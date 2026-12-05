/*
* Wildcard Matching Engine
* Copyright 2026 Alexander Danileiko
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at:
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* This software is provided on an "AS IS" basis, WITHOUT WARRANTIES OR CONDITIONS
* OF ANY KIND, either express or implied.
*/

#pragma once

#include "wild_card_nfa_platform.h"

#if (defined(__GNUC__) || defined(__clang__)) && defined(NFA_HAS_X86)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

// -------------------------------------------------------------------------------------
// Hardware SIMD Backend Kernels (SSE4.1, AVX2, AVX-512BW/VL, ARM64 NEON, and Scalar)
//
// Architectural Overview:
//   Implements pure-ISA, NFA_NOINLINE direct-call vector kernels shared by WildcardNfa
//   for steady-state '*' skipping, UTF-8 non-ASCII boundary scanning, and literal-run
//   verification across 8-bit, 16-bit, and 32-bit character types:
//     - TraitsSse41  : 128-bit x64 SSSE3 + SSE4.1 (16 B/iter).
//     - TraitsAvx2   : 256-bit pure-VEX x64 AVX2 (32 B/iter; zero legacy non-VEX SSE
//                      instructions to eliminate AVX-SSE transition stalls on MSVC).
//     - TraitsAvx512 : 512-bit x64 AVX-512F + BW + VL (64 B/iter in nested Zmm traits
//                      with automatic 32-byte TraitsAvx2 tail and pure-scalar >= 64 B
//                      entry gates so short inputs never touch ZMM registers).
//     - TraitsNeon   : 128-bit ARM64 NEON (16 B/iter) with strict-aliasing-safe memcpy
//                      loads and 4-bit-per-byte vshrn_n_u16 nibble-mask indexing.
//     - TraitsNoTail / TraitsScalar : Terminal/scalar sentinel traits satisfying C++20
//                      two-phase template parsing inside discarded if constexpr branches.
//
// Kernel Set Stamped per ISA (via NFA_DEFINE_SIMD_COMMON_KERNELS):
//   1. SkipBroadcastPair    : 1-2 exit DualOr broadcast OR exact 2-char digraph (NextChar)
//                             using single-op bit-5 case masking and packed 64-bit returns.
//   2. SkipBroadcastNextLut : Primary broadcast scan + inline 2nd-char 16-byte nibble LUT.
//   3. SkipToNonAscii       : Pure-ASCII fast-skip for UTF-8 non-ASCII exits.
//   4. VerifyLiteralRun     : Multi-lane literal-run verification with branchless ASCII
//                             case-folding, overlapping unaligned tail, and exact
//                             UTF-8 / UTF-16 multi-unit resumption.
//   5. SkipAsciiSet         : Unified 1-char pshufb/vqtbl1q_u8 nibble LUT (IsTeddy2 == false)
//                             and 2-char 8-bucket Teddy (IsTeddy2 == true) ASCII-set scanner.
//
// ABI & Microarchitecture Design:
//   - Keeping SIMD kernels NFA_NOINLINE keeps caller VM frames 100% scalar-clean (zero
//     XMM/YMM/ZMM spills, zero stack realignment, zero Windows x64 xmm6..xmm15 saves).
//   - Stateless TPolicy overloads omit the policy argument so Windows x64 calls remain
//     within 4 GPR arguments with zero stack spills; packed 64-bit returns combine hit
//     status (SIMD_SKIP_HIT_BIT) and updated offset in RAX/X0.
//   - Unlikely non-ASCII 16/32-bit chunks delegate to shared NFA_NOINLINE scalar helpers
//     (ScanNonAsciiChunk, VerifyNonAsciiChunk, ScanAsciiSetScalarChunk) to keep hot SIMD
//     loops compact inside L1 I-cache / DSB uop cache.
// -------------------------------------------------------------------------------------
namespace WildcardNfaDetail
{
    // High bit packed into SkipBroadcastPair / SkipBroadcastNextLut return values so
    // both hit status and updated offset return in a single 64-bit register (RAX/X0)
    // without spilling an out-parameter on Windows x64 ABI (valid since length <= PTRDIFF_MAX).
    inline constexpr uint64_t SIMD_SKIP_HIT_BIT = (1ULL << 63);

    // Broadcast wildcard scanning strategy shared across SIMD backends and 64-bit SWAR
    enum class BroadcastScanMode : uint8_t
    {
        DualOr   = 0, // Matches exit1 OR exit2
        NextLut  = 1, // Matches exit1 followed by a character in 16-byte nextLut16
        NextChar = 2  // Matches exact 2-char digraph (exit1 followed by exit2)
    };

    // ---------------------------------------------------------------------------------
    // Precomputes a branchless bit-5 OR mask and lowercase target for single-character
    // standard-ASCII case-insensitive comparisons:
    //   - For ASCII letters 'A'..'Z': (x | 0x20) == (c | 0x20) matches strictly {c, c+32}
    //     across all 8/16/32-bit values with zero false positives.
    //   - For non-letters (or exact mode): mask = 0, target = c (exact equality).
    //
    // Parameters:
    //   exitChar  - Pre-normalized exit character ('A'..'Z' for letters under CI).
    //   outMask   - Out-parameter receiving 0x20 for ASCII letters under CI, else 0.
    //   outTarget - Out-parameter receiving (exitChar | 0x20) for ASCII letters, else exitChar.
    // ---------------------------------------------------------------------------------
    template <bool IsCaseInsensitive, SupportedNfaChar TChar>
    NFA_FORCEINLINE void ComputeAsciiCaseMaskAndTarget(TChar               exitChar,
                                                       TChar& NFA_RESTRICT outMask,
                                                       TChar& NFA_RESTRICT outTarget) noexcept
    {
        if constexpr (IsCaseInsensitive)
        {
            uint32_t code = ToUnsignedCode(exitChar);
            if (code >= 'A' && code <= 'Z')
            {
                outMask   = static_cast<TChar>(0x20U);
                outTarget = static_cast<TChar>(code | 0x20U);
                return;
            }
        }

        outMask   = static_cast<TChar>(0);
        outTarget = exitChar;
    }

    // ---------------------------------------------------------------------------------
    // Shared cold scalar fallback helpers invoked inside SIMD backends only when an
    // unlikely non-ASCII 16-bit/32-bit block is encountered. Marked NFA_NOINLINE so
    // MSVC, GCC, and Clang keep hot SIMD kernels I-cache dense with minimal register
    // pressure and share one cold instantiation across all x86 ISA backends.
    //
    // Parameters:
    //   text            - Input code-unit buffer.
    //   cursor          - Starting index of the non-ASCII SIMD chunk within text.
    //   count           - Number of code units in the current SIMD chunk (STEP).
    //   exit1           - Pre-normalized primary exit character.
    //   exit2           - Pre-normalized secondary exit (DualOr) or 2nd digraph char (NextChar).
    //   nextLut16       - 16-byte 2nd-char nibble LUT (used when Mode == NextLut).
    //   stopOnNonAscii2 - True if NextLut's 2nd-char test accepts non-ASCII units >= 0x80.
    //   policy          - Active case-folding policy.
    //
    // Return:
    //   Index of the first matching hit or UTF-16 surrogate boundary, or SIZE_MAX on miss
    //   (scalar return avoids out-parameter stack spills in SIMD callers).
    // ---------------------------------------------------------------------------------
    template <BroadcastScanMode Mode, SupportedNfaChar TChar, typename TPolicy>
    NFA_NOINLINE inline size_t ScanNonAsciiChunk(const TChar* NFA_RESTRICT   text,
                                                 size_t                      cursor,
                                                 size_t                      count,
                                                 TChar                       exit1,
                                                 TChar                       exit2,
                                                 const uint8_t* NFA_RESTRICT nextLut16,
                                                 bool                        stopOnNonAscii2,
                                                 const TPolicy&              policy) noexcept
    {
        (void)exit2;
        (void)nextLut16;
        (void)stopOnNonAscii2;

        constexpr bool IS_UTF16 = PolicyIsUtf16<TPolicy>();

        for (size_t k = 0; k < count; k++)
        {
            if constexpr (IS_UTF16)
            {
                uint32_t raw0 = ToUnsignedCode(text[cursor + k]);
                if ((raw0 & 0xF800U) == 0xD800U)
                {
                    // Halt on a UTF-16 surrogate boundary for full pair decoding in the VM
                    return cursor + k;
                }

                uint32_t folded = policy(raw0);
                if constexpr (Mode == BroadcastScanMode::NextLut)
                {
                    if (folded == ToUnsignedCode(exit1) &&
                        MatchesNextLut(text[cursor + k + 1], nextLut16, stopOnNonAscii2))
                    {
                        return cursor + k;
                    }
                }
                else if constexpr (Mode == BroadcastScanMode::NextChar)
                {
                    if (folded == ToUnsignedCode(exit1))
                    {
                        // Also yield to VM if lookahead unit is a surrogate so it is never split
                        uint32_t raw1 = ToUnsignedCode(text[cursor + k + 1]);
                        if ((raw1 & 0xF800U) == 0xD800U || policy(raw1) == ToUnsignedCode(exit2))
                        {
                            return cursor + k;
                        }
                    }
                }
                else if (folded == ToUnsignedCode(exit1) || folded == ToUnsignedCode(exit2))
                {
                    return cursor + k;
                }
            }
            else
            {
                TChar folded = policy(text[cursor + k]);
                if constexpr (Mode == BroadcastScanMode::NextLut)
                {
                    if (folded == exit1 && MatchesNextLut(text[cursor + k + 1], nextLut16, stopOnNonAscii2))
                    {
                        return cursor + k;
                    }
                }
                else if constexpr (Mode == BroadcastScanMode::NextChar)
                {
                    if (folded == exit1 && policy(text[cursor + k + 1]) == exit2)
                    {
                        return cursor + k;
                    }
                }
                else if (folded == exit1 || folded == exit2)
                {
                    return cursor + k;
                }
            }
        }

        return SIZE_MAX;
    }

    // ---------------------------------------------------------------------------------
    // Cold scalar fallback verifying a non-ASCII 16-bit/32-bit chunk inside SIMD
    // VerifyLiteralRun().
    //
    // Parameters:
    //   text     - Input slice for the current SIMD chunk.
    //   expected - Pre-normalized expected literal slice.
    //   count    - Number of TChar elements in the chunk (STEP).
    //   policy   - Active case-folding policy.
    //
    // Return:
    //   1 : Chunk matched expected[0..count-1].
    //   0 : Mismatch.
    //  -1 : UTF-16 surrogate encountered (caller falls back to code-point stepping).
    // ---------------------------------------------------------------------------------
    template <SupportedNfaChar TChar, typename TPolicy>
    NFA_NOINLINE inline int VerifyNonAsciiChunk(const TChar* NFA_RESTRICT text,
                                                const TChar* NFA_RESTRICT expected,
                                                size_t                    count,
                                                const TPolicy&            policy) noexcept
    {
        constexpr bool IS_UTF16 = PolicyIsUtf16<TPolicy>();

        for (size_t k = 0; k < count; k++)
        {
            if constexpr (IS_UTF16)
            {
                uint32_t raw = ToUnsignedCode(text[k]);
                if ((raw & 0xF800U) == 0xD800U)
                {
                    return -1;
                }

                if (policy(raw) != ToUnsignedCode(expected[k]))
                {
                    return 0;
                }
            }
            else
            {
                if (policy(text[k]) != expected[k])
                {
                    return 0;
                }
            }
        }

        return 1;
    }

    // ---------------------------------------------------------------------------------
    // Cold scalar fallback for 1-char / 2-char 8-bucket Teddy ASCII-set scanning on
    // non-ASCII 16-bit/32-bit chunks. Precondition: cursor + count + IsTeddy2 <= length.
    //
    // Parameters:
    //   text            - Input code-unit buffer.
    //   cursor          - Starting index of the chunk within text.
    //   count           - Number of TChar elements in the chunk (STEP).
    //   lut64           - 16-byte nibble LUT (IsTeddy2 == false) or 4x16B Teddy2 table.
    //   stopOnNonAscii1 - True if primary character check must stop on code units >= 0x80.
    //   stopOnNonAscii2 - True if Teddy2 2nd-char check must stop on code units >= 0x80.
    //
    // Return:
    //   Index of the first hit or non-ASCII stop boundary, or SIZE_MAX on miss.
    // ---------------------------------------------------------------------------------
    template <bool IsTeddy2, SupportedNfaChar TChar>
    NFA_NOINLINE inline size_t ScanAsciiSetScalarChunk(const TChar* NFA_RESTRICT   text,
                                                       size_t                      cursor,
                                                       size_t                      count,
                                                       const uint8_t* NFA_RESTRICT lut64,
                                                       bool                        stopOnNonAscii1,
                                                       bool                        stopOnNonAscii2) noexcept
    {
        for (size_t k = 0; k < count; k++)
        {
            if constexpr (!IsTeddy2)
            {
                (void)stopOnNonAscii2;
                if (MatchesNextLut(text[cursor + k], lut64, stopOnNonAscii1))
                {
                    return cursor + k;
                }
            }
            else
            {
                uint32_t c0 = ToUnsignedCode(text[cursor + k]);
                if (c0 >= 0x80U)
                {
                    if (stopOnNonAscii1)
                    {
                        return cursor + k;
                    }

                    continue;
                }

                // Intersect 1st-char low/high nibble bucket masks; check 2nd-char tables only if non-zero
                uint8_t b0 = static_cast<uint8_t>(lut64[c0 & 0x0FU] & lut64[16 + (c0 >> 4)]);
                if (b0 != 0)
                {
                    uint32_t c1 = ToUnsignedCode(text[cursor + k + 1]);
                    if (c1 >= 0x80U)
                    {
                        if (stopOnNonAscii2)
                        {
                            return cursor + k;
                        }

                        continue;
                    }

                    if ((b0 & lut64[32 + (c1 & 0x0FU)] & lut64[48 + (c1 >> 4)]) != 0)
                    {
                        return cursor + k;
                    }
                }
            }
        }

        return SIZE_MAX;
    }

    // Constant nibble bit-position lookup tables for pshufb / vqtbl1q_u8:
    // Indices 0..7 map high nibble 0..7 to bitmask 0x01..0x80; indices 8..15 map
    // non-ASCII bytes (>= 0x80) to 0x00. Pre-replicated 32-byte and 64-byte
    // copies let AVX2/AVX-512 load via pure VEX/EVEX without any legacy non-VEX SSE loads.
    alignas(16) inline constexpr uint8_t ASCII_HIGH_NIBBLE_BITMASK[16] =
    {
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U
    };

    alignas(32) inline constexpr uint8_t ASCII_HIGH_NIBBLE_BITMASK_256[32] =
    {
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U
    };

    alignas(64) inline constexpr uint8_t ASCII_HIGH_NIBBLE_BITMASK_512[64] =
    {
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U
    };

#if defined(NFA_HAS_X86)
    // Aligned static bitmasks enabling direct memory-operand folding in ptest / vptest /
    // packuswb so SSE4.1 and AVX2 SkipAsciiSet stay within Windows x64's 6 volatile
    // vector registers (xmm0..xmm5 / ymm0..ymm5) with zero callee-saved spills.
    alignas(16) inline constexpr uint16_t NON_ASCII_MASK16_128[8] =
    {
        0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U
    };

    alignas(16) inline constexpr uint32_t NON_ASCII_MASK32_128[4] =
    {
        0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U
    };

    alignas(32) inline constexpr uint16_t NON_ASCII_MASK16_256[16] =
    {
        0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U,
        0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U, 0xFF80U
    };

    alignas(32) inline constexpr uint32_t NON_ASCII_MASK32_256[8] =
    {
        0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U,
        0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U, 0xFFFFFF80U
    };

    // High-half padding (0x00FF -> packs to byte 0xFF) for UTF-32 PackAsciiToBytes:
    // byte 0xFF has high nibble 0xF, which always maps to 0x00 in pshufb hiLut (never matches).
    alignas(32) inline constexpr uint16_t PAD_FF16_256[16] =
    {
        0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU,
        0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU, 0x00FFU
    };
#endif

    // ---------------------------------------------------------------------------------
    // Sentinel traits type used both as TAIL_TRAITS for terminal backends
    // (TraitsSse41, TraitsAvx2, TraitsNeon) and as TraitsScalar for SimdMode::Scalar so
    // TRAITS::template ... remains syntactically valid inside discarded if constexpr
    // branches under strict C++20 two-phase parsing.
    // ---------------------------------------------------------------------------------
    struct TraitsNoTail
    {
        static constexpr bool   IS_SIMD          = false; // Disables all vector kernel dispatch in VM templates
        static constexpr size_t BYTES_PER_VEC    = 0;     // No SIMD vector width
        static constexpr size_t MIN_SIMD_BYTES   = 0;     // Unused when IS_SIMD == false
        static constexpr size_t MIN_VERIFY_BYTES = 0;     // Unused when IS_SIMD == false

        template <SupportedNfaChar TChar>
        static consteval size_t MinAsciiSetChars() noexcept
        {
            return 0;
        }

        template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>
            requires (std::is_empty_v<TPolicy>)
        static uint64_t SkipBroadcastPair(const TChar*, size_t, size_t offset, uint64_t) noexcept
        {
            return static_cast<uint64_t>(offset);
        }

        template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>
            requires (!std::is_empty_v<TPolicy>)
        static uint64_t SkipBroadcastPair(const TChar*, size_t, size_t offset, uint64_t, const TPolicy&) noexcept
        {
            return static_cast<uint64_t>(offset);
        }

        template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>
            requires (std::is_empty_v<TPolicy>)
        static uint64_t SkipBroadcastNextLut(const TChar*, size_t, size_t offset, uint64_t, const uint8_t*) noexcept
        {
            return static_cast<uint64_t>(offset);
        }

        template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>
            requires (!std::is_empty_v<TPolicy>)
        static uint64_t SkipBroadcastNextLut(const TChar*, size_t, size_t offset, uint64_t, const uint8_t*, const TPolicy&) noexcept
        {
            return static_cast<uint64_t>(offset);
        }

        template <bool IsTeddy2, SupportedNfaChar TChar>
        static bool SkipAsciiSet(const TChar*, size_t, const uint8_t*, uint32_t, size_t&) noexcept
        {
            return false;
        }

        template <SupportedNfaChar TChar>
            requires (sizeof(TChar) == 1)
        static bool SkipToNonAscii(const TChar*, size_t, size_t&) noexcept
        {
            return false;
        }

        template <SupportedNfaChar TChar, typename TPolicy>
        static int64_t VerifyLiteralRun(const TChar*, const TChar*, uint32_t, const TPolicy&) noexcept
        {
            return -1;
        }
    };

    // Alias designating the pure-scalar / 64-bit SWAR execution backend
    using TraitsScalar = TraitsNoTail;

    // ---------------------------------------------------------------------------------
    // Shared SIMD Kernel Generator Macro (SkipBroadcastPair, SkipBroadcastNextLut,
    // SkipToNonAscii, VerifyLiteralRun, SkipAsciiSet). Stamped as NFA_NOINLINE
    // direct-call kernels inside each ISA traits struct so the VM stack frames remain
    // 100% scalar-clean (zero YMM/XMM spills, zero stack realignment, zero DSB
    // uop-cache overflow) while executing pure ISA vector code via direct non-indirect
    // calls.
    // ---------------------------------------------------------------------------------
#define NFA_DEFINE_SIMD_COMMON_KERNELS(TARGET_ATTR, TAIL_TRAITS)                                                                 \
    /* Scans for DualOr (exit1 | exit2) or NextChar (2-char digraph exit1 followed by exit2).                                    \
       Returns updated offset in low 63 bits with SIMD_SKIP_HIT_BIT set iff a hit/boundary occurred. */                          \
    template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>                                    \
    TARGET_ATTR static NFA_FORCEINLINE uint64_t SkipBroadcastPairImpl(const TChar* NFA_RESTRICT     text,                        \
                                                                      size_t                        length,                      \
                                                                      size_t                        offset,                      \
                                                                      uint64_t                      packedExits,                 \
                                                                      [[maybe_unused]] const TPolicy& policy) noexcept           \
    {                                                                                                                            \
        static_assert(sizeof(size_t) <= sizeof(uint64_t));                                                                       \
                                                                                                                                 \
        const TChar      exit1               = static_cast<TChar>(packedExits & 0xFFFFFFFFULL);                                  \
        const TChar      exit2               = static_cast<TChar>(packedExits >> 32);                                            \
        constexpr size_t STEP                = BYTES_PER_VEC / sizeof(TChar);                                                    \
        constexpr size_t GUARD               = STEP + (IsNextChar ? 1U : 0U);                                                    \
        constexpr bool   IS_CI               = TPolicy::isCaseInsensitive;                                                       \
        constexpr bool   IS_UTF8             = TPolicy::isUtf8;                                                                  \
        constexpr bool   PURE_ASCII          = PolicyIsPureAsciiFoldOnly<TPolicy>();                                             \
        constexpr bool   STOP_UTF8_NON_ASCII = IS_UTF8 && IS_CI && StopOnNonAscii;                                               \
                                                                                                                                 \
        size_t cursor = offset;                                                                                                  \
                                                                                                                                 \
        /* Guard prevents touching wider registers (e.g., ZMM) and keeps +1 lookahead in-bounds */                               \
        if (cursor + GUARD <= length)                                                                                            \
        {                                                                                                                        \
            TChar mask1Char   = 0;                                                                                               \
            TChar target1Char = 0;                                                                                               \
            TChar mask2Char   = 0;                                                                                               \
            TChar target2Char = 0;                                                                                               \
            ComputeAsciiCaseMaskAndTarget<IS_CI, TChar>(exit1, mask1Char, target1Char);                                          \
            ComputeAsciiCaseMaskAndTarget<IS_CI, TChar>(exit2, mask2Char, target2Char);                                          \
                                                                                                                                 \
            const auto                  vTarget1 = Broadcast<TChar>(target1Char);                                                \
            const auto                  vTarget2 = Broadcast<TChar>(target2Char);                                                \
            [[maybe_unused]] const auto vMask1   = Broadcast<TChar>(mask1Char);                                                  \
            [[maybe_unused]] const auto vMask2   = Broadcast<TChar>(mask2Char);                                                  \
            [[maybe_unused]] const bool hasTwo   = (!IsNextChar) && (exit1 != exit2);                                            \
                                                                                                                                 \
            while (cursor + GUARD <= length)                                                                                     \
            {                                                                                                                    \
                auto raw0 = Load<TChar>(text + cursor);                                                                          \
                [[maybe_unused]] decltype(raw0) raw1;                                                                            \
                if constexpr (IsNextChar)                                                                                        \
                {                                                                                                                \
                    raw1 = Load<TChar>(text + cursor + 1);                                                                       \
                }                                                                                                                \
                                                                                                                                 \
                /* 16/32-bit CI with non-ASCII fold targets: delegate unlikely non-ASCII chunks to cold scalar */                \
                if constexpr (!IS_UTF8 && IS_CI && !PURE_ASCII)                                                                  \
                {                                                                                                                \
                    auto checkVec = raw0;                                                                                        \
                    if constexpr (IsNextChar)                                                                                    \
                    {                                                                                                            \
                        checkVec = BitOr<TChar>(raw0, raw1);                                                                     \
                    }                                                                                                            \
                                                                                                                                 \
                    if (HasNonAscii<TChar>(checkVec)) [[unlikely]]                                                               \
                    {                                                                                                            \
                        constexpr BroadcastScanMode SCAN_MODE = IsNextChar                                                       \
                            ? BroadcastScanMode::NextChar                                                                        \
                            : BroadcastScanMode::DualOr;                                                                         \
                        size_t hitPos = ScanNonAsciiChunk<SCAN_MODE>(                                                            \
                                text, cursor, STEP, exit1, exit2, nullptr, false, policy);                                       \
                        if (hitPos != SIZE_MAX)                                                                                  \
                        {                                                                                                        \
                            return static_cast<uint64_t>(hitPos) | SIMD_SKIP_HIT_BIT;                                            \
                        }                                                                                                        \
                                                                                                                                 \
                        cursor += STEP;                                                                                          \
                        continue;                                                                                                \
                    }                                                                                                            \
                }                                                                                                                \
                                                                                                                                 \
                decltype(CmpSingleEq<TChar>(raw0, vTarget1)) hitMask;                                                            \
                if constexpr (IS_CI)                                                                                             \
                {                                                                                                                \
                    [[maybe_unused]] decltype(hitMask) nonAsciiMask;                                                             \
                    if constexpr (STOP_UTF8_NON_ASCII)                                                                           \
                    {                                                                                                            \
                        /* Extract non-ASCII mask before masking raw0/raw1 to stay <= 6 volatile YMMs */                         \
                        auto checkVec = raw0;                                                                                    \
                        if constexpr (IsNextChar)                                                                                \
                        {                                                                                                        \
                            checkVec = BitOr<TChar>(raw0, raw1);                                                                 \
                        }                                                                                                        \
                                                                                                                                 \
                        nonAsciiMask = NonAsciiMask8(checkVec);                                                                  \
                    }                                                                                                            \
                                                                                                                                 \
                    auto cmp0 = BitOr<TChar>(raw0, vMask1);                                                                      \
                    if constexpr (IsNextChar)                                                                                    \
                    {                                                                                                            \
                        hitMask = CmpPairAnd<TChar>(cmp0, vTarget1, BitOr<TChar>(raw1, vMask2), vTarget2);                       \
                    }                                                                                                            \
                    else                                                                                                         \
                    {                                                                                                            \
                        auto cmp2 = hasTwo ? BitOr<TChar>(raw0, vMask2) : cmp0;                                                  \
                        hitMask   = CmpDualOr<TChar>(cmp0, vTarget1, cmp2, vTarget2, hasTwo);                                    \
                    }                                                                                                            \
                                                                                                                                 \
                    if constexpr (STOP_UTF8_NON_ASCII)                                                                           \
                    {                                                                                                            \
                        hitMask = OrMasks(hitMask, nonAsciiMask);                                                                \
                    }                                                                                                            \
                }                                                                                                                \
                else                                                                                                             \
                {                                                                                                                \
                    if constexpr (IsNextChar)                                                                                    \
                    {                                                                                                            \
                        hitMask = CmpPairAnd<TChar>(raw0, vTarget1, raw1, vTarget2);                                             \
                    }                                                                                                            \
                    else                                                                                                         \
                    {                                                                                                            \
                        hitMask = CmpDualOr<TChar>(raw0, vTarget1, raw0, vTarget2, hasTwo);                                      \
                    }                                                                                                            \
                }                                                                                                                \
                                                                                                                                 \
                if (AnyHit(hitMask))                                                                                             \
                {                                                                                                                \
                    return static_cast<uint64_t>(cursor + FirstHitLane<TChar>(hitMask)) |                                        \
                           SIMD_SKIP_HIT_BIT;                                                                                    \
                }                                                                                                                \
                                                                                                                                 \
                cursor += STEP;                                                                                                  \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        /* Delegate remaining 32..63 byte tail to narrower SIMD backend (e.g., AVX-512 -> AVX2) */                               \
        if constexpr (!std::is_same_v<TAIL_TRAITS, TraitsNoTail>)                                                                \
        {                                                                                                                        \
            if (cursor + (TAIL_TRAITS::BYTES_PER_VEC / sizeof(TChar)) + (IsNextChar ? 1U : 0U) <= length)                        \
            {                                                                                                                    \
                if constexpr (std::is_empty_v<TPolicy>)                                                                          \
                {                                                                                                                \
                    return TAIL_TRAITS::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text,             \
                                                                                                               length,           \
                                                                                                               cursor,           \
                                                                                                               packedExits);     \
                }                                                                                                                \
                else                                                                                                             \
                {                                                                                                                \
                    return TAIL_TRAITS::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text,             \
                                                                                                               length,           \
                                                                                                               cursor,           \
                                                                                                               packedExits,      \
                                                                                                               policy);          \
                }                                                                                                                \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        return static_cast<uint64_t>(cursor);                                                                                    \
    }                                                                                                                            \
                                                                                                                                 \
    template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>                                    \
        requires (std::is_empty_v<TPolicy>)                                                                                      \
    TARGET_ATTR static NFA_NOINLINE uint64_t SkipBroadcastPair(const TChar* NFA_RESTRICT text,                                   \
                                                               size_t                    length,                                 \
                                                               size_t                    offset,                                 \
                                                               uint64_t                  packedExits) noexcept                   \
    {                                                                                                                            \
        return SkipBroadcastPairImpl<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits, TPolicy{});  \
    }                                                                                                                            \
                                                                                                                                 \
    template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>                                    \
        requires (!std::is_empty_v<TPolicy>)                                                                                     \
    TARGET_ATTR static NFA_NOINLINE uint64_t SkipBroadcastPair(const TChar* NFA_RESTRICT text,                                   \
                                                               size_t                    length,                                 \
                                                               size_t                    offset,                                 \
                                                               uint64_t                  packedExits,                            \
                                                               const TPolicy&            policy) noexcept                        \
    {                                                                                                                            \
        return SkipBroadcastPairImpl<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits, policy);     \
    }                                                                                                                            \
                                                                                                                                 \
    /* Scans for primary exit1 and verifies the following lookahead character against 16-byte nextLut16.                         \
       Returns updated offset in low 63 bits with SIMD_SKIP_HIT_BIT set iff a verified hit or UTF-8 stop occurred. */            \
    template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>                                                    \
    TARGET_ATTR static NFA_FORCEINLINE uint64_t SkipBroadcastNextLutImpl(const TChar* NFA_RESTRICT   text,                       \
                                                                         size_t                      length,                     \
                                                                         size_t                      offset,                     \
                                                                         uint64_t                    exitAndStop,                \
                                                                         const uint8_t* NFA_RESTRICT nextLut16,                  \
                                                                         [[maybe_unused]] const TPolicy& policy) noexcept        \
    {                                                                                                                            \
        static_assert(sizeof(size_t) <= sizeof(uint64_t));                                                                       \
                                                                                                                                 \
        const TChar      exit1               = static_cast<TChar>(exitAndStop & 0xFFFFFFFFULL);                                  \
        const bool       stopOnNonAscii2     = (exitAndStop >> 32) != 0;                                                         \
        constexpr size_t STEP                = BYTES_PER_VEC / sizeof(TChar);                                                    \
        constexpr size_t GUARD               = STEP + 1U;                                                                        \
        constexpr bool   IS_CI               = TPolicy::isCaseInsensitive;                                                       \
        constexpr bool   IS_UTF8             = TPolicy::isUtf8;                                                                  \
        constexpr bool   PURE_ASCII          = PolicyIsPureAsciiFoldOnly<TPolicy>();                                             \
        constexpr bool   STOP_UTF8_NON_ASCII = IS_UTF8 && IS_CI && StopOnNonAscii1;                                              \
                                                                                                                                 \
        size_t cursor = offset;                                                                                                  \
                                                                                                                                 \
        /* Guard prevents touching wider registers (e.g., ZMM) and keeps +1 lookahead in-bounds */                               \
        if (cursor + GUARD <= length)                                                                                            \
        {                                                                                                                        \
            TChar mask1Char   = 0;                                                                                               \
            TChar target1Char = 0;                                                                                               \
            ComputeAsciiCaseMaskAndTarget<IS_CI, TChar>(exit1, mask1Char, target1Char);                                          \
                                                                                                                                 \
            const auto                  vTarget1 = Broadcast<TChar>(target1Char);                                                \
            [[maybe_unused]] const auto vMask1   = Broadcast<TChar>(mask1Char);                                                  \
                                                                                                                                 \
            while (cursor + GUARD <= length)                                                                                     \
            {                                                                                                                    \
                auto raw = Load<TChar>(text + cursor);                                                                           \
                                                                                                                                 \
                if constexpr (!IS_UTF8 && IS_CI && !PURE_ASCII)                                                                  \
                {                                                                                                                \
                    if (HasNonAscii<TChar>(raw)) [[unlikely]]                                                                    \
                    {                                                                                                            \
                        size_t hitPos = ScanNonAsciiChunk<BroadcastScanMode::NextLut>(text,                                      \
                                                                                      cursor,                                    \
                                                                                      STEP,                                      \
                                                                                      exit1,                                     \
                                                                                      exit1,                                     \
                                                                                      nextLut16,                                 \
                                                                                      stopOnNonAscii2,                           \
                                                                                      policy);                                   \
                        if (hitPos != SIZE_MAX)                                                                                  \
                        {                                                                                                        \
                            return static_cast<uint64_t>(hitPos) | SIMD_SKIP_HIT_BIT;                                            \
                        }                                                                                                        \
                                                                                                                                 \
                        cursor += STEP;                                                                                          \
                        continue;                                                                                                \
                    }                                                                                                            \
                }                                                                                                                \
                                                                                                                                 \
                [[maybe_unused]] decltype(CmpSingleEq<TChar>(raw, vTarget1)) nonAsciiMask;                                       \
                if constexpr (STOP_UTF8_NON_ASCII)                                                                               \
                {                                                                                                                \
                    nonAsciiMask = NonAsciiMask8(raw);                                                                           \
                }                                                                                                                \
                                                                                                                                 \
                auto eqMask = IS_CI                                                                                              \
                    ? CmpSingleEq<TChar>(BitOr<TChar>(raw, vMask1), vTarget1)                                                    \
                    : CmpSingleEq<TChar>(raw, vTarget1);                                                                         \
                                                                                                                                 \
                bool hasStop = AnyHit(eqMask);                                                                                   \
                if constexpr (STOP_UTF8_NON_ASCII)                                                                               \
                {                                                                                                                \
                    hasStop = hasStop || AnyHit(nonAsciiMask);                                                                   \
                }                                                                                                                \
                                                                                                                                 \
                if (hasStop)                                                                                                     \
                {                                                                                                                \
                    [[maybe_unused]] size_t firstNonAscii = STEP;                                                                \
                    if constexpr (STOP_UTF8_NON_ASCII)                                                                           \
                    {                                                                                                            \
                        if (AnyHit(nonAsciiMask))                                                                                \
                        {                                                                                                        \
                            firstNonAscii = FirstHitLane<TChar>(nonAsciiMask);                                                   \
                        }                                                                                                        \
                    }                                                                                                            \
                                                                                                                                 \
                    /* Test each candidate 1st-char hit strictly before any earlier UTF-8 non-ASCII stop byte */                 \
                    for (auto bits = ToHitBits(eqMask); bits != 0; )                                                             \
                    {                                                                                                            \
                        size_t lane = FirstHitLane<TChar>(bits);                                                                 \
                        if constexpr (STOP_UTF8_NON_ASCII)                                                                       \
                        {                                                                                                        \
                            if (lane >= firstNonAscii)                                                                           \
                            {                                                                                                    \
                                break;                                                                                           \
                            }                                                                                                    \
                        }                                                                                                        \
                                                                                                                                 \
                        if (MatchesNextLut(text[cursor + lane + 1], nextLut16, stopOnNonAscii2))                                 \
                        {                                                                                                        \
                            return static_cast<uint64_t>(cursor + lane) | SIMD_SKIP_HIT_BIT;                                     \
                        }                                                                                                        \
                                                                                                                                 \
                        bits = ClearBitLane<TChar>(bits, lane);                                                                  \
                    }                                                                                                            \
                                                                                                                                 \
                    /* No earlier ASCII candidate passed nextLut16: stop at the first UTF-8 non-ASCII byte if present */         \
                    if constexpr (STOP_UTF8_NON_ASCII)                                                                           \
                    {                                                                                                            \
                        if (firstNonAscii < STEP)                                                                                \
                        {                                                                                                        \
                            return static_cast<uint64_t>(cursor + firstNonAscii) | SIMD_SKIP_HIT_BIT;                            \
                        }                                                                                                        \
                    }                                                                                                            \
                }                                                                                                                \
                                                                                                                                 \
                cursor += STEP;                                                                                                  \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        if constexpr (!std::is_same_v<TAIL_TRAITS, TraitsNoTail>)                                                                \
        {                                                                                                                        \
            if (cursor + (TAIL_TRAITS::BYTES_PER_VEC / sizeof(TChar)) + 1U <= length)                                            \
            {                                                                                                                    \
                if constexpr (std::is_empty_v<TPolicy>)                                                                          \
                {                                                                                                                \
                    return TAIL_TRAITS::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text,                     \
                                                                                                       length,                   \
                                                                                                       cursor,                   \
                                                                                                       exitAndStop,              \
                                                                                                       nextLut16);               \
                }                                                                                                                \
                else                                                                                                             \
                {                                                                                                                \
                    return TAIL_TRAITS::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text,                     \
                                                                                                       length,                   \
                                                                                                       cursor,                   \
                                                                                                       exitAndStop,              \
                                                                                                       nextLut16,                \
                                                                                                       policy);                  \
                }                                                                                                                \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        return static_cast<uint64_t>(cursor);                                                                                    \
    }                                                                                                                            \
                                                                                                                                 \
    template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>                                                    \
        requires (std::is_empty_v<TPolicy>)                                                                                      \
    TARGET_ATTR static NFA_NOINLINE uint64_t SkipBroadcastNextLut(const TChar* NFA_RESTRICT   text,                              \
                                                                  size_t                      length,                            \
                                                                  size_t                      offset,                            \
                                                                  uint64_t                    exitAndStop,                       \
                                                                  const uint8_t* NFA_RESTRICT nextLut16) noexcept                \
    {                                                                                                                            \
        return SkipBroadcastNextLutImpl<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16, TPolicy{}); \
    }                                                                                                                            \
                                                                                                                                 \
    template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>                                                    \
        requires (!std::is_empty_v<TPolicy>)                                                                                     \
    TARGET_ATTR static NFA_NOINLINE uint64_t SkipBroadcastNextLut(const TChar* NFA_RESTRICT   text,                              \
                                                                  size_t                      length,                            \
                                                                  size_t                      offset,                            \
                                                                  uint64_t                    exitAndStop,                       \
                                                                  const uint8_t* NFA_RESTRICT nextLut16,                         \
                                                                  const TPolicy&              policy) noexcept                   \
    {                                                                                                                            \
        return SkipBroadcastNextLutImpl<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16, policy);  \
    }                                                                                                                            \
                                                                                                                                 \
    /* Fast-skips pure-ASCII UTF-8 stretches until the first byte >= 0x80 (returns true iff found). */                           \
    template <SupportedNfaChar TChar>                                                                                            \
        requires (sizeof(TChar) == 1)                                                                                            \
    TARGET_ATTR static NFA_NOINLINE bool SkipToNonAscii(const TChar* NFA_RESTRICT text,                                          \
                                                        size_t                    length,                                        \
                                                        size_t& NFA_RESTRICT      offset) noexcept                               \
    {                                                                                                                            \
        size_t cursor = offset;                                                                                                  \
                                                                                                                                 \
        while (cursor + BYTES_PER_VEC <= length)                                                                                 \
        {                                                                                                                        \
            auto nonAscii = NonAsciiMask8(Load<TChar>(text + cursor));                                                           \
            if (AnyHit(nonAscii))                                                                                                \
            {                                                                                                                    \
                offset = cursor + FirstHitLane<TChar>(nonAscii);                                                                 \
                return true;                                                                                                     \
            }                                                                                                                    \
                                                                                                                                 \
            cursor += BYTES_PER_VEC;                                                                                             \
        }                                                                                                                        \
                                                                                                                                 \
        offset = cursor;                                                                                                         \
        if constexpr (!std::is_same_v<TAIL_TRAITS, TraitsNoTail>)                                                                \
        {                                                                                                                        \
            if (cursor + TAIL_TRAITS::BYTES_PER_VEC <= length)                                                                   \
            {                                                                                                                    \
                return TAIL_TRAITS::template SkipToNonAscii<TChar>(text, length, offset);                                        \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        return false;                                                                                                            \
    }                                                                                                                            \
                                                                                                                                 \
    /* Returns static_cast<int64_t>(runLen) on full match, -1 on mismatch, or verifiedPrefix [0..runLen-1]                       \
       when UTF-8/UTF-16 CI encounters a multi-unit boundary (zero out-parameter stack spill). */                                \
    template <SupportedNfaChar TChar, typename TPolicy>                                                                          \
    TARGET_ATTR static NFA_NOINLINE int64_t VerifyLiteralRun(const TChar* NFA_RESTRICT text,                                     \
                                                             const TChar* NFA_RESTRICT expected,                                 \
                                                             uint32_t                  runLen,                                   \
                                                             const TPolicy&            policy) noexcept                          \
    {                                                                                                                            \
        (void)policy;                                                                                                            \
        constexpr uint32_t STEP       = static_cast<uint32_t>(BYTES_PER_VEC / sizeof(TChar));                                    \
        constexpr bool     IS_CI      = TPolicy::isCaseInsensitive;                                                              \
        constexpr bool     IS_UTF8    = TPolicy::isUtf8;                                                                         \
        constexpr bool     PURE_ASCII = PolicyIsPureAsciiFoldOnly<TPolicy>();                                                    \
                                                                                                                                 \
        if constexpr (!std::is_same_v<TAIL_TRAITS, TraitsNoTail>)                                                                \
        {                                                                                                                        \
            if (runLen < STEP)                                                                                                   \
            {                                                                                                                    \
                return TAIL_TRAITS::template VerifyLiteralRun<TChar, TPolicy>(text, expected, runLen, policy);                   \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        /* Unified loop covering full vector strides and an overlapping unaligned tail */                                        \
        uint32_t i = 0;                                                                                                          \
        while (true)                                                                                                             \
        {                                                                                                                        \
            uint32_t idx            = i;                                                                                         \
            uint32_t verifiedPrefix = i;                                                                                         \
            bool     isTail         = false;                                                                                     \
                                                                                                                                 \
            if (i + STEP > runLen)                                                                                               \
            {                                                                                                                    \
                if ((runLen & (STEP - 1)) == 0)                                                                                  \
                {                                                                                                                \
                    break;                                                                                                       \
                }                                                                                                                \
                                                                                                                                 \
                idx    = runLen - STEP;                                                                                          \
                isTail = true;                                                                                                   \
            }                                                                                                                    \
                                                                                                                                 \
            auto raw = Load<TChar>(text + idx);                                                                                  \
            auto exp = Load<TChar>(expected + idx);                                                                              \
                                                                                                                                 \
            if constexpr (IS_CI)                                                                                                 \
            {                                                                                                                    \
                if constexpr (IS_UTF8)                                                                                           \
                {                                                                                                                \
                    /* Multi-byte UTF-8 may fold to 1-byte ASCII (e.g., '?'->'S'): yield verified prefix to caller */            \
                    if (HasNonAscii<TChar>(raw)) [[unlikely]]                                                                    \
                    {                                                                                                            \
                        return static_cast<int64_t>(verifiedPrefix);                                                             \
                    }                                                                                                            \
                }                                                                                                                \
                else if constexpr (!PURE_ASCII)                                                                                  \
                {                                                                                                                \
                    if (HasNonAscii<TChar>(raw)) [[unlikely]]                                                                    \
                    {                                                                                                            \
                        int chunkStatus = VerifyNonAsciiChunk(text + idx, expected + idx, STEP, policy);                         \
                        /* chunkStatus < 0 signals UTF-16 surrogate: yield verifiedPrefix for code-point fallback */             \
                        if (chunkStatus < 0)                                                                                     \
                        {                                                                                                        \
                            return static_cast<int64_t>(verifiedPrefix);                                                         \
                        }                                                                                                        \
                                                                                                                                 \
                        if (chunkStatus == 0)                                                                                    \
                        {                                                                                                        \
                            return -1;                                                                                           \
                        }                                                                                                        \
                                                                                                                                 \
                        if (isTail)                                                                                              \
                        {                                                                                                        \
                            break;                                                                                               \
                        }                                                                                                        \
                                                                                                                                 \
                        i += STEP;                                                                                               \
                        continue;                                                                                                \
                    }                                                                                                            \
                }                                                                                                                \
                                                                                                                                 \
                raw = FoldAscii<TChar>(raw);                                                                                     \
            }                                                                                                                    \
                                                                                                                                 \
            if (!BlocksEqual<TChar>(raw, exp))                                                                                   \
            {                                                                                                                    \
                return -1;                                                                                                       \
            }                                                                                                                    \
                                                                                                                                 \
            if (isTail)                                                                                                          \
            {                                                                                                                    \
                break;                                                                                                           \
            }                                                                                                                    \
                                                                                                                                 \
            i += STEP;                                                                                                           \
        }                                                                                                                        \
                                                                                                                                 \
        return static_cast<int64_t>(runLen);                                                                                     \
    }                                                                                                                            \
                                                                                                                                 \
    /* Unified 1-char nibble-LUT (IsTeddy2 == false) and 2-char 8-bucket Teddy (IsTeddy2 == true)                                \
       ASCII-set scanner. stopFlags: bit 0 = stopOnNonAscii1, bit 1 = stopOnNonAscii2 (Teddy2).                                  \
       Packs 2 vectors of 16/32-bit ASCII chars into 1 byte-lane vector so pshufb/vqtbl1q_u8                                     \
       processes BYTES_PER_VEC (16-bit) or BYTES_PER_VEC/2 (32-bit) characters per iteration. */                                 \
    template <bool IsTeddy2, SupportedNfaChar TChar>                                                                             \
    TARGET_ATTR static NFA_NOINLINE bool SkipAsciiSet(const TChar* NFA_RESTRICT   text,                                          \
                                                      size_t                      length,                                        \
                                                      const uint8_t* NFA_RESTRICT lut64,                                         \
                                                      uint32_t                    stopFlags,                                     \
                                                      size_t& NFA_RESTRICT        offset) noexcept                               \
    {                                                                                                                            \
        constexpr size_t            STEP            = (sizeof(TChar) == 4) ? (BYTES_PER_VEC / 2U) : BYTES_PER_VEC;               \
        constexpr size_t            GUARD           = STEP + (IsTeddy2 ? 1U : 0U);                                               \
        const bool                  stopOnNonAscii1 = (stopFlags & 1U) != 0;                                                     \
        [[maybe_unused]] const bool stopOnNonAscii2 = (stopFlags & 2U) != 0;                                                     \
        size_t                      cursor          = offset;                                                                    \
                                                                                                                                 \
        /* Guard prevents touching wider registers (e.g., ZMM) and keeps +1 lookahead in-bounds */                               \
        if (cursor + GUARD <= length)                                                                                            \
        {                                                                                                                        \
            LutVecT<TChar>                  lut0Lo{};                                                                            \
            LutVecT<TChar>                  lut0Hi{};                                                                            \
            [[maybe_unused]] LutVecT<TChar> lut1Lo{};                                                                            \
            [[maybe_unused]] LutVecT<TChar> lut1Hi{};                                                                            \
            LoadLutTables<IsTeddy2, TChar>(lut64, lut0Lo, lut0Hi, lut1Lo, lut1Hi);                                               \
                                                                                                                                 \
            if constexpr (sizeof(TChar) == 1)                                                                                    \
            {                                                                                                                    \
                while (cursor + GUARD <= length)                                                                                 \
                {                                                                                                                \
                    auto v0 = Load<TChar>(text + cursor);                                                                        \
                    auto m0 = NibbleLookup(v0, lut0Lo, lut0Hi);                                                                  \
                                                                                                                                 \
                    if constexpr (!IsTeddy2)                                                                                     \
                    {                                                                                                            \
                        if (stopOnNonAscii1)                                                                                     \
                        {                                                                                                        \
                            m0 = OrNonAscii8(m0, v0);                                                                            \
                        }                                                                                                        \
                                                                                                                                 \
                        if (AnyByteHit(m0))                                                                                      \
                        {                                                                                                        \
                            offset = cursor + FirstHitLane<char>(NonZeroByteMask<TChar>(m0));                                    \
                            return true;                                                                                         \
                        }                                                                                                        \
                    }                                                                                                            \
                    else                                                                                                         \
                    {                                                                                                            \
                        /* Skip loading cursor+1 and running 2nd-char Teddy lookup unless >= 1 byte matched 1st-char LUT */      \
                        if (AnyByteHit(m0))                                                                                      \
                        {                                                                                                        \
                            auto v1 = Load<TChar>(text + cursor + 1);                                                            \
                            auto m1 = NibbleLookup(v1, lut1Lo, lut1Hi);                                                          \
                            if (stopOnNonAscii2)                                                                                 \
                            {                                                                                                    \
                                m1 = OrNonAscii8(m1, v1);                                                                        \
                            }                                                                                                    \
                                                                                                                                 \
                            auto hit = BitAndBytes(m0, m1);                                                                      \
                            if (AnyByteHit(hit))                                                                                 \
                            {                                                                                                    \
                                auto hitBits = NonZeroByteMask<TChar>(hit);                                                      \
                                if (stopOnNonAscii1)                                                                             \
                                {                                                                                                \
                                    /* Ensure any earlier UTF-8 non-ASCII stop byte beats a later Teddy hit */                   \
                                    hitBits |= ToHitBits(NonAsciiMask8(v0));                                                     \
                                }                                                                                                \
                                                                                                                                 \
                                offset = cursor + FirstHitLane<char>(hitBits);                                                   \
                                return true;                                                                                     \
                            }                                                                                                    \
                        }                                                                                                        \
                                                                                                                                 \
                        if (stopOnNonAscii1)                                                                                     \
                        {                                                                                                        \
                            auto nonAscii0 = NonAsciiMask8(v0);                                                                  \
                            if (AnyHit(nonAscii0))                                                                               \
                            {                                                                                                    \
                                offset = cursor + FirstHitLane<char>(nonAscii0);                                                 \
                                return true;                                                                                     \
                            }                                                                                                    \
                        }                                                                                                        \
                    }                                                                                                            \
                                                                                                                                 \
                    cursor += STEP;                                                                                              \
                }                                                                                                                \
            }                                                                                                                    \
            else                                                                                                                 \
            {                                                                                                                    \
                constexpr size_t HALF = STEP / 2U;                                                                               \
                                                                                                                                 \
                while (cursor + GUARD <= length)                                                                                 \
                {                                                                                                                \
                    auto v0 = Load<TChar>(text + cursor);                                                                        \
                    auto v1 = Load<TChar>(text + cursor + HALF);                                                                 \
                                                                                                                                 \
                    /* Packing 16/32-bit lanes to bytes requires all STEP lanes to be ASCII (< 0x80) */                          \
                    if (HasNonAscii<TChar>(BitOr<TChar>(v0, v1))) [[unlikely]]                                                   \
                    {                                                                                                            \
                        size_t hitPos = ScanAsciiSetScalarChunk<IsTeddy2>(                                                       \
                            text, cursor, STEP, lut64, stopOnNonAscii1, stopOnNonAscii2);                                        \
                        if (hitPos != SIZE_MAX)                                                                                  \
                        {                                                                                                        \
                            offset = hitPos;                                                                                     \
                            return true;                                                                                         \
                        }                                                                                                        \
                                                                                                                                 \
                        cursor += STEP;                                                                                          \
                        continue;                                                                                                \
                    }                                                                                                            \
                                                                                                                                 \
                    auto m0 = NibbleLookup(PackAsciiToBytes<TChar>(v0, v1), lut0Lo, lut0Hi);                                     \
                                                                                                                                 \
                    if constexpr (!IsTeddy2)                                                                                     \
                    {                                                                                                            \
                        if (AnyByteHit(m0))                                                                                      \
                        {                                                                                                        \
                            offset = cursor + FirstHitLane<char>(NonZeroByteMask<TChar>(m0));                                    \
                            return true;                                                                                         \
                        }                                                                                                        \
                    }                                                                                                            \
                    else                                                                                                         \
                    {                                                                                                            \
                        if (AnyByteHit(m0))                                                                                      \
                        {                                                                                                        \
                            /* [cursor..cursor+STEP-1] are already proven ASCII; only lookahead text[cursor+STEP] can be >= 0x80 */ \
                            if (ToUnsignedCode(text[cursor + STEP]) >= 0x80U) [[unlikely]]                                       \
                            {                                                                                                    \
                                size_t hitPos = ScanAsciiSetScalarChunk<true>(                                                   \
                                    text, cursor, STEP, lut64, stopOnNonAscii1, stopOnNonAscii2);                                \
                                if (hitPos != SIZE_MAX)                                                                          \
                                {                                                                                                \
                                    offset = hitPos;                                                                             \
                                    return true;                                                                                 \
                                }                                                                                                \
                            }                                                                                                    \
                            else                                                                                                 \
                            {                                                                                                    \
                                auto w0  = Load<TChar>(text + cursor + 1);                                                       \
                                auto w1  = Load<TChar>(text + cursor + 1 + HALF);                                                \
                                auto m1  = NibbleLookup(PackAsciiToBytes<TChar>(w0, w1), lut1Lo, lut1Hi);                        \
                                auto hit = BitAndBytes(m0, m1);                                                                  \
                                                                                                                                 \
                                if (AnyByteHit(hit))                                                                             \
                                {                                                                                                \
                                    offset = cursor + FirstHitLane<char>(NonZeroByteMask<TChar>(hit));                           \
                                    return true;                                                                                 \
                                }                                                                                                \
                            }                                                                                                    \
                        }                                                                                                        \
                    }                                                                                                            \
                                                                                                                                 \
                    cursor += STEP;                                                                                              \
                }                                                                                                                \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        offset = cursor;                                                                                                         \
        if constexpr (!std::is_same_v<TAIL_TRAITS, TraitsNoTail>)                                                                \
        {                                                                                                                        \
            constexpr size_t TAIL_STEP = (sizeof(TChar) == 4)                                                                    \
                ? (TAIL_TRAITS::BYTES_PER_VEC / 2U)                                                                              \
                : TAIL_TRAITS::BYTES_PER_VEC;                                                                                    \
            if (cursor + TAIL_STEP + (IsTeddy2 ? 1U : 0U) <= length)                                                             \
            {                                                                                                                    \
                return TAIL_TRAITS::template SkipAsciiSet<IsTeddy2, TChar>(text, length, lut64, stopFlags, offset);              \
            }                                                                                                                    \
        }                                                                                                                        \
                                                                                                                                 \
        return false;                                                                                                            \
    }

#if defined(NFA_HAS_X86)

    // ---------------------------------------------------------------------------------
    // 128-Bit SSSE3 + SSE4.1 Backend (16 bytes per iteration)
    // ---------------------------------------------------------------------------------
    struct TraitsSse41
    {
        static constexpr bool   IS_SIMD          = true; // Enables SIMD dispatch paths in WildcardNfa VM
        static constexpr size_t BYTES_PER_VEC    = 16;   // 128-bit XMM register width in bytes
        static constexpr size_t MIN_SIMD_BYTES   = 16;   // Minimum remaining span before calling SkipBroadcast / SkipToNonAscii
        static constexpr size_t MIN_VERIFY_BYTES = 32;   // Minimum literal-run byte span before calling VerifyLiteralRun (shorter stays in inline SWAR)

        template <SupportedNfaChar TChar>
        static consteval size_t MinAsciiSetChars() noexcept
        {
            return (sizeof(TChar) == 4) ? 8U : 16U;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i Load(const TChar* ptr) noexcept
        {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i Broadcast(TChar ch) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm_set1_epi8(static_cast<char>(ch));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return _mm_set1_epi16(static_cast<short>(static_cast<uint16_t>(ch)));
            }
            else
            {
                return _mm_set1_epi32(static_cast<int>(static_cast<uint32_t>(ch)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i BitOr(__m128i a, __m128i b) noexcept
        {
            return _mm_or_si128(a, b);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i FoldAscii(__m128i v) noexcept
        {
            // Single-compare signed-bias range test: (v + (INT_MIN - 'a')) < (INT_MIN + 26)
            // wraps 'a'..'z' cleanly to [INT_MIN .. INT_MIN + 25] in signed arithmetic.
            if constexpr (sizeof(TChar) == 1)
            {
                __m128i isLower = _mm_cmpgt_epi8(_mm_set1_epi8(static_cast<char>(-102)),
                                                 _mm_add_epi8(v, _mm_set1_epi8(31)));
                return _mm_sub_epi8(v, _mm_and_si128(isLower, _mm_set1_epi8(32)));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                __m128i isLower = _mm_cmpgt_epi16(_mm_set1_epi16(static_cast<short>(-32742)),
                                                  _mm_add_epi16(v, _mm_set1_epi16(static_cast<short>(0x7F9F))));
                return _mm_sub_epi16(v, _mm_and_si128(isLower, _mm_set1_epi16(32)));
            }
            else
            {
                __m128i isLower = _mm_cmpgt_epi32(_mm_set1_epi32(static_cast<int>(0x8000001AU)),
                                                  _mm_add_epi32(v, _mm_set1_epi32(static_cast<int>(0x7FFFFF9FU))));
                return _mm_sub_epi32(v, _mm_and_si128(isLower, _mm_set1_epi32(32)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE bool HasNonAscii(__m128i v) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm_movemask_epi8(v) != 0;
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return !_mm_testz_si128(v, _mm_load_si128(reinterpret_cast<const __m128i*>(NON_ASCII_MASK16_128)));
            }
            else
            {
                return !_mm_testz_si128(v, _mm_load_si128(reinterpret_cast<const __m128i*>(NON_ASCII_MASK32_128)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i CmpEqVec(__m128i a, __m128i b) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm_cmpeq_epi8(a, b);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return _mm_cmpeq_epi16(a, b);
            }
            else
            {
                return _mm_cmpeq_epi32(a, b);
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t CmpSingleEq(__m128i a, __m128i b) noexcept
        {
            return static_cast<uint32_t>(_mm_movemask_epi8(CmpEqVec<TChar>(a, b)));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t CmpDualOr(__m128i a1,
                                                                   __m128i t1,
                                                                   __m128i a2,
                                                                   __m128i t2,
                                                                   bool    hasTwo) noexcept
        {
            __m128i eq = CmpEqVec<TChar>(a1, t1);
            if (hasTwo)
            {
                eq = _mm_or_si128(eq, CmpEqVec<TChar>(a2, t2));
            }

            return static_cast<uint32_t>(_mm_movemask_epi8(eq));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t CmpPairAnd(__m128i a1,
                                                                    __m128i t1,
                                                                    __m128i a2,
                                                                    __m128i t2) noexcept
        {
            return static_cast<uint32_t>(_mm_movemask_epi8(_mm_and_si128(CmpEqVec<TChar>(a1, t1),
                                                                         CmpEqVec<TChar>(a2, t2))));
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t NonAsciiMask8(__m128i raw) noexcept
        {
            return static_cast<uint32_t>(_mm_movemask_epi8(raw));
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t OrMasks(uint32_t a, uint32_t b) noexcept
        {
            return a | b;
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE bool AnyHit(uint32_t mask) noexcept
        {
            return mask != 0;
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t ToHitBits(uint32_t mask) noexcept
        {
            return mask;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE size_t FirstHitLane(uint32_t mask) noexcept
        {
            // _mm_movemask_epi8 yields 1/2/4 mask bits per 8/16/32-bit character lane
            constexpr uint32_t SHIFT = (sizeof(TChar) == 1) ? 0 : ((sizeof(TChar) == 2) ? 1 : 2);
            return static_cast<size_t>(std::countr_zero(mask) >> SHIFT);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t ClearBitLane(uint32_t bits, size_t lane) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                (void)lane;
                return bits & (bits - 1U);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return bits & ~(0x3U << (lane * 2));
            }
            else
            {
                return bits & ~(0xFU << (lane * 4));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE bool BlocksEqual(__m128i a, __m128i b) noexcept
        {
            return _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) == 0xFFFF;
        }

        template <SupportedNfaChar>
        using LutVecT = __m128i;

        template <bool IsTeddy2, SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE void LoadLutTables(const uint8_t* NFA_RESTRICT lut64,
                                                                   __m128i&                    lut0Lo,
                                                                   __m128i&                    lut0Hi,
                                                                   __m128i&                    lut1Lo,
                                                                   __m128i&                    lut1Hi) noexcept
        {
            lut0Lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut64));
            if constexpr (IsTeddy2)
            {
                lut0Hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut64 + 16));
                lut1Lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut64 + 32));
                lut1Hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut64 + 48));
            }
            else
            {
                (void)lut1Lo;
                (void)lut1Hi;
                lut0Hi = _mm_load_si128(reinterpret_cast<const __m128i*>(ASCII_HIGH_NIBBLE_BITMASK));
            }
        }

        // Evaluates 16 bytes simultaneously against low-nibble and high-nibble 16-byte tables via pshufb
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i NibbleLookup(__m128i v,
                                                                     __m128i loLut,
                                                                     __m128i hiLut) noexcept
        {
            __m128i mask0F = _mm_set1_epi8(0x0F);
            __m128i lo     = _mm_and_si128(v, mask0F);
            __m128i hi     = _mm_and_si128(_mm_srli_epi16(v, 4), mask0F);
            return _mm_and_si128(_mm_shuffle_epi8(loLut, lo), _mm_shuffle_epi8(hiLut, hi));
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i BitAndBytes(__m128i a, __m128i b) noexcept
        {
            return _mm_and_si128(a, b);
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i OrNonAscii8(__m128i m, __m128i v) noexcept
        {
            // Signed compare (0 > v) yields 0xFF for all bytes with MSB set (>= 0x80)
            return _mm_or_si128(m, _mm_cmpgt_epi8(_mm_setzero_si128(), v));
        }

        NFA_TARGET_SSE41 static NFA_FORCEINLINE bool AnyByteHit(__m128i v) noexcept
        {
            return !_mm_testz_si128(v, v);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE uint32_t NonZeroByteMask(__m128i v) noexcept
        {
            uint32_t mask = (~static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())))) & 0xFFFFU;
            if constexpr (sizeof(TChar) == 4)
            {
                // Only low 8 bytes hold packed UTF-32 lanes; mask off padded upper 8 bytes
                mask &= 0xFFU;
            }

            return mask;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_SSE41 static NFA_FORCEINLINE __m128i PackAsciiToBytes(__m128i v0, __m128i v1) noexcept
        {
            if constexpr (sizeof(TChar) == 2)
            {
                // Pack 16 UTF-16 code units (32 bytes) into 16 ASCII bytes for pshufb
                return _mm_packus_epi16(v0, v1);
            }
            else
            {
                // Pack 8 UTF-32 code points (32 bytes) into low 8 bytes; pad upper 8 bytes with 0xFF
                return _mm_packus_epi16(_mm_packus_epi32(v0, v1),
                                        _mm_load_si128(reinterpret_cast<const __m128i*>(PAD_FF16_256)));
            }
        }

        NFA_DEFINE_SIMD_COMMON_KERNELS(NFA_TARGET_SSE41, TraitsNoTail)
    };

    // ---------------------------------------------------------------------------------
    // 256-Bit Pure-VEX AVX2 Backend (32 bytes per iteration; < 32 B spans use inline
    // 64-bit SWAR with zero legacy non-VEX SSE instructions to eliminate AVX-SSE stalls
    // on MSVC builds compiled without global /arch:AVX2).
    // ---------------------------------------------------------------------------------
    struct TraitsAvx2
    {
        static constexpr bool   IS_SIMD          = true; // Enables SIMD dispatch paths in WildcardNfa VM
        static constexpr size_t BYTES_PER_VEC    = 32;   // 256-bit YMM register width in bytes
        static constexpr size_t MIN_SIMD_BYTES   = 32;   // Minimum remaining span before calling SkipBroadcast / SkipToNonAscii
        static constexpr size_t MIN_VERIFY_BYTES = 64;   // Minimum literal-run byte span before calling VerifyLiteralRun (shorter stays in inline SWAR)

        template <SupportedNfaChar TChar>
        static consteval size_t MinAsciiSetChars() noexcept
        {
            return (sizeof(TChar) == 4) ? 16U : 32U;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i Load(const TChar* ptr) noexcept
        {
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i Broadcast(TChar ch) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm256_set1_epi8(static_cast<char>(ch));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return _mm256_set1_epi16(static_cast<short>(static_cast<uint16_t>(ch)));
            }
            else
            {
                return _mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(ch)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i BitOr(__m256i a, __m256i b) noexcept
        {
            return _mm256_or_si256(a, b);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i FoldAscii(__m256i v) noexcept
        {
            // Single-compare signed-bias range test: (v + (INT_MIN - 'a')) < (INT_MIN + 26)
            if constexpr (sizeof(TChar) == 1)
            {
                __m256i isLower = _mm256_cmpgt_epi8(_mm256_set1_epi8(static_cast<char>(-102)),
                                                    _mm256_add_epi8(v, _mm256_set1_epi8(31)));
                return _mm256_sub_epi8(v, _mm256_and_si256(isLower, _mm256_set1_epi8(32)));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                __m256i isLower = _mm256_cmpgt_epi16(_mm256_set1_epi16(static_cast<short>(-32742)),
                                                     _mm256_add_epi16(v, _mm256_set1_epi16(static_cast<short>(0x7F9F))));
                return _mm256_sub_epi16(v, _mm256_and_si256(isLower, _mm256_set1_epi16(32)));
            }
            else
            {
                __m256i isLower = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(0x8000001AU)),
                                                     _mm256_add_epi32(v, _mm256_set1_epi32(static_cast<int>(0x7FFFFF9FU))));
                return _mm256_sub_epi32(v, _mm256_and_si256(isLower, _mm256_set1_epi32(32)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE bool HasNonAscii(__m256i v) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm256_movemask_epi8(v) != 0;
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return !_mm256_testz_si256(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(NON_ASCII_MASK16_256)));
            }
            else
            {
                return !_mm256_testz_si256(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(NON_ASCII_MASK32_256)));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i CmpEqVec(__m256i a, __m256i b) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return _mm256_cmpeq_epi8(a, b);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return _mm256_cmpeq_epi16(a, b);
            }
            else
            {
                return _mm256_cmpeq_epi32(a, b);
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t CmpSingleEq(__m256i a, __m256i b) noexcept
        {
            return static_cast<uint32_t>(_mm256_movemask_epi8(CmpEqVec<TChar>(a, b)));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t CmpDualOr(__m256i a1,
                                                                  __m256i t1,
                                                                  __m256i a2,
                                                                  __m256i t2,
                                                                  bool    hasTwo) noexcept
        {
            __m256i eq = CmpEqVec<TChar>(a1, t1);
            if (hasTwo)
            {
                eq = _mm256_or_si256(eq, CmpEqVec<TChar>(a2, t2));
            }

            return static_cast<uint32_t>(_mm256_movemask_epi8(eq));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t CmpPairAnd(__m256i a1,
                                                                   __m256i t1,
                                                                   __m256i a2,
                                                                   __m256i t2) noexcept
        {
            return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_and_si256(CmpEqVec<TChar>(a1, t1),
                                                                               CmpEqVec<TChar>(a2, t2))));
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t NonAsciiMask8(__m256i raw) noexcept
        {
            return static_cast<uint32_t>(_mm256_movemask_epi8(raw));
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t OrMasks(uint32_t a, uint32_t b) noexcept
        {
            return a | b;
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE bool AnyHit(uint32_t mask) noexcept
        {
            return mask != 0;
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t ToHitBits(uint32_t mask) noexcept
        {
            return mask;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE size_t FirstHitLane(uint32_t mask) noexcept
        {
            // _mm256_movemask_epi8 yields 1/2/4 mask bits per 8/16/32-bit character lane
            constexpr uint32_t SHIFT = (sizeof(TChar) == 1) ? 0 : ((sizeof(TChar) == 2) ? 1 : 2);
            return static_cast<size_t>(std::countr_zero(mask) >> SHIFT);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t ClearBitLane(uint32_t bits, size_t lane) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                (void)lane;
                return bits & (bits - 1U);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return bits & ~(0x3U << (lane * 2));
            }
            else
            {
                return bits & ~(0xFU << (lane * 4));
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE bool BlocksEqual(__m256i a, __m256i b) noexcept
        {
            return static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b))) == 0xFFFFFFFFU;
        }

        template <SupportedNfaChar>
        using LutVecT = __m256i;

        template <bool IsTeddy2, SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE void LoadLutTables(const uint8_t* NFA_RESTRICT lut64,
                                                                  __m256i&                    lut0Lo,
                                                                  __m256i&                    lut0Hi,
                                                                  __m256i&                    lut1Lo,
                                                                  __m256i&                    lut1Hi) noexcept
        {
            if constexpr (IsTeddy2)
            {
                // Pure-VEX replication of all 4 16-byte Teddy LUTs (zero legacy SSE loads)
                __m256i pair0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut64));
                __m256i pair1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut64 + 32));
                lut0Lo        = _mm256_permute2x128_si256(pair0, pair0, 0x00);
                lut0Hi        = _mm256_permute2x128_si256(pair0, pair0, 0x11);
                lut1Lo        = _mm256_permute2x128_si256(pair1, pair1, 0x00);
                lut1Hi        = _mm256_permute2x128_si256(pair1, pair1, 0x11);
            }
            else
            {
                (void)lut1Lo;
                (void)lut1Hi;
                // Direct pure-VEX 256-bit load from pre-replicated 64-byte LUT
                // (zero legacy non-VEX SSE loads, zero stack staging, zero store-to-load stall)
                lut0Lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut64));
                lut0Hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(ASCII_HIGH_NIBBLE_BITMASK_256));
            }
        }

        // Evaluates 32 bytes simultaneously via two in-lane 128-bit vpshufb lookups
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i NibbleLookup(__m256i v,
                                                                    __m256i loLut,
                                                                    __m256i hiLut) noexcept
        {
            __m256i mask0F = _mm256_set1_epi8(0x0F);
            __m256i lo     = _mm256_and_si256(v, mask0F);
            __m256i hi     = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0F);
            return _mm256_and_si256(_mm256_shuffle_epi8(loLut, lo), _mm256_shuffle_epi8(hiLut, hi));
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i BitAndBytes(__m256i a, __m256i b) noexcept
        {
            return _mm256_and_si256(a, b);
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i OrNonAscii8(__m256i m, __m256i v) noexcept
        {
            return _mm256_or_si256(m, _mm256_cmpgt_epi8(_mm256_setzero_si256(), v));
        }

        NFA_TARGET_AVX2 static NFA_FORCEINLINE bool AnyByteHit(__m256i v) noexcept
        {
            return !_mm256_testz_si256(v, v);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE uint32_t NonZeroByteMask(__m256i v) noexcept
        {
            if constexpr (sizeof(TChar) >= 2)
            {
                // Restore sequential lane order after in-lane packuswb (deferred until hit)
                v = _mm256_permute4x64_epi64(v, 0xD8);
            }

            uint32_t mask = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
            if constexpr (sizeof(TChar) == 4)
            {
                // Only low 16 bytes hold packed UTF-32 lanes; mask off padded upper 16 bytes
                mask &= 0xFFFFU;
            }

            return mask;
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_AVX2 static NFA_FORCEINLINE __m256i PackAsciiToBytes(__m256i v0, __m256i v1) noexcept
        {
            if constexpr (sizeof(TChar) == 2)
            {
                // Pack 32 UTF-16 code units (64 bytes) into 32 ASCII bytes; permute only on hit.
                // Preserves identical in-lane order on (cursor) and (cursor + 1) for Teddy2 m0 & m1.
                return _mm256_packus_epi16(v0, v1);
            }
            else
            {
                // Pack 16 UTF-32 code points (64 bytes) in pure 256-bit VEX (zero legacy SSE)
                __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(v0, v1), 0xD8);
                return _mm256_packus_epi16(p16, _mm256_load_si256(reinterpret_cast<const __m256i*>(PAD_FF16_256)));
            }
        }

        NFA_DEFINE_SIMD_COMMON_KERNELS(NFA_TARGET_AVX2, TraitsNoTail)
    };

    // ---------------------------------------------------------------------------------
    // 512-Bit AVX-512F + AVX-512BW + AVX-512VL Backend (64 bytes/iter + 32-byte AVX2 tail)
    // Pure scalar >= 64 B gates route 32..63 byte spans straight to pure-VEX TraitsAvx2
    // while keeping 512-bit Zmm kernels out-of-line so short strings never touch ZMM
    // registers or trigger ZMM frequency scaling.
    // ---------------------------------------------------------------------------------
    struct TraitsAvx512
    {
        static constexpr bool   IS_SIMD          = true; // Enables SIMD dispatch paths in WildcardNfa VM
        static constexpr size_t BYTES_PER_VEC    = 64;   // 512-bit ZMM register width in bytes
        static constexpr size_t MIN_SIMD_BYTES   = 32;   // 32..63 byte spans route to pure-VEX TraitsAvx2
        static constexpr size_t MIN_VERIFY_BYTES = 64;   // Minimum literal-run byte span before calling VerifyLiteralRun

        template <SupportedNfaChar TChar>
        static consteval size_t MinAsciiSetChars() noexcept
        {
            return (sizeof(TChar) == 4) ? 16U : 32U;
        }

        // Inner 512-bit ZMM kernel suite isolated behind >= 64-byte scalar entry gates below
        struct Zmm
        {
            static constexpr size_t BYTES_PER_VEC = 64; // 512-bit ZMM register width in bytes

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i Load(const TChar* ptr) noexcept
            {
                return _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i Broadcast(TChar ch) noexcept
            {
                if constexpr (sizeof(TChar) == 1)
                {
                    return _mm512_set1_epi8(static_cast<char>(ch));
                }
                else if constexpr (sizeof(TChar) == 2)
                {
                    return _mm512_set1_epi16(static_cast<short>(static_cast<uint16_t>(ch)));
                }
                else
                {
                    return _mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(ch)));
                }
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i BitOr(__m512i a, __m512i b) noexcept
            {
                return _mm512_or_si512(a, b);
            }

            // Unsigned range test (v - 'a') <= 25 with masked subtraction (2 ops per width)
            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i FoldAscii(__m512i v) noexcept
            {
                if constexpr (sizeof(TChar) == 1)
                {
                    __m512i   diff    = _mm512_sub_epi8(v, _mm512_set1_epi8('a'));
                    __mmask64 isLower = _mm512_cmple_epu8_mask(diff, _mm512_set1_epi8(25));
                    return _mm512_mask_sub_epi8(v, isLower, v, _mm512_set1_epi8(32));
                }
                else if constexpr (sizeof(TChar) == 2)
                {
                    __m512i   diff    = _mm512_sub_epi16(v, _mm512_set1_epi16('a'));
                    __mmask32 isLower = _mm512_cmple_epu16_mask(diff, _mm512_set1_epi16(25));
                    return _mm512_mask_sub_epi16(v, isLower, v, _mm512_set1_epi16(32));
                }
                else
                {
                    __m512i   diff    = _mm512_sub_epi32(v, _mm512_set1_epi32('a'));
                    __mmask16 isLower = _mm512_cmple_epu32_mask(diff, _mm512_set1_epi32(25));
                    return _mm512_mask_sub_epi32(v, isLower, v, _mm512_set1_epi32(32));
                }
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE bool HasNonAscii(__m512i v) noexcept
            {
                if constexpr (sizeof(TChar) == 1)
                {
                    return _mm512_movepi8_mask(v) != 0;
                }
                else if constexpr (sizeof(TChar) == 2)
                {
                    return _mm512_test_epi16_mask(v, _mm512_set1_epi16(static_cast<short>(0xFF80))) != 0;
                }
                else
                {
                    return _mm512_test_epi32_mask(v, _mm512_set1_epi32(static_cast<int>(0xFFFFFF80U))) != 0;
                }
            }

            // Native 1-bit-per-lane opmask compares (__mmask64/32/16) require zero lane-shift math
            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t CmpSingleEq(__m512i a, __m512i b) noexcept
            {
                if constexpr (sizeof(TChar) == 1)
                {
                    return static_cast<uint64_t>(_mm512_cmpeq_epi8_mask(a, b));
                }
                else if constexpr (sizeof(TChar) == 2)
                {
                    return static_cast<uint64_t>(_mm512_cmpeq_epi16_mask(a, b));
                }
                else
                {
                    return static_cast<uint64_t>(_mm512_cmpeq_epi32_mask(a, b));
                }
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t CmpDualOr(__m512i a1,
                                                                        __m512i t1,
                                                                        __m512i a2,
                                                                        __m512i t2,
                                                                        bool    hasTwo) noexcept
            {
                uint64_t m = CmpSingleEq<TChar>(a1, t1);
                if (hasTwo)
                {
                    m |= CmpSingleEq<TChar>(a2, t2);
                }

                return m;
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t CmpPairAnd(__m512i a1,
                                                                         __m512i t1,
                                                                         __m512i a2,
                                                                         __m512i t2) noexcept
            {
                return CmpSingleEq<TChar>(a1, t1) & CmpSingleEq<TChar>(a2, t2);
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t NonAsciiMask8(__m512i raw) noexcept
            {
                return static_cast<uint64_t>(_mm512_movepi8_mask(raw));
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t OrMasks(uint64_t a, uint64_t b) noexcept
            {
                return a | b;
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE bool AnyHit(uint64_t mask) noexcept
            {
                return mask != 0;
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t ToHitBits(uint64_t mask) noexcept
            {
                return mask;
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE size_t FirstHitLane(uint64_t mask) noexcept
            {
                return static_cast<size_t>(std::countr_zero(mask));
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t ClearBitLane(uint64_t bits, size_t lane) noexcept
            {
                (void)lane;
                return bits & (bits - 1ULL);
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE bool BlocksEqual(__m512i a, __m512i b) noexcept
            {
                return _mm512_cmpneq_epi8_mask(a, b) == 0;
            }

            // Two 512-bit UTF-32 loads (32 code points) pack into one 256-bit YMM for byte LUT lookup.
            // Uses a non-type size_t partial specialization rather than std::conditional_t so __m256i /
            // __m512i are never passed as template arguments (preserves vector attributes and avoids
            // GCC -Wignored-attributes).
            template <size_t CharSize, typename = void>
            struct LutVecSelect
            {
                using Type = __m512i;
            };

            template <typename Dummy>
            struct LutVecSelect<4, Dummy>
            {
                using Type = __m256i;
            };

            template <SupportedNfaChar TChar>
            using LutVecT = typename LutVecSelect<sizeof(TChar)>::Type;

            template <bool IsTeddy2, SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE void LoadLutTables(const uint8_t* NFA_RESTRICT lut64,
                                                                        LutVecT<TChar>&             lut0Lo,
                                                                        LutVecT<TChar>&             lut0Hi,
                                                                        LutVecT<TChar>&             lut1Lo,
                                                                        LutVecT<TChar>&             lut1Hi) noexcept
            {
                if constexpr (sizeof(TChar) == 4)
                {
                    TraitsAvx2::LoadLutTables<IsTeddy2, TChar>(lut64, lut0Lo, lut0Hi, lut1Lo, lut1Hi);
                }
                else if constexpr (IsTeddy2)
                {
                    // Load all 4x16B Teddy tables once and broadcast each 128-bit lane across all 4 ZMM lanes
                    __m512i all4 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut64));
                    lut0Lo       = _mm512_shuffle_i32x4(all4, all4, 0x00);
                    lut0Hi       = _mm512_shuffle_i32x4(all4, all4, 0x55);
                    lut1Lo       = _mm512_shuffle_i32x4(all4, all4, 0xAA);
                    lut1Hi       = _mm512_shuffle_i32x4(all4, all4, 0xFF);
                }
                else
                {
                    (void)lut1Lo;
                    (void)lut1Hi;
                    lut0Lo = _mm512_loadu_si512(reinterpret_cast<const void*>(lut64));
                    lut0Hi = _mm512_load_si512(reinterpret_cast<const void*>(ASCII_HIGH_NIBBLE_BITMASK_512));
                }
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i NibbleLookup(__m512i v,
                                                                          __m512i loLut,
                                                                          __m512i hiLut) noexcept
            {
                __m512i mask0F = _mm512_set1_epi8(0x0F);
                __m512i lo     = _mm512_and_si512(v, mask0F);
                __m512i hi     = _mm512_and_si512(_mm512_srli_epi16(v, 4), mask0F);
                return _mm512_and_si512(_mm512_shuffle_epi8(loLut, lo), _mm512_shuffle_epi8(hiLut, hi));
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m256i NibbleLookup(__m256i v,
                                                                          __m256i loLut,
                                                                          __m256i hiLut) noexcept
            {
                return TraitsAvx2::NibbleLookup(v, loLut, hiLut);
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i BitAndBytes(__m512i a, __m512i b) noexcept
            {
                return _mm512_and_si512(a, b);
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m256i BitAndBytes(__m256i a, __m256i b) noexcept
            {
                return _mm256_and_si256(a, b);
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE __m512i OrNonAscii8(__m512i m, __m512i v) noexcept
            {
                return _mm512_or_si512(m, _mm512_movm_epi8(_mm512_movepi8_mask(v)));
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE bool AnyByteHit(__m512i v) noexcept
            {
                return _mm512_test_epi8_mask(v, v) != 0;
            }

            NFA_TARGET_AVX512 static NFA_FORCEINLINE bool AnyByteHit(__m256i v) noexcept
            {
                return _mm256_test_epi8_mask(v, v) != 0;
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t NonZeroByteMask(__m512i v) noexcept
            {
                return static_cast<uint64_t>(_mm512_test_epi8_mask(v, v));
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE uint64_t NonZeroByteMask(__m256i v) noexcept
            {
                return static_cast<uint64_t>(static_cast<uint32_t>(_mm256_test_epi8_mask(v, v)));
            }

            template <SupportedNfaChar TChar>
            NFA_TARGET_AVX512 static NFA_FORCEINLINE LutVecT<TChar> PackAsciiToBytes(__m512i v0, __m512i v1) noexcept
            {
                if constexpr (sizeof(TChar) == 2)
                {
                    // Narrow 64 UTF-16 code units (128 bytes) in-order into one 64-byte ZMM for vpshufb
                    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(v0)),
                                              _mm512_cvtepi16_epi8(v1), 1);
                }
                else
                {
                    // Narrow 32 UTF-32 code points (128 bytes) in-order into one 32-byte YMM for vpshufb
                    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_cvtepi32_epi8(v0)),
                                                   _mm512_cvtepi32_epi8(v1), 1);
                }
            }

            NFA_DEFINE_SIMD_COMMON_KERNELS(NFA_TARGET_AVX512, TraitsAvx2)
        };

        // Pure-scalar >= 64 B dispatch gates: avoid entering Zmm kernels on 32..63 byte spans
        template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>
            requires (std::is_empty_v<TPolicy>)
        static NFA_FORCEINLINE uint64_t SkipBroadcastPair(const TChar* NFA_RESTRICT text,
                                                          size_t                    length,
                                                          size_t                    offset,
                                                          uint64_t                  packedExits) noexcept
        {
            if ((length - offset) >= (64 / sizeof(TChar)) + (IsNextChar ? 1U : 0U))
            {
                return Zmm::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits);
            }

            return TraitsAvx2::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits);
        }

        template <bool IsNextChar, bool StopOnNonAscii, SupportedNfaChar TChar, typename TPolicy>
            requires (!std::is_empty_v<TPolicy>)
        static NFA_FORCEINLINE uint64_t SkipBroadcastPair(const TChar* NFA_RESTRICT text,
                                                          size_t                    length,
                                                          size_t                    offset,
                                                          uint64_t                  packedExits,
                                                          const TPolicy&            policy) noexcept
        {
            if ((length - offset) >= (64 / sizeof(TChar)) + (IsNextChar ? 1U : 0U))
            {
                return Zmm::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits, policy);
            }

            return TraitsAvx2::template SkipBroadcastPair<IsNextChar, StopOnNonAscii, TChar, TPolicy>(text, length, offset, packedExits, policy);
        }

        template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>
            requires (std::is_empty_v<TPolicy>)
        static NFA_FORCEINLINE uint64_t SkipBroadcastNextLut(const TChar* NFA_RESTRICT   text,
                                                             size_t                      length,
                                                             size_t                      offset,
                                                             uint64_t                    exitAndStop,
                                                             const uint8_t* NFA_RESTRICT nextLut16) noexcept
        {
            if ((length - offset) >= (64 / sizeof(TChar)) + 1U)
            {
                return Zmm::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16);
            }

            return TraitsAvx2::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16);
        }

        template <bool StopOnNonAscii1, SupportedNfaChar TChar, typename TPolicy>
            requires (!std::is_empty_v<TPolicy>)
        static NFA_FORCEINLINE uint64_t SkipBroadcastNextLut(const TChar* NFA_RESTRICT   text,
                                                             size_t                      length,
                                                             size_t                      offset,
                                                             uint64_t                    exitAndStop,
                                                             const uint8_t* NFA_RESTRICT nextLut16,
                                                             const TPolicy&              policy) noexcept
        {
            if ((length - offset) >= (64 / sizeof(TChar)) + 1U)
            {
                return Zmm::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16, policy);
            }

            return TraitsAvx2::template SkipBroadcastNextLut<StopOnNonAscii1, TChar, TPolicy>(text, length, offset, exitAndStop, nextLut16, policy);
        }

        template <bool IsTeddy2, SupportedNfaChar TChar>
        static NFA_FORCEINLINE bool SkipAsciiSet(const TChar* NFA_RESTRICT   text,
                                                 size_t                      length,
                                                 const uint8_t* NFA_RESTRICT lut64,
                                                 uint32_t                    stopFlags,
                                                 size_t& NFA_RESTRICT        offset) noexcept
        {
            constexpr size_t ZMM_LUT_CHARS = ((sizeof(TChar) == 4) ? 32U : 64U) + (IsTeddy2 ? 1U : 0U);
            if ((length - offset) >= ZMM_LUT_CHARS)
            {
                return Zmm::template SkipAsciiSet<IsTeddy2, TChar>(text, length, lut64, stopFlags, offset);
            }

            return TraitsAvx2::template SkipAsciiSet<IsTeddy2, TChar>(text, length, lut64, stopFlags, offset);
        }

        template <SupportedNfaChar TChar>
            requires (sizeof(TChar) == 1)
        static NFA_FORCEINLINE bool SkipToNonAscii(const TChar* NFA_RESTRICT text,
                                                   size_t                    length,
                                                   size_t& NFA_RESTRICT      offset) noexcept
        {
            if ((length - offset) >= 64)
            {
                return Zmm::template SkipToNonAscii<TChar>(text, length, offset);
            }

            return TraitsAvx2::template SkipToNonAscii<TChar>(text, length, offset);
        }

        template <SupportedNfaChar TChar, typename TPolicy>
        static NFA_FORCEINLINE int64_t VerifyLiteralRun(const TChar* NFA_RESTRICT text,
                                                        const TChar* NFA_RESTRICT expected,
                                                        uint32_t                  runLen,
                                                        const TPolicy&            policy) noexcept
        {
            if (runLen >= static_cast<uint32_t>(64 / sizeof(TChar)))
            {
                return Zmm::template VerifyLiteralRun<TChar, TPolicy>(text, expected, runLen, policy);
            }

            return TraitsAvx2::template VerifyLiteralRun<TChar, TPolicy>(text, expected, runLen, policy);
        }
    };

#elif defined(NFA_HAS_NEON)

    // ---------------------------------------------------------------------------------
    // 128-Bit ARM64 NEON Backend (16 bytes per iteration; 32 bytes for 16-bit LUT)
    // Uses strict-aliasing-safe std::memcpy loads (compiling to single LDR instructions)
    // and the 4-bit-per-byte vshrn_n_u16 nibble-mask trick for branchless lane indexing.
    // ---------------------------------------------------------------------------------
    struct TraitsNeon
    {
        static constexpr bool   IS_SIMD          = true; // Enables SIMD dispatch paths in WildcardNfa VM
        static constexpr size_t BYTES_PER_VEC    = 16;   // 128-bit NEON Q-register width in bytes
        static constexpr size_t MIN_SIMD_BYTES   = 16;   // Minimum remaining span before calling SkipBroadcast / SkipToNonAscii
        static constexpr size_t MIN_VERIFY_BYTES = 32;   // Minimum literal-run byte span before calling VerifyLiteralRun (shorter stays in inline SWAR)

        static_assert(std::endian::native == std::endian::little,
                      "TraitsNeon requires little-endian AArch64.");

        template <SupportedNfaChar TChar>
        static consteval size_t MinAsciiSetChars() noexcept
        {
            return (sizeof(TChar) == 4) ? 8U : 16U;
        }

        // Strict-aliasing-safe unaligned vector load (compiles to a single LDR Q instruction)
        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE auto Load(const TChar* ptr) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                uint8_t buf[16];
                std::memcpy(buf, ptr, sizeof(buf));
                return vld1q_u8(buf);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                uint16_t buf[8];
                std::memcpy(buf, ptr, sizeof(buf));
                return vld1q_u16(buf);
            }
            else
            {
                uint32_t buf[4];
                std::memcpy(buf, ptr, sizeof(buf));
                return vld1q_u32(buf);
            }
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE auto Broadcast(TChar ch) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return vdupq_n_u8(static_cast<uint8_t>(ch));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return vdupq_n_u16(static_cast<uint16_t>(ch));
            }
            else
            {
                return vdupq_n_u32(static_cast<uint32_t>(ch));
            }
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE VecT BitOr(VecT a, VecT b) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return vorrq_u8(a, b);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return vorrq_u16(a, b);
            }
            else
            {
                return vorrq_u32(a, b);
            }
        }

        // Unsigned range fold: (v - 'a') < 26 identifies lowercase ASCII in 1 subtraction + 1 compare
        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE VecT FoldAscii(VecT v) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                uint8x16_t isLower = vcltq_u8(vsubq_u8(v, vdupq_n_u8('a')), vdupq_n_u8(26));
                return vsubq_u8(v, vandq_u8(isLower, vdupq_n_u8(32)));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                uint16x8_t isLower = vcltq_u16(vsubq_u16(v, vdupq_n_u16('a')), vdupq_n_u16(26));
                return vsubq_u16(v, vandq_u16(isLower, vdupq_n_u16(32)));
            }
            else
            {
                uint32x4_t isLower = vcltq_u32(vsubq_u32(v, vdupq_n_u32('a')), vdupq_n_u32(26));
                return vsubq_u32(v, vandq_u32(isLower, vdupq_n_u32(32)));
            }
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE bool HasNonAscii(VecT v) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return vmaxvq_u8(v) >= 0x80U;
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return vmaxvq_u16(v) >= 0x80U;
            }
            else
            {
                return vmaxvq_u32(v) >= 0x80U;
            }
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t CmpSingleEq(VecT a, VecT b) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return vceqq_u8(a, b);
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return vreinterpretq_u8_u16(vceqq_u16(a, b));
            }
            else
            {
                return vreinterpretq_u8_u32(vceqq_u32(a, b));
            }
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t CmpDualOr(VecT a1,
                                                                    VecT t1,
                                                                    VecT a2,
                                                                    VecT t2,
                                                                    bool hasTwo) noexcept
        {
            uint8x16_t eq = CmpSingleEq<TChar>(a1, t1);
            return hasTwo ? vorrq_u8(eq, CmpSingleEq<TChar>(a2, t2)) : eq;
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t CmpPairAnd(VecT a1,
                                                                     VecT t1,
                                                                     VecT a2,
                                                                     VecT t2) noexcept
        {
            return vandq_u8(CmpSingleEq<TChar>(a1, t1), CmpSingleEq<TChar>(a2, t2));
        }

        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t NonAsciiMask8(uint8x16_t raw) noexcept
        {
            return vcgeq_u8(raw, vdupq_n_u8(0x80U));
        }

        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t OrMasks(uint8x16_t a, uint8x16_t b) noexcept
        {
            return vorrq_u8(a, b);
        }

        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t OrNonAscii8(uint8x16_t hitMask, uint8x16_t raw) noexcept
        {
            return vorrq_u8(hitMask, vcgeq_u8(raw, vdupq_n_u8(0x80U)));
        }

        // Single horizontal UMAXV.4S checks all 16 bytes for any non-zero lane
        NFA_TARGET_NEON static NFA_FORCEINLINE bool AnyHit(uint8x16_t mask) noexcept
        {
            return vmaxvq_u32(vreinterpretq_u32_u8(mask)) != 0;
        }

        // Compacts a 16-byte all-0x00 / all-0xFF mask into a 64-bit nibble mask
        // (4 bits per byte lane) so countr_zero(mask) >> shift yields the exact lane index.
        NFA_TARGET_NEON static NFA_FORCEINLINE uint64_t ToHitBits(uint8x16_t mask) noexcept
        {
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(mask), 4);
            return vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE size_t FirstHitLane(uint64_t bits) noexcept
        {
            // Nibble mask encodes 4/8/16 bits per 8/16/32-bit character lane (shift by 2/3/4)
            constexpr uint32_t SHIFT = (sizeof(TChar) == 1) ? 2 : ((sizeof(TChar) == 2) ? 3 : 4);
            return static_cast<size_t>(std::countr_zero(bits) >> SHIFT);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE size_t FirstHitLane(uint8x16_t mask) noexcept
        {
            return FirstHitLane<TChar>(ToHitBits(mask));
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint64_t ClearBitLane(uint64_t bits, size_t lane) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return bits & ~(0xFULL << (lane * 4));
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return bits & ~(0xFFULL << (lane * 8));
            }
            else
            {
                return bits & ~(0xFFFFULL << (lane * 16));
            }
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE bool BlocksEqual(VecT a, VecT b) noexcept
        {
            if constexpr (sizeof(TChar) == 1)
            {
                return vminvq_u8(vceqq_u8(a, b)) == 0xFFU;
            }
            else if constexpr (sizeof(TChar) == 2)
            {
                return vminvq_u16(vceqq_u16(a, b)) == 0xFFFFU;
            }
            else
            {
                return vminvq_u32(vceqq_u32(a, b)) == 0xFFFFFFFFU;
            }
        }

        template <SupportedNfaChar>
        using LutVecT = uint8x16_t;

        template <bool IsTeddy2, SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE void LoadLutTables(const uint8_t* NFA_RESTRICT lut64,
                                                                  uint8x16_t&                 lut0Lo,
                                                                  uint8x16_t&                 lut0Hi,
                                                                  uint8x16_t&                 lut1Lo,
                                                                  uint8x16_t&                 lut1Hi) noexcept
        {
            lut0Lo = vld1q_u8(lut64);
            if constexpr (IsTeddy2)
            {
                lut0Hi = vld1q_u8(lut64 + 16);
                lut1Lo = vld1q_u8(lut64 + 32);
                lut1Hi = vld1q_u8(lut64 + 48);
            }
            else
            {
                (void)lut1Lo;
                (void)lut1Hi;
                lut0Hi = vld1q_u8(ASCII_HIGH_NIBBLE_BITMASK);
            }
        }

        // ARM64 TBL instruction evaluates 16 nibble indices simultaneously (indices >= 16 yield 0x00)
        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t NibbleLookup(uint8x16_t v,
                                                                       uint8x16_t loLut,
                                                                       uint8x16_t hiLut) noexcept
        {
            uint8x16_t lo = vandq_u8(v, vdupq_n_u8(0x0F));
            uint8x16_t hi = vshrq_n_u8(v, 4);
            return vandq_u8(vqtbl1q_u8(loLut, lo), vqtbl1q_u8(hiLut, hi));
        }

        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t BitAndBytes(uint8x16_t a, uint8x16_t b) noexcept
        {
            return vandq_u8(a, b);
        }

        NFA_TARGET_NEON static NFA_FORCEINLINE bool AnyByteHit(uint8x16_t v) noexcept
        {
            return AnyHit(v);
        }

        template <SupportedNfaChar TChar>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint64_t NonZeroByteMask(uint8x16_t v) noexcept
        {
            return ToHitBits(vmvnq_u8(vceqq_u8(v, vdupq_n_u8(0))));
        }

        template <SupportedNfaChar TChar, typename VecT>
        NFA_TARGET_NEON static NFA_FORCEINLINE uint8x16_t PackAsciiToBytes(VecT v0, VecT v1) noexcept
        {
            if constexpr (sizeof(TChar) == 2)
            {
                // Pack 16 UTF-16 code units (32 bytes) in-order into 16 ASCII bytes for vqtbl1q_u8
                return vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
            }
            else
            {
                // Pack 8 UTF-32 code points (32 bytes) into low 8 bytes; upper 8 lanes padded 0xFF
                uint16x8_t p16 = vcombine_u16(vmovn_u32(v0), vmovn_u32(v1));
                return vcombine_u8(vmovn_u16(p16), vdup_n_u8(0xFFU));
            }
        }

        NFA_DEFINE_SIMD_COMMON_KERNELS(NFA_TARGET_NEON, TraitsNoTail)
    };

#endif // NFA_HAS_X86 / NFA_HAS_NEON

} // namespace WildcardNfaDetail

#undef NFA_DEFINE_SIMD_COMMON_KERNELS

#if (defined(__GNUC__) || defined(__clang__)) && defined(NFA_HAS_X86)
#pragma GCC diagnostic pop
#endif