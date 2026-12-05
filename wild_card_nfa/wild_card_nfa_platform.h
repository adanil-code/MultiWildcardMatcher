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

#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

// Platform-specific headers for locale-independent user-mode Unicode case-folding (>= 0x80)
#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#elif defined(__APPLE__)
    #include <locale.h>
    #include <wctype.h>
    #include <xlocale.h>
#elif defined(__linux__) || defined(__unix__)
    #include <locale.h>
    #include <wctype.h>
#endif

// Platform-specific SIMD headers and runtime CPU detection support.
// Check ARM64/ARM64EC before x64 because ARM64EC defines both _M_ARM64EC/_M_X64
// (MSVC / clang-cl) or __arm64ec__/__x86_64__ (Clang MinGW).
#if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__) || \
    (defined(__aarch64__) && defined(__ARM_NEON) && \
     !defined(__AARCH64EB__) && !defined(__ARM_BIG_ENDIAN) && \
     !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__))
    #define NFA_HAS_NEON 1
    #if defined(_MSC_VER) && !defined(__clang__)
        #include <arm64_neon.h>
    #else
        #include <arm_neon.h>
    #endif
#elif defined(_M_X64) || defined(__x86_64__)
    #define NFA_HAS_X86 1
    #include <immintrin.h>
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <cpuid.h>
    #endif
#endif

// Target attribute macros allowing GCC and Clang to compile SSE4.1, AVX2, and AVX-512
// kernels into a single portable binary without requiring global -mavx2/-mavx512f flags.
// Superset targets list prerequisite ISAs explicitly so GCC/Clang inline narrower tails cleanly.
#if (defined(__GNUC__) || defined(__clang__)) && defined(NFA_HAS_X86)
    #define NFA_TARGET_SSE41  __attribute__((target("ssse3,sse4.1")))
    #define NFA_TARGET_AVX2   __attribute__((target("ssse3,sse4.1,avx2")))
    #define NFA_TARGET_AVX512 __attribute__((target("ssse3,sse4.1,avx2,avx512f,avx512bw,avx512vl")))
#else
    #define NFA_TARGET_SSE41
    #define NFA_TARGET_AVX2
    #define NFA_TARGET_AVX512
#endif

// Target attribute macro for ARM64 NEON kernels. GCC requires the additive "+simd"
// modifier while Clang/Apple Clang expects "neon"; MSVC enables NEON unconditionally.
// Additive syntax keeps higher -march/-mcpu flags superset-clean for always_inline helpers.
#if defined(NFA_HAS_NEON)
    #if defined(__clang__)
        #define NFA_TARGET_NEON __attribute__((target("neon")))
    #elif defined(__GNUC__)
        #define NFA_TARGET_NEON __attribute__((target("+simd")))
    #else
        #define NFA_TARGET_NEON
    #endif
#else
    #define NFA_TARGET_NEON
#endif

// Cross-compiler force-inline, no-inline, aliasing hint, and empty-member macros
#if defined(_MSC_VER)
    #define NFA_FORCEINLINE __forceinline
    #define NFA_NOINLINE    __declspec(noinline)
    #define NFA_RESTRICT    __restrict
    // MSVC requires VS 2019 16.10+ (_MSC_VER >= 1929) for [[msvc::no_unique_address]]
    #if _MSC_VER >= 1929
        #define NFA_NO_UNIQUE_ADDRESS [[msvc::no_unique_address]]
    #else
        #define NFA_NO_UNIQUE_ADDRESS
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define NFA_FORCEINLINE       inline __attribute__((always_inline))
    #define NFA_NOINLINE          __attribute__((noinline))
    #define NFA_RESTRICT          __restrict__
    #define NFA_NO_UNIQUE_ADDRESS [[no_unique_address]]
#else
    #define NFA_FORCEINLINE       inline
    #define NFA_NOINLINE
    #define NFA_RESTRICT
    #define NFA_NO_UNIQUE_ADDRESS
#endif

// -------------------------------------------------------------------------------------
// Platform Abstraction & Shared Runtime Layer Description
// -------------------------------------------------------------------------------------
// This header provides the shared, non-templated platform and runtime foundation for
// WildcardNfa across Windows (x64 / ARM64 / ARM64EC), macOS (ARM64 / x64), and Linux
// (x64 / ARM64) so process-wide resources are never duplicated across WildcardNfa
// template instantiations:
//   1. Public C++20 Concepts & Enumerations: SupportedNfaChar, NfaCasePolicy, and
//      SimdMode governing character types, casing policies, and ISA selection.
//   2. Runtime CPU / OS SIMD Probing: Cached CPUID + OSXSAVE/XCR0 inspection on x64
//      (verifying hardware + OS register-save support for SSSE3/SSE4.1, AVX2, and
//      AVX-512F/BW/VL) and compile-time NEON resolution on ARM64.
//   3. Lock-Free Segmented Scratch Pool (ScratchSlot / ScratchPool): CPU-count-agnostic
//      cache-line-isolated scratch management for Path B and Path C state bitsets
//      (up to 512 slots across 7 doubling segments, inline 1-shot home-slot fast path,
//      seed-derived odd-stride probing, out-of-window buffer stealing, and concurrent
//      Trim() without hazard pointers or ABA hazards).
//   4. Locale-Independent User-Mode Unicode Case-Folding: Lazily initialized runtime
//      two-stage delta tries for Plane 0 BMP (~12 KB active RAM) and Plane 1 SMP
//      (~10 KB active RAM), populated via Windows LCMapStringEx(LOCALE_NAME_INVARIANT)
//      or immortal POSIX UTF-8 locale_t + towupper_l (with Latin-1 fallback on stripped
//      containers), plus branchless ASCII and Turkish dotted/dotless 'I' folding.
//   5. Streaming RFC 3629 UTF-8 & UTF-16 Surrogate-Pair Decoders: Register-returned
//      DecodedCodePoint decoders (including fused DecodeAndFoldUtf8NonAscii) mapping
//      malformed UTF-8 bytes and unpaired UTF-16 surrogates to disjoint lossless
//      private sentinels (> 0x10FFFF).
//   6. Compile-Time Policy Trait Introspection: consteval helpers querying optional
//      optimization hooks exposed by built-in or user-defined NfaCasePolicy types.
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------
// Concepts & Public Enumerations
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------
// SupportedNfaChar
//
// Semantics:
//   Restricts supported code-unit types to the 5 standard C++20 8-bit, 16-bit, and
//   32-bit character types (char, wchar_t, char8_t, char16_t, char32_t).
// -------------------------------------------------------------------------------------
template <typename T>
concept SupportedNfaChar = std::same_as<T, char>     ||
                           std::same_as<T, wchar_t>  ||
                           std::same_as<T, char8_t>  ||
                           std::same_as<T, char16_t> ||
                           std::same_as<T, char32_t>;

namespace WildcardNfaDetail
{
    // Compile-time policy trait helper querying optional UTF-16 code-point decoding.
    // Declared ahead of NfaCasePolicy so policies omitting isUtf16 default to false.
    template <typename TPolicy>
    consteval bool PolicyIsUtf16() noexcept
    {
        if constexpr (requires { { TPolicy::isUtf16 } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::isUtf16);
        }
        else
        {
            return false;
        }
    }
} // namespace WildcardNfaDetail

// -------------------------------------------------------------------------------------
// NfaCasePolicy<TPolicy, CharT>
//
// Semantics:
//   Defines compile-time casing, UTF-8/UTF-16 code-point decoding, and pattern
//   validation contracts required by WildcardNfa<TContext, CharT, TPolicy>.
//
// Required Members:
//   - static constexpr bool isCaseInsensitive : Enables case normalization when true.
//   - static constexpr bool isUtf8            : Enables RFC 3629 UTF-8 decoding (requires sizeof(CharT) == 1).
//   - static bool IsValid(std::basic_string_view<CharT>) noexcept : Validates pattern input.
//   - CodePointT operator()(CodePointT) const noexcept : Idempotent character/scalar normalizer
//     leaving wildcard syntax tokens ('*', '?', '|') invariant. CodePointT is uint32_t when
//     isUtf8 || isUtf16, or CharT otherwise.
//
// Optional Optimization Hooks:
//   - static constexpr bool isAsciiStandardFold = true;
//     Declare when operator() maps ASCII 'a'..'z' to 'A'..'Z' and leaves all other
//     0x00..0x7F code points unchanged, unlocking 64-bit SWAR and SIMD ASCII fast-paths.
//   - static constexpr bool isUtf16 = true;
//     Declare on 16-bit character types (sizeof(CharT) == 2) to enable UTF-16
//     surrogate-pair decoding (mutually exclusive with isUtf8).
// -------------------------------------------------------------------------------------
template <typename TPolicy, typename CharT>
concept NfaCasePolicy =
    SupportedNfaChar<CharT> &&
    requires
    {
        { TPolicy::isCaseInsensitive } -> std::convertible_to<bool>;
        { TPolicy::isUtf8 }            -> std::convertible_to<bool>;
    } &&
    (!TPolicy::isUtf8 || sizeof(CharT) == 1) &&
    (!WildcardNfaDetail::PolicyIsUtf16<TPolicy>() || sizeof(CharT) == 2) &&
    (!TPolicy::isUtf8 || !WildcardNfaDetail::PolicyIsUtf16<TPolicy>()) &&
    requires(const TPolicy                                                                                    policy,
             std::conditional_t<TPolicy::isUtf8 || WildcardNfaDetail::PolicyIsUtf16<TPolicy>(), uint32_t, CharT> codeUnit,
             std::basic_string_view<CharT>                                                                    text)
    {
        { policy(codeUnit)       } noexcept -> std::same_as<std::conditional_t<TPolicy::isUtf8 || WildcardNfaDetail::PolicyIsUtf16<TPolicy>(), uint32_t, CharT>>;
        { TPolicy::IsValid(text) } noexcept -> std::same_as<bool>;
    };

// -------------------------------------------------------------------------------------
// SimdMode
//
// Semantics:
//   Controls runtime SIMD backend selection for wildcard steady-state skipping (2-char
//   next-LUT prefiltering, dual-broadcast, and 16-byte pshufb/vqtbl1q_u8 multi-exit
//   ASCII-set scanning), UTF-8 non-ASCII boundary skipping, and literal-run verification.
//
// How to Use:
//   - Pass SimdMode::Auto (recommended) to dynamically probe CPUID/OSXSAVE/XCR0 on x64
//     or ARM64 NEON capabilities and dispatch to the fastest supported backend.
//   - Pass SimdMode::Scalar to run pure 64-bit SWAR (useful for baselines or environments
//     avoiding vector register usage).
//   - Pass an explicit ISA (Sse41, Avx2, Avx512, Neon) to pin a specific backend (e.g.,
//     choosing Avx2 to avoid ZMM frequency scaling, or benchmarking individual backends).
//     If the requested ISA is unsupported on the host CPU, WildcardNfa safely clamps to
//     the highest supported mode and exposes the resolved choice via GetActiveSimdMode().
// -------------------------------------------------------------------------------------
enum class SimdMode : uint8_t
{
    Auto   = 0, // Dynamically detects highest supported CPU/OS SIMD backend
    Scalar = 1, // Pure 64-bit SWAR; disables SSE/AVX/NEON vector kernels
    Sse41  = 2, // 128-bit x64 SSSE3 + SSE4.1
    Avx2   = 3, // 256-bit x64 AVX2
    Avx512 = 4, // 512-bit x64 AVX-512F + AVX-512BW + AVX-512VL
    Neon   = 5  // 128-bit ARM64 NEON
};

// -------------------------------------------------------------------------------------
// Internal platform abstraction utilities shared across all WildcardNfa template
// instantiations so per-process Unicode tries, UTF-8/UTF-16 decoders, runtime CPUID
// probing, SIMD backend kernels, lock-free scratch pools, and cache-line constants are
// never duplicated unnecessarily.
// -------------------------------------------------------------------------------------
namespace WildcardNfaDetail
{
    // Hardware cache-line alignment size matching destructive interference boundaries:
    // 128 bytes on ARM64 (Apple Silicon M-series and conservative Windows/Linux ARM64)
    // and 64 bytes on x64. Avoids GCC -Winterference-size header diagnostics while
    // guaranteeing cache-line isolation for Path B / Path C scratch slots and buffers.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__)
    inline constexpr size_t CACHE_LINE_SIZE = 128; // Conservative ARM64 L1/L2 destructive interference line size
#else
    inline constexpr size_t CACHE_LINE_SIZE = 64;  // Standard x64 cache line size
#endif

    // Threshold separating small/medium cache-line-aligned Path B buffers (< 128 KiB)
    // from large Path C buffers (>= 128 KiB) that use std::calloc to preserve OS
    // demand-zero pages while remaining fully visible to ASan/LSan and custom allocators.
    inline constexpr size_t SCRATCH_CALLOC_THRESHOLD_BYTES = 128U * 1024U; // Cutoff between aligned operator new and demand-zero calloc

    // Lossless out-of-range sentinel base for malformed UTF-8 bytes (0x80..0xFF ->
    // 0x80000080..0x800000FF) and unpaired UTF-16 surrogates (0xD800..0xDFFF ->
    // 0x8000D800..0x8000DFFF). Completely disjoint from valid Unicode scalar values
    // (0x000000..0x10FFFF) and U+FFFD so arbitrary POSIX/Windows paths never collide.
    inline constexpr uint32_t INVALID_UTF8_SENTINEL_BASE  = 0x80000000U; // Bit-31 tag for malformed UTF-8 bytes
    inline constexpr uint32_t INVALID_UTF16_SENTINEL_BASE = 0x80000000U; // Bit-31 tag for unpaired UTF-16 surrogates

    // ---------------------------------------------------------------------------------
    // Portable C++20 trailing-zero bit scan replacing MSVC _BitScanForward64.
    // Compiles to tzcnt/bsf on x64 and rbit+clz on ARM64. Caller guarantees mask != 0.
    //
    // Parameters:
    //   mask - Non-zero 64-bit bitmask to scan from least-significant bit upward.
    //
    // Return:
    //   Zero-based index (0..63) of the lowest set bit in mask.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t BitScanForward64(uint64_t mask) noexcept
    {
        return static_cast<uint32_t>(std::countr_zero(mask));
    }

    // ---------------------------------------------------------------------------------
    // Zero-extends a character or code-point value to uint32_t without sign-extension.
    // Prevents negative char / signed wchar_t values from sign-extending to >= 0xFFFFFF80.
    //
    // Parameters:
    //   ch - Character code unit or Unicode scalar value.
    //
    // Return:
    //   Unsigned 32-bit representation of ch.
    // ---------------------------------------------------------------------------------
    template <typename CharOrCpT>
    NFA_FORCEINLINE uint32_t ToUnsignedCode(CharOrCpT ch) noexcept
    {
        if constexpr (sizeof(CharOrCpT) == 1)
        {
            return static_cast<uint32_t>(static_cast<uint8_t>(ch));
        }
        else if constexpr (sizeof(CharOrCpT) == 2)
        {
            return static_cast<uint32_t>(static_cast<uint16_t>(ch));
        }
        else
        {
            return static_cast<uint32_t>(ch);
        }
    }

    // ---------------------------------------------------------------------------------
    // Tests a single lookahead character against a 16-byte nibble LUT (exact 128-bit
    // ASCII set), honoring stopOnNonAscii for characters >= 0x80.
    //
    // Parameters:
    //   nextChar       - Character to test against the 128-bit ASCII bitmap.
    //   nextLut16      - 16-byte nibble LUT (low nibble selects byte, high nibble selects bit).
    //   stopOnNonAscii - Result returned whenever nextChar >= 0x80.
    //
    // Return:
    //   True if nextChar is present in nextLut16 (or is >= 0x80 with stopOnNonAscii == true).
    // ---------------------------------------------------------------------------------
    template <SupportedNfaChar TChar>
    NFA_FORCEINLINE bool MatchesNextLut(TChar                       nextChar,
                                        const uint8_t* NFA_RESTRICT nextLut16,
                                        bool                        stopOnNonAscii) noexcept
    {
        uint32_t code = ToUnsignedCode(nextChar);
        if (code >= 0x80U)
        {
            return stopOnNonAscii;
        }

        // Low 4 bits index the 16-byte table; high 3 bits (0..7) select the exact bit
        return ((nextLut16[code & 0x0FU] >> (code >> 4)) & 1U) != 0;
    }

    // ---------------------------------------------------------------------------------
    // Runtime CPU SIMD Capability Detection (cached once per process on x86-64;
    // compile-time constant on ARM64 NEON and non-SIMD architectures)
    // ---------------------------------------------------------------------------------
#if !defined(_MSC_VER) && defined(NFA_HAS_X86)
    // Reads x86 Extended Control Register 0 (XCR0) via xgetbv to verify OS-enabled
    // vector register context saving (YMM / ZMM / opmask state) on GCC / Clang.
    inline uint64_t ReadXcr0() noexcept
    {
        uint32_t eax = 0;
        uint32_t edx = 0;
        __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
        return (static_cast<uint64_t>(edx) << 32) | eax;
    }
#endif

    // ---------------------------------------------------------------------------------
    // Probes CPUID and XCR0 once per process and returns a bitmask indexed by
    // static_cast<uint32_t>(SimdMode) indicating all SIMD backends supported by both
    // the host CPU and OS context-save state.
    //
    // Return:
    //   Bitmask with bit (1U << static_cast<uint32_t>(mode)) set for each usable ISA.
    // ---------------------------------------------------------------------------------
    inline uint32_t DetectSupportedSimdMask() noexcept
    {
#if defined(NFA_HAS_X86)
        static const uint32_t supportedMask = []() noexcept -> uint32_t
        {
            uint32_t mask        = (1U << static_cast<uint32_t>(SimdMode::Scalar));
            bool     hasSsse3    = false;
            bool     hasSse41    = false;
            bool     hasOsxsave  = false;
            bool     hasAvx      = false;
            bool     hasAvx2     = false;
            bool     hasAvx512F  = false;
            bool     hasAvx512Bw = false;
            bool     hasAvx512Vl = false;

    #if defined(_MSC_VER)
            int cpuInfo[4] = { 0, 0, 0, 0 };
            __cpuid(cpuInfo, 0);
            int maxLeaf = cpuInfo[0];

            // Leaf 1 ECX feature bits: 9=SSSE3, 19=SSE4.1, 27=OSXSAVE, 28=AVX
            if (maxLeaf >= 1)
            {
                __cpuid(cpuInfo, 1);
                hasSsse3   = (cpuInfo[2] & (1 << 9))  != 0;
                hasSse41   = (cpuInfo[2] & (1 << 19)) != 0;
                hasOsxsave = (cpuInfo[2] & (1 << 27)) != 0;
                hasAvx     = (cpuInfo[2] & (1 << 28)) != 0;
            }

            // Leaf 7 subleaf 0 EBX feature bits: 5=AVX2, 16=AVX512F, 30=AVX512BW, 31=AVX512VL
            if (maxLeaf >= 7)
            {
                __cpuidex(cpuInfo, 7, 0);
                hasAvx2     = (cpuInfo[1] & (1 << 5))  != 0;
                hasAvx512F  = (cpuInfo[1] & (1 << 16)) != 0;
                hasAvx512Bw = (cpuInfo[1] & (1 << 30)) != 0;
                hasAvx512Vl = (cpuInfo[1] & (1 << 31)) != 0;
            }
    #else
            unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
            if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) != 0)
            {
                hasSsse3   = (ecx & (1U << 9))  != 0;
                hasSse41   = (ecx & (1U << 19)) != 0;
                hasOsxsave = (ecx & (1U << 27)) != 0;
                hasAvx     = (ecx & (1U << 28)) != 0;
            }

            eax = ebx = ecx = edx = 0;
            if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) != 0)
            {
                hasAvx2     = (ebx & (1U << 5))  != 0;
                hasAvx512F  = (ebx & (1U << 16)) != 0;
                hasAvx512Bw = (ebx & (1U << 30)) != 0;
                hasAvx512Vl = (ebx & (1U << 31)) != 0;
            }
    #endif

            // SSSE3 (pshufb) + SSE4.1 (ptest, packusdw)
            if (hasSsse3 && hasSse41)
            {
                mask |= (1U << static_cast<uint32_t>(SimdMode::Sse41));

                if (hasOsxsave && hasAvx && hasAvx2)
                {
    #if defined(_MSC_VER)
                    uint64_t xcr0 = _xgetbv(0);
    #else
                    uint64_t xcr0 = ReadXcr0();
    #endif
                    // XCR0[2:1] (0x06) = XMM+YMM state; XCR0[7:5,2:1] (0xE6) = +opmask+ZMM_Hi256+Hi16_ZMM
                    bool osAvxSupport    = (xcr0 & 0x06ULL) == 0x06ULL;
                    bool osAvx512Support = (xcr0 & 0xE6ULL) == 0xE6ULL;

                    if (osAvxSupport)
                    {
                        mask |= (1U << static_cast<uint32_t>(SimdMode::Avx2));

                        // Require F + BW (8/16-bit vpshufb/vpcmp/vpmovb2m) + VL (128/256-bit EVEX tails)
                        if (hasAvx512F && hasAvx512Bw && hasAvx512Vl && osAvx512Support)
                        {
                            mask |= (1U << static_cast<uint32_t>(SimdMode::Avx512));
                        }
                    }
                }
            }

            return mask;
        }();

        return supportedMask;
#elif defined(NFA_HAS_NEON)
        // ARM64 (AArch64 / ARM64EC) mandates 128-bit Advanced SIMD (NEON) unconditionally
        return (1U << static_cast<uint32_t>(SimdMode::Scalar)) |
               (1U << static_cast<uint32_t>(SimdMode::Neon));
#else
        return (1U << static_cast<uint32_t>(SimdMode::Scalar));
#endif
    }

    // ---------------------------------------------------------------------------------
    // Tests whether a specific SimdMode is executable on the current host CPU and OS.
    //
    // Parameters:
    //   mode - SimdMode enumerator to test (SimdMode::Auto always returns true).
    //
    // Return:
    //   True if mode is supported on this host, false otherwise.
    // ---------------------------------------------------------------------------------
    inline bool IsSimdModeSupported(SimdMode mode) noexcept
    {
        if (mode == SimdMode::Auto)
        {
            return true;
        }

        uint32_t bit = static_cast<uint32_t>(mode);
        if (bit >= 32U)
        {
            return false;
        }

        return (DetectSupportedSimdMask() & (1U << bit)) != 0;
    }

    // ---------------------------------------------------------------------------------
    // Selects the highest-throughput SIMD backend supported by the current host
    // (priority: Avx512 > Avx2 > Sse41 > Scalar on x64; Neon on ARM64).
    //
    // Return:
    //   Best concrete executable SimdMode (never returns SimdMode::Auto).
    // ---------------------------------------------------------------------------------
    inline SimdMode DetectBestSimdMode() noexcept
    {
#if defined(NFA_HAS_X86)
        uint32_t mask = DetectSupportedSimdMask();

        if ((mask & (1U << static_cast<uint32_t>(SimdMode::Avx512))) != 0)
        {
            return SimdMode::Avx512;
        }

        if ((mask & (1U << static_cast<uint32_t>(SimdMode::Avx2))) != 0)
        {
            return SimdMode::Avx2;
        }

        if ((mask & (1U << static_cast<uint32_t>(SimdMode::Sse41))) != 0)
        {
            return SimdMode::Sse41;
        }

        return SimdMode::Scalar;
#elif defined(NFA_HAS_NEON)
        return SimdMode::Neon;
#else
        return SimdMode::Scalar;
#endif
    }

    // ---------------------------------------------------------------------------------
    // Resolves a client-requested SimdMode into a concrete executable backend,
    // clamping unsupported explicit requests to DetectBestSimdMode().
    //
    // Parameters:
    //   requested - Caller-requested SimdMode (or SimdMode::Auto).
    //
    // Return:
    //   Concrete executable SimdMode bound to a WildcardNfa instance.
    // ---------------------------------------------------------------------------------
    inline SimdMode ResolveSimdMode(SimdMode requested) noexcept
    {
        if (requested == SimdMode::Auto)
        {
            return DetectBestSimdMode();
        }

        if (IsSimdModeSupported(requested))
        {
            return requested;
        }

        // Safely clamp unsupported explicit requests to the highest host-supported mode
        return DetectBestSimdMode();
    }

    // ---------------------------------------------------------------------------------
    // Allocates a zero-initialized scratch buffer for Path B / Path C:
    //   - < 128 KiB (Path B & small Path C): cache-line-aligned and padded storage via
    //     C++20 std::align_val_t to eliminate cross-thread false sharing on hot Word 0.
    //   - >= 128 KiB (large Path C up to ~1.02 MiB): std::calloc padded by one trailing
    //     cache line to preserve OS demand-zero pages while remaining 100% visible to
    //     ASan/LSan, CRT leak detectors, and application-wide custom allocators.
    //
    // Parameters:
    //   scratchWords - Required buffer length in uint64_t words.
    //
    // Return:
    //   Pointer to zero-initialized scratch memory on success, or nullptr on overflow/OOM.
    // ---------------------------------------------------------------------------------
    inline uint64_t* AllocateScratchMemory(size_t scratchWords) noexcept
    {
        constexpr size_t LINE_BYTES = CACHE_LINE_SIZE;
        constexpr size_t LINE_WORDS = LINE_BYTES / sizeof(uint64_t);

        // Guard against zero-sized requests and byte-size/padding overflow
        if (scratchWords == 0 || scratchWords > ((SIZE_MAX / sizeof(uint64_t)) - LINE_WORDS))
        {
            return nullptr;
        }

        size_t rawBytes = scratchWords * sizeof(uint64_t);

        if (rawBytes >= SCRATCH_CALLOC_THRESHOLD_BYTES)
        {
            // Large Path C buffer: use demand-zero calloc padded by 1 trailing cache line
            return static_cast<uint64_t*>(std::calloc(scratchWords + LINE_WORDS, sizeof(uint64_t)));
        }

        // Round byte length up to a multiple of CACHE_LINE_SIZE to isolate adjacent heap allocations
        size_t paddedBytes = (rawBytes + LINE_BYTES - 1U) & ~(LINE_BYTES - 1U);
        void*  mem         = ::operator new(paddedBytes, std::align_val_t{ LINE_BYTES }, std::nothrow);
        if (mem != nullptr)
        {
            std::memset(mem, 0, paddedBytes);
        }

        return static_cast<uint64_t*>(mem);
    }

    // ---------------------------------------------------------------------------------
    // Releases a scratch buffer previously allocated via AllocateScratchMemory().
    // scratchWords must match the allocation size to select the matching deallocator.
    //
    // Parameters:
    //   buffer       - Pointer returned by AllocateScratchMemory() (may be nullptr).
    //   scratchWords - Exact word count originally passed to AllocateScratchMemory().
    // ---------------------------------------------------------------------------------
    inline void FreeScratchMemory(uint64_t* buffer,
                                  size_t    scratchWords) noexcept
    {
        if (buffer == nullptr)
        {
            return;
        }

        size_t rawBytes = scratchWords * sizeof(uint64_t);
        if (rawBytes >= SCRATCH_CALLOC_THRESHOLD_BYTES)
        {
            std::free(buffer);
            return;
        }

        ::operator delete(buffer, std::align_val_t{ CACHE_LINE_SIZE });
    }

    // ---------------------------------------------------------------------------------
    // Returns a sticky 0-based thread seed for lock-free Path B / Path C scratch-slot
    // affinity. Non-templated so all WildcardNfa instantiations share a single 4-byte
    // constant-initialized POD TLS slot with zero dynamic TLS init guards and zero TLS
    // destructors (safe across Windows DLL unload, TerminateThread, and idle workers).
    // Sequential assignment gives zero-collision bijection for contiguous worker pools.
    //
    // Return:
    //   Stable 0-based thread affinity seed for the calling thread.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t GetThreadScratchSlotSeed() noexcept
    {
        static std::atomic<uint32_t> nextThreadId{ 0U };
        thread_local uint32_t        threadId = 0U;

        if (threadId == 0U) [[unlikely]]
        {
            uint32_t assigned = nextThreadId.fetch_add(1U, std::memory_order_relaxed) + 1U;
            // Skip 0 on 32-bit wraparound so threadId == 0U remains a unique uninitialized sentinel
            if (assigned == 0U) [[unlikely]]
            {
                assigned = nextThreadId.fetch_add(1U, std::memory_order_relaxed) + 1U;
            }

            threadId = assigned;
        }

        return threadId - 1U;
    }

    // ---------------------------------------------------------------------------------
    // Cache-line-isolated scratch slot for Path B / Path C (> 64 state words).
    // buffer is atomic solely to allow race-free relaxed pre-checks in Trim() and
    // TryStealOutOfWindowBuffer(); all modifications occur strictly while inUse == 1.
    // ---------------------------------------------------------------------------------
    struct alignas(CACHE_LINE_SIZE) ScratchSlot
    {
        std::atomic<int32_t>   inUse;  // Lock-free ownership latch: 0 = idle, 1 = actively held by a caller
        std::atomic<uint64_t*> buffer; // Pre-zeroed scratch allocation owned by this slot (mutated only when inUse == 1)

        ScratchSlot() noexcept
            : inUse(0),
              buffer(nullptr)
        {
        }
    };

    static_assert(std::is_trivially_destructible_v<ScratchSlot>,
                  "ScratchSlot must remain trivially destructible.");

    static_assert(std::atomic<int32_t>::is_always_lock_free &&
                  std::atomic<uint32_t>::is_always_lock_free &&
                  std::atomic<uint64_t*>::is_always_lock_free &&
                  std::atomic<ScratchSlot*>::is_always_lock_free,
                  "WildcardNfa requires lock-free 32-bit and pointer std::atomic.");

    // ---------------------------------------------------------------------------------
    // CPU-count-agnostic lock-free segmented scratch pool packing into 1 cache
    // line. Segment lengths: [8, 8, 16, 32, 64, 128, 256] -> cumulative [8 .. 512] slots.
    // activeWindowLog2 starts at 2 (4 active slots in seg0[0..3]), expands lock-freely
    // under concurrency without skipping segments, and shrinks in Trim() without freeing
    // segment arrays (zero ABA / zero hazard pointers).
    // ---------------------------------------------------------------------------------
    struct alignas(CACHE_LINE_SIZE) ScratchPool
    {
        static constexpr uint32_t MAX_SEGMENTS    = 7U; // Directory size: 7 doubling segments spanning up to 512 slots
        static constexpr uint32_t MIN_WINDOW_LOG2 = 2U; // Minimum active probe window: 2^2 = 4 slots (seg0[0..3])
        static constexpr uint32_t MAX_WINDOW_LOG2 = 9U; // Maximum active probe window: 2^9 = 512 slots across all segments

        std::atomic<ScratchSlot*> segments[MAX_SEGMENTS]; // 56 B: monotonic segment directory
        std::atomic<uint32_t>     state;                  //  4 B: low 16 = segCount (1..7), high 16 = winLog2 (2..9)
        const uint32_t            scratchWords;           //  4 B: immutable buffer size ensuring matching FreeScratchMemory

        explicit ScratchPool(uint32_t words) noexcept
            : state(PackState(1U, MIN_WINDOW_LOG2)),
              scratchWords(words)
        {
            for (uint32_t i = 0; i < MAX_SEGMENTS; i++)
            {
                segments[i].store(nullptr, std::memory_order_relaxed);
            }
        }

        // Packs published segment count (low 16 bits) and active probe window log2 (high 16 bits)
        static constexpr uint32_t PackState(uint32_t segCount,
                                            uint32_t winLog2) noexcept
        {
            return (segCount & 0xFFFFU) | (winLog2 << 16);
        }

        // Extracts published segment count (1..MAX_SEGMENTS) from packed state
        static constexpr uint32_t UnpackSegCount(uint32_t packed) noexcept
        {
            return packed & 0xFFFFU;
        }

        // Extracts active probe window log2 (MIN_WINDOW_LOG2..MAX_WINDOW_LOG2) from packed state
        static constexpr uint32_t UnpackWinLog2(uint32_t packed) noexcept
        {
            return packed >> 16;
        }

        // Returns slot count of segment segIdx: [8, 8, 16, 32, 64, 128, 256]
        static NFA_FORCEINLINE uint32_t SegmentLength(uint32_t segIdx) noexcept
        {
            return (segIdx == 0U) ? 8U : (4U << segIdx);
        }

        // Returns cumulative slots across seg0..seg[segCount-1] (Precondition: segCount in [1 .. MAX_SEGMENTS])
        static NFA_FORCEINLINE uint32_t TotalSlotsForSegments(uint32_t segCount) noexcept
        {
            return 4U << segCount;
        }

        // Returns minimum segments required to cover 2^winLog2 slots (Precondition: winLog2 in [MIN_WINDOW_LOG2 .. MAX_WINDOW_LOG2])
        static NFA_FORCEINLINE uint32_t RequiredSegmentsForLog2(uint32_t winLog2) noexcept
        {
            return (winLog2 <= 3U) ? 1U : (winLog2 - 2U);
        }

        // Returns maximum winLog2 addressable within segCount segments (Precondition: segCount in [1 .. MAX_SEGMENTS])
        static NFA_FORCEINLINE uint32_t MaxWindowLog2ForSegments(uint32_t segCount) noexcept
        {
            return segCount + 2U;
        }

        // Maps a flat slot index [0..511] to its backing ScratchSlot in O(1) via bit_width.
        // Precondition: flatIdx < TotalSlotsForSegments(acquiredSegCount).
        NFA_FORCEINLINE ScratchSlot& SlotAt(uint32_t flatIdx) noexcept
        {
            // flatIdx in [0..7] -> seg0[flatIdx]; [8..15] -> seg1[0..7]; [16..31] -> seg2[0..15]; etc.
            uint32_t     segIdx   = (flatIdx < 8U) ? 0U : (static_cast<uint32_t>(std::bit_width(flatIdx)) - 3U);
            uint32_t     localIdx = (flatIdx < 8U) ? flatIdx : (flatIdx & ((1U << (segIdx + 2U)) - 1U));
            ScratchSlot* seg      = segments[segIdx].load(std::memory_order_relaxed);
            return seg[localIdx];
        }

        // -----------------------------------------------------------------------------
        // Lazily allocates and lock-freely publishes a ScratchPool + Segment 0 into
        // poolPtr on first internal-pool Path B / Path C query.
        //
        // Parameters:
        //   poolPtr - Atomic pointer on WildcardNfa receiving the published pool.
        //   words   - Immutable scratchWords size for every buffer in the pool.
        //
        // Return:
        //   Pointer to the published ScratchPool (either newly created or the winner of
        //   a concurrent race), or nullptr on allocation failure.
        // -----------------------------------------------------------------------------
        static NFA_NOINLINE ScratchPool* CreateAndPublish(std::atomic<ScratchPool*>& poolPtr,
                                                          uint32_t                   words) noexcept
        {
            ScratchPool* newPool = new (std::nothrow) ScratchPool(words);
            if (newPool == nullptr)
            {
                return nullptr;
            }

            ScratchSlot* seg0 = new (std::nothrow) ScratchSlot[SegmentLength(0U)];
            if (seg0 == nullptr)
            {
                delete newPool;
                return nullptr;
            }

            newPool->segments[0].store(seg0, std::memory_order_relaxed);

            // Publish with release ordering; if another thread won the race, discard our copy and return winner
            ScratchPool* expected = nullptr;
            if (!poolPtr.compare_exchange_strong(expected,
                                                 newPool,
                                                 std::memory_order_release,
                                                 std::memory_order_acquire))
            {
                delete[] seg0;
                delete newPool;
                return expected;
            }

            return newPool;
        }

        // -----------------------------------------------------------------------------
        // Deterministically frees every allocated scratch buffer, segment array, and
        // pool header during FreeCompiledBuffers() / Clear() / ~WildcardNfa().
        // Scans all 0 .. MAX_SEGMENTS - 1 entries so partial OOM states never leak.
        //
        // Parameters:
        //   pool - ScratchPool instance to destroy (may be nullptr).
        // -----------------------------------------------------------------------------
        static void Destroy(ScratchPool* pool) noexcept
        {
            if (pool == nullptr)
            {
                return;
            }

            size_t words = static_cast<size_t>(pool->scratchWords);
            for (uint32_t segIdx = 0; segIdx < MAX_SEGMENTS; segIdx++)
            {
                ScratchSlot* seg = pool->segments[segIdx].load(std::memory_order_relaxed);
                if (seg != nullptr)
                {
                    uint32_t segLen = SegmentLength(segIdx);
                    for (uint32_t i = 0; i < segLen; i++)
                    {
                        FreeScratchMemory(seg[i].buffer.load(std::memory_order_relaxed), words);
                    }

                    delete[] seg;
                }
            }

            delete pool;
        }

        // -----------------------------------------------------------------------------
        // Lock-freely publishes segments[segIdx] and advances segCount to segIdx + 1.
        // Uses acq_rel on packed state so happens-before transitivity holds across
        // concurrent window adjustments in Acquire() and Trim().
        //
        // Parameters:
        //   segIdx - Zero-based segment index to materialize (1 .. MAX_SEGMENTS - 1).
        //
        // Return:
        //   True if segments[segIdx] is allocated and published, false on bounds/OOM.
        // -----------------------------------------------------------------------------
        NFA_NOINLINE bool TryGrowSegment(uint32_t segIdx) noexcept
        {
            if (segIdx >= MAX_SEGMENTS)
            {
                return false;
            }

            if (segments[segIdx].load(std::memory_order_acquire) == nullptr)
            {
                ScratchSlot* newSeg = new (std::nothrow) ScratchSlot[SegmentLength(segIdx)];
                if (newSeg == nullptr)
                {
                    return false;
                }

                // Publish segment array; free duplicate if another thread beat us to the slot
                ScratchSlot* expectedNull = nullptr;
                if (!segments[segIdx].compare_exchange_strong(expectedNull,
                                                              newSeg,
                                                              std::memory_order_release,
                                                              std::memory_order_acquire))
                {
                    delete[] newSeg;
                }
            }

            // Advance monotonic segCount in packed state while preserving concurrent winLog2 updates
            uint32_t s = state.load(std::memory_order_relaxed);
            while (UnpackSegCount(s) == segIdx)
            {
                uint32_t desired = PackState(segIdx + 1U, UnpackWinLog2(s));
                if (state.compare_exchange_weak(s,
                                                desired,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed))
                {
                    break;
                }
            }

            return true;
        }

        // -----------------------------------------------------------------------------
        // Probes up to maxProbes slots in a power-of-two range using threadSeed's home
        // slot + a seed-derived odd stride so colliding threads follow distinct paths.
        //
        // Parameters:
        //   seg        - Direct segment array pointer, or nullptr to index via SlotAt().
        //   baseOffset - Local starting offset within seg (0 when seg == nullptr).
        //   rangeLen   - Power-of-two slot range length to probe.
        //   rangeLog2  - log2(rangeLen), used to derive upper-bit stride dispersion.
        //   threadSeed - Calling thread's affinity seed.
        //   maxProbes  - Maximum candidate slots to attempt before giving up.
        //
        // Return:
        //   Pointer to the acquired ScratchSlot (with inUse == 1), or nullptr if busy.
        // -----------------------------------------------------------------------------
        NFA_FORCEINLINE ScratchSlot* TryAcquireRange(ScratchSlot* seg,
                                                     uint32_t     baseOffset,
                                                     uint32_t     rangeLen,
                                                     uint32_t     rangeLog2,
                                                     uint32_t     threadSeed,
                                                     uint32_t     maxProbes) noexcept
        {
            uint32_t mask       = rangeLen - 1U;
            uint32_t start      = threadSeed & mask;
            uint32_t upper      = threadSeed >> rangeLog2;
            // Odd stride is coprime to power-of-two rangeLen (visits every slot without cycles)
            uint32_t stride     = (((rangeLen >> 3) * 3U) | 1U) + (upper * 2U);
            uint32_t probeCount = (rangeLen < maxProbes) ? rangeLen : maxProbes;

            for (uint32_t probe = 0; probe < probeCount; probe++)
            {
                uint32_t     localIdx = (start + (probe * stride)) & mask;
                ScratchSlot& slot     = (seg != nullptr) ? seg[baseOffset + localIdx] : SlotAt(localIdx);

                // Relaxed read before CAS prevents cache-line RFO invalidations on busy slots
                if (slot.inUse.load(std::memory_order_relaxed) == 0)
                {
                    int32_t expected = 0;
                    if (slot.inUse.compare_exchange_strong(expected,
                                                           1,
                                                           std::memory_order_acquire,
                                                           std::memory_order_relaxed))
                    {
                        return &slot;
                    }
                }
            }

            return nullptr;
        }

        // -----------------------------------------------------------------------------
        // Cold path only: steals an idle buffer strictly outside [0 .. windowSize - 1]
        // (top-down) so spike buffers migrate back into the active window without
        // causing steal-thrashing among active workers inside the window.
        //
        // Parameters:
        //   segCount   - Currently published segment count.
        //   windowSize - Lower exclusive bound protecting active-window slots from theft.
        //   selfSlot   - Caller's already-latched slot (never re-latched).
        //
        // Return:
        //   Detached pre-zeroed scratch buffer stolen from an out-of-window slot, or nullptr.
        // -----------------------------------------------------------------------------
        NFA_NOINLINE uint64_t* TryStealOutOfWindowBuffer(uint32_t     segCount,
                                                         uint32_t     windowSize,
                                                         ScratchSlot* selfSlot) noexcept
        {
            uint32_t totalAllocated = TotalSlotsForSegments(segCount);
            if (totalAllocated <= windowSize)
            {
                return nullptr;
            }

            // Scan top-down from highest segment down to windowSize boundary
            for (uint32_t s = segCount; s-- > 0U; )
            {
                uint32_t segBase = (s == 0U) ? 0U : (4U << s);
                uint32_t segLen  = SegmentLength(s);
                if (segBase + segLen <= windowSize)
                {
                    break;
                }

                uint32_t     minLocal = (windowSize > segBase) ? (windowSize - segBase) : 0U;
                ScratchSlot* seg      = segments[s].load(std::memory_order_relaxed);

                for (uint32_t i = segLen; i-- > minLocal; )
                {
                    ScratchSlot& cand = seg[i];
                    if (&cand == selfSlot)
                    {
                        continue;
                    }

                    if (cand.buffer.load(std::memory_order_relaxed) != nullptr &&
                        cand.inUse.load(std::memory_order_relaxed) == 0)
                    {
                        int32_t expected = 0;
                        if (cand.inUse.compare_exchange_strong(expected,
                                                               1,
                                                               std::memory_order_acquire,
                                                               std::memory_order_relaxed))
                        {
                            // Re-verify buffer after latching in case Trim() or another thief cleared it
                            uint64_t* stolen = cand.buffer.load(std::memory_order_relaxed);
                            if (stolen != nullptr)
                            {
                                cand.buffer.store(nullptr, std::memory_order_relaxed);
                                cand.inUse.store(0, std::memory_order_release);
                                return stolen;
                            }

                            cand.inUse.store(0, std::memory_order_release);
                        }
                    }
                }
            }

            return nullptr;
        }

        // -----------------------------------------------------------------------------
        // Inline 1-shot home-slot fast path invoked from WildcardNfa::AcquireScratchBuffer.
        // Eliminates the secondary out-of-line call and probe-loop setup on warm,
        // uncontended slots; returns nullptr to fall back to Acquire().
        //
        // Parameters:
        //   outSlot - Out-pointer receiving the latched ScratchSlot on fast-path hit.
        //
        // Return:
        //   Pre-zeroed scratch buffer if home slot was idle and warm, or nullptr on miss.
        // -----------------------------------------------------------------------------
        NFA_FORCEINLINE uint64_t* TryAcquireFast(ScratchSlot*& NFA_RESTRICT outSlot) noexcept
        {
            const uint32_t threadSeed = GetThreadScratchSlotSeed();
            const uint32_t snap       = state.load(std::memory_order_acquire);
            const uint32_t winLog2    = UnpackWinLog2(snap);
            const uint32_t homeIdx    = threadSeed & ((1U << winLog2) - 1U);
            ScratchSlot&   slot       = SlotAt(homeIdx);

            if (slot.inUse.load(std::memory_order_relaxed) == 0) [[likely]]
            {
                int32_t expected = 0;
                if (slot.inUse.compare_exchange_strong(expected,
                                                       1,
                                                       std::memory_order_acquire,
                                                       std::memory_order_relaxed)) [[likely]]
                {
                    uint64_t* buf = slot.buffer.load(std::memory_order_relaxed);
                    if (buf != nullptr) [[likely]]
                    {
                        outSlot = &slot;
                        return buf;
                    }

                    // First-use or trimmed slot: release latch so cold Acquire() allocates or steals
                    slot.inUse.store(0, std::memory_order_release);
                }
            }

            return nullptr;
        }

        // -----------------------------------------------------------------------------
        // Acquires a pre-zeroed scratch buffer from this pool, growing segments on
        // demand under burst concurrency and falling back to per-call allocation only
        // if all 512 slots are saturated or allocation fails.
        //
        // Parameters:
        //   outSlot - Out-pointer receiving the latched ScratchSlot (or nullptr if an
        //             unpooled fallback allocation was returned and must be freed by caller).
        //
        // Return:
        //   Pre-zeroed scratch buffer on success, or nullptr on OOM.
        // -----------------------------------------------------------------------------
        NFA_NOINLINE uint64_t* Acquire(ScratchSlot*& NFA_RESTRICT outSlot) noexcept
        {
            outSlot = nullptr;

            const size_t   words      = static_cast<size_t>(scratchWords);
            const uint32_t threadSeed = GetThreadScratchSlotSeed();
            const uint32_t snap       = state.load(std::memory_order_acquire);
            uint32_t       segCount   = UnpackSegCount(snap);
            uint32_t       winLog2    = UnpackWinLog2(snap);

            if (segCount == 0U)
            {
                return AllocateScratchMemory(words);
            }

            uint32_t maxLog2 = MaxWindowLog2ForSegments(segCount);
            if (winLog2 < MIN_WINDOW_LOG2)
            {
                winLog2 = MIN_WINDOW_LOG2;
            }
            else if (winLog2 > maxLog2)
            {
                winLog2 = maxLog2;
            }

            // At full 512-slot saturation, probe all 512 slots for large Path C buffers (>= 128 KiB)
            // to maximize reuse before resorting to an unpooled calloc; cap small buffers at 64 probes.
            const bool     isLargeBuffer = ((words * sizeof(uint64_t)) >= SCRATCH_CALLOC_THRESHOLD_BYTES);
            const uint32_t satProbes     = isLargeBuffer ? 512U : 64U;

            // 1. Primary probe within the active window [0 .. (1 << winLog2) - 1]
            uint32_t initialProbes = (winLog2 == MAX_WINDOW_LOG2) ? satProbes : 16U;
            outSlot                = TryAcquireRange(nullptr, 0U, 1U << winLog2, winLog2, threadSeed, initialProbes);

            // 2. Sequentially expand active window (4 -> 8 -> 16 -> ... -> 512) without skipping segments
            uint32_t curLog2 = winLog2;
            while (outSlot == nullptr && curLog2 < MAX_WINDOW_LOG2)
            {
                uint32_t nextLog2 = curLog2 + 1U;
                uint32_t reqSegs  = RequiredSegmentsForLog2(nextLog2);

                if (reqSegs > segCount)
                {
                    segCount = UnpackSegCount(state.load(std::memory_order_acquire));
                    if (reqSegs > segCount)
                    {
                        if (!TryGrowSegment(reqSegs - 1U))
                        {
                            break;
                        }

                        segCount = UnpackSegCount(state.load(std::memory_order_acquire));
                    }
                }

                // Publish expanded active window (monotonic raise; acq_rel preserves release chain)
                uint32_t s = state.load(std::memory_order_relaxed);
                while (UnpackWinLog2(s) < nextLog2)
                {
                    uint32_t curSegs = UnpackSegCount(s);
                    uint32_t clamped = (nextLog2 > MaxWindowLog2ForSegments(curSegs))
                        ? MaxWindowLog2ForSegments(curSegs)
                        : nextLog2;
                    if (UnpackWinLog2(s) >= clamped)
                    {
                        break;
                    }

                    uint32_t desired = PackState(curSegs, clamped);
                    if (state.compare_exchange_weak(s,
                                                    desired,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_relaxed))
                    {
                        break;
                    }
                }

                uint32_t halfProbes = (nextLog2 == MAX_WINDOW_LOG2) ? satProbes : 16U;
                if (curLog2 == MIN_WINDOW_LOG2)
                {
                    // Expand 4 -> 8 directly inside seg0[4..7] with zero heap allocation
                    ScratchSlot* seg0 = segments[0].load(std::memory_order_relaxed);
                    outSlot           = TryAcquireRange(seg0, 4U, 4U, 2U, threadSeed, halfProbes);
                }
                else
                {
                    uint32_t     newSegIdx = curLog2 - 2U;
                    ScratchSlot* newSeg    = segments[newSegIdx].load(std::memory_order_relaxed);
                    outSlot                = TryAcquireRange(newSeg, 0U, SegmentLength(newSegIdx), curLog2, threadSeed, halfProbes);
                }

                curLog2 = nextLog2;
            }

            if (outSlot != nullptr)
            {
                uint64_t* buf = outSlot->buffer.load(std::memory_order_relaxed);
                if (buf == nullptr) [[unlikely]]
                {
                    // Reload live window floor so stealing never touches active-window slots
                    uint32_t liveState   = state.load(std::memory_order_acquire);
                    uint32_t liveSegs    = UnpackSegCount(liveState);
                    uint32_t liveWinLog2 = UnpackWinLog2(liveState);
                    uint32_t floorLog2   = (curLog2 > liveWinLog2) ? curLog2 : liveWinLog2;
                    if (floorLog2 > MAX_WINDOW_LOG2)
                    {
                        floorLog2 = MAX_WINDOW_LOG2;
                    }

                    buf = TryStealOutOfWindowBuffer(liveSegs, 1U << floorLog2, outSlot);

                    if (buf == nullptr)
                    {
                        buf = AllocateScratchMemory(words);
                        if (buf == nullptr)
                        {
                            outSlot->inUse.store(0, std::memory_order_release);
                            outSlot = nullptr;
                            return nullptr;
                        }
                    }

                    outSlot->buffer.store(buf, std::memory_order_relaxed);
                }

                return buf;
            }

            // All 512 slots saturated (or segment growth OOM): fall back to standalone allocation
            return AllocateScratchMemory(words);
        }

        // -----------------------------------------------------------------------------
        // Lock-freely detaches and frees idle scratch buffers outside slot latches
        // (preserving warm idle slots in [0 .. maxRetainedIdleSlots - 1]), then shrinks
        // activeWindowLog2 so subsequent low-concurrency thread churn stays compact.
        //
        // Parameters:
        //   maxRetainedIdleSlots - Number of low-indexed idle slots to keep allocated
        //                          (clamped to 512; pass 0 to shed all idle buffers).
        // -----------------------------------------------------------------------------
        NFA_NOINLINE void Trim(uint32_t maxRetainedIdleSlots) noexcept
        {
            if (maxRetainedIdleSlots > 512U)
            {
                maxRetainedIdleSlots = 512U;
            }

            uint32_t s         = state.load(std::memory_order_acquire);
            uint32_t segCount  = UnpackSegCount(s);
            size_t   words     = static_cast<size_t>(scratchWords);
            uint32_t busyCount = 0U;
            uint32_t flatIdx   = 0U;

            for (uint32_t segIdx = 0; segIdx < segCount; segIdx++)
            {
                ScratchSlot* seg    = segments[segIdx].load(std::memory_order_relaxed);
                uint32_t     segLen = SegmentLength(segIdx);

                for (uint32_t i = 0; i < segLen; i++, flatIdx++)
                {
                    ScratchSlot& slot = seg[i];
                    if (slot.inUse.load(std::memory_order_relaxed) != 0)
                    {
                        busyCount++;
                        continue;
                    }

                    // Preserve warm idle buffers in [0 .. maxRetainedIdleSlots - 1] and
                    // skip empty slots without issuing atomic RMW / RFO invalidations.
                    if (flatIdx < maxRetainedIdleSlots ||
                        slot.buffer.load(std::memory_order_relaxed) == nullptr)
                    {
                        continue;
                    }

                    int32_t expected = 0;
                    if (slot.inUse.compare_exchange_strong(expected,
                                                           1,
                                                           std::memory_order_acquire,
                                                           std::memory_order_relaxed))
                    {
                        // Detach buffer and release slot latch BEFORE calling FreeScratchMemory
                        // so allocator locks / syscalls never stall concurrent readers.
                        uint64_t* bufferToFree = slot.buffer.load(std::memory_order_relaxed);
                        slot.buffer.store(nullptr, std::memory_order_relaxed);
                        slot.inUse.store(0, std::memory_order_release);

                        if (bufferToFree != nullptr)
                        {
                            FreeScratchMemory(bufferToFree, words);
                        }
                    }
                    else
                    {
                        busyCount++;
                    }
                }
            }

            // Compute smallest power-of-two window covering live concurrency and retained slots
            uint32_t neededSlots = (busyCount > maxRetainedIdleSlots) ? busyCount : maxRetainedIdleSlots;
            uint32_t targetLog2  = (neededSlots <= 4U)
                ? MIN_WINDOW_LOG2
                : static_cast<uint32_t>(std::bit_width(neededSlots - 1U));
            if (targetLog2 > MAX_WINDOW_LOG2)
            {
                targetLog2 = MAX_WINDOW_LOG2;
            }

            // Monotonically shrink winLog2 without freeing segment arrays (zero ABA / hazard pointers)
            s = state.load(std::memory_order_relaxed);
            while (UnpackWinLog2(s) > targetLog2)
            {
                uint32_t curSegs = UnpackSegCount(s);
                uint32_t clamped = (targetLog2 > MaxWindowLog2ForSegments(curSegs))
                    ? MaxWindowLog2ForSegments(curSegs)
                    : targetLog2;
                if (UnpackWinLog2(s) <= clamped)
                {
                    break;
                }

                uint32_t desired = PackState(curSegs, clamped);
                if (state.compare_exchange_weak(s,
                                                desired,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed))
                {
                    break;
                }
            }
        }
    };

    static_assert(sizeof(ScratchPool) == CACHE_LINE_SIZE,
                  "ScratchPool must pack into a single cache line.");

    static_assert(std::is_trivially_destructible_v<ScratchPool>,
                  "ScratchPool must remain trivially destructible.");

    static_assert(std::atomic<ScratchPool*>::is_always_lock_free,
                  "WildcardNfa requires lock-free std::atomic<ScratchPool*>.");

#if !defined(_WIN32)
    // ---------------------------------------------------------------------------------
    // Minimal Latin-1 Supplement uppercase fallback used only on stripped POSIX
    // containers where no UTF-8 locale is installed.
    //
    // Parameters:
    //   code - BMP code point (0x0000..0xFFFF).
    //
    // Return:
    //   Uppercase Latin-1 mapping if applicable, or code unchanged.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint16_t UpcaseLatin1Fallback(uint16_t code) noexcept
    {
        // U+00E0..U+00F6 and U+00F8..U+00FE skip U+00F7
        if ((code >= 0x00E0U && code <= 0x00F6U) ||
            (code >= 0x00F8U && code <= 0x00FEU))
        {
            return static_cast<uint16_t>(code - 0x20U);
        }

        // U+00FF -> U+0178
        if (code == 0x00FFU)
        {
            return 0x0178U;
        }

        // U+00B5 (MICRO SIGN) -> U+039C (GREEK CAPITAL LETTER MU)
        if (code == 0x00B5U)
        {
            return 0x039CU;
        }

        return code;
    }
#endif

#if !defined(_WIN32) && (defined(__APPLE__) || defined(__linux__) || defined(__unix__))
    // ---------------------------------------------------------------------------------
    // Validates that a candidate POSIX CTYPE locale performs locale-independent
    // Unicode case-folding (rejecting "C"/"POSIX" locales that leave non-ASCII unmapped
    // as well as Turkic locales such as tr_TR.UTF-8 that map 'i' -> U+0130).
    //
    // Parameters:
    //   locale - Candidate POSIX locale_t handle (may be nullptr).
    //
    // Return:
    //   True if locale maps U+00E9 (e-acute)->U+00C9 (E-acute) and 'i'->'I', false otherwise.
    // ---------------------------------------------------------------------------------
    inline bool IsValidInvariantUtf8Locale(locale_t locale) noexcept
    {
        if (locale == nullptr)
        {
            return false;
        }

        return (towupper_l(static_cast<wint_t>(0x00E9U), locale) == static_cast<wint_t>(0x00C9U)) &&
               (towupper_l(static_cast<wint_t>('i'), locale)     == static_cast<wint_t>('I'));
    }

    // ---------------------------------------------------------------------------------
    // Creates a process-locale-independent POSIX UTF-8 CTYPE locale handle.
    // Returns nullptr if no valid invariant UTF-8 locale is installed so callers fall
    // back to UpcaseLatin1Fallback.
    //
    // Return:
    //   Valid invariant UTF-8 locale_t handle, or nullptr if unavailable on the host.
    // ---------------------------------------------------------------------------------
    inline locale_t CreateUtf8Locale() noexcept
    {
        auto tryLocale = [](const char* name) noexcept -> locale_t
        {
            locale_t candidate = newlocale(LC_CTYPE_MASK, name, nullptr);
            if (IsValidInvariantUtf8Locale(candidate))
            {
                return candidate;
            }

            if (candidate != nullptr)
            {
                freelocale(candidate);
            }

            return nullptr;
        };

    #if defined(__APPLE__)
        // macOS ships the dedicated "UTF-8" CTYPE locale unconditionally
        return tryLocale("UTF-8");
    #else
        // Prefer POSIX/glibc/musl locale-independent "C.UTF-8" on Linux, falling back
        // to en_US.UTF-8 and finally the environment's default locale if invariant.
        locale_t locale = tryLocale("C.UTF-8");
        if (locale == nullptr)
        {
            locale = tryLocale("en_US.UTF-8");
        }

        if (locale == nullptr)
        {
            locale = tryLocale("");
        }

        return locale;
    #endif
    }

    // ---------------------------------------------------------------------------------
    // Returns an immortal process-lifetime POSIX UTF-8 CTYPE locale handle (reclaimed
    // by the OS at exit) so static destructors or background threads never observe a
    // freed locale_t during teardown.
    //
    // Return:
    //   Cached process-lifetime invariant UTF-8 locale_t, or nullptr if none exists.
    // ---------------------------------------------------------------------------------
    inline locale_t GetInvariantUtf8Locale() noexcept
    {
        static const locale_t utf8Locale = CreateUtf8Locale();
        return utf8Locale;
    }
#endif

    // ---------------------------------------------------------------------------------
    // Unified single-code-point OS uppercase fallback for both BMP (<= 0xFFFF) and
    // supplementary-plane scalars (0x10000..0x10FFFF). Used to handle batch mismatches,
    // PlaneUpcaseTrie overflow sentinels, and Planes 2..16 (>= U+20000). Guarantees BMP
    // inputs always return <= 0xFFFF (retaining only 1:1 mappings).
    //
    // Parameters:
    //   codePoint - Unicode scalar value (0..0x10FFFF; out-of-range values pass through).
    //
    // Return:
    //   1:1 uppercase mapped scalar value, or codePoint unchanged if no 1:1 fold exists.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE inline uint32_t UpcaseCodePointOsFallback(uint32_t codePoint) noexcept
    {
        if (codePoint > 0x10FFFFU)
        {
            return codePoint;
        }

#if defined(_WIN32)
        // Encode BMP as 1 WCHAR or supplementary-plane scalar as a UTF-16 surrogate pair
        // for LCMapStringEx, then decode the mapped result back to UTF-32.
        WCHAR src[2];
        WCHAR dst[2];
        int   srcLen = 1;

        if (codePoint <= 0xFFFFU)
        {
            src[0] = static_cast<WCHAR>(codePoint);
        }
        else
        {
            uint32_t adjusted = codePoint - 0x10000U;
            src[0]            = static_cast<WCHAR>(0xD800U + (adjusted >> 10));
            src[1]            = static_cast<WCHAR>(0xDC00U + (adjusted & 0x3FFU));
            srcLen            = 2;
        }

        int mapped = LCMapStringEx(LOCALE_NAME_INVARIANT,
                                   LCMAP_UPPERCASE,
                                   src,
                                   srcLen,
                                   dst,
                                   2,
                                   nullptr,
                                   nullptr,
                                   0);

        // Retain 1-unit non-surrogate BMP mappings (rejects 1->2 expansions for BMP inputs)
        if (mapped == 1 && (dst[0] < 0xD800U || dst[0] > 0xDFFFU))
        {
            return static_cast<uint32_t>(dst[0]);
        }

        // Retain valid 2-unit surrogate-pair mappings for supplementary-plane inputs
        if (mapped == 2 &&
            srcLen == 2 &&
            dst[0] >= 0xD800U && dst[0] <= 0xDBFFU &&
            dst[1] >= 0xDC00U && dst[1] <= 0xDFFFU)
        {
            return 0x10000U +
                   ((static_cast<uint32_t>(dst[0] - 0xD800U) << 10) |
                    static_cast<uint32_t>(dst[1] - 0xDC00U));
        }

        return codePoint;
#else
    #if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
        locale_t locale = GetInvariantUtf8Locale();
        if (locale != nullptr)
        {
            wint_t   mapped = towupper_l(static_cast<wint_t>(codePoint), locale);
            uint32_t limit  = (codePoint <= 0xFFFFU) ? 0xFFFFU : 0x10FFFFU;
            if (mapped != WEOF && static_cast<uint32_t>(mapped) <= limit)
            {
                return static_cast<uint32_t>(mapped);
            }

            return codePoint;
        }
    #endif
        return (codePoint <= 0xFFFFU)
            ? static_cast<uint32_t>(UpcaseLatin1Fallback(static_cast<uint16_t>(codePoint)))
            : codePoint;
#endif
    }

    // ---------------------------------------------------------------------------------
    // Lazily initialized runtime two-stage uppercase delta trie covering one 65,536-
    // code-point Unicode plane (Plane 0 BMP or Plane 1 SMP).
    // Never initialized or faulted into physical memory unless a character in its plane
    // is actually encountered. Replaces a 128 KB flat BMP table and per-character OS
    // calls with a compact two-stage trie (~12 KB active BMP RAM, ~10 KB active Plane 1
    // RAM) using unsigned modular deltas (exact for all intra-plane mappings, including
    // distant BMP deltas such as U+019B -> U+A7AD) and an all-zero Block 0 for strictly
    // branchless O(1) lookup. Untouched reserve blocks remain demand-zero BSS pages.
    // Trivially destructible so it has zero static-teardown hazards.
    // ---------------------------------------------------------------------------------
    template <uint32_t PlaneBase, typename DeltaT, uint32_t MaxActiveBlocks>
    struct PlaneUpcaseTrie
    {
        static constexpr uint32_t BLOCK_SIZE        = 256;               // Code points per L2 delta block
        static constexpr uint32_t NUM_BLOCKS        = 256;               // L1 index entries covering 65,536 code points (65,536 / 256)
        static constexpr uint8_t  OVERFLOW_SENTINEL = 0xFFU;             // L1 sentinel delegating to UpcaseCodePointOsFallback if MaxActiveBlocks fills
        static constexpr bool     IS_BMP            = (PlaneBase == 0U); // True for Plane 0 (BMP), false for Plane 1 (SMP)

        static_assert(MaxActiveBlocks < OVERFLOW_SENTINEL,
                      "MaxActiveBlocks must remain strictly less than OVERFLOW_SENTINEL.");

        uint8_t l1[NUM_BLOCKS];                  // 256 bytes (4 cache lines): maps high 8 bits -> L2 block index (0 = identity)
        DeltaT  l2[MaxActiveBlocks][BLOCK_SIZE]; // Modular unsigned deltas; Block 0 is all zeroes (identity)

        PlaneUpcaseTrie() noexcept
        {
            std::memset(l1, 0, sizeof(l1));
            std::memset(l2[0], 0, sizeof(l2[0])); // Block 0 = identity (delta 0)

            uint32_t blockCount = NUM_BLOCKS;

#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
            locale_t locale = GetInvariantUtf8Locale();
            if (locale == nullptr)
            {
                // UpcaseLatin1Fallback only maps code points in Block 0 (0x0000..0x00FF);
                // SMP has no locale-free fallback, so skip all blocks when !IS_BMP.
                blockCount = IS_BMP ? 1U : 0U;
            }
#elif !defined(_WIN32)
            // UpcaseLatin1Fallback only maps code points in Block 0 (0x0000..0x00FF);
            // SMP has no locale-free fallback, so skip all blocks when !IS_BMP.
            blockCount = IS_BMP ? 1U : 0U;
#endif

            uint32_t nextBlock = 1;
            uint32_t mappedBlock[BLOCK_SIZE];
            DeltaT   deltas[BLOCK_SIZE];

            for (uint32_t blockIdx = 0; blockIdx < blockCount; blockIdx++)
            {
                uint32_t base  = PlaneBase + (blockIdx * BLOCK_SIZE);
                uint32_t start = 0;

                if constexpr (IS_BMP)
                {
                    // Preserve UTF-16 surrogates (0xD800..0xDFFF) as identity mappings (Block 0)
                    if (base >= 0xD800U && base < 0xE000U)
                    {
                        continue;
                    }

                    // Populate ASCII range (0x0000..0x007F) deterministically so trie lookups
                    // always agree with SWAR/SIMD ASCII upcasing and WordSwarFilter::asciiMatchMask.
                    if (blockIdx == 0)
                    {
                        for (uint32_t i = 0; i < 0x80U; i++)
                        {
                            uint32_t isLower = static_cast<uint32_t>(i >= 'a' && i <= 'z');
                            mappedBlock[i]   = i - (isLower << 5);
                        }

                        start = 0x80U;
                    }
                }

#if defined(_WIN32)
                // Populate plane blocks in 256-code-point batches using Windows invariant
                // file-system casing (LCMapStringEx without linguistic expansion).
                constexpr uint32_t UNITS_PER_CP = IS_BMP ? 1U : 2U;
                uint32_t           count        = BLOCK_SIZE - start;
                uint32_t           unitCount    = count * UNITS_PER_CP;
                WCHAR              src[BLOCK_SIZE * UNITS_PER_CP];
                WCHAR              dst[BLOCK_SIZE * UNITS_PER_CP];

                for (uint32_t i = 0; i < count; i++)
                {
                    uint32_t cp = base + start + i;
                    if constexpr (IS_BMP)
                    {
                        src[i] = static_cast<WCHAR>(cp);
                    }
                    else
                    {
                        uint32_t adjusted = cp - 0x10000U;
                        src[i * 2]        = static_cast<WCHAR>(0xD800U + (adjusted >> 10));
                        src[i * 2 + 1]    = static_cast<WCHAR>(0xDC00U + (adjusted & 0x3FFU));
                    }
                }

                int  mappedLen = LCMapStringEx(LOCALE_NAME_INVARIANT,
                                               LCMAP_UPPERCASE,
                                               src,
                                               static_cast<int>(unitCount),
                                               dst,
                                               static_cast<int>(unitCount),
                                               nullptr,
                                               nullptr,
                                               0);
                bool batchOk   = (mappedLen == static_cast<int>(unitCount));

                if (batchOk)
                {
                    for (uint32_t i = 0; i < count; i++)
                    {
                        if constexpr (IS_BMP)
                        {
                            mappedBlock[start + i] = static_cast<uint32_t>(dst[i]);
                        }
                        else
                        {
                            WCHAR hi = dst[i * 2];
                            WCHAR lo = dst[i * 2 + 1];
                            if (hi >= 0xD800U && hi <= 0xDBFFU &&
                                lo >= 0xDC00U && lo <= 0xDFFFU)
                            {
                                mappedBlock[start + i] = 0x10000U +
                                                         ((static_cast<uint32_t>(hi - 0xD800U) << 10) |
                                                          static_cast<uint32_t>(lo - 0xDC00U));
                            }
                            else
                            {
                                batchOk = false;
                                break;
                            }
                        }
                    }
                }

                // Fallback if any NLS version expands or narrows a code point within the batch:
                // map each code point individually, retaining only 1:1 mappings.
                if (!batchOk)
                {
                    for (uint32_t i = start; i < BLOCK_SIZE; i++)
                    {
                        mappedBlock[i] = UpcaseCodePointOsFallback(base + i);
                    }
                }
#elif defined(__APPLE__) || defined(__linux__) || defined(__unix__)
                if constexpr (IS_BMP)
                {
                    if (locale != nullptr)
                    {
                        for (uint32_t i = start; i < BLOCK_SIZE; i++)
                        {
                            uint32_t cp     = base + i;
                            wint_t   mapped = towupper_l(static_cast<wint_t>(cp), locale);
                            // Guard against WEOF or non-BMP mappings so 16-bit BMP trie stays exact
                            mappedBlock[i]  = (mapped != WEOF && static_cast<uint32_t>(mapped) <= 0xFFFFU)
                                ? static_cast<uint32_t>(mapped)
                                : cp;
                        }
                    }
                    else
                    {
                        for (uint32_t i = start; i < BLOCK_SIZE; i++)
                        {
                            mappedBlock[i] = UpcaseLatin1Fallback(static_cast<uint16_t>(base + i));
                        }
                    }
                }
                else
                {
                    // Precondition: locale != nullptr whenever blockCount > 0 and !IS_BMP
                    for (uint32_t i = start; i < BLOCK_SIZE; i++)
                    {
                        uint32_t cp     = base + i;
                        wint_t   mapped = towupper_l(static_cast<wint_t>(cp), locale);
                        mappedBlock[i]  = (mapped != WEOF) ? static_cast<uint32_t>(mapped) : cp;
                    }
                }
#else
                for (uint32_t i = start; i < BLOCK_SIZE; i++)
                {
                    if constexpr (IS_BMP)
                    {
                        mappedBlock[i] = UpcaseLatin1Fallback(static_cast<uint16_t>(base + i));
                    }
                    else
                    {
                        mappedBlock[i] = base + i;
                    }
                }
#endif

                // Compute unsigned modular deltas; blocks with zero casing stay pointed at identity Block 0
                bool hasCasing = false;
                for (uint32_t i = 0; i < BLOCK_SIZE; i++)
                {
                    DeltaT delta = static_cast<DeltaT>(mappedBlock[i] - (base + i));
                    deltas[i]    = delta;
                    if (delta != 0)
                    {
                        hasCasing = true;
                    }
                }

                if (hasCasing)
                {
                    if (nextBlock < MaxActiveBlocks) [[likely]]
                    {
                        std::memcpy(l2[nextBlock], deltas, sizeof(deltas));
                        l1[blockIdx] = static_cast<uint8_t>(nextBlock++);
                    }
                    else
                    {
                        // Future Unicode expansion exceeding MaxActiveBlocks falls back to OS per lookup
                        l1[blockIdx] = OVERFLOW_SENTINEL;
                    }
                }
            }
        }

        // -----------------------------------------------------------------------------
        // Performs an O(1) two-stage uppercase delta lookup for codePoint.
        // Precondition: codePoint is in [PlaneBase, PlaneBase + 0xFFFF].
        //
        // Parameters:
        //   codePoint - Code point within this trie's 65,536-entry plane.
        //
        // Return:
        //   Uppercase mapped code point within the same plane.
        // -----------------------------------------------------------------------------
        NFA_FORCEINLINE DeltaT Lookup(DeltaT codePoint) const noexcept
        {
            uint32_t rel     = static_cast<uint32_t>(codePoint) - PlaneBase;
            uint8_t  blockId = l1[rel >> 8];
            if (blockId != OVERFLOW_SENTINEL) [[likely]]
            {
                return static_cast<DeltaT>(codePoint + l2[blockId][rel & 0xFFU]);
            }

            return static_cast<DeltaT>(UpcaseCodePointOsFallback(static_cast<uint32_t>(codePoint)));
        }
    };

    using BmpUpcaseTrie = PlaneUpcaseTrie<0x0000U,  uint16_t, 64>; // Plane 0 BMP (~12 KB active RAM)
    using SmpUpcaseTrie = PlaneUpcaseTrie<0x10000U, uint32_t, 32>; // Plane 1 SMP / Emoji (~10 KB active RAM)

    // ---------------------------------------------------------------------------------
    // Returns the process-wide lazily initialized runtime BMP uppercase delta trie.
    // Thread-safe per C++11/20 magic statics; never faulted for pure-ASCII workloads.
    // ---------------------------------------------------------------------------------
    inline const BmpUpcaseTrie& GetBmpUpcaseTrie() noexcept
    {
        static const BmpUpcaseTrie trie;
        return trie;
    }

    // ---------------------------------------------------------------------------------
    // Returns the process-wide lazily initialized Plane 1 (SMP) uppercase delta trie.
    // Thread-safe per C++11/20 magic statics; never faulted unless >= U+10000 is seen.
    // ---------------------------------------------------------------------------------
    inline const SmpUpcaseTrie& GetSmpUpcaseTrie() noexcept
    {
        static const SmpUpcaseTrie trie;
        return trie;
    }

    // ---------------------------------------------------------------------------------
    // Native 16-bit BMP uppercase lookup (uint16_t -> uint16_t).
    // Marked noinline to keep guard checks and trie addressing off the ASCII hot path.
    //
    // Parameters:
    //   code - 16-bit BMP code unit (0x0000..0xFFFF).
    //
    // Return:
    //   1:1 invariant uppercase BMP code unit.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE inline uint16_t UpcaseBmpChar(uint16_t code) noexcept
    {
        return GetBmpUpcaseTrie().Lookup(code);
    }

    // ---------------------------------------------------------------------------------
    // Maps a supplementary-plane Unicode scalar value (U+10000..U+10FFFF) to its 1:1
    // uppercase equivalent. Referenced only by 32-bit, UTF-16, and UTF-8 instantiations.
    // Fast-paths Plane 1 (U+10000..U+1FFFF, covering Emoji and supplementary cased
    // scripts) via SmpUpcaseTrie and delegates Planes 2..16 (>= U+20000) to OS fallback.
    //
    // Parameters:
    //   codePoint - Supplementary Unicode scalar value (>= 0x10000) or private sentinel.
    //
    // Return:
    //   1:1 uppercase mapped scalar value (sentinels > 0x10FFFF pass through untouched).
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE inline uint32_t UpcaseSupplementaryCodePoint(uint32_t codePoint) noexcept
    {
        if (codePoint > 0x10FFFFU) [[unlikely]]
        {
            return codePoint;
        }

        if (codePoint <= 0x1FFFFU) [[likely]]
        {
            return GetSmpUpcaseTrie().Lookup(codePoint);
        }

        return UpcaseCodePointOsFallback(codePoint);
    }

    // ---------------------------------------------------------------------------------
    // Maps a non-ASCII 32-bit Unicode scalar value (>= 0x80) to its uppercase form.
    // Fast-paths all BMP code points (<= 0xFFFF) via the O(1) BMP delta trie.
    //
    // Parameters:
    //   codePoint - 32-bit Unicode scalar value (or private sentinel > 0x10FFFF).
    //
    // Return:
    //   1:1 invariant uppercase Unicode scalar value.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE inline uint32_t UpcaseCodePoint32(uint32_t codePoint) noexcept
    {
        if (codePoint <= 0xFFFFU) [[likely]]
        {
            return static_cast<uint32_t>(GetBmpUpcaseTrie().Lookup(static_cast<uint16_t>(codePoint)));
        }

        return UpcaseSupplementaryCodePoint(codePoint);
    }

    // ---------------------------------------------------------------------------------
    // Shared inline Unicode case-folding core used by both NfaUnicodeCaseFoldPolicy
    // (16/32-bit code units and UTF-16 decoded code points) and NfaUtf8CaseFoldPolicy
    // (UTF-8 decoded code points). Performs branchless zero-load folding on ASCII
    // (<= 0x7F) including Turkish dotted 'i' -> '?' (U+0130), and delegates non-ASCII
    // scalars to the runtime delta tries.
    //
    // Parameters:
    //   code - Unsigned code unit or decoded Unicode scalar value.
    //
    // Return:
    //   Normalized uppercase code point under standard or Turkish folding rules.
    // ---------------------------------------------------------------------------------
    template <bool IsTurkish, bool Is16Bit = false>
    NFA_FORCEINLINE uint32_t FoldUnicodeScalar(uint32_t code) noexcept
    {
        if (code <= 0x7FU) [[likely]]
        {
            uint32_t isLower = static_cast<uint32_t>(code >= 'a' && code <= 'z');
            uint32_t folded  = code - (isLower << 5);

            if constexpr (IsTurkish)
            {                
                folded = (code == static_cast<uint32_t>('i')) ? 0x0130U : folded;
            }

            return folded;
        }

        if constexpr (IsTurkish)
        {
            // Explicit dotless U+0131 -> 'I' guarantees identical Turkish semantics on
            // Windows (where LCMapStringEx invariant casing leaves U+0131 unmapped) and POSIX.
            if (code == 0x0131U) [[unlikely]]
            {
                return static_cast<uint32_t>('I');
            }
        }

        if constexpr (Is16Bit)
        {
            return static_cast<uint32_t>(UpcaseBmpChar(static_cast<uint16_t>(code)));
        }
        else
        {
            return UpcaseCodePoint32(code);
        }
    }

    // ---------------------------------------------------------------------------------
    // Value-returned decoded Unicode code point (or lossless sentinel) and consumed
    // code-unit count (1..4 in UTF-8, 1..2 in UTF-16). Fits in a single 64-bit return
    // register (RAX on x64, X0 on ARM64), eliminating &offset stack escapes in hot VM loops.
    // ---------------------------------------------------------------------------------
    struct DecodedCodePoint
    {
        uint32_t cp;    // Decoded Unicode scalar value (0..0x10FFFF) or lossless private sentinel
        uint32_t units; // Number of input code units consumed (1..4 UTF-8, 1..2 UTF-16)
    };

    static_assert(sizeof(DecodedCodePoint) == 8 && std::is_trivially_copyable_v<DecodedCodePoint>,
                  "DecodedCodePoint must remain an 8-byte trivially copyable register-returned pair.");

    // ---------------------------------------------------------------------------------
    // Extracts the leading 1..2 UTF-8 bytes of a valid Unicode scalar value (0..0x10FFFF).
    // Precondition: codePoint <= 0x10FFFFU (never pass malformed sentinels > 0x10FFFFU).
    // Sets outB0 to the UTF-8 lead byte (0x00..0x7F or 0xC2..0xF4), sets outB1 to the
    // 2nd UTF-8 byte for multi-byte scalars (0x80..0xBF), and returns true iff multi-byte.
    //
    // Parameters:
    //   codePoint - Valid Unicode scalar value (0..0x10FFFF).
    //   outB0     - Out-byte receiving the first (leading) UTF-8 byte.
    //   outB1     - Out-byte receiving the second UTF-8 byte (0 for 1-byte ASCII).
    //
    // Return:
    //   True if codePoint encodes to 2..4 UTF-8 bytes, false for 1-byte ASCII (< 0x80).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool GetUtf8LeadBytes(uint32_t              codePoint,
                                          uint8_t& NFA_RESTRICT outB0,
                                          uint8_t& NFA_RESTRICT outB1) noexcept
    {
        if (codePoint < 0x80U)
        {
            outB0 = static_cast<uint8_t>(codePoint);
            outB1 = 0U;
            return false;
        }

        // 2-byte UTF-8: 110xxxxx 10xxxxxx (U+0080..U+07FF)
        if (codePoint <= 0x7FFU)
        {
            outB0 = static_cast<uint8_t>(0xC0U | (codePoint >> 6));
            outB1 = static_cast<uint8_t>(0x80U | (codePoint & 0x3FU));
            return true;
        }

        // 3-byte UTF-8: 1110xxxx 10xxxxxx 10xxxxxx (U+0800..U+FFFF)
        if (codePoint <= 0xFFFFU)
        {
            outB0 = static_cast<uint8_t>(0xE0U | (codePoint >> 12));
            outB1 = static_cast<uint8_t>(0x80U | ((codePoint >> 6) & 0x3FU));
            return true;
        }

        // 4-byte UTF-8: 11110xxx 10xxxxxx 10xxxxxx 10xxxxxx (U+10000..U+10FFFF)
        outB0 = static_cast<uint8_t>(0xF0U | (codePoint >> 18));
        outB1 = static_cast<uint8_t>(0x80U | ((codePoint >> 12) & 0x3FU));
        return true;
    }

    // ---------------------------------------------------------------------------------
    // Shared inline RFC 3629 non-ASCII UTF-8 decoder core (rejecting overlong encodings,
    // UTF-16 surrogates, out-of-range scalars > U+10FFFF, and truncated sequences).
    // Precondition: offset < length and data[offset] >= 0x80.
    //
    // Parameters:
    //   text   - Input UTF-8 byte buffer.
    //   length - Total length of text in bytes.
    //   offset - Index of the leading non-ASCII byte (>= 0x80).
    //
    // Return:
    //   { scalarValue, 2..4 } on a valid RFC 3629 sequence, or { lossless sentinel
    //   (INVALID_UTF8_SENTINEL_BASE | leadByte), 1 } on malformed input.
    // ---------------------------------------------------------------------------------
    template <typename CharT>
        requires (sizeof(CharT) == 1)
    NFA_FORCEINLINE DecodedCodePoint DecodeUtf8NonAsciiCore(const CharT* NFA_RESTRICT text,
                                                            size_t                    length,
                                                            size_t                    offset) noexcept
    {
        uint8_t b0 = static_cast<uint8_t>(text[offset]);

        // 2-byte sequence: C2..DF 80..BF (U+0080..U+07FF; C0/C1 are always overlong)
        if (b0 >= 0xC2U && b0 <= 0xDFU)
        {
            if (offset + 1 < length)
            {
                uint8_t b1 = static_cast<uint8_t>(text[offset + 1]);
                if ((b1 & 0xC0U) == 0x80U)
                {
                    return { (static_cast<uint32_t>(b0 & 0x1FU) << 6) |
                             static_cast<uint32_t>(b1 & 0x3FU),
                             2U };
                }
            }
        }
        // 3-byte sequence: E0..EF 80..BF 80..BF (U+0800..U+D7FF, U+E000..U+FFFF)
        else if (b0 >= 0xE0U && b0 <= 0xEFU)
        {
            if (offset + 2 < length)
            {
                uint8_t b1 = static_cast<uint8_t>(text[offset + 1]);
                uint8_t b2 = static_cast<uint8_t>(text[offset + 2]);
                if ((b1 & 0xC0U) == 0x80U &&
                    (b2 & 0xC0U) == 0x80U &&
                    (b0 != 0xE0U || b1 >= 0xA0U) && // Reject overlong (< U+0800)
                    (b0 != 0xEDU || b1 <= 0x9FU))   // Reject UTF-16 surrogates (U+D800..U+DFFF)
                {
                    return { (static_cast<uint32_t>(b0 & 0x0FU) << 12) |
                             (static_cast<uint32_t>(b1 & 0x3FU) << 6)  |
                             static_cast<uint32_t>(b2 & 0x3FU),
                             3U };
                }
            }
        }
        // 4-byte sequence: F0..F4 80..BF 80..BF 80..BF (U+10000..U+10FFFF)
        else if (b0 >= 0xF0U && b0 <= 0xF4U)
        {
            if (offset + 3 < length)
            {
                uint8_t b1 = static_cast<uint8_t>(text[offset + 1]);
                uint8_t b2 = static_cast<uint8_t>(text[offset + 2]);
                uint8_t b3 = static_cast<uint8_t>(text[offset + 3]);
                if ((b1 & 0xC0U) == 0x80U &&
                    (b2 & 0xC0U) == 0x80U &&
                    (b3 & 0xC0U) == 0x80U &&
                    (b0 != 0xF0U || b1 >= 0x90U) && // Reject overlong (< U+10000)
                    (b0 != 0xF4U || b1 <= 0x8FU))   // Reject out-of-range (> U+10FFFF)
                {
                    return { (static_cast<uint32_t>(b0 & 0x07U) << 18) |
                             (static_cast<uint32_t>(b1 & 0x3FU) << 12) |
                             (static_cast<uint32_t>(b2 & 0x3FU) << 6)  |
                             static_cast<uint32_t>(b3 & 0x3FU),
                             4U };
                }
            }
        }

        // Malformed UTF-8 byte: advance by 1 byte and emit lossless private sentinel
        return { INVALID_UTF8_SENTINEL_BASE | static_cast<uint32_t>(b0), 1U };
    }

    // ---------------------------------------------------------------------------------
    // Out-of-line non-ASCII UTF-8 decoder keeping multi-byte decode logic out of the
    // ASCII hot loop.
    //
    // Parameters:
    //   text   - Input UTF-8 byte buffer.
    //   length - Total length of text in bytes.
    //   offset - Index of the leading non-ASCII byte (>= 0x80).
    //
    // Return:
    //   DecodedCodePoint containing scalar/sentinel and consumed byte count (1..4).
    // ---------------------------------------------------------------------------------
    template <typename CharT>
        requires (sizeof(CharT) == 1)
    NFA_NOINLINE inline DecodedCodePoint DecodeUtf8NonAscii(const CharT* NFA_RESTRICT text,
                                                            size_t                    length,
                                                            size_t                    offset) noexcept
    {
        return DecodeUtf8NonAsciiCore(text, length, offset);
    }

    // ---------------------------------------------------------------------------------
    // Fused non-ASCII UTF-8 decoder + built-in 1:1 Unicode uppercase folder for
    // NfaUtf8CaseFoldPolicy<CharT, IsTurkish>. Eliminates two back-to-back NFA_NOINLINE
    // calls (DecodeUtf8NonAscii -> UpcaseCodePoint32) per non-ASCII code point in
    // ReadNextNormalizedSymbol(). Valid 2/3-byte BMP scalars dispatch directly to
    // BmpUpcaseTrie, 4-byte supplementary scalars dispatch directly to
    // UpcaseSupplementaryCodePoint, and malformed bytes return lossless sentinels
    // untouched without consulting casing tables.
    //
    // Parameters:
    //   text   - Input UTF-8 byte buffer.
    //   length - Total length of text in bytes.
    //   offset - Index of the leading non-ASCII byte (>= 0x80).
    //
    // Return:
    //   DecodedCodePoint containing the folded scalar (or untouched sentinel) and byte
    //   count.
    // ---------------------------------------------------------------------------------
    template <bool IsTurkish, typename CharT>
        requires (sizeof(CharT) == 1)
    NFA_NOINLINE inline DecodedCodePoint DecodeAndFoldUtf8NonAscii(const CharT* NFA_RESTRICT text,
                                                                   size_t                    length,
                                                                   size_t                    offset) noexcept
    {
        DecodedCodePoint dec = DecodeUtf8NonAsciiCore(text, length, offset);

        // Valid 2-byte / 3-byte sequences are strictly BMP (0x0080..0xFFFF);
        // 4-byte sequences are strictly supplementary (0x10000..0x10FFFF);
        // 1-byte returns are malformed-byte sentinels (> 0x10FFFF) left untouched.
        if (dec.units == 2U || dec.units == 3U) [[likely]]
        {
            if constexpr (IsTurkish)
            {
                if (dec.cp == 0x0131U) [[unlikely]]
                {
                    dec.cp = static_cast<uint32_t>('I');
                    return dec;
                }
            }

            dec.cp = static_cast<uint32_t>(GetBmpUpcaseTrie().Lookup(static_cast<uint16_t>(dec.cp)));
        }
        else if (dec.units == 4U)
        {
            dec.cp = UpcaseSupplementaryCodePoint(dec.cp);
        }

        return dec;
    }

    // ---------------------------------------------------------------------------------
    // Counts the exact number of decoded UTF-8 code points (plus invalid-byte sentinels)
    // in a UTF-8 buffer for exact-sized pattern arena allocation during AddPattern().
    //
    // Parameters:
    //   text   - Input UTF-8 byte buffer.
    //   length - Total length of text in bytes.
    //
    // Return:
    //   Exact number of decoded CodePointT elements produced by streaming text.
    // ---------------------------------------------------------------------------------
    template <typename CharT>
        requires (sizeof(CharT) == 1)
    inline size_t CountUtf8CodePoints(const CharT* NFA_RESTRICT text,
                                      size_t                    length) noexcept
    {
        size_t count  = 0;
        size_t offset = 0;

        while (offset < length)
        {
            if (static_cast<uint8_t>(text[offset]) < 0x80U) [[likely]]
            {
                offset++;
            }
            else [[unlikely]]
            {
                offset += DecodeUtf8NonAscii(text, length, offset).units;
            }

            count++;
        }

        return count;
    }

    // ---------------------------------------------------------------------------------
    // Decodes a UTF-16 surrogate unit at text[offset] (precondition: offset < length
    // and text[offset] is in 0xD800..0xDFFF).
    //   - Valid high + low surrogate pair (0xD800..0xDBFF followed by 0xDC00..0xDFFF):
    //     returns { Unicode scalar value (0x10000..0x10FFFF), 2 }.
    //   - Unpaired / malformed surrogate: returns { lossless private sentinel
    //     (INVALID_UTF16_SENTINEL_BASE | codeUnit), 1 }, disjoint from valid Unicode
    //     scalars and U+FFFD so arbitrary WTF-16 Windows paths never collide.
    // Marked noinline to keep surrogate decode logic out of the ASCII/BMP hot loop.
    //
    // Parameters:
    //   text   - Input 16-bit UTF-16 code-unit buffer.
    //   length - Total length of text in 16-bit code units.
    //   offset - Index of the surrogate code unit (0xD800..0xDFFF).
    //
    // Return:
    //   DecodedCodePoint containing supplementary scalar or sentinel and consumed unit count (1..2).
    // ---------------------------------------------------------------------------------
    template <typename CharT>
        requires (sizeof(CharT) == 2)
    NFA_NOINLINE inline DecodedCodePoint DecodeUtf16Surrogate(const CharT* NFA_RESTRICT text,
                                                              size_t                    length,
                                                              size_t                    offset) noexcept
    {
        uint16_t u0 = static_cast<uint16_t>(text[offset]);

        // High surrogate (0xD800..0xDBFF) followed by low surrogate (0xDC00..0xDFFF)
        if ((u0 & 0xFC00U) == 0xD800U && (offset + 1 < length))
        {
            uint16_t u1 = static_cast<uint16_t>(text[offset + 1]);
            if ((u1 & 0xFC00U) == 0xDC00U)
            {
                return { 0x10000U +
                         ((static_cast<uint32_t>(u0 - 0xD800U) << 10) |
                          static_cast<uint32_t>(u1 - 0xDC00U)),
                         2U };
            }
        }

        // Unpaired surrogate: advance by 1 code unit and emit lossless private sentinel
        return { INVALID_UTF16_SENTINEL_BASE | static_cast<uint32_t>(u0), 1U };
    }

    // ---------------------------------------------------------------------------------
    // Counts the exact number of decoded UTF-16 code points (plus unpaired-surrogate
    // sentinels) in a 16-bit buffer for exact-sized pattern allocation during AddPattern().
    //
    // Parameters:
    //   text   - Input 16-bit UTF-16 code-unit buffer.
    //   length - Total length of text in 16-bit code units.
    //
    // Return:
    //   Exact number of decoded CodePointT elements produced by streaming text.
    // ---------------------------------------------------------------------------------
    template <typename CharT>
        requires (sizeof(CharT) == 2)
    inline size_t CountUtf16CodePoints(const CharT* NFA_RESTRICT text,
                                       size_t                    length) noexcept
    {
        size_t count  = 0;
        size_t offset = 0;

        while (offset < length)
        {
            uint16_t u0 = static_cast<uint16_t>(text[offset]);
            // Masking with 0xF800 identifies the entire surrogate range 0xD800..0xDFFF in 1 test
            if ((u0 & 0xF800U) != 0xD800U) [[likely]]
            {
                offset++;
            }
            else [[unlikely]]
            {
                offset += DecodeUtf16Surrogate(text, length, offset).units;
            }

            count++;
        }

        return count;
    }

    // ---------------------------------------------------------------------------------
    // Compile-time policy trait helpers querying optional optimization hooks.
    // Policies omitting any hook safely default to false without breaking compilation.
    // ---------------------------------------------------------------------------------

    // Returns true iff TPolicy is case-insensitive and guarantees standard ASCII 'a'..'z'->'A'..'Z' folding.
    template <typename TPolicy>
    consteval bool PolicyHasStandardAsciiFold() noexcept
    {
        if constexpr (!TPolicy::isCaseInsensitive)
        {
            return false;
        }
        else if constexpr (requires { { TPolicy::isAsciiStandardFold } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::isAsciiStandardFold);
        }
        else
        {
            return false;
        }
    }

    // Returns true iff TPolicy uses the built-in non-Turkish BMP delta trie (enables direct trie lookups in SWAR).
    template <typename TPolicy>
    consteval bool PolicyUsesBuiltinBmpTable() noexcept
    {
        if constexpr (requires { { TPolicy::usesBuiltinBmpTable } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::usesBuiltinBmpTable);
        }
        else
        {
            return false;
        }
    }

    // Returns true iff TPolicy uses built-in 1:1 Unicode folding (restricts non-ASCII->ASCII folds to {'I','S','K'}).
    template <typename TPolicy>
    consteval bool PolicyUsesBuiltinUnicodeFold() noexcept
    {
        if constexpr (requires { { TPolicy::usesBuiltinUnicodeFold } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::usesBuiltinUnicodeFold);
        }
        else
        {
            return false;
        }
    }

    // Returns true iff TPolicy enables Turkish/Azerbaijani dotted/dotless 'I' folding rules.
    template <typename TPolicy>
    consteval bool PolicyIsTurkishFold() noexcept
    {
        if constexpr (requires { { TPolicy::isTurkishFold } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::isTurkishFold);
        }
        else
        {
            return false;
        }
    }

    // Returns true iff TPolicy folds strictly 7-bit ASCII and leaves all code units >= 0x80 invariant.
    template <typename TPolicy>
    consteval bool PolicyIsPureAsciiFoldOnly() noexcept
    {
        if constexpr (requires { { TPolicy::isPureAsciiFoldOnly } -> std::convertible_to<bool>; })
        {
            return static_cast<bool>(TPolicy::isPureAsciiFoldOnly);
        }
        else
        {
            return false;
        }
    }
} // namespace WildcardNfaDetail
