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
#include "wild_card_nfa_simd.h"

// -------------------------------------------------------------------------------------
// Algorithm Description
// -------------------------------------------------------------------------------------
// This header implements a lock-free, bit-parallel Non-Deterministic Finite Automaton
// (NFA) multi-pattern wildcard matching engine engineered for high-throughput evaluation
// of hundreds to tens of thousands of patterns simultaneously across 8-bit raw bytes
// (char), code-point-aware UTF-8 (char, char8_t), code-point-aware UTF-16 (char16_t,
// Windows wchar_t), and 32-bit UTF-32 (char32_t, macOS/Linux wchar_t) strings.
//
// Pattern Syntax & Wildcard Semantics:
//   - '*' matches zero or more characters / Unicode code points.
//   - '?' matches any single code unit (fixed-width) or complete Unicode scalar value
//     (1..4 UTF-8 bytes or 1..2 UTF-16 units in code-point-aware modes).
//   - '|' escapes wildcard control tokens ('|*', '|?', '||'); any other character
//     preceded by '|' is treated as a literal '|'.
//   - WildcardScope::Default allows '*' and '?' to cross path separators freely;
//     WildcardScope::PathSegment halts wildcard expansion upon encountering configured
//     path separator(s) (controlled by PathSeparatorMode).
//
// Phase 1: Pattern Registration (AddPattern)
//   Each registered pattern is validated against TPolicy::IsValid(), decoded into
//   normalized CodePointT elements (uint32_t scalar values with lossless private
//   sentinels for malformed sequences in UTF-8 / UTF-16 modes, or raw TChar units in
//   fixed-width modes), and pre-folded via TPolicy / 64-bit SWAR into a staging array.
//   Mutating registration invalidates any previously compiled runtime tables.
//
// Phase 2: Compilation (Compile)
//   All staged patterns are compiled offline into compact, cache-friendly runtime tables:
//   1. Anchored / Leading-'*' Partitioning: Mixed pattern sets are partitioned into an
//      anchored primary NFA (preserving Radix compression and literal runs) plus a
//      dedicated leading-'*' sub-NFA (retaining full root '*' SIMD skipping).
//   2. Compile-Time Leading-'?' Stripping: Uniform shared leading-'?' prefixes and
//      mixed deterministic leading-'?' patterns are stripped so suffixes merge into a
//      single Radix-compressed Trie, guarded by O(1) 128-bit first-character prefilters
//      (m_strippedStarts) and per-match leaf verification (m_matchStartReqs).
//   3. Prefix Trie Merging, Radix Compression & Hot/Cold BFS Layout: Collapses shared
//      prefixes and adjacent '*' operators into a prefix Trie, extracts any shared
//      anchored root literal prefix (>= CHARS_PER_QUAD), Radix-compresses strictly
//      single-active deterministic literal chains into 1 state each, and assigns state
//      indices via Chain-Contiguous Sibling BFS (deferring cold interior states of long
//      unbranched chains to the tail on large NFAs > 4,096 nodes).
//   4. Table & Accelerator Synthesis: Precomputes 16-byte epsilon-closed NfaInstruction
//      entries (+ ExtraTargetWord overflow), per-word 64-bit SWAR character compatibility
//      masks (WordSwarFilter::asciiMatchMask[128]), front-loaded 24-byte LiteralRunDesc
//      entries, post-dominating Word-0 '*' pruning metadata, and root '*' SIMD/SWAR
//      steady-state skip descriptors (2-char digraph, next-char LUT, DualBroadcast,
//      2-char 8-bucket Teddy, 64-byte nibble LUT, or UTF-8 SkipToNonAscii).
//   5. Publication: Resolves m_executeVmFn once for the active SIMD ISA and publishes
//      m_compiled = true with std::memory_order_release.
//
// Phase 3: Execution (MatchFirst / MatchAll)
//   Queries dispatch ONCE through m_executeVmFn into a scalar-clean ISA-specialized VM
//   (AVX-512, AVX2, SSE4.1, NEON, or Scalar; inputs < 64 bytes tail-jump to Scalar),
//   verifying any shared root prefix before entering one of three hierarchical bitset
//   tiers:
//   - Path A (<= 64 state words / 4,096 states): Stack-allocated buffers (16-word &
//     64-word tiers) tracked by a single 64-bit register (currentWordsMask).
//   - Path B (65 .. 4,096 state words / 262,144 states): 3-level hierarchy headed by
//     a 64-bit superMask register backed by WildcardNfaScratch or lazy ScratchPool.
//   - Path C (4,097 .. 65,536 state words / 4,194,304 states): 4-level hierarchy headed
//     by a 16-bit hyperMask register over pre-zeroed pooled L3/L2/L1 scratch buffers.
//   Hot loops accelerate execution via Word-0 permanent-accept early exit, root and
//   stack-cached dynamic Word-0 '*' SIMD/SWAR skipping, single-state unbranched/Radix
//   literal-run fast-forwarding, and O(1) 64-way SWAR state filtering.
//
// Thread Safety & Concurrency Architecture:
//   - Read Path (MatchFirst, MatchAll, TrimScratchBuffers): 100% lock-free and safe for
//     concurrent invocation across arbitrary threads after Compile() succeeds (paired
//     Acquire/Release synchronization on m_compiled across x64 and ARM64).
//   - Write Path (AddPattern, Compile, Clear): Intentionally NOT thread-safe against
//     concurrent readers or other mutations to preserve zero-lock cache performance.
//     Do NOT guard MatchFirst()/MatchAll() with a std::mutex. For live rule reloads,
//     use Read-Copy-Update (RCU) / atomic pointer swaps:
//       1. Construct and populate a new WildcardNfa instance offline.
//       2. Call Compile() on the new instance.
//       3. Atomically publish it (e.g., via std::atomic<std::shared_ptr<T>> or RCU).
//       4. Readers atomically load the active instance and query lock-free.
//   - Noexcept Guarantee: All methods are noexcept and never throw C++ exceptions;
//     parameter errors and allocation/capacity limits are reported via Status codes.
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------
// Predefined Case & Encoding Policies
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------
// NfaCaseSensitivePolicy<CharT>
//
// Semantics:
//   Enforces exact binary equality with zero character case transformation.
//   Supports all 8-bit, 16-bit, and 32-bit character types.
//   - On 16-bit types (Windows wchar_t, char16_t): enables code-point-aware UTF-16
//     surrogate-pair decoding so '?' matches 1 complete Unicode scalar value (1 BMP unit
//     or 1 surrogate pair), '*' never splits surrogate pairs, and unpaired surrogates
//     are preserved via lossless private sentinels (matching 32-bit wchar_t / char32_t).
//
// Validation (IsValid):
//   Always returns true. Accepts all input strings unconditionally, including arbitrary
//   binary byte streams, raw POSIX paths, and multi-byte UTF-8 or UTF-16 sequences.
//
// Performance & SIMD:
//   Peak throughput path. Disables all runtime case-folding and Unicode table lookups.
//   Root prefixes, mid-Trie literal runs, and '*' skipping execute directly on raw
//   SIMD (SSE4.1/AVX2/AVX-512/NEON) or 64-bit SWAR registers.
//
// Recommended Use Cases:
//   - Default policy for exact binary / byte-level narrow strings (char), UTF-16
//     (char16_t / Windows wchar_t), and UTF-32 (char32_t / POSIX wchar_t).
//   - Case-sensitive identifiers, binary signatures, and POSIX case-sensitive paths.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT>
struct NfaCaseSensitivePolicy
{
    static constexpr bool isCaseInsensitive   = false;                // Disables all character case-folding transformations
    static constexpr bool isUtf8              = false;                // Operates on raw fixed-width code units rather than UTF-8
    static constexpr bool isUtf16             = (sizeof(CharT) == 2); // Enables UTF-16 surrogate-pair decoding on 16-bit code units
    static constexpr bool isAsciiStandardFold = false;                // Unused when isCaseInsensitive == false

    // Validates pattern text at registration time (accepts all input unconditionally).
    static constexpr bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        (void)text;
        return true;
    }

    // Identity transformation for fixed-width code units.
    NFA_FORCEINLINE CharT operator()(CharT character) const noexcept
    {
        return character;
    }

    // Identity transformation for decoded UTF-16 Unicode scalar values.
    NFA_FORCEINLINE uint32_t operator()(uint32_t codePoint) const noexcept
        requires (sizeof(CharT) == 2)
    {
        return codePoint;
    }
};

// -------------------------------------------------------------------------------------
// NfaAsciiCaseFoldPolicy<CharT>
//
// Semantics:
//   Performs 7-bit ASCII case-folding ('a'..'z' -> 'A'..'Z'), leaving code units >= 0x80
//   unchanged. On 16-bit types (Windows wchar_t, char16_t), decodes UTF-16 surrogate
//   pairs so '?' and '*' respect Unicode code-point boundaries consistently.
//
// Validation (IsValid):
//   Inspects pattern text and rejects any pattern containing non-ASCII code units
//   (> 0x7F) at registration time via Status::InvalidParameter. Note: While patterns are
//   validated at registration, callers using 8-bit char should ensure target text is
//   ASCII-compliant if '?' wildcards are used, as byte-level '?' will slice multi-byte
//   UTF-8 code points (use NfaUtf8CaseFoldPolicy for code-point-aware UTF-8).
//
// Performance & SIMD:
//   100% branchless SIMD & 64-bit SWAR across all character widths with zero Unicode
//   table memory footprint, zero non-ASCII fallback branches, and zero OS calls.
//
// Recommended Use Cases:
//   - Protocol headers (HTTP, SIP, MIME), DNS names, URI schemes, and network commands.
//   - ASCII file extensions (*.exe, *.dll, *.log) and high-throughput ASCII path rules.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT>
struct NfaAsciiCaseFoldPolicy
{
    static constexpr bool isCaseInsensitive   = true;                 // Enables 7-bit ASCII uppercase case-folding
    static constexpr bool isUtf8              = false;                // Operates on raw code units (non-UTF-8)
    static constexpr bool isUtf16             = (sizeof(CharT) == 2); // Enables UTF-16 surrogate-pair decoding on 16-bit types
    static constexpr bool isAsciiStandardFold = true;                 // Unlocks branchless SIMD / SWAR ASCII folding fast-paths
    static constexpr bool isPureAsciiFoldOnly = true;                 // Leaves all code units >= 0x80 untouched (zero non-ASCII fold stops)

    // Rejects patterns containing any code unit outside the 7-bit ASCII range (0x00..0x7F).
    static inline bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        for (CharT character : text)
        {
            if (static_cast<std::make_unsigned_t<CharT>>(character) > 0x7FU)
            {
                return false;
            }
        }

        return true;
    }

    // Branchlessly folds ASCII 'a'..'z' to 'A'..'Z' by clearing bit 5 (subtracting 32).
    NFA_FORCEINLINE CharT operator()(CharT character) const noexcept
    {
        uint32_t code    = WildcardNfaDetail::ToUnsignedCode(character);
        uint32_t isLower = static_cast<uint32_t>(code >= 'a' && code <= 'z');
        return static_cast<CharT>(code - (isLower << 5));
    }

    // Branchless ASCII uppercase fold overload for decoded UTF-16 Unicode scalar values.
    NFA_FORCEINLINE uint32_t operator()(uint32_t codePoint) const noexcept
        requires (sizeof(CharT) == 2)
    {
        uint32_t isLower = static_cast<uint32_t>(codePoint >= 'a' && codePoint <= 'z');
        return codePoint - (isLower << 5);
    }
};

// -------------------------------------------------------------------------------------
// NfaUnicodeCaseFoldPolicy<CharT, IsTurkish>
//
// Semantics:
//   Locale-independent 1:1 Unicode uppercase case-folding for NFC-normalized 16-bit
//   UTF-16 (Windows wchar_t, char16_t) and 32-bit UTF-32 (macOS/Linux wchar_t, char32_t)
//   strings across Windows, macOS, and Linux.
//   - On 16-bit types (Windows wchar_t, char16_t): performs code-point-aware UTF-16
//     surrogate-pair decoding so '?' matches 1 complete Unicode scalar value (including
//     supplementary characters U+10000..U+10FFFF), '*' never splits surrogate pairs,
//     supplementary cased scripts fold via Plane 1 / OS lookup identically to 32-bit
//     wchar_t / char32_t, and unpaired surrogates are preserved via lossless sentinels.
//   - When IsTurkish == false (default): Standard 1:1 OS invariant uppercase mapping.
//   - When IsTurkish == true: Enables Turkish/Azerbaijani dotted/dotless 'I' folding
//     ('i' <-> [U+0130], [U+0131] <-> 'I') for NFC-normalized text.
//
// Validation (IsValid):
//   Always returns true. Constrained at compile time via C++20 requires (sizeof(CharT) >= 2)
//   so single-byte char / char8_t cannot accidentally invoke fixed-width Unicode folding
//   (use NfaUtf8CaseFoldPolicy for UTF-8 strings).
//
// Performance & SIMD:
//   Branchless SIMD & 64-bit SWAR fast-path on ASCII blocks (when IsTurkish == false);
//   when IsTurkish == true, retains branchless zero-load ASCII folding and SIMD
//   pshufb/vqtbl1q_u8 AsciiSetLut / AsciiSetTeddy2 root '*' skipping. Non-ASCII BMP
//   characters (>= 0x80) resolve in O(1) via the lazily initialized runtime BMP delta
//   trie (~12 KB) with zero per-character OS calls; Plane 1 scalars (U+10000..U+1FFFF)
//   resolve via a lazy Plane 1 delta trie, and >= U+20000 delegate.
//
// Recommended Use Cases:
//   - Windows NTFS/registry/user paths (wchar_t / char16_t) requiring locale-independent
//     case-insensitive matching without CRT setlocale dependencies.
//   - Cross-platform internationalized UTF-16 and UTF-32 text matching (including
//     Turkish/Azerbaijani locale rules when IsTurkish == true).
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, bool IsTurkish = false>
    requires (sizeof(CharT) >= 2)
struct NfaUnicodeCaseFoldPolicy
{
    static constexpr bool isCaseInsensitive      = true;                 // Enables 1:1 Unicode uppercase folding
    static constexpr bool isUtf8                 = false;                // Operates on UTF-16 or UTF-32 code units
    static constexpr bool isUtf16                = (sizeof(CharT) == 2); // Enables UTF-16 surrogate-pair decoding on 16-bit types
    static constexpr bool isAsciiStandardFold    = !IsTurkish;           // Standard ASCII SIMD/SWAR folding active unless Turkish 'i'->U+0130 (dotted 'I') applies
    static constexpr bool usesBuiltinBmpTable    = !IsTurkish;           // Enables direct lookup in built-in 2-stage BMP delta trie
    static constexpr bool usesBuiltinUnicodeFold = true;                 // Enables {'I','S','K'} non-ASCII stop optimization across SIMD/SWAR skippers
    static constexpr bool isTurkishFold          = IsTurkish;            // Enables Turkish/Azerbaijani dotted/dotless 'I' folding rules

    // Validates pattern text at registration time (accepts all UTF-16 / UTF-32 input).
    static constexpr bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        (void)text;
        return true;
    }

    // Folds a single BMP or UTF-32 code unit via the built-in Unicode delta trie.
    NFA_FORCEINLINE CharT operator()(CharT character) const noexcept
    {
        return static_cast<CharT>(WildcardNfaDetail::FoldUnicodeScalar<IsTurkish, (sizeof(CharT) == 2)>(
                WildcardNfaDetail::ToUnsignedCode(character)));
    }

    // Folds a decoded UTF-16 Unicode scalar value (BMP or supplementary plane).
    NFA_FORCEINLINE uint32_t operator()(uint32_t codePoint) const noexcept
        requires (sizeof(CharT) == 2)
    {
        return WildcardNfaDetail::FoldUnicodeScalar<IsTurkish, false>(codePoint);
    }
};

// -------------------------------------------------------------------------------------
// NfaUtf8CaseSensitivePolicy<CharT>
//
// Semantics:
//   Full RFC 3629 code-point-aware UTF-8 matching (case-sensitive) for char and char8_t.
//   - '?' matches 1 complete Unicode code point (1..4 UTF-8 bytes).
//   - '*' respects code-point boundaries and configured path separators.
//   - Malformed UTF-8 bytes are mapped to private lossless sentinels so arbitrary POSIX
//     file paths never crash, loop, or falsely collide with valid Unicode characters.
//
// Validation (IsValid):
//   Always returns true. Constrained at compile time via requires (sizeof(CharT) == 1).
//   Malformed byte sequences are tolerated safely via lossless private sentinels rather
//   than rejected.
//
// Performance & SIMD:
//   Streams directly over UTF-8 input with zero heap transcoding. Retains full SIMD
//   (16/32/64 B/iter) and 64-bit SWAR acceleration on ASCII literal runs and '*' skipping
//   (including 2-byte UTF-8 digraph, 2-char 8-bucket Teddy, and lead-byte broadcast
//   skipping on non-ASCII exits).
//
// Recommended Use Cases:
//   - POSIX / Linux / macOS UTF-8 file paths, URLs, JSON keys, and log lines requiring
//     exact case matching with true Unicode code-point semantics for '?' and '*'.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT = char>
    requires (sizeof(CharT) == 1)
struct NfaUtf8CaseSensitivePolicy
{
    static constexpr bool isCaseInsensitive   = false; // Exact Unicode scalar equality with no case transformation
    static constexpr bool isUtf8              = true;  // Enables RFC 3629 streaming UTF-8 code-point decoding
    static constexpr bool isUtf16             = false; // Not UTF-16
    static constexpr bool isAsciiStandardFold = false; // Unused when isCaseInsensitive == false

    // Validates pattern text at registration time (accepts all UTF-8 / byte input).
    static constexpr bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        (void)text;
        return true;
    }

    // Identity transformation for decoded UTF-8 Unicode scalar values.
    NFA_FORCEINLINE uint32_t operator()(uint32_t codePoint) const noexcept
    {
        return codePoint;
    }
};

// -------------------------------------------------------------------------------------
// NfaUtf8CaseFoldPolicy<CharT, IsTurkish>
//
// Semantics:
//   Full RFC 3629 code-point-aware UTF-8 matching with locale-independent 1:1 Unicode
//   case-folding across Windows, macOS, and Linux for char and char8_t.
//   - '?' matches 1 complete Unicode code point (1..4 UTF-8 bytes).
//   - Handles all BMP and supplementary-plane Unicode case mappings, including mappings
//     that change UTF-8 byte length (e.g., 3-byte U+2C65 '?' <-> 2-byte U+023A '?',
//     2-byte U+017F <-> 1-byte ASCII 'S', and when IsTurkish == true, 1-byte 'i' <->
//     2-byte '?' [U+0130] and 2-byte '?' [U+0131] <-> 1-byte 'I').
//   - Malformed UTF-8 bytes are preserved via lossless sentinels.
//
// Validation (IsValid):
//   Always returns true. Constrained at compile time via requires (sizeof(CharT) == 1).
//
// Performance & SIMD:
//   Zero input transcoding or heap allocation. Pure-ASCII stretches run at full SIMD
//   (16/32/64 B/iter) and 64-bit SWAR speed (when IsTurkish == false), and patterns
//   whose active ASCII exits exclude {'I', 'S', 'K'} fly straight over non-ASCII UTF-8
//   runs in SIMD without stopping on every non-ASCII byte; when IsTurkish == true,
//   retains SIMD pshufb/vqtbl1q_u8 AsciiSetLut / AsciiSetTeddy2 root '*' skipping and
//   branchless ASCII folding. Non-ASCII sequences decode and fold in a single fused
//   out-of-line call resolving via the O(1) runtime BMP / Plane 1 delta tries.
//
// Recommended Use Cases:
//   - Case-insensitive UTF-8 path matching, search filters, telemetry rules, and
//     internationalized text streams where converting to UTF-16/UTF-32 is undesirable.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT = char, bool IsTurkish = false>
    requires (sizeof(CharT) == 1)
struct NfaUtf8CaseFoldPolicy
{
    static constexpr bool isCaseInsensitive      = true;       // Enables 1:1 Unicode uppercase folding on decoded scalars
    static constexpr bool isUtf8                 = true;       // Enables RFC 3629 streaming UTF-8 code-point decoding
    static constexpr bool isUtf16                = false;      // Not UTF-16
    static constexpr bool isAsciiStandardFold    = !IsTurkish; // Standard ASCII SIMD/SWAR folding active unless Turkish 'i'->'?' applies
    static constexpr bool usesBuiltinBmpTable    = !IsTurkish; // Enables direct lookup in built-in 2-stage BMP delta trie
    static constexpr bool usesBuiltinUnicodeFold = true;       // Enables {'I','S','K'} non-ASCII stop optimization across SIMD/SWAR skippers
    static constexpr bool isTurkishFold          = IsTurkish;  // Enables Turkish/Azerbaijani dotted/dotless 'I' folding rules

    // Validates pattern text at registration time (accepts all UTF-8 / byte input).
    static constexpr bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        (void)text;
        return true;
    }

    // Folds a decoded UTF-8 Unicode scalar value via the built-in Unicode delta tries.
    NFA_FORCEINLINE uint32_t operator()(uint32_t codePoint) const noexcept
    {
        return WildcardNfaDetail::FoldUnicodeScalar<IsTurkish, false>(codePoint);
    }
};

// -------------------------------------------------------------------------------------
// NfaCustomCasePolicy<CharT, TFunctor, IsUtf8, IsAsciiStandardFold, IsUtf16>
//
// Semantics:
//   Adapter policy delegating character/code-point normalization to a caller-supplied
//   const noexcept idempotent functor (e.g., ICU u_toupper, a custom 64K NTFS upcase
//   table, Turkish casing, or a Windows-1252 codepage table) that leaves wildcard syntax
//   characters ('*', '?', '|') invariant.
//   - When IsUtf8 == false && IsUtf16 == false: functor accepts CharT and returns CharT.
//   - When IsUtf8 == true (requires sizeof(CharT) == 1) or IsUtf16 == true (requires
//     sizeof(CharT) == 2): functor accepts a valid Unicode scalar value uint32_t
//     (0..0x10FFFF) and returns uint32_t. Malformed UTF-8/UTF-16 sentinels (> 0x10FFFF)
//     automatically bypass the user functor untouched.
//
// Validation (IsValid):
//   Defaults to returning true unconditionally. Compile-time C++20 constraints verify
//   encoding-width compatibility and that TFunctor::operator() is const noexcept with
//   exact signature CodePointT -> CodePointT.
//
// Performance & SIMD:
//   - Inlines TFunctor directly with zero virtual dispatch or indirect calls; stateless
//     functors occupy 0 bytes inside WildcardNfa via [[no_unique_address]].
//   - Set IsAsciiStandardFold = true if your functor maps ASCII 'a'..'z' -> 'A'..'Z'
//     and leaves all other 0x00..0x7F values unchanged to unlock SIMD & SWAR fast-paths.
//     When false (default), arbitrary non-standard ASCII mappings (such as Turkish
//     'i' -> U+0130 '?') are precomputed into WordSwarFilter::asciiMatchMask[128] and
//     SIMD pshufb/vqtbl1q_u8 nibble LUTs at Compile() time for O(1) match-time speed.
//
// Recommended Use Cases:
//   - Custom 64K / 128 KB flat NTFS $UpCase tables (mirroring FsRtlUpcaseUnicodeChar).
//   - Integration with ICU (u_toupper), custom locale rules, or legacy 8-bit codepages
//     (e.g., Windows-1252, ISO-8859-1).
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT,
          typename         TFunctor,
          bool             IsUtf8              = false,
          bool             IsAsciiStandardFold = false,
          bool             IsUtf16             = false>
    requires (!IsUtf8 || sizeof(CharT) == 1) &&
             (!IsUtf16 || sizeof(CharT) == 2) &&
             (!IsUtf8 || !IsUtf16) &&
    requires(const TFunctor& fn,
             std::conditional_t<IsUtf8 || IsUtf16, uint32_t, CharT> cp)
    {
        { fn(cp) } noexcept -> std::same_as<std::conditional_t<IsUtf8 || IsUtf16, uint32_t, CharT>>;
    }

struct NfaCustomCasePolicy
{
    using CodePointT = std::conditional_t<IsUtf8 || IsUtf16, uint32_t, CharT>; // Normalized character / scalar domain accepted by functor

    static constexpr bool isCaseInsensitive   = true;                // Marks policy as performing custom case/character normalization
    static constexpr bool isUtf8              = IsUtf8;              // Enables RFC 3629 UTF-8 code-point decoding when true
    static constexpr bool isUtf16             = IsUtf16;             // Enables UTF-16 surrogate-pair decoding when true
    static constexpr bool isAsciiStandardFold = IsAsciiStandardFold; // Opts into SIMD/SWAR ASCII 'a'..'z'->'A'..'Z' fast-paths when true

    NFA_NO_UNIQUE_ADDRESS TFunctor functor; // User-provided normalization functor (0 bytes if stateless)

    // ---------------------------------------------------------------------------------
    // Constructs a custom case policy wrapping a caller-supplied normalization functor.
    //
    // Parameters:
    //   userFunctor - Stateless or stateful const noexcept idempotent callable.
    // ---------------------------------------------------------------------------------
    explicit NfaCustomCasePolicy(TFunctor userFunctor = TFunctor()) noexcept(std::is_nothrow_move_constructible_v<TFunctor>)
        : functor(std::move(userFunctor))
    {
    }

    // Validates pattern text at registration time (accepts all input unconditionally).
    static constexpr bool IsValid(std::basic_string_view<CharT> text) noexcept
    {
        (void)text;
        return true;
    }

    // Invokes the caller-supplied normalization functor directly inline.
    NFA_FORCEINLINE CodePointT operator()(CodePointT codePoint) const noexcept
    {
        return functor(codePoint);
    }
};

// -------------------------------------------------------------------------------------
// Forward declaration of WildcardNfa for WildcardNfaScratch friendship.
// -------------------------------------------------------------------------------------
template <typename             TContext,
          SupportedNfaChar     TChar   = wchar_t,
          NfaCasePolicy<TChar> TPolicy = NfaCaseSensitivePolicy<TChar>>
class WildcardNfa;

// -------------------------------------------------------------------------------------
// WildcardNfaScratch
//
// Semantics:
//   Optional thread-confined, reusable scratch workspace for zero-atomic, zero-TLS
//   Path B / Path C execution. Type-erased so a single WildcardNfaScratch per worker
//   thread can be reused across any number of WildcardNfa<TContext, TChar, TPolicy>
//   instances of varying sizes (auto-growing as needed while preserving the all-zero
//   invariant).
//
// How to Use:
//   - Allocate one WildcardNfaScratch per worker thread (e.g., thread_local or on the
//     worker stack/context).
//   - Optionally call scratch.Reserve(nfa.GetScratchWordsRequired()) at startup to
//     pre-warm the buffer and eliminate first-call heap allocation.
//   - Pass scratch to the MatchFirst(..., scratch) / MatchAll(..., scratch) overloads.
//
// Concurrency & Safety:
//   - Must not be shared concurrently across threads without external synchronization.
//   - Guarded by a non-atomic m_inUse flag so accidental same-thread recursion (e.g.,
//     from a custom NfaCustomCasePolicy functor) safely falls back to the NFA's
//     internal lock-free ScratchPool rather than corrupting outer state bitsets.
// -------------------------------------------------------------------------------------
class WildcardNfaScratch
{
    uint64_t* m_buffer        = nullptr; // Pre-zeroed scratch buffer owned by this workspace
    size_t    m_capacityWords = 0;       // Allocated capacity in uint64_t words
    bool      m_inUse         = false;   // Non-atomic same-thread re-entrancy guard (0 atomic cost)

    template <typename TContext, SupportedNfaChar TChar, NfaCasePolicy<TChar> TPolicy>
    friend class WildcardNfa;

    // ---------------------------------------------------------------------------------
    // Ensures the owned pre-zeroed scratch buffer holds at least requiredWords uint64_t
    // elements, reallocating only on growth while preserving the existing buffer on OOM.
    //
    // Parameters:
    //   requiredWords - Minimum scratch buffer size in 64-bit words.
    //
    // Return:
    //   Pointer to the pre-zeroed scratch buffer on success, or nullptr on allocation failure.
    // ---------------------------------------------------------------------------------
    uint64_t* EnsureCapacity(size_t requiredWords) noexcept
    {
        // Fast path: reuse existing pre-zeroed allocation without touching the allocator
        if (requiredWords <= m_capacityWords && m_buffer != nullptr) [[likely]]
        {
            return m_buffer;
        }

        uint64_t* newBuf = WildcardNfaDetail::AllocateScratchMemory(requiredWords);
        if (newBuf == nullptr)
        {
            return nullptr;
        }

        // Release old allocation only after the replacement buffer has been secured
        WildcardNfaDetail::FreeScratchMemory(m_buffer, m_capacityWords);
        m_buffer        = newBuf;
        m_capacityWords = requiredWords;
        return m_buffer;
    }

public:

    // ---------------------------------------------------------------------------------
    // Constructs an empty scratch workspace with zero initial heap allocation.
    // ---------------------------------------------------------------------------------
    WildcardNfaScratch() noexcept = default;

    // ---------------------------------------------------------------------------------
    // Destroys the scratch workspace and releases any owned heap buffer.
    // ---------------------------------------------------------------------------------
    ~WildcardNfaScratch() noexcept
    {
        Release();
    }

    WildcardNfaScratch(const WildcardNfaScratch&)            = delete;
    WildcardNfaScratch& operator=(const WildcardNfaScratch&) = delete;

    // ---------------------------------------------------------------------------------
    // Move-constructs a scratch workspace by transferring buffer ownership from other.
    // Leaves this workspace empty if other is actively in use on the current call stack.
    //
    // Parameters:
    //   other - Source scratch workspace whose buffer ownership is transferred.
    // ---------------------------------------------------------------------------------
    WildcardNfaScratch(WildcardNfaScratch&& other) noexcept
        : m_buffer(nullptr),
          m_capacityWords(0),
          m_inUse(false)
    {
        if (!other.m_inUse)
        {
            m_buffer              = other.m_buffer;
            m_capacityWords       = other.m_capacityWords;
            other.m_buffer        = nullptr;
            other.m_capacityWords = 0;
        }
    }

    // ---------------------------------------------------------------------------------
    // Move-assigns buffer ownership from other after releasing any currently owned buffer.
    // No-op if self-assigning or if either workspace is currently active on the call stack.
    //
    // Parameters:
    //   other - Source scratch workspace whose buffer ownership is transferred.
    //
    // Return:
    //   Reference to *this.
    // ---------------------------------------------------------------------------------
    WildcardNfaScratch& operator=(WildcardNfaScratch&& other) noexcept
    {
        if (this != &other && !m_inUse && !other.m_inUse)
        {
            Release();
            m_buffer              = other.m_buffer;
            m_capacityWords       = other.m_capacityWords;
            other.m_buffer        = nullptr;
            other.m_capacityWords = 0;
        }

        return *this;
    }

    // ---------------------------------------------------------------------------------
    // Pre-allocates capacity (e.g., via nfa.GetScratchWordsRequired()) to avoid
    // first-call heap allocation during Path B / Path C matching.
    //
    // Parameters:
    //   scratchWords - Desired minimum capacity in uint64_t words (0 is a no-op).
    //
    // Return:
    //   True if capacity is satisfied (or scratchWords == 0); false if currently active
    //   on the call stack (m_inUse) or if memory allocation failed.
    // ---------------------------------------------------------------------------------
    bool Reserve(size_t scratchWords) noexcept
    {
        if (m_inUse)
        {
            return false;
        }

        return (scratchWords == 0) || (EnsureCapacity(scratchWords) != nullptr);
    }

    // ---------------------------------------------------------------------------------
    // Releases the owned scratch buffer back to the OS/allocator and resets capacity
    // to 0. Safely acts as a no-op if the workspace is currently active on the call stack.
    // ---------------------------------------------------------------------------------
    void Release() noexcept
    {
        if (m_inUse)
        {
            return;
        }

        WildcardNfaDetail::FreeScratchMemory(m_buffer, m_capacityWords);
        m_buffer        = nullptr;
        m_capacityWords = 0;
    }

    // ---------------------------------------------------------------------------------
    // Returns the currently allocated scratch buffer capacity in uint64_t words.
    //
    // Return:
    //   Allocated capacity in 64-bit words, or 0 if no buffer is currently allocated.
    // ---------------------------------------------------------------------------------
    size_t CapacityWords() const noexcept
    {
        return m_capacityWords;
    }
};

// -------------------------------------------------------------------------------------
// Template class implementing a lock-free, bit-parallel Non-Deterministic Finite
// Automaton (NFA) capable of evaluating hundreds of wildcard patterns simultaneously
// across raw 8-bit ANSI/ASCII (char), real code-point-aware UTF-8 (char, char8_t),
// real code-point-aware 16-bit UTF-16 (char16_t, Windows wchar_t), and 32-bit UTF-32
// (char32_t, macOS/Linux wchar_t) strings with pluggable compile-time Case Policies
// and runtime-dispatched SIMD acceleration (SSE4.1, AVX2, AVX-512BW/VL, ARM64 NEON,
// and 64-bit SWAR).
//
// Architectural Highlights:
//   1. Compile-Time Trie Prefix Merging, Anchored / Leading-'*' Partitioning,
//      Compile-Time Leading-'?' Stripping, Deterministic Radix Compression & Hot/Cold
//      Layout: Collapses shared literal and wildcard prefixes across patterns into a
//      unified state DAG, drastically reducing active initial states and eliminating
//      redundant transitions on common path prefixes.
//      - Mixed anchored and leading-'*' pattern sets are partitioned at Compile() time
//        into an anchored primary NFA (preserving Radix compression, shared root
//        prefixes, and mid-Trie literal runs) plus a compact leading-'*' sub-NFA
//        (retaining full root '*' SIMD skipping), selected via m_executeVmFn with zero
//        overhead on non-partitioned automata.
//      - Leading '?' wildcards (both uniform shared prefixes like ?:\Windows\... /
//        ?*keyword* and mixed deterministic sets like 10,000 literals + ?guard) are
//        stripped at Compile() time so remaining literal suffixes merge into the single
//        Radix-compressed Trie, guarded by 128-bit per-start first-character masks and
//        offset/scope leaf verification (m_matchStartReqs).
//      - Strictly single-active deterministic literal chains (>= CHARS_PER_QUAD) -
//        including chains beneath sole-child '?' wildcards - are Radix-compressed into
//        a single NFA state backed by compact 24-byte LiteralRunDesc entries (inlining
//        endState's NfaInstruction for L2-resident single-line dispatch without touching
//        m_stateMetadata or m_instructions[end]).
//      - Uses Chain-Contiguous Sibling BFS to keep sibling branches contiguous while
//        packing single-child chains into the same 64-bit state word; on large
//        non-deterministic NFAs (> 4,096 nodes), defers interior states of long
//        unbranched literal chains (>= 8 units) to the cold tail of stateIdx space so
//        branching nodes, chain heads, chain ends, and accepting states remain tightly
//        packed in L3/STLB.
//   2. Hierarchical Bitset State Tracking & Lock-Free Segmented Scratch Pooling:
//      - <= 64 State Words (Path A): Uses stack-allocated state buffers (tiered at 16
//        and 64 words = 4,096 states) and a single 64-bit word mask register
//        (currentWordsMask) for zero-allocation O(1) bit scans.
//      - 65 .. 4,096 State Words (Path B): Uses a 3-level hierarchy headed by a single
//        64-bit register (superMask) tracking up to 64 mask words (4,096 state words =
//        262,144 states), eliminating linear mask-word loops per character.
//      - 4,097 .. 65,536 State Words (Path C): Uses a 4-level hierarchy headed by a
//        16-bit register (hyperMask) over pre-zeroed pooled L3 superMask + L2 wordsMask
//        double-buffers packed at the front of scratch memory (tracking up to 1,024 mask
//        words = 65,536 state words = 4,194,304 states) with zero per-call stack zeroing
//        while preserving the compact 16-byte NfaInstruction layout.
//      - Path B & Path C Scratch Scaling: Backed by a lazily materialized, CPU-count-
//        agnostic, lock-free segmented ScratchPool (up to 512 cache-line-isolated slots
//        with inline 1-shot home-slot acquisition, shrinkable active probe window,
//        seed-derived odd stride, out-of-window buffer stealing, and concurrent
//        TrimScratchBuffers()), plus optional caller-owned WildcardNfaScratch overloads
//        for zero-atomic cross-NFA workspace reuse.
//   3. Single-Entry ISA-Specialized VM Dispatch + Hybrid 64-Bit SWAR Acceleration:
//      - Automatically detects host CPU/OS capabilities via CPUID/OSXSAVE/XCR0 (x64)
//        or ARM64 NEON, or honors an explicit client-selected SimdMode.
//      - Dispatches ONCE at MatchFirst()/MatchAll() entry into an ISA-specialized VM
//        (Scalar, Sse41, Avx2, Avx512, or Neon) keeping VM frames 100% scalar-clean
//        while invoking pure-ISA SIMD kernels via direct non-indirect calls with zero
//        AVX2 <-> legacy-SSE transition stalls.
//      - 2-Character Root '*' Prefiltering (SingleExitWithNextChar & SingleExitWithNextLut):
//        When a root '*' single literal exit has a single literal child (e.g., *allocation*,
//        *random*, *error*) or is a multi-byte exact UTF-8 scalar,
//        evaluates the 2-char/2-byte digraph directly in SIMD/SWAR registers via single-op
//        bit-5 case masking with zero false 1st-char hits; when it has multiple literal
//        children (e.g., *A%dB*, *.exe/*.dll/*.sys), rejects non-matching 2nd characters
//        via a 16-byte nibble LUT without waking the scalar NFA VM.
//      - Multi-Exit ASCII-Set '*' Skipping (2-Char 8-Bucket Teddy & Pre-Replicated
//        64-Byte pshufb / vqtbl1q_u8 Nibble LUT) & Stack-Cached Dynamic Word-0
//        Steady-State Analysis: Tests 16 / 32 / 64 chars per step against ANY number of
//        ASCII literal exits (3..60+ patterns) with zero false positives, rejecting
//        1st-char false hits and cross-pattern pairs in SIMD registers when all exits
//        have literal-only children, zero store-to-load forwarding stalls, adaptive
//        inline SWAR pre-probing on short gaps, and permanent-star exit subsumption
//        pruning redundant upstream exits once their downstream WildcardScope::Default
//        Op::Star is already permanently active.
//      - Dual-Broadcast '*' Skipping & UTF-8 Non-ASCII Boundary Skipping: Scans
//        16 / 32 / 64 bytes per step in root and dynamic Word-0 steady states, skipping
//        non-ASCII UTF-8 bytes at full SIMD speed whenever active exits cannot be reached
//        via non-ASCII case folding.
//      - Early-Exit on Permanent Accepting States (m_word0PermanentAcceptMask):
//        Precomputes terminal WildcardScope::Default Op::Star accepting states
//        so MatchFirst returns true immediately upon activating an un-killable wildcard
//        state.
//      - Multi-Lane Unbranched Literal-Run & Root Prefix Verification: Compares
//        shared anchored prefixes and unbranched Op::Literal chains anywhere in the Trie
//        16 / 32 / 64 bytes at a time (or 8 bytes inline for short runs), with exact
//        UTF-8/UTF-16 fallback when case-folding changes code-unit length (e.g., U+017F
//        -> 'S').
//      - 64-Way Bit-Parallel State Filtering: Precomputes per-word 64-bit character
//        compatibility masks (asciiMatchMask[128]) according to TPolicy at Compile() time
//        to evaluate all 64 states in a word with a single bitwise AND and zero
//        per-character ASCII policy calls before bit-scanning.
//
// Recommended Configuration for Large Pattern Sets (Path B / Path C):
//   - Thread-Local Scratch: Provide a per-worker WildcardNfaScratch pre-warmed via
//     scratch.Reserve(nfa.GetScratchWordsRequired()) to eliminate internal ScratchPool
//     atomics and TLS lookups on Path B / Path C hot paths.
//   - Large / Huge Pages (Client-Managed): WildcardNfa intentionally uses standard
//     heap allocation and does not manage OS large/huge pages internally so it remains
//     portable and privilege-free across Windows, macOS, and Linux. When deploying
//     genuinely massive active Path C pattern sets whose compiled tables exceed host
//     STLB coverage (e.g., > 6 MiB on 4 KiB-page x64 systems with tens of thousands
//     of active wildcard states), client applications can reduce dTLB pressure by
//     enabling transparent huge pages / large-page allocator backing at the process or
//     allocator level (e.g., Linux THP or huge-page-enabled mimalloc/jemalloc/tcmalloc).
//
// Concurrency & Thread-Safety Contract:
//   - MatchFirst(), MatchAll(), and TrimScratchBuffers() are lock-free and safe for
//     concurrent execution across multiple threads after Compile() succeeds (synchronized
//     via std::atomic acquire/release barriers on both x64 and ARM64).
//   - Mutating methods (AddPattern, Compile, Clear) are not thread-safe with respect to
//     each other or concurrent readers; callers must synchronize mutations externally
//     (e.g., via std::shared_mutex, RCU, or atomic shared-pointer swaps) if hot-reloading
//     patterns.
//   - All methods are noexcept and never throw C++ exceptions; allocation failures and
//     state capacity limits are reported deterministically via Status::InsufficientResources.
//
// Template Parameters:
//   TContext - Caller-supplied trivially copyable context type associated with each pattern.
//   TChar    - Input code-unit type (char, char8_t, char16_t, char32_t, or wchar_t).
//   TPolicy  - Compile-time Case & Encoding policy satisfying NfaCasePolicy<TPolicy, TChar>.
// -------------------------------------------------------------------------------------
template <typename             TContext,
          SupportedNfaChar     TChar,
          NfaCasePolicy<TChar> TPolicy>
class WildcardNfa
{
    static_assert(std::endian::native == std::endian::little,
                  "WildcardNfa SWAR/SIMD lane arithmetic requires a little-endian architecture (x64/ARM64).");

    static_assert(std::is_trivially_copyable_v<TContext>,
                  "WildcardNfa requires TContext to be trivially copyable.");

    static_assert(std::is_copy_assignable_v<TContext>,
                  "WildcardNfa requires TContext to be copy-assignable.");

    static_assert(std::atomic<bool>::is_always_lock_free,
                  "WildcardNfa requires lock-free std::atomic<bool>.");

    static_assert(std::atomic<int32_t>::is_always_lock_free,
                  "WildcardNfa requires lock-free std::atomic<int32_t>.");

    static_assert(std::atomic<uint32_t>::is_always_lock_free,
                  "WildcardNfa requires lock-free std::atomic<uint32_t>.");

public:

    using CharType       = TChar;                        // Input code-unit type accepted by AddPattern / Match* APIs
    using PolicyType     = TPolicy;                      // Compile-time case-folding and encoding policy type
    using StringViewType = std::basic_string_view<TChar>; // Non-owning string view matching CharType

    // ---------------------------------------------------------------------------------
    // Status
    //
    // Semantics:
    //   Result status codes returned by mutating and compilation methods (noexcept API).
    //   Replaces Windows kernel NTSTATUS for cross-platform user-mode portability.
    //
    // How to Use:
    //   Compare the return value of AddPattern() and Compile() against Status::Success.
    //   Handle Status::InvalidParameter for caller input/policy errors and
    //   Status::InsufficientResources for OOM or state-capacity limits.
    // ---------------------------------------------------------------------------------
    enum class Status : uint32_t
    {
        Success               = 0, // Operation completed successfully
        InvalidParameter      = 1, // Null buffer with non-zero length, oversized length, invalid scope, or policy rejection
        InsufficientResources = 2  // Heap allocation failed or compiled NFA exceeded MAX_INSTRUCTIONS
    };

    // ---------------------------------------------------------------------------------
    // WildcardScope
    //
    // Semantics:
    //   Defines boundary constraints for wildcard operators ('*' and '?') per pattern.
    //   Passed to AddPattern() to govern whether wildcards may cross path separator
    //   characters (configured via PathSeparatorMode).
    //   Note: '|' acts as the escape token for literal '*', '?', and '|' ('|*', '|?', '||').
    //
    // How to Use:
    //   - Pass WildcardScope::Default for generic strings, URLs, logs, or deep recursive
    //     path matches where '*' should consume separators freely.
    //   - Pass WildcardScope::PathSegment when matching single directory levels so
    //     patterns like "src/*.cpp" or "C:\Windows\*" do not match nested subdirectories.
    // ---------------------------------------------------------------------------------
    enum class WildcardScope : uint8_t
    {
        Default     = 0, // Wildcards can freely cross path separator boundaries
        PathSegment = 1  // Wildcards halt expansion upon encountering a path separator
    };

    // ---------------------------------------------------------------------------------
    // PathSeparatorMode
    //
    // Semantics:
    //   Defines which path separator character(s) halt WildcardScope::PathSegment
    //   wildcards ('*' and '?'). Baked into asciiMatchMask[128] during Compile() for
    //   zero match-time overhead.
    //
    // How to Use:
    //   - Pass PathSeparatorMode::Native (default) for host OS semantics ('\\' on Windows,
    //     '/' on macOS/Linux).
    //   - Pass PathSeparatorMode::Backslash or PathSeparatorMode::Slash for cross-platform
    //     processing of Windows-only or POSIX-only paths.
    //   - Pass PathSeparatorMode::Both when inputs may mix '\\' and '/' separators.
    // ---------------------------------------------------------------------------------
    enum class PathSeparatorMode : uint8_t
    {
        Native    = 0, // Platform default: '\\' on Windows, '/' on macOS/Linux
        Backslash = 1, // '\\' only (matches Windows NT kernel behavior on all platforms)
        Slash     = 2, // '/' only (POSIX path separator on all platforms)
        Both      = 3  // Both '\\' and '/' halt PathSegment wildcards
    };

private:

    // Compile-time policy characteristics driving dead-code elimination across VM & SIMD paths
    static constexpr bool IS_CASE_INSENSITIVE       = static_cast<bool>(TPolicy::isCaseInsensitive);                   // True if policy performs case/character folding
    static constexpr bool IS_UTF8                   = static_cast<bool>(TPolicy::isUtf8);                              // True if input streams RFC 3629 UTF-8 code points
    static constexpr bool IS_UTF16                  = WildcardNfaDetail::PolicyIsUtf16<TPolicy>();                     // True if 16-bit input decodes UTF-16 surrogate pairs
    static constexpr bool IS_ASCII_STANDARD_FOLD    = WildcardNfaDetail::PolicyHasStandardAsciiFold<TPolicy>();        // True if ASCII maps strictly 'a'..'z'->'A'..'Z' (enables SIMD/SWAR folding)
    static constexpr bool USES_BUILTIN_BMP_TABLE    = WildcardNfaDetail::PolicyUsesBuiltinBmpTable<TPolicy>();         // True if non-ASCII BMP scalars fold via built-in 2-stage delta trie
    static constexpr bool USES_BUILTIN_UNICODE_FOLD = WildcardNfaDetail::PolicyUsesBuiltinUnicodeFold<TPolicy>();      // True if built-in Unicode folding is active (non-ASCII only folds into ASCII {'I','S','K'})
    static constexpr bool IS_TURKISH_FOLD           = WildcardNfaDetail::PolicyIsTurkishFold<TPolicy>();               // True if Turkish/Azerbaijani dotted/dotless 'I' folding rules are active
    static constexpr bool IS_PURE_ASCII_FOLD        = WildcardNfaDetail::PolicyIsPureAsciiFoldOnly<TPolicy>();         // True if code units >= 0x80 are guaranteed untouched (zero non-ASCII fold stops)

    // Internal normalized character / code-point type stored in Trie nodes and state metadata:
    // uint32_t for real code-point-aware UTF-8 / UTF-16 modes, TChar for fixed-width modes.
    using CodePointT = std::conditional_t<IS_UTF8 || IS_UTF16, uint32_t, TChar>;

    // Single-entry ISA-specialized VM function pointer resolved at construction / Compile()
    using ExecuteVmFn = bool (*)(const WildcardNfa* NFA_RESTRICT self,
                                 const TChar* NFA_RESTRICT       text,
                                 size_t                          length,
                                 TContext* NFA_RESTRICT          outContexts,
                                 uint32_t                        maxMatches,
                                 uint32_t* NFA_RESTRICT          outMatchCount,
                                 bool                            matchFirst,
                                 WildcardNfaScratch*             externalScratch) noexcept;

    // ---------------------------------------------------------------------------------
    // Internal VM opcodes representing compiled NFA state transitions.
    // ---------------------------------------------------------------------------------
    enum class Op : uint8_t
    {
        Literal = 0, // Matches an exact CodePointT literal
        Any     = 1, // '?' - Matches any single code unit (or UTF-8/UTF-16 code point) within Scope constraints
        Star    = 2, // '*' - Self-looping zero-or-more wildcard within Scope constraints
        Accept  = 3  // Terminal accepting state for patterns not ending in '*'
    };

    // Precomputed root '*' steady-state skipping strategy
    enum class RootSteadyStateKind : uint8_t
    {
        None                   = 0, // Disabled; falls back to dynamic Word-0 steady-state analysis
        SingleExitWithNextLut  = 1, // 1 literal exit + 16-byte next-char nibble LUT prefilter (2-char skip)
        DualBroadcast          = 2, // 1 or 2 literal exits (or 1-2 UTF-8 lead bytes) via dual-broadcast SIMD / SWAR
        AsciiSetLut            = 3, // 3+ (or custom-policy) ASCII literal exits via pre-replicated 64-byte pshufb / vqtbl1q_u8 LUT
        SingleExitWithNextChar = 4, // 1 literal exit + 1 literal child (or 2-byte UTF-8 scalar) via 2-char SIMD / SWAR digraph scan
        SkipToNonAscii         = 5, // UTF-8 mode: all exits are non-ASCII (>= 0x80); skip ASCII stretches 16/32/64 B/iter
        AsciiSetTeddy2         = 6  // 3+ (or custom-policy) literal exits with literal-only children via 2-char 8-bucket Teddy LUT
    };

    // Cached dynamic Word-0 steady-state classification stored on the VM stack
    enum class DynamicSkipKind : uint8_t
    {
        None           = 0, // Cache slot empty
        Absorbing      = 1, // Self-sustained with zero exits outside states0 (fast-forward to length)
        DualBroadcast  = 2, // 1 or 2 literal exits (or 1-2 UTF-8 lead bytes) via dual-broadcast SIMD / SWAR
        SkipToNonAscii = 3, // UTF-8 mode: all exits are non-ASCII (>= 0x80)
        AsciiSetLut    = 4, // 3+ (or mixed/custom) literal exits via cached 64-byte nibble LUT + adaptive SWAR probe
        SwarFilter     = 5  // Non-literal (Op::Any) or Scalar exits via unrolled 64-bit SWAR filter cascade
    };

    // Per-call stack cache eliminating repeated Word-0 steady-state analysis and
    // BuildWord0AsciiSetLut rebuilds when the VM repeatedly re-enters the same
    // dynamic steady state across a long buffer. Keeps lastNotSteadyWord0 in a
    // separate slot so transient post-hit states never evict the pinned steady LUT.
    // Only the sentinel keys and rootLutProbeQ are zeroed on VM entry; remaining
    // fields are populated on cache miss by ClassifyWord0DynamicSteadyState before use.
    struct Word0DynamicSkipCache
    {
        uint64_t            cachedSteadyWord0;  // Last classified self-sustained Word-0 bitmask (0 if empty)
        uint64_t            lastNotSteadyWord0; // Most recent transient Word-0 bitmask that failed steady-state check
        uint64_t            exitStateMask;      // Word-0 bitmask of unpruned states able to transition outside cachedSteadyWord0
        uint64_t            exitBroadcast1;     // First broadcast exit character (or UTF-8 lead byte) for DualBroadcast
        uint64_t            exitBroadcast2;     // Second broadcast exit character (or duplicate of exitBroadcast1) for DualBroadcast
        alignas(16) uint8_t asciiLut[64];       // Pre-replicated 4x16-byte nibble LUT for dynamic AsciiSetLut SIMD skipping
        DynamicSkipKind     kind;               // Active skip strategy classified for cachedSteadyWord0
        bool                stopOnNonAscii;     // True if dynamic skipping must halt upon encountering code units >= 0x80
        uint8_t             asciiLutProbeQ;     // Adaptive inline SWAR pre-probe quad budget for dynamic AsciiSetLut
        uint8_t             rootLutProbeQ;      // Adaptive inline SWAR pre-probe quad budget for root AsciiSetLut

        NFA_FORCEINLINE Word0DynamicSkipCache() noexcept
            : cachedSteadyWord0(0),
              lastNotSteadyWord0(0),
              rootLutProbeQ(0)
        {
        }
    };

    // ---------------------------------------------------------------------------------
    // Per-start-offset descriptor for compile-time stripped leading-'?' patterns.
    // Provides an O(1) 128-bit pre-folded ASCII first-character reject mask so
    // non-matching start offsets (e.g., start == 1 for ?ZZZ_PATHC_GUARD) reject in
    // ~1 cycle without entering the VM or acquiring Path B/C scratch buffers.
    // ---------------------------------------------------------------------------------
    struct StrippedStartInfo
    {
        uint64_t firstAsciiMaskLo;  // Pre-folded ASCII 0..63 first-character mask for patterns at startCodePoints
        uint64_t firstAsciiMaskHi;  // Pre-folded ASCII 64..127 first-character mask for patterns at startCodePoints
        uint8_t  startCodePoints;   // Number of leading '?' code points stripped (1..63)
        bool     hasDefaultPattern; // true if any stripped pattern at this start uses WildcardScope::Default
        bool     hasPathSegPattern; // true if any stripped pattern at this start uses WildcardScope::PathSegment
        bool     canAcceptAtStart;  // true if a pure "??..." or "?*..." pattern at this start can accept at pos == length
        bool     hasNonAsciiStart;  // true if any stripped pattern at this start can match a code unit >= 0x80 at start
    };

    static_assert(std::is_trivially_copyable_v<StrippedStartInfo>,
                  "StrippedStartInfo must remain trivially copyable.");

    // Architectural capacity and tiered execution path constants
    static constexpr uint32_t STACK_SMALL_FAST_PATH_WORDS = 16;                               // Small stack fast-path tier (1,024 states, 256-byte buffers) minimizing L1 footprint
    static constexpr uint32_t STACK_FAST_PATH_WORDS       = 64;                               // Max 64-bit state words (4,096 states) handled on the thread stack in Path A
    static constexpr uint32_t MAX_SUPERMASK_WORDS         = 64;                               // Max 2nd-level mask words tracked by the 64-bit superMask register in Path B
    static constexpr uint32_t SUPERMASK_FAST_PATH_WORDS   = MAX_SUPERMASK_WORDS * 64;         // Max 64-bit state words (4,096 words = 262,144 states) handled in Path B
    static constexpr uint32_t MAX_HYPERMASK_SUPER_WORDS   = 16;                               // Max 3rd-level superMask words tracked by the 16-bit hyperMask register in Path C
    static constexpr uint32_t MAX_STATE_WORDS             = MAX_HYPERMASK_SUPER_WORDS * 4096; // Max 64-bit state words (65,536 words) supported by the 4-level hierarchy
    static constexpr uint32_t MAX_INSTRUCTIONS            = MAX_STATE_WORDS * 64;             // Max total NFA states/instructions (4,194,304 states) supported by the engine

    // Compile-time leading-'?' stripping limits and per-match requirement bit encoding:
    //   bits 0..5 : required stripped leading-'?' code-point offset (0..63)
    //   bit  6    : 1 iff pattern requires WildcardScope::PathSegment (no separator before start)
    static constexpr uint32_t MAX_STRIPPED_LEADING_ANY    = 63U;   // Maximum stripped leading '?' depth representable in 6-bit start offset field
    static constexpr uint32_t MAX_STRIPPED_STARTS         = 8U;    // Maximum distinct non-zero start offsets allowed in mixed deterministic stripping
    static constexpr uint8_t  MATCH_REQ_START_MASK        = 0x3FU; // Bitmask extracting the 6-bit required start code-point offset (0..63)
    static constexpr uint8_t  MATCH_REQ_PATH_SEG_BIT      = 0x40U; // Flag bit indicating WildcardScope::PathSegment (must not cross separator before start)

    static_assert(STACK_FAST_PATH_WORDS <= 64,
                  "STACK_FAST_PATH_WORDS must fit within a single 64-bit currentWordsMask register.");

    static_assert(MAX_STATE_WORDS <= (static_cast<uint32_t>(UINT16_MAX) + 1U),
                  "MAX_STATE_WORDS must fit natively in uint16_t targetWord without bit-packing.");

    static_assert((MAX_STATE_WORDS - 1U) <= static_cast<uint32_t>(UINT16_MAX),
                  "Maximum overflow target count per instruction must fit in uint16_t extraCount.");

    static_assert(((static_cast<uint64_t>(MAX_STATE_WORDS) +
                    ((MAX_STATE_WORDS + 63U) >> 6) +
                    MAX_HYPERMASK_SUPER_WORDS) * 2ULL) <= UINT32_MAX,
                  "Maximum Path C scratchWords must fit in uint32_t ScratchPool::scratchWords.");

    // High-bit flag stored in NfaInstruction::extraOffset when a state dispatches into
    // m_literalRunDescs (lower 31 bits hold the descriptor index). Safe without masking
    // in the common transition path because literal-run states always have extraCount == 0
    // (their end state's full outgoing instruction is inlined in LiteralRunDesc::endInst).
    static constexpr uint32_t NFA_INST_LITERAL_RUN_FLAG = 0x80000000U; // Bit 31 of NfaInstruction::extraOffset marking a LiteralRunDesc dispatch

    // Transient compile-time flags stored in TrieNode::flags during Compile()
    static constexpr uint8_t TRIE_FLAG_LITERAL_VISITED  = 0x01U; // Marks Trie nodes already covered by root prefix or a scanned literal chain
    static constexpr uint8_t TRIE_FLAG_LITERAL_RUN_HEAD = 0x02U; // Marks the head node of a qualifying Radix or mid-Trie literal run

    // Character width & 64-bit SWAR lane geometry:
    //   - 8-bit  (1 byte) : 8 lanes per 64-bit quad, bit-index >> 3 yields lane index 0..7
    //   - 16-bit (2 bytes): 4 lanes per 64-bit quad, bit-index >> 4 yields lane index 0..3
    //   - 32-bit (4 bytes): 2 lanes per 64-bit quad, bit-index >> 5 yields lane index 0..1
    static constexpr uint32_t CHARS_PER_QUAD      = static_cast<uint32_t>(sizeof(uint64_t) / sizeof(TChar));   // Number of TChar lanes per 64-bit register (8, 4, or 2)
    static constexpr uint32_t CHARS_PER_QUAD_MASK = CHARS_PER_QUAD - 1;                                        // Bitmask (7, 3, or 1) for modulo-CHARS_PER_QUAD tail checks
    static constexpr uint32_t LANE_BITS_SHIFT     = (sizeof(TChar) == 1) ? 3 : ((sizeof(TChar) == 2) ? 4 : 5); // Log2 of bits per lane (3 for 8-bit, 4 for 16-bit, 5 for 32-bit)
    static constexpr uint32_t SWAR_LANE_BITS      = static_cast<uint32_t>(sizeof(TChar) * 8);                  // Bit width of a single TChar lane (8, 16, or 32)
    static constexpr uint64_t SWAR_LANE_MASK      = (sizeof(TChar) == 1)                                       // Single-lane extraction bitmask (0xFF, 0xFFFF, or 0xFFFFFFFF)
        ? 0xFFULL
        : ((sizeof(TChar) == 2) ? 0xFFFFULL : 0xFFFFFFFFULL);

    // 64-bit SWAR masks parameterized at compile time for 8x8-bit, 4x16-bit, or 2x32-bit lanes
    static constexpr uint64_t SWAR_ASCII_HIGH_MASK = (sizeof(TChar) == 1) // Masks all non-ASCII bits (>= 0x80) across all lanes in a 64-bit register
        ? 0x8080808080808080ULL
        : ((sizeof(TChar) == 2) ? 0xFF80FF80FF80FF80ULL : 0xFFFFFF80FFFFFF80ULL);

    static constexpr uint64_t SWAR_LANE_ONES       = (sizeof(TChar) == 1) // Multiplier containing 1 in the LSB of each lane for broadcasting a TChar
        ? 0x0101010101010101ULL
        : ((sizeof(TChar) == 2) ? 0x0001000100010001ULL : 0x0000000100000001ULL);

    static constexpr uint64_t SWAR_LANE_MSB_MASK   = (sizeof(TChar) == 1) // Masks the most significant bit (MSB) of each lane for zero-lane detection
        ? 0x8080808080808080ULL
        : ((sizeof(TChar) == 2) ? 0x8000800080008000ULL : 0x8000000080000000ULL);

    // Pattern syntax & path separator character constants in CodePointT domain
    static constexpr CodePointT STAR_CHAR      = static_cast<CodePointT>('*');  // Zero-or-more wildcard operator character
    static constexpr CodePointT QUESTION_CHAR  = static_cast<CodePointT>('?');  // Single-character wildcard operator character
    static constexpr CodePointT ESCAPE_CHAR    = static_cast<CodePointT>('|');  // Escape prefix character for literal '*', '?', and '|'
    static constexpr CodePointT BACKSLASH_CHAR = static_cast<CodePointT>('\\'); // Windows path segment separator boundary for PathSegment
    static constexpr CodePointT SLASH_CHAR     = static_cast<CodePointT>('/');  // POSIX path segment separator boundary for PathSegment

    // ---------------------------------------------------------------------------------
    // Stores uncompiled pattern metadata added via AddPattern().
    // Holds normalized CodePointT elements (decoded uint32_t code points in UTF-8/UTF-16
    // modes, or normalized TChar code units in fixed-width modes).
    // ---------------------------------------------------------------------------------
    struct PatternEntry
    {
        CodePointT*   pattern; // Heap buffer holding normalized pattern code units / code points
        uint32_t      length;  // Length of pattern in CodePointT elements
        WildcardScope scope;   // Boundary behavior for '*' and '?' wildcards within this pattern
        TContext      context; // Caller-supplied payload returned when this pattern matches
    };

    static_assert(std::is_trivially_copyable_v<PatternEntry>,
                  "PatternEntry must remain trivially copyable.");

    // ---------------------------------------------------------------------------------
    // Compile-time Trie node used to deduplicate shared pattern prefixes.
    // ---------------------------------------------------------------------------------
    struct TrieNode
    {
        Op            op;                // State transition opcode (Literal, Any, Star, or Accept)
        WildcardScope scope;             // Wildcard boundary scope (used for Op::Any and Op::Star)
        uint8_t       flags;             // Transient compile-time flags (TRIE_FLAG_*)
        CodePointT    literal;           // Target character / code point (used when op == Op::Literal)
        uint32_t      firstChild;        // Index of first child node in trieNodes, or UINT32_MAX if leaf
        uint32_t      nextSibling;       // Index of next sibling node under the same parent, or UINT32_MAX
        uint32_t      firstMatchIdx;     // Head index in m_matchLinks if accepting state, or UINT32_MAX
        uint32_t      stateIdx;          // Assigned NFA state index (0..MAX_INSTRUCTIONS-1), or UINT32_MAX if omitted; transiently stores match list tail during BuildPrefixTrie
        uint32_t      compressedEndNode; // Final Trie node of a Radix-compressed deterministic chain, or UINT32_MAX if uncompressed
    };

    static_assert(std::is_trivially_copyable_v<TrieNode>,
                  "TrieNode must remain trivially copyable.");

    // ---------------------------------------------------------------------------------
    // Singly-linked list node mapping an accepting NFA state directly to one or more
    // caller-supplied pattern contexts (supports identical patterns with distinct IDs).
    // Inlines TContext to eliminate secondary pointer chases into m_patterns.
    // ---------------------------------------------------------------------------------
    struct MatchLinkNode
    {
        TContext context;      // Inlined caller context for a pattern terminating at this accepting state
        uint32_t nextMatchIdx; // Next index in m_matchLinks sharing the same accepting state, or UINT32_MAX
    };

    static_assert(std::is_trivially_copyable_v<MatchLinkNode>,
                  "MatchLinkNode must remain trivially copyable.");

    // ---------------------------------------------------------------------------------
    // Compact 16-byte overflow transition descriptor used when a branching Trie state's
    // epsilon-closure spans across multiple 64-bit state words (4 entries per cache line).
    // ---------------------------------------------------------------------------------
    struct ExtraTargetWord
    {
        uint64_t targetBits; // 64-bit mask of target states to activate within targetWord
        uint32_t targetWord; // Destination 64-bit state word index (0..m_stateWords64-1)
    };

    static_assert(sizeof(ExtraTargetWord) == 16,
                  "ExtraTargetWord must pack to 16 bytes (4 entries per 64-byte cache line).");

    // ---------------------------------------------------------------------------------
    // Hot 16-byte compiled NFA instruction describing a single state's outgoing
    // epsilon-closed transition bitmask (packs 4 instructions per 64-byte cache line).
    // ---------------------------------------------------------------------------------
    struct NfaInstruction
    {
        uint64_t targetBits;  // Primary 64-bit transition bitmask applied to state word targetWord
        uint32_t extraOffset; // Base index into m_extraTargets; bit 31 stores NFA_INST_LITERAL_RUN_FLAG (low 31 bits index m_literalRunDescs)
        uint16_t targetWord;  // Primary destination 64-bit state word index (0..65,535; valid when targetBits != 0)
        uint16_t extraCount;  // Number of additional overflow target words in m_extraTargets
    };

    static_assert(sizeof(NfaInstruction) == 16,
                  "NfaInstruction must pack to 16 bytes (4 entries per 64-byte cache line).");

    // ---------------------------------------------------------------------------------
    // Compact 24-byte literal-run descriptor indexed by the lower 31 bits of
    // NfaInstruction::extraOffset whenever NFA_INST_LITERAL_RUN_FLAG is set.
    // Inlines the chain end state's outgoing NfaInstruction so literal-run dispatch
    // resolves both the run slice and post-run transition from a single L2-resident
    // entry without touching m_stateMetadata or m_instructions[endState].
    // ---------------------------------------------------------------------------------
    struct LiteralRunDesc
    {
        NfaInstruction endInst;   // Outgoing transition of the chain's final state (16 bytes)
        uint32_t       runOffset; // Starting offset of the unbranched literal chain in m_literalRuns
        uint32_t       runLength; // Remaining length (in TChars / ASCII bytes) of the unbranched literal run
    };

    static_assert(sizeof(LiteralRunDesc) == 24,
                  "LiteralRunDesc must pack to 24 bytes.");

    static_assert(std::is_trivially_copyable_v<LiteralRunDesc>,
                  "LiteralRunDesc must remain trivially copyable.");

    // ---------------------------------------------------------------------------------
    // Cold per-state metadata accessed only during non-ASCII literal filtering,
    // dynamic Word-0 steady-state analysis, or match harvest (8 bytes for 1/2-byte
    // CodePointT, 12 bytes for 4-byte CodePointT).
    // ---------------------------------------------------------------------------------
    struct NfaStateMetadata
    {
        uint32_t   firstMatchIdx;   // Head index into m_matchLinks if this state is accepting, else UINT32_MAX
        CodePointT literal;         // Expected literal code unit / Unicode code point (when op == Op::Literal)
        Op         op;              // State operation type (Literal, Any, Star, or Accept)
        uint8_t    domWord0StarBit; // Nearest post-dominating Word-0 Default Op::Star bit (< 64), or 0xFF if none
    };

    // ---------------------------------------------------------------------------------
    // Per-64-state-word SWAR filter table allowing all 64 states in a word to be
    // evaluated for character compatibility in a single 64-bit bitwise AND.
    // ---------------------------------------------------------------------------------
    struct WordSwarFilter
    {
        uint64_t asciiMatchMask[128];  // Exact matching state bits for ASCII 0x00..0x7F (pre-folded via TPolicy)
        uint64_t nonAsciiWildcardMask; // Op::Star / Op::Any states with valid targets
        uint64_t nonAsciiLiteralMask;  // Op::Literal states with normalized literal >= 0x80
    };

private:

    // Cache Line 0 (Bytes 0..63): Hot read-only VM execution scalars & core table pointers
    std::atomic<bool>            m_compiled;                 // Acquire/Release flag indicating runtime NFA tables are valid
    const PathSeparatorMode      m_separatorMode;            // Active path separator policy for PathSegment wildcards
    const SimdMode               m_activeSimdMode;           // Resolved runtime SIMD backend (Scalar, Sse41, Avx2, Avx512, or Neon)
    uint8_t                      m_strippedStartCount;       // Number of distinct stripped leading-'?' start offsets (0..MAX_STRIPPED_STARTS)
    uint32_t                     m_stateWords64;             // Number of 64-bit state words required for all compiled states
    uint32_t                     m_prefixLength;             // Length in TChars of shared anchored root literal prefix (if >= CHARS_PER_QUAD)
    uint32_t                     m_stateCount;               // Number of live compiled NFA states (0..MAX_INSTRUCTIONS)

    NfaInstruction*              m_instructions;             // Heap array of hot 16-byte compiled state instructions
    NfaStateMetadata*            m_stateMetadata;            // Heap array of cold per-state metadata
    WordSwarFilter*              m_wordFilters;              // Heap array of per-word 64-bit SWAR character compatibility filters
    ExtraTargetWord*             m_extraTargets;             // Heap array of overflow transition descriptors for multi-word closures
    MatchLinkNode*               m_matchLinks;               // Heap linked-list array mapping accepting states to pattern contexts
    uint64_t*                    m_initialStates;            // Consolidated heap buffer: InitialStates[W] + AcceptStates[W] + InitialWordsMask[M] (+ InitialSuperMask[S] in Path C)

    // Cache Line 1 (Bytes 64..127): Literal-run tables, hot VM masks, lazy scratch pool & dispatcher
    TChar*                                               m_literalRuns;              // Contiguous TChar buffer storing root prefix and mid-Trie literal runs (ASCII in UTF-8, BMP in UTF-16)
    LiteralRunDesc*                                      m_literalRunDescs;          // Front-loaded L2-hot literal-run descriptors (chain heads first, sparse checkpoints at tail)
    uint64_t                                             m_initialTopMask;           // Path B: initial 3rd-level superMask; Path C: initial 4th-level hyperMask
    uint64_t                                             m_steadyStateWord0;         // Precomputed Word-0 state bitmask for root '*' steady-state skipping (0 if disabled)
    uint64_t                                             m_word0DefaultStarMask;     // Bitmask of Word-0 Default Op::Star states whose closure stays entirely in Word 0
    uint64_t                                             m_word0PermanentAcceptMask; // Bitmask of un-killable Word-0 Default Op::Star accepting states for MatchFirst early-exit
    mutable std::atomic<WildcardNfaDetail::ScratchPool*> m_scratchPool;              // Lazily materialized lock-free segmented scratch pool for Path B / Path C (nullptr for Path A or external-scratch-only use)
    ExecuteVmFn                                          m_executeVmFn;              // ISA-specialized VM entry point (zero inner-loop indirect calls; selects fast vs extended at Compile())

    // Cache Line 2+ (Bytes 128..): Root '*' broadcast constants & precomputed nibble LUT
    uint64_t                     m_starExitBroadcast1;         // First literal exit character (or UTF-8 lead byte) broadcast across all lanes of a 64-bit register
    uint64_t                     m_starExitBroadcast2;         // Second literal exit character / lead byte (DualBroadcast) or 2nd digraph char/byte (SingleExitWithNextChar)
    RootSteadyStateKind          m_rootSteadyStateKind;        // Active root '*' steady-state strategy (None, SingleExitWithNextChar/Lut, DualBroadcast, AsciiSetLut, SkipToNonAscii, AsciiSetTeddy2)
    bool                         m_rootStarStopOnNonAscii;     // true if root '*' primary scan (Broadcast / AsciiSetLut / AsciiSetTeddy2) must stop on non-ASCII code units (>= 0x80)
    bool                         m_rootStarNextStopOnNonAscii; // true if root '*' 2nd-char check (SingleExitWithNextLut / AsciiSetTeddy2) must stop on non-ASCII code units (>= 0x80)
    bool                         m_hasStart0Patterns;          // true if any pattern in the primary NFA starts at offset 0 (used when m_strippedStartCount > 0)
    alignas(16) uint8_t          m_rootStarAsciiLut[64];       // Pre-replicated 4x16-byte nibble LUT (root multi-exit set, 2-char 8-bucket Teddy LUT, or 2nd-char next-LUT prefilter)

    // Partitioned leading-'*' sub-NFA and compile-time stripped leading-'?' descriptors (nullptr unless active)
    WildcardNfa*                 m_starSubNfa;               // Partitioned sub-NFA for leading-'*' patterns in mixed anchored + leading-'*' sets
    StrippedStartInfo*           m_strippedStarts;           // Ascending-sorted per-start descriptors for stripped leading-'?' patterns
    uint8_t*                     m_matchStartReqs;           // Per-match start offset (bits 0..5) and PathSegment flag (bit 6); nullptr when no leading '?' stripped

    // Cold pattern-staging metadata & policy instance (strictly read-only during matching)
    PatternEntry*                 m_patterns;                // Dynamically resized heap array of staged pattern entries
    uint32_t                      m_patternCount;            // Current number of patterns registered via AddPattern()
    uint32_t                      m_patternCapacity;         // Allocated capacity (in entries) of m_patterns
    NFA_NO_UNIQUE_ADDRESS TPolicy m_policy;                  // Compile-time case/encoding policy (0 bytes for stateless built-in policies)

private:

    // ---------------------------------------------------------------------------------
    // Allocates an array of elementCount elements of type T without throwing exceptions.
    // Automatically supports over-aligned TContext types via C++20 std::align_val_t,
    // while using std::calloc / std::malloc for standard-aligned tables to benefit from
    // OS zero-page optimization on large zero-initialized buffers.
    // ---------------------------------------------------------------------------------
    template <typename T>
    static T* AllocateBuffer(size_t elementCount,
                             bool   zeroInit) noexcept
    {
        // Guard against zero-sized allocations and byte-size multiplication overflow
        if (elementCount == 0 || elementCount > (SIZE_MAX / sizeof(T)))
        {
            return nullptr;
        }

        size_t byteSize = elementCount * sizeof(T);

        // Route over-aligned types (e.g., alignas(32)/alignas(64) TContext) through C++20 aligned new
        if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
        {
            void* mem = ::operator new(byteSize, std::align_val_t{ alignof(T) }, std::nothrow);
            if (mem != nullptr && zeroInit)
            {
                std::memset(mem, 0, byteSize);
            }

            return static_cast<T*>(mem);
        }
        else
        {
            // Prefer std::calloc for zero-init so the OS can back large tables with demand-zero pages
            if (zeroInit)
            {
                return static_cast<T*>(std::calloc(elementCount, sizeof(T)));
            }

            return static_cast<T*>(std::malloc(byteSize));
        }
    }

    // ---------------------------------------------------------------------------------
    // Releases a buffer previously allocated via AllocateBuffer<T>().
    // ---------------------------------------------------------------------------------
    template <typename T>
    static void FreeBuffer(T* buffer) noexcept
    {
        if (buffer == nullptr)
        {
            return;
        }

        if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
        {
            ::operator delete(buffer, std::align_val_t{ alignof(T) });
        }
        else
        {
            std::free(buffer);
        }
    }

    // ---------------------------------------------------------------------------------
    // Resizes a standard-aligned buffer previously allocated via AllocateBuffer<T>()
    // without throwing exceptions. Preserves the original buffer untouched on failure.
    // ---------------------------------------------------------------------------------
    template <typename T>
    static T* ReallocateBuffer(T*     buffer,
                               size_t newElementCount) noexcept
    {
        static_assert(std::is_trivially_copyable_v<T>,
                      "ReallocateBuffer requires a trivially copyable type.");

        static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                      "ReallocateBuffer supports standard-aligned types only.");

        // Guard against zero-sized reallocation and byte-size overflow
        if (newElementCount == 0 || newElementCount > (SIZE_MAX / sizeof(T)))
        {
            return nullptr;
        }

        return static_cast<T*>(std::realloc(buffer, newElementCount * sizeof(T)));
    }

    // ---------------------------------------------------------------------------------
    // Out-of-line scratch acquisition helper shared by all SIMD backend instantiations
    // for Path B and Path C. Tries the thread's warm home slot inline before falling
    // back to ScratchPool::Acquire(), and lazily materializes m_scratchPool on first
    // internal-pool call so Path A and external-scratch-only NFAs allocate zero pool memory.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE uint64_t* AcquireScratchBuffer(size_t                                        scratchWords,
                                                WildcardNfaDetail::ScratchSlot*& NFA_RESTRICT outSlot) const noexcept
    {
        outSlot = nullptr;

        WildcardNfaDetail::ScratchPool* pool = m_scratchPool.load(std::memory_order_acquire);
        if (pool != nullptr) [[likely]]
        {
            // Fast path: 1-shot home-slot acquisition avoids multi-slot pool probing
            if (uint64_t* fastBuf = pool->TryAcquireFast(outSlot)) [[likely]]
            {
                return fastBuf;
            }

            return pool->Acquire(outSlot);
        }

        // Lazily materialize and publish the lock-free ScratchPool on first internal-pool use
        pool = WildcardNfaDetail::ScratchPool::CreateAndPublish(m_scratchPool, static_cast<uint32_t>(scratchWords));
        if (pool != nullptr)
        {
            return pool->Acquire(outSlot);
        }

        // OOM fallback: allocate a standalone zeroed buffer freed directly by the caller (outSlot == nullptr)
        return WildcardNfaDetail::AllocateScratchMemory(scratchWords);
    }

    // ---------------------------------------------------------------------------------
    // Portable C++20 trailing-zero bit scan delegating to WildcardNfaDetail.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t BitScanForward64(uint64_t mask) noexcept
    {
        return WildcardNfaDetail::BitScanForward64(mask);
    }

    // ---------------------------------------------------------------------------------
    // Returns the number of 64-bit hierarchy mask words required to track m_stateWords64.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t GetActiveMaskWords64() const noexcept
    {
        // Divide by 64 rounding up: each 2nd-level mask word tracks 64 state words
        return (m_stateWords64 + 63) >> 6;
    }

    // ---------------------------------------------------------------------------------
    // Returns a pointer to the accepting-state bitvector stored immediately after
    // the initial-state bitvector in the consolidated m_initialStates allocation.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t* GetAcceptStates() const noexcept
    {
        // AcceptStates occupies words [m_stateWords64 .. 2*m_stateWords64 - 1]
        return m_initialStates + m_stateWords64;
    }

    // ---------------------------------------------------------------------------------
    // Returns a pointer to the 2-level initial active word mask array stored after
    // the accepting-state bitvector in the consolidated m_initialStates allocation.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t* GetInitialWordsMask() const noexcept
    {
        // InitialWordsMask immediately follows InitialStates[W] and AcceptStates[W]
        return m_initialStates + (static_cast<size_t>(m_stateWords64) * 2);
    }

    // ---------------------------------------------------------------------------------
    // Returns the number of 64-bit 3rd-level superMask words required for Path C
    // (> 4,096 state words), or 0 for Path A / Path B.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t GetSuperMaskWords64() const noexcept
    {
        if (m_stateWords64 <= SUPERMASK_FAST_PATH_WORDS)
        {
            return 0U;
        }

        // Divide activeMaskWords64 by 64 rounding up: each 3rd-level superMask word tracks 64 mask words
        return (GetActiveMaskWords64() + 63U) >> 6;
    }

    // ---------------------------------------------------------------------------------
    // Returns a pointer to the 3rd-level initial superMask array appended after
    // InitialWordsMask[M] in the consolidated m_initialStates allocation (valid
    // strictly when Path C is active: m_stateWords64 > SUPERMASK_FAST_PATH_WORDS).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t* GetInitialSuperMask() const noexcept
    {
        return GetInitialWordsMask() + GetActiveMaskWords64();
    }

    // ---------------------------------------------------------------------------------
    // Returns true if Word 0 is the sole initially active state word across all
    // hierarchy levels (used by ConfigureStarSteadyStateSkip).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool HasOnlyWord0InitialStates() const noexcept
    {
        if (m_initialTopMask != 1ULL || GetInitialWordsMask()[0] != 1ULL)
        {
            return false;
        }

        // In Path C, m_initialTopMask is the L4 hyperMask; also confirm L3 superMask[0] == 1
        if (m_stateWords64 > SUPERMASK_FAST_PATH_WORDS &&
            GetInitialSuperMask()[0] != 1ULL)
        {
            return false;
        }

        return true;
    }

    // ---------------------------------------------------------------------------------
    // Tests whether an ASCII code point (0..127) acts as a path segment separator under
    // the configured m_separatorMode. Evaluated at Compile() time and during stripped
    // leading-'?' prefix advancement.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool IsPathSeparatorAscii(uint32_t code) const noexcept
    {
        switch (m_separatorMode)
        {
            case PathSeparatorMode::Backslash:
                return (code == static_cast<uint32_t>(BACKSLASH_CHAR));

            case PathSeparatorMode::Slash:
                return (code == static_cast<uint32_t>(SLASH_CHAR));

            case PathSeparatorMode::Both:
                return (code == static_cast<uint32_t>(BACKSLASH_CHAR) ||
                        code == static_cast<uint32_t>(SLASH_CHAR));

            case PathSeparatorMode::Native:
            default:
#if defined(_WIN32)
                return (code == static_cast<uint32_t>(BACKSLASH_CHAR));
#else
                return (code == static_cast<uint32_t>(SLASH_CHAR));
#endif
        }
    }

    // ---------------------------------------------------------------------------------
    // Zero-extends a CodePointT or TChar to uint32_t / uint64_t without sign-extension.
    // ---------------------------------------------------------------------------------
    template <typename CharOrCpT>
    static NFA_FORCEINLINE uint32_t ToUnsignedCode(CharOrCpT ch) noexcept
    {
        return WildcardNfaDetail::ToUnsignedCode(ch);
    }

    template <typename CharOrCpT>
    static NFA_FORCEINLINE uint64_t ToUint64Code(CharOrCpT ch) noexcept
    {
        return static_cast<uint64_t>(ToUnsignedCode(ch));
    }

    // ---------------------------------------------------------------------------------
    // Returns true if normalized literal lit can be matched by any non-ASCII input code
    // unit (>= 0x80) under TPolicy.
    // For built-in Unicode folding (UTF-8, UTF-16, and UTF-32, both standard and
    // Turkish), Unicode 1:1 uppercase only maps non-ASCII scalars to ASCII {'I'
    // (U+0131), 'S' (U+017F), 'K' (U+212A)}, so patterns excluding those
    // exits safely scan past non-ASCII stretches at full SIMD speed. Arbitrary
    // NfaCustomCasePolicy functors remain conservatively true.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool LiteralRequiresNonAsciiStop(CodePointT lit) noexcept
    {
        uint32_t code = ToUnsignedCode(lit);
        if (code >= 0x80U)
        {
            return true;
        }

        if constexpr (IS_CASE_INSENSITIVE && !IS_PURE_ASCII_FOLD)
        {
            if constexpr (USES_BUILTIN_UNICODE_FOLD)
            {
                // Exact 3 ASCII uppercase targets reachable from non-ASCII 1:1 Unicode folds
                return (code == static_cast<uint32_t>('I') ||
                        code == static_cast<uint32_t>('S') ||
                        code == static_cast<uint32_t>('K'));
            }
            else
            {
                // Arbitrary custom functor may fold any non-ASCII scalar into any ASCII literal
                return true;
            }
        }
        else
        {
            return false;
        }
    }

    // ---------------------------------------------------------------------------------
    // Performs an unaligned-safe 64-bit (8-CHAR, 4-UTF16, or 2-UTF32) load directly into
    // a register. Compiles down to a single 64-bit MOV/LDR instruction on x64/ARM64.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t Read64Safe(const TChar* text) noexcept
    {
        uint64_t quad = 0;
        // std::memcpy avoids undefined behavior from unaligned pointer dereferences
        std::memcpy(&quad, text, sizeof(uint64_t));
        return quad;
    }

    // ---------------------------------------------------------------------------------
    // Checks whether an entire 64-bit SWAR block (8 8-bit, 4 16-bit, or 2 32-bit lanes)
    // contains only ASCII code units (< 0x80).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool IsAsciiSwar(uint64_t quad) noexcept
    {
        // Any code unit >= 0x80 sets at least one bit covered by SWAR_ASCII_HIGH_MASK
        return (quad & SWAR_ASCII_HIGH_MASK) == 0;
    }

    // ---------------------------------------------------------------------------------
    // Branchless 8-byte ASCII case-folding across all 0x00..0xFF byte values.
    // Clearing bit 7 prevents cross-byte carries from high bytes (>= 0x80), while
    // masking with ~quad guarantees high bytes (>= 0x80) are never modified.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t SwarUpcaseAsciiBytes8(uint64_t quad) noexcept
    {
        uint64_t low7    = quad & 0x7F7F7F7F7F7F7F7FULL; // Clear MSBs so additions cannot carry across lanes
        uint64_t geA     = low7 + 0x1F1F1F1F1F1F1F1FULL; // Sets bit 7 iff low7 >= 'a' (0x61 + 0x1F == 0x80)
        uint64_t gtZ     = low7 + 0x0505050505050505ULL; // Sets bit 7 iff low7 >  'z' (0x7B + 0x05 == 0x80)
        uint64_t isLower = (geA & ~gtZ & ~quad) & 0x8080808080808080ULL;

        // Flip bit 5 (0x20) exclusively on lowercase ASCII bytes ('a'..'z' -> 'A'..'Z')
        return quad ^ (isLower >> 2);
    }

    // ---------------------------------------------------------------------------------
    // Case-folds a purely ASCII 64-bit SWAR block (8 8-bit, 4 16-bit, or 2 32-bit lanes)
    // inline via universal branchless bitwise range arithmetic.
    // Precondition: IsAsciiSwar(quad) == true so every byte is <= 0x7F (zero carries).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t ToUpperSwarAscii(uint64_t quad) noexcept
    {
        uint64_t geA     = quad + 0x1F1F1F1F1F1F1F1FULL; // Sets bit 7 iff byte >= 'a' (0x80 - 'a')
        uint64_t gtZ     = quad + 0x0505050505050505ULL; // Sets bit 7 iff byte >  'z' (0x80 - '{')
        uint64_t isLower = (geA & ~gtZ) & 0x8080808080808080ULL;

        // Flip bit 5 (0x20) on lowercase lanes (high bytes of 16/32-bit ASCII lanes are 0x00, so unaffected)
        return quad ^ (isLower >> 2);
    }

    // ---------------------------------------------------------------------------------
    // Shared built-in BMP/supplementary uppercase lookup helper used by cold non-ASCII
    // quad paths (SwarUpcaseQuadFallback and FindFirstMatchingNonAsciiQuad).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t LookupBuiltinUpcase(const WildcardNfaDetail::BmpUpcaseTrie& trie,
                                                        uint32_t                                code) noexcept
    {
        if constexpr (sizeof(TChar) == 2)
        {
            // Branchless BMP lookup directly in runtime two-stage delta trie
            return static_cast<uint32_t>(trie.Lookup(static_cast<uint16_t>(code)));
        }
        else
        {
            // UTF-32 lookup: O(1) BMP trie for <= 0xFFFF, Plane 1 trie / OS fallback >= 0x10000
            return (code <= 0xFFFFU)
                ? static_cast<uint32_t>(trie.Lookup(static_cast<uint16_t>(code)))
                : WildcardNfaDetail::UpcaseSupplementaryCodePoint(code);
        }
    }

    // ---------------------------------------------------------------------------------
    // Maps a non-ASCII CodePointT (precondition: ToUnsignedCode(ch) >= 0x80) via TPolicy
    // without repeating the ASCII check already performed on the VM hot path.
    // In UTF-8 / UTF-16 modes, malformed sentinels (> 0x10FFFF) bypass TPolicy untouched.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE CodePointT FoldNonAsciiCodePoint(CodePointT ch) const noexcept
    {
        if constexpr (USES_BUILTIN_BMP_TABLE)
        {
            if constexpr (sizeof(CodePointT) == 2)
            {
                return static_cast<CodePointT>(WildcardNfaDetail::UpcaseBmpChar(static_cast<uint16_t>(ch)));
            }
            else
            {
                return static_cast<CodePointT>(WildcardNfaDetail::UpcaseCodePoint32(static_cast<uint32_t>(ch)));
            }
        }
        else if constexpr (IS_UTF8 || IS_UTF16)
        {
            // Never pass private invalid-UTF-8/UTF-16 sentinels (> 0x10FFFF) to user custom functors
            if (ch <= 0x10FFFFU) [[likely]]
            {
                return m_policy(ch);
            }

            return ch;
        }
        else
        {
            return m_policy(ch);
        }
    }

    // ---------------------------------------------------------------------------------
    // Decodes a single UTF-8 or UTF-16 code point from text[offset..length), advances
    // offset, and applies TPolicy normalization to both ASCII and non-ASCII values when
    // IS_CASE_INSENSITIVE is true (shared by AddPattern() and VerifyMultiUnitRunFallback()).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t DecodeAndFoldMultiUnitSymbol(const TChar* NFA_RESTRICT text,
                                                          size_t                    length,
                                                          size_t& NFA_RESTRICT      offset) const noexcept
    {
        static_assert(IS_UTF8 || IS_UTF16);

        uint32_t firstUnit = ToUnsignedCode(text[offset]);
        if (firstUnit < 0x80U) [[likely]]
        {
            offset += 1;
            if constexpr (IS_CASE_INSENSITIVE)
            {
                return m_policy(firstUnit);
            }

            return firstUnit;
        }

        // Delegate multi-byte UTF-8 or non-ASCII/surrogate UTF-16 decoding and folding
        return ReadNextNormalizedSymbol(text, length, offset);
    }

    // ---------------------------------------------------------------------------------
    // Unrolled slow-path evaluation fallback for fixed-width SWAR blocks containing
    // non-ASCII code units (>= 0x80). Excluded from inline to preserve L1 cache density.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE uint64_t SwarUpcaseQuadFallback(uint64_t quad) const noexcept
    {
        static_assert(!IS_UTF8 && IS_CASE_INSENSITIVE && (!IS_UTF16 || USES_BUILTIN_BMP_TABLE));

        uint64_t folded = 0;

        if constexpr (USES_BUILTIN_BMP_TABLE)
        {
            const WildcardNfaDetail::BmpUpcaseTrie& trie = WildcardNfaDetail::GetBmpUpcaseTrie();

            // Constant-count loop fully unrolls across 4x16-bit or 2x32-bit lanes
            for (uint32_t lane = 0; lane < CHARS_PER_QUAD; lane++)
            {
                uint32_t shift  = lane * SWAR_LANE_BITS;
                uint32_t code   = static_cast<uint32_t>((quad >> shift) & SWAR_LANE_MASK);
                uint32_t mapped = LookupBuiltinUpcase(trie, code);
                folded         |= (static_cast<uint64_t>(mapped) << shift);
            }
        }
        else
        {
            for (uint32_t lane = 0; lane < CHARS_PER_QUAD; lane++)
            {
                uint32_t shift = lane * SWAR_LANE_BITS;
                TChar    ch    = static_cast<TChar>((quad >> shift) & SWAR_LANE_MASK);
                folded        |= (ToUint64Code(m_policy(ch)) << shift);
            }
        }

        return folded;
    }

    // ---------------------------------------------------------------------------------
    // SWAR Optimization 1: Upcases a 64-bit block of CHARS_PER_QUAD fixed-width code
    // units simultaneously in-register under a standard-ASCII-folding policy.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t SwarUpcaseQuad(uint64_t quad) const noexcept
    {
        static_assert(!IS_UTF8 && IS_ASCII_STANDARD_FOLD);

        if constexpr (sizeof(TChar) == 1 && IS_PURE_ASCII_FOLD)
        {
            // NfaAsciiCaseFoldPolicy leaves bytes >= 0x80 untouched: 100% branchless
            return SwarUpcaseAsciiBytes8(quad);
        }
        else
        {
            // Fast path: branchless in-register case-folding when all lanes are standard ASCII
            if (IsAsciiSwar(quad)) [[likely]]
            {
                return ToUpperSwarAscii(quad);
            }

            // Slow path: per-lane O(1) BMP table or custom policy evaluation for >= 0x80
            return SwarUpcaseQuadFallback(quad);
        }
    }

    // ---------------------------------------------------------------------------------
    // Loads CHARS_PER_QUAD fixed-width characters (64 bits) from text and applies SWAR
    // case-folding when IS_CASE_INSENSITIVE is true.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t ReadNormalizedQuad(const TChar* text) const noexcept
    {
        static_assert(!IS_UTF8 && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD));

        uint64_t quad = Read64Safe(text);
        if constexpr (IS_CASE_INSENSITIVE)
        {
            return SwarUpcaseQuad(quad);
        }
        else
        {
            return quad;
        }
    }

    // ---------------------------------------------------------------------------------
    // SWAR Optimization 1B: Normalizes an arbitrary-length fixed-width pattern buffer
    // CHARS_PER_QUAD characters (64 bits) at a time during AddPattern() staging.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE void NormalizeFixedPatternBuffer(TChar* NFA_RESTRICT       dst,
                                                     const TChar* NFA_RESTRICT src,
                                                     size_t                    count) const noexcept
    {
        static_assert(!IS_UTF8 && !IS_UTF16 && IS_CASE_INSENSITIVE);

        if constexpr (IS_ASCII_STANDARD_FOLD)
        {
            size_t i = 0;
            for (; i + CHARS_PER_QUAD <= count; i += CHARS_PER_QUAD)
            {
                uint64_t quad = SwarUpcaseQuad(Read64Safe(src + i));
                std::memcpy(dst + i, &quad, sizeof(uint64_t));
            }

            // Scalar tail for final 0..(CHARS_PER_QUAD - 1) code units
            for (; i < count; i++)
            {
                dst[i] = m_policy(src[i]);
            }
        }
        else
        {
            for (size_t i = 0; i < count; i++)
            {
                dst[i] = m_policy(src[i]);
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Mycroft zero-lane detector: sets the MSB of the lowest zero lane in val
    // (0 if no lane is zero; BitScanForward64(mask) >> LANE_BITS_SHIFT yields the exact
    // 0..(CHARS_PER_QUAD-1) index of the first zero lane).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t SwarHasZeroLane64(uint64_t val) noexcept
    {
        return ((val - SWAR_LANE_ONES) & ~val & SWAR_LANE_MSB_MASK);
    }

    // ---------------------------------------------------------------------------------
    // Branchless 4-lane UTF-16 surrogate detector (0xD800..0xDFFF): returns non-zero
    // iff any 16-bit lane in quad satisfies (lane & 0xF800) == 0xD800.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t SwarHasSurrogate16(uint64_t quad) noexcept
    {
        static_assert(sizeof(TChar) == 2);
        // Masking with 0xF800 collapses both high (0xD800..0xDBFF) and low (0xDC00..0xDFFF) surrogates to 0xD800
        return SwarHasZeroLane64((quad & 0xF800F800F800F800ULL) ^ 0xD800D800D800D800ULL);
    }

    // ---------------------------------------------------------------------------------
    // SWAR Optimization 2: Tests whether any of the CHARS_PER_QUAD lanes (8 8-bit,
    // 4 16-bit, or 2 32-bit) in quad matches the broadcast character in broadcastChar
    // (ToUint64Code(ch) * SWAR_LANE_ONES).
    // Returns the 64-bit MSB lane mask (0 if no lane matches; otherwise BitScanForward64
    // shifted right by LANE_BITS_SHIFT yields the exact 0..(CHARS_PER_QUAD-1) lane index).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint64_t SwarHasChar64(uint64_t quad,
                                                  uint64_t broadcastChar) noexcept
    {
        // XOR produces 0 in any lane matching broadcastChar.
        // Mycroft zero-lane detection sets the MSB of the first zero lane.
        return SwarHasZeroLane64(quad ^ broadcastChar);
    }

    // ---------------------------------------------------------------------------------
    // Unified inline 64-bit SWAR scanning loop handling DualOr, NextChar (exact 2-char
    // digraph via single combined zero-lane test), and NextLut for < MIN_SIMD_BYTES
    // spans, post-SIMD tails, and SimdMode::Scalar.
    // StopOnNonAscii controls whether UTF-8 CI stops on bytes >= 0x80 (false allows
    // skipping non-ASCII stretches when active ASCII exits exclude {'I', 'S', 'K'}).
    // ---------------------------------------------------------------------------------
    template <WildcardNfaDetail::BroadcastScanMode Mode, bool StopOnNonAscii = false>
    NFA_FORCEINLINE void SkipBroadcastSwarTail(const TChar* NFA_RESTRICT   text,
                                               size_t                      length,
                                               uint64_t                    exit1,
                                               uint64_t                    exit2,
                                               const uint8_t* NFA_RESTRICT nextLut16,
                                               bool                        stopOnNonAscii2,
                                               size_t& NFA_RESTRICT        offset) const noexcept
    {
        static_assert(!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD);
        (void)exit2;
        (void)nextLut16;
        (void)stopOnNonAscii2;

        // NextChar and NextLut peek 1 element ahead (cursor + 1 / cursor + lane + 1), requiring +1 guard element
        constexpr bool   IS_NEXT_CHAR    = (Mode == WildcardNfaDetail::BroadcastScanMode::NextChar);
        constexpr bool   IS_DUAL_OR      = (Mode == WildcardNfaDetail::BroadcastScanMode::DualOr);
        constexpr bool   NEEDS_LOOKAHEAD = (Mode != WildcardNfaDetail::BroadcastScanMode::DualOr);
        constexpr size_t GUARD           = CHARS_PER_QUAD + (NEEDS_LOOKAHEAD ? 1U : 0U);

        TChar mask1Char   = 0;
        TChar target1Char = 0;
        TChar mask2Char   = 0;
        TChar target2Char = 0;

        // Precompute single-op bit-5 case masks ('A'..'Z' -> OR 0x20 compares against lowercase target)
        WildcardNfaDetail::ComputeAsciiCaseMaskAndTarget<IS_CASE_INSENSITIVE, TChar>(
            static_cast<TChar>(exit1), mask1Char, target1Char);

        WildcardNfaDetail::ComputeAsciiCaseMaskAndTarget<IS_CASE_INSENSITIVE, TChar>(
            static_cast<TChar>(exit2), mask2Char, target2Char);

        [[maybe_unused]] const uint64_t mask1   = ToUint64Code(mask1Char)   * SWAR_LANE_ONES;
        [[maybe_unused]] const uint64_t target1 = ToUint64Code(target1Char) * SWAR_LANE_ONES;
        [[maybe_unused]] const uint64_t mask2   = ToUint64Code(mask2Char)   * SWAR_LANE_ONES;
        [[maybe_unused]] const uint64_t target2 = ToUint64Code(target2Char) * SWAR_LANE_ONES;
        [[maybe_unused]] const bool     hasTwo  = IS_DUAL_OR && (exit1 != exit2);

        [[maybe_unused]] auto matchExact = [&](uint64_t a0, uint64_t a1) noexcept -> uint64_t
        {
            if constexpr (IS_NEXT_CHAR)
            {
                // Bitwise OR of two lane XORs is 0 iff BOTH adjacent characters match their targets
                return SwarHasZeroLane64((a0 ^ exit1) | (a1 ^ exit2));
            }
            else
            {
                (void)a1;
                uint64_t m = SwarHasChar64(a0, exit1);
                if constexpr (IS_DUAL_OR)
                {
                    if (hasTwo)
                    {
                        m |= SwarHasChar64(a0, exit2);
                    }
                }

                return m;
            }
        };

        [[maybe_unused]] auto matchAsciiCi = [&](uint64_t a0, uint64_t a1) noexcept -> uint64_t
        {
            if constexpr (IS_NEXT_CHAR)
            {
                return SwarHasZeroLane64(((a0 | mask1) ^ target1) | ((a1 | mask2) ^ target2));
            }
            else
            {
                (void)a1;
                uint64_t m = SwarHasZeroLane64((a0 | mask1) ^ target1);
                if constexpr (IS_DUAL_OR)
                {
                    if (hasTwo)
                    {
                        m |= SwarHasZeroLane64((a0 | mask2) ^ target2);
                    }
                }

                return m;
            }
        };

        size_t cursor = offset;

        while (cursor + GUARD <= length)
        {
            uint64_t q0 = Read64Safe(text + cursor);
            uint64_t q1 = 0;
            if constexpr (IS_NEXT_CHAR)
            {
                q1 = Read64Safe(text + cursor + 1);
            }

            uint64_t zeroMask = 0;

            if constexpr (!IS_CASE_INSENSITIVE)
            {
                // Exact mode (including UTF-8 exact: ASCII bytes < 0x80 and lead bytes >= 0xC0 never occur as continuations)
                zeroMask = matchExact(q0, q1);
            }
            else if constexpr (IS_UTF8)
            {
                zeroMask = matchAsciiCi(q0, q1);
                if constexpr (StopOnNonAscii)
                {
                    // Stop on whichever appears first: a matching ASCII exit or a UTF-8 non-ASCII byte >= 0x80
                    zeroMask |= (IS_NEXT_CHAR ? (q0 | q1) : q0) & 0x8080808080808080ULL;
                }
            }
            else if constexpr (IS_PURE_ASCII_FOLD)
            {
                zeroMask = matchAsciiCi(q0, q1);
            }
            else if (IsAsciiSwar(IS_NEXT_CHAR ? (q0 | q1) : q0)) [[likely]]
            {
                zeroMask = matchAsciiCi(q0, q1);
            }
            else [[unlikely]]
            {
                if constexpr (IS_UTF16 && !USES_BUILTIN_BMP_TABLE)
                {
                    // Custom UTF-16 functor operates on decoded scalar values; yield to scalar VM
                    break;
                }
                else
                {
                    if constexpr (IS_UTF16)
                    {
                        // Halt SWAR skipping on any surrogate code unit so pairs are decoded intact
                        uint64_t surr = SwarHasSurrogate16(q0);
                        if constexpr (IS_NEXT_CHAR)
                        {
                            surr |= SwarHasSurrogate16(q1);
                        }

                        if (surr != 0)
                        {
                            break;
                        }
                    }

                    q0 = SwarUpcaseQuad(q0);
                    if constexpr (IS_NEXT_CHAR)
                    {
                        q1 = SwarUpcaseQuad(q1);
                    }

                    zeroMask = matchExact(q0, q1);
                }
            }

            // No lane matched (and no UTF-8 stop byte); advance by a full 64-bit quad
            if (zeroMask == 0)
            {
                cursor += CHARS_PER_QUAD;
                continue;
            }

            // Shifting the matching MSB bit position right by LANE_BITS_SHIFT
            // (>> 3 for 8-bit, >> 4 for 16-bit, >> 5 for 32-bit) yields the exact lane offset.
            size_t lane = static_cast<size_t>(BitScanForward64(zeroMask) >> LANE_BITS_SHIFT);

            if constexpr (Mode == WildcardNfaDetail::BroadcastScanMode::NextLut)
            {
                if constexpr (IS_UTF8 && IS_CASE_INSENSITIVE && StopOnNonAscii)
                {
                    // Stop directly on non-ASCII lead byte before peeking nextLut16
                    if (static_cast<uint8_t>(text[cursor + lane]) >= 0x80U)
                    {
                        cursor += lane;
                        break;
                    }
                }

                if (WildcardNfaDetail::MatchesNextLut(text[cursor + lane + 1], nextLut16, stopOnNonAscii2))
                {
                    cursor += lane;
                    break;
                }

                // Non-matching 2nd character: advance past the rejected lane
                cursor += lane + 1;
            }
            else
            {
                cursor += lane;
                break;
            }
        }

        offset = cursor;
    }

    // ---------------------------------------------------------------------------------
    // Sets the exact bit(s) in a 16-byte ASCII nibble LUT (16 bytes x 8 bits = 128 bits)
    // for an ASCII code point (< 0x80), mirroring 'A'..'Z' to 'a'..'z' under standard
    // case-insensitive policies.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE void AddAsciiCodeToNibbleLut(uint8_t* NFA_RESTRICT lut16,
                                                        uint32_t              code) noexcept
    {
        // Low 4 bits select the byte slot (0..15); high 3 bits select the bit position (0..7)
        lut16[code & 0x0FU] |= static_cast<uint8_t>(1U << (code >> 4));

        if constexpr (IS_CASE_INSENSITIVE)
        {
            if (code >= 'A' && code <= 'Z')
            {
                uint32_t lower = code + ('a' - 'A');
                lut16[lower & 0x0FU] |= static_cast<uint8_t>(1U << (lower >> 4));
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Builds a 16-byte nibble lookup table (16 bytes x 8 bits = exact 128-bit ASCII set)
    // and pre-replicates it across 64 bytes for pshufb / vqtbl1q_u8 matching all ASCII
    // characters accepted by exitStateMask in Word 0. Pre-replication lets AVX2 (32 B)
    // and AVX-512 (64 B) load directly without stack staging or store-to-load stalls.
    // Uses an O(popcount) state walk for exact/standard-ASCII policies and falls back
    // to scanning asciiMatchMask[0..127] for arbitrary custom policies.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE void BuildWord0AsciiSetLut(uint64_t              exitStateMask,
                                               uint8_t* NFA_RESTRICT outLut64) const noexcept
    {
        std::memset(outLut64, 0, 16);

        if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
        {
            const NfaStateMetadata* NFA_RESTRICT stateMetadata = m_stateMetadata;
            uint64_t                             walk          = exitStateMask;

            while (walk != 0)
            {
                uint32_t bit  = BitScanForward64(walk);
                walk &= (walk - 1);

                uint32_t code = ToUnsignedCode(stateMetadata[bit].literal);
                if (code < 0x80U)
                {
                    AddAsciiCodeToNibbleLut(outLut64, code);
                }
            }
        }
        else
        {
            // Non-standard policy (e.g., Turkish or custom table): harvest exact accepted ASCII bytes from filter0
            const WordSwarFilter& filter0 = m_wordFilters[0];
            for (uint32_t c = 0; c < 128; c++)
            {
                if ((filter0.asciiMatchMask[c] & exitStateMask) != 0)
                {
                    outLut64[c & 0x0FU] |= static_cast<uint8_t>(1U << (c >> 4));
                }
            }
        }

        // Pre-replicate across 64 bytes once so AVX2 (32 B) and AVX-512 (64 B) load
        // directly without stack staging or store-to-load forwarding stalls.
        std::memcpy(outLut64 + 16, outLut64, 16);
        std::memcpy(outLut64 + 32, outLut64, 32);
    }

    // ---------------------------------------------------------------------------------
    // SWAR Optimization 4: Filters a 64-bit active state word in O(1) time so that only
    // states matching ch and possessing valid outgoing transitions remain set.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint64_t FilterActiveStatesSwar(uint32_t   wordIdx,
                                                    uint64_t   activeStates,
                                                    CodePointT ch) const noexcept
    {
        const WordSwarFilter& NFA_RESTRICT filter = m_wordFilters[wordIdx];
        uint32_t                           code   = ToUnsignedCode(ch);

        // O(1) bitmask lookup for all standard ASCII characters (0x00..0x7F)
        if (code < 0x80U)
        {
            return activeStates & filter.asciiMatchMask[code];
        }

        // For non-ASCII characters (>= 0x80), all active wildcards automatically match
        // (since neither '\\' nor '/' is >= 0x80), and only non-ASCII literals need checking.
        uint64_t result      = activeStates & filter.nonAsciiWildcardMask;
        uint64_t literalCand = activeStates & filter.nonAsciiLiteralMask;

        if (literalCand != 0)
        {
            const NfaStateMetadata* NFA_RESTRICT stateMetadata = m_stateMetadata;
            uint32_t                             baseStateIdx  = wordIdx << 6;

            // Iterate over active non-ASCII literal states using Kernighan bit-clearing
            while (literalCand != 0)
            {
                uint32_t bit = BitScanForward64(literalCand);
                literalCand &= (literalCand - 1);

                if (stateMetadata[baseStateIdx + bit].literal == ch)
                {
                    result |= (1ULL << bit);
                }
            }
        }

        return result;
    }

    // ---------------------------------------------------------------------------------
    // Cold non-ASCII fallback for TryProbeQuadsSwar (precondition: !IsAsciiSwar(quad)).
    // Outlined once per WildcardNfa instantiation so non-ASCII folding and per-lane
    // FilterActiveStatesSwar loops are never replicated into hot ASCII probe/tail loops.
    // Folds only lanes >= 0x80 lazily (matching ReadNextNormalizedSymbol semantics).
    // In UTF-16 mode, halts on any surrogate lane for exact pair decoding.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE bool FindFirstMatchingNonAsciiQuad(uint64_t             quad,
                                                    uint64_t             exitStateMask,
                                                    size_t& NFA_RESTRICT matchedLane) const noexcept
    {
        static_assert(!IS_UTF8);

        [[maybe_unused]] const WildcardNfaDetail::BmpUpcaseTrie* bmpTrie = nullptr;
        if constexpr (IS_CASE_INSENSITIVE && USES_BUILTIN_BMP_TABLE)
        {
            bmpTrie = &WildcardNfaDetail::GetBmpUpcaseTrie();
        }

        for (uint32_t lane = 0; lane < CHARS_PER_QUAD; lane++)
        {
            TChar    rawCh = static_cast<TChar>((quad >> (lane * SWAR_LANE_BITS)) & SWAR_LANE_MASK);
            uint32_t code  = ToUnsignedCode(rawCh);

            if constexpr (IS_UTF16)
            {
                if ((code & 0xF800U) == 0xD800U) [[unlikely]]
                {
                    // Halt quad skipping on a UTF-16 surrogate boundary
                    matchedLane = lane;
                    return true;
                }
            }

            CodePointT sym = IS_UTF16 ? static_cast<CodePointT>(code) : static_cast<CodePointT>(rawCh);

            if constexpr (IS_CASE_INSENSITIVE && !IS_PURE_ASCII_FOLD)
            {
                // Fold only non-ASCII lanes; ASCII lanes (< 0x80) are pre-folded in asciiMatchMask[128]
                if (code >= 0x80U)
                {
                    if constexpr (USES_BUILTIN_BMP_TABLE)
                    {
                        sym = static_cast<CodePointT>(LookupBuiltinUpcase(*bmpTrie, code));
                    }
                    else
                    {
                        sym = FoldNonAsciiCodePoint(sym);
                    }
                }
            }

            if (FilterActiveStatesSwar(0, exitStateMask, sym) != 0)
            {
                matchedLane = lane;
                return true;
            }
        }

        return false;
    }

    // ---------------------------------------------------------------------------------
    // Pure-ASCII fast-path lane tester (precondition: IsAsciiSwar(quad) == true).
    // Loads all CHARS_PER_QUAD entries from m_wordFilters[0].asciiMatchMask in parallel
    // and tests their bitwise OR with a single branch, eliminating per-lane (< 0x80U)
    // checks and intermediate lane branches on non-matching quads.
    // ---------------------------------------------------------------------------------
    template <size_t... LaneIndices>
    NFA_FORCEINLINE bool FindFirstMatchingAsciiLaneInQuad(uint64_t             quad,
                                                          uint64_t             exitStateMask,
                                                          size_t& NFA_RESTRICT matchedLane,
                                                          std::index_sequence<LaneIndices...>) const noexcept
    {
        const uint64_t* NFA_RESTRICT asciiMasks = m_wordFilters[0].asciiMatchMask;

        if constexpr (CHARS_PER_QUAD <= 4)
        {
            // Cache the 2 or 4 loaded masks in registers to avoid reloading on a hit
            uint64_t laneMasks[CHARS_PER_QUAD] = {
                asciiMasks[(quad >> (LaneIndices * SWAR_LANE_BITS)) & SWAR_LANE_MASK]...
            };

            uint64_t combined = 0;
            if constexpr (CHARS_PER_QUAD == 4)
            {
                combined = (laneMasks[0] | laneMasks[1]) | (laneMasks[2] | laneMasks[3]);
            }
            else
            {
                combined = laneMasks[0] | laneMasks[1];
            }

            if ((combined & exitStateMask) == 0)
            {
                return false;
            }

            (([&]() noexcept -> bool
              {
                  if ((laneMasks[LaneIndices] & exitStateMask) != 0)
                  {
                      matchedLane = LaneIndices;
                      return true;
                  }

                  return false;
              }()) || ...);

            return true;
        }
        else
        {
            // Keep GPR pressure minimal for 8-lane 8-bit quads on the hot miss loop
            uint64_t combined = (asciiMasks[(quad >> (LaneIndices * SWAR_LANE_BITS)) & SWAR_LANE_MASK] | ...);
            if ((combined & exitStateMask) == 0)
            {
                return false;
            }

            (([&]() noexcept -> bool
              {
                  if ((asciiMasks[(quad >> (LaneIndices * SWAR_LANE_BITS)) & SWAR_LANE_MASK] & exitStateMask) != 0)
                  {
                      matchedLane = LaneIndices;
                      return true;
                  }

                  return false;
              }()) || ...);

            return true;
        }
    }

    // ---------------------------------------------------------------------------------
    // Probes up to probeEnd (<= length) in 64-bit quads via inline Word-0 SWAR filtering.
    // Returns true if a matching exit lane or UTF-8/UTF-16 boundary was encountered
    // (leaving offset pointing directly at the hit/boundary); returns false if all probed
    // full quads were clean (advancing offset past them).
    // When IS_UTF8 && !stopOnNonAscii (strictly when all unpruned exits are proven
    // non-foldable ASCII literals), scans only ASCII lanes (< 0x80) without halting on
    // non-ASCII UTF-8 bytes so multi-pattern search never stalls on non-ASCII prose.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool TryProbeQuadsSwar(uint64_t                  exitStateMask,
                                           const TChar* NFA_RESTRICT text,
                                           size_t                    probeEnd,
                                           size_t& NFA_RESTRICT      offset,
                                           bool                      stopOnNonAscii = true) const noexcept
    {
        (void)stopOnNonAscii;
        size_t cursor = offset;

        while (cursor + CHARS_PER_QUAD <= probeEnd)
        {
            uint64_t quad        = Read64Safe(text + cursor);
            size_t   matchedLane = 0;

            if (!IsAsciiSwar(quad)) [[unlikely]]
            {
                if constexpr (IS_UTF8)
                {
                    if (stopOnNonAscii)
                    {
                        // Halt quad skipping on a code-point boundary upon hitting any byte >= 0x80
                        offset = cursor;
                        return true;
                    }

                    // All unpruned exits are non-foldable ASCII literals (< 0x80): inspect only
                    // ASCII lanes in this quad without halting on non-ASCII UTF-8 bytes.
                    const uint64_t* NFA_RESTRICT asciiMasks = m_wordFilters[0].asciiMatchMask;
                    for (uint32_t lane = 0; lane < CHARS_PER_QUAD; lane++)
                    {
                        uint32_t byteVal = static_cast<uint32_t>((quad >> (lane * SWAR_LANE_BITS)) & SWAR_LANE_MASK);
                        if (byteVal < 0x80U && (asciiMasks[byteVal] & exitStateMask) != 0)
                        {
                            offset = cursor + lane;
                            return true;
                        }
                    }

                    cursor += CHARS_PER_QUAD;
                    continue;
                }
                else
                {
                    if (FindFirstMatchingNonAsciiQuad(quad, exitStateMask, matchedLane))
                    {
                        offset = cursor + matchedLane;
                        return true;
                    }

                    cursor += CHARS_PER_QUAD;
                    continue;
                }
            }

            // ASCII lanes (0x00..0x7F) are already pre-folded inside asciiMatchMask[128],
            // so ToUpperSwarAscii is bypassed and all lanes evaluate with a single branch.
            if (FindFirstMatchingAsciiLaneInQuad(quad, exitStateMask, matchedLane, std::make_index_sequence<CHARS_PER_QUAD>{}))
            {
                offset = cursor + matchedLane;
                return true;
            }

            cursor += CHARS_PER_QUAD;
        }

        offset = cursor;
        return false;
    }

    // ---------------------------------------------------------------------------------
    // Cold dynamic Word-0 steady-state classifier populating Word0DynamicSkipCache
    // on cache miss. Keeps the hot TrySkipWord0SteadyState path compact and L1-dense.
    // allowSimdLut reflects TTraits::IS_SIMD so TraitsScalar tail-calls on short inputs
    // route straight to SwarFilter without building an unused 64-byte SIMD LUT.
    // Returns true if states0 is self-sustained (cache.cachedSteadyWord0 populated);
    // returns false and records cache.lastNotSteadyWord0 otherwise.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE bool ClassifyWord0DynamicSteadyState(uint64_t                            states0,
                                                      bool                                allowSimdLut,
                                                      Word0DynamicSkipCache& NFA_RESTRICT cache) const noexcept
    {
        // Dynamic path: verify if states0 is self-sustained by Word-0 Default '*' states.
        // A state word is self-sustained if the union of outgoing transitions from its
        // active WildcardScope::Default Op::Star states equals states0 itself.
        uint64_t activeStars = states0 & m_word0DefaultStarMask;
        if (activeStars == 0)
        {
            cache.lastNotSteadyWord0 = states0;
            return false;
        }

        const NfaInstruction* NFA_RESTRICT   instructions  = m_instructions;
        const NfaStateMetadata* NFA_RESTRICT stateMetadata = m_stateMetadata;
        uint64_t                             sustained     = 0;
        uint64_t                             tempStars     = activeStars;

        // Accumulate the union of all target states self-sustained by active Word-0 '*' states
        while (tempStars != 0)
        {
            uint32_t starBit = BitScanForward64(tempStars);
            tempStars &= (tempStars - 1);

            sustained |= instructions[starBit].targetBits;
        }

        // If any currently active state in Word 0 is not regenerated by the '*' loop, abort skip
        if (sustained != states0)
        {
            cache.lastNotSteadyWord0 = states0;
            return false;
        }

        // Identify non-star active states capable of transitioning outside states0.
        // Note: Op::Star nodes never have terminal Op::Accept children, so all sustained
        // candidates have valid outgoing targets (targetBits != 0).
        uint64_t                    exitCandidates              = states0 & ~activeStars;
        uint64_t                    exitStateMask               = 0;
        [[maybe_unused]] CodePointT exitChar1                   = 0;
        [[maybe_unused]] CodePointT exitChar2                   = 0;
        [[maybe_unused]] uint32_t   distinctLitExits            = 0;
        bool                        allExitLiterals             = true;
        [[maybe_unused]] bool       hasNonAsciiExit             = false;
        bool                        anyExitRequiresNonAsciiStop = false;
        [[maybe_unused]] bool       hasSuppOrSurrExit           = false;
        [[maybe_unused]] bool       hasAsciiExit                = false;
        [[maybe_unused]] bool       hasInvalidUtf8Exit          = false;
        [[maybe_unused]] uint8_t    leadByte1                   = 0;
        [[maybe_unused]] uint8_t    leadByte2                   = 0;
        [[maybe_unused]] uint32_t   distinctLeadBytes           = 0;

        while (exitCandidates != 0)
        {
            uint32_t bit = BitScanForward64(exitCandidates);
            exitCandidates &= (exitCandidates - 1);

            const NfaInstruction& inst = instructions[bit];

            // Ignore states whose transitions remain completely inside states0
            if (inst.extraCount == 0 &&
                inst.targetWord == 0 &&
                (inst.targetBits & ~states0) == 0)
            {
                continue;
            }

            const NfaStateMetadata& meta = stateMetadata[bit];

            // Prune exits whose entire unbranched non-accepting subtree exclusively
            // leads to a Word-0 Default Op::Star state that is already permanently active.
            if (meta.domWord0StarBit < 64 &&
                ((activeStars & (1ULL << meta.domWord0StarBit)) != 0))
            {
                continue;
            }

            exitStateMask |= (1ULL << bit);

            if (meta.op == Op::Literal)
            {
                // Deduplicate identical literal exit characters across multiple active '*' branches
                CodePointT ch   = meta.literal;
                uint32_t   code = ToUnsignedCode(ch);
                if (LiteralRequiresNonAsciiStop(ch))
                {
                    anyExitRequiresNonAsciiStop = true;
                }

                if (code >= 0x80U)
                {
                    hasNonAsciiExit = true;
                    if constexpr (IS_UTF16)
                    {
                        if (code > 0xFFFFU)
                        {
                            hasSuppOrSurrExit = true;
                        }
                    }
                }
                else if constexpr (IS_UTF8 && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD))
                {
                    hasAsciiExit = true;
                }

                // In exact UTF-8, lead bytes (>= 0xC0) never appear as continuation bytes (0x80..0xBF),
                // so 1-2 distinct lead bytes can broadcast directly in SIMD/SWAR without false splits.
                if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
                {
                    if (code > 0x10FFFFU)
                    {
                        hasInvalidUtf8Exit = true;
                    }
                    else
                    {
                        uint8_t b0 = 0;
                        uint8_t b1 = 0;
                        (void)WildcardNfaDetail::GetUtf8LeadBytes(code, b0, b1);

                        if (distinctLeadBytes == 0)
                        {
                            leadByte1         = b0;
                            distinctLeadBytes = 1;
                        }
                        else if (b0 != leadByte1)
                        {
                            if (distinctLeadBytes == 1)
                            {
                                leadByte2         = b0;
                                distinctLeadBytes = 2;
                            }
                            else if (b0 != leadByte2)
                            {
                                distinctLeadBytes = 3;
                            }
                        }
                    }
                }

                if (distinctLitExits == 0)
                {
                    exitChar1        = ch;
                    distinctLitExits = 1;
                }
                else if (ch != exitChar1)
                {
                    if (distinctLitExits == 1)
                    {
                        exitChar2        = ch;
                        distinctLitExits = 2;
                    }
                    else if (ch != exitChar2)
                    {
                        distinctLitExits = 3;
                    }
                }
            }
            else
            {
                allExitLiterals = false;
            }
        }

        cache.cachedSteadyWord0 = states0;
        cache.exitStateMask     = exitStateMask;

        // If no state can transition outside states0, fast-forward to end of buffer
        if (exitStateMask == 0)
        {
            cache.kind = DynamicSkipKind::Absorbing;
            return true;
        }

        // Exact UTF-8 mode: 1 or 2 distinct valid UTF-8 lead bytes (ASCII, non-ASCII, or mixed)
        // broadcast directly in SIMD/SWAR without stopping on unrelated non-ASCII sequences.
        if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
        {
            if (allExitLiterals &&
                !hasInvalidUtf8Exit &&
                (distinctLeadBytes == 1 || distinctLeadBytes == 2))
            {
                cache.exitBroadcast1 = static_cast<uint64_t>(leadByte1) * SWAR_LANE_ONES;
                cache.exitBroadcast2 = (distinctLeadBytes == 2)
                    ? (static_cast<uint64_t>(leadByte2) * SWAR_LANE_ONES)
                    : cache.exitBroadcast1;
                cache.stopOnNonAscii = false;
                cache.kind           = DynamicSkipKind::DualBroadcast;
                return true;
            }
        }

        // In UTF-8 exact/standard-ASCII-fold mode, if all exits are strictly non-ASCII (>= 0x80),
        // no ASCII byte (< 0x80) can ever match them: skip pure-ASCII stretches 16/32/64 bytes
        // (SIMD) or 8 bytes (SWAR) at a time until the first UTF-8 lead byte.
        if constexpr (IS_UTF8 && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD))
        {
            if (allExitLiterals && !hasAsciiExit)
            {
                cache.stopOnNonAscii = true;
                cache.kind           = DynamicSkipKind::SkipToNonAscii;
                return true;
            }
        }

        // 1 or 2 distinct single-unit literal exit characters: use SIMD / 64-bit SWAR broadcast lane detection
        if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
        {
            if (allExitLiterals &&
                (distinctLitExits == 1 || distinctLitExits == 2) &&
                (!IS_UTF8 || !hasNonAsciiExit) &&
                (!IS_UTF16 || !hasSuppOrSurrExit))
            {
                cache.exitBroadcast1 = ToUint64Code(exitChar1) * SWAR_LANE_ONES;
                cache.exitBroadcast2 = (distinctLitExits == 2)
                    ? (ToUint64Code(exitChar2) * SWAR_LANE_ONES)
                    : cache.exitBroadcast1;
                cache.stopOnNonAscii = anyExitRequiresNonAsciiStop;
                cache.kind           = DynamicSkipKind::DualBroadcast;
                return true;
            }
        }

        // 3+ literal exits (or mixed UTF-8/UTF-16 / custom-policy literal exits): prebuild the
        // pre-replicated 64-byte nibble LUT once in the stack cache for SIMD backends.
        // Scalar paths (SimdMode::Scalar or < 64 B tail-call) route straight to SwarFilter.
        if (allExitLiterals && allowSimdLut)
        {
            BuildWord0AsciiSetLut(exitStateMask, cache.asciiLut);
            cache.stopOnNonAscii = anyExitRequiresNonAsciiStop;
            cache.asciiLutProbeQ = 0;
            cache.kind           = DynamicSkipKind::AsciiSetLut;
            return true;
        }

        // Whenever Op::Any ('?') is active (!allExitLiterals), stopOnNonAscii MUST stay true
        // so non-ASCII UTF-8 code points are never skipped past single-char wildcards.
        cache.stopOnNonAscii = allExitLiterals ? anyExitRequiresNonAsciiStop : true;
        cache.kind           = DynamicSkipKind::SwarFilter;
        return true;
    }

    // ---------------------------------------------------------------------------------
    // Releases all buffers allocated during Compile() while preserving raw patterns.
    // ---------------------------------------------------------------------------------
    void FreeCompiledBuffers() noexcept
    {
        // Mark uncompiled with Release semantics before freeing underlying runtime tables
        m_compiled.store(false, std::memory_order_release);

        delete m_starSubNfa;
        m_starSubNfa = nullptr;

        FreeBuffer(m_strippedStarts);
        m_strippedStarts = nullptr;

        FreeBuffer(m_matchStartReqs);
        m_matchStartReqs = nullptr;

        FreeBuffer(m_instructions);
        m_instructions = nullptr;

        FreeBuffer(m_stateMetadata);
        m_stateMetadata = nullptr;

        FreeBuffer(m_wordFilters);
        m_wordFilters = nullptr;

        FreeBuffer(m_extraTargets);
        m_extraTargets = nullptr;

        FreeBuffer(m_matchLinks);
        m_matchLinks = nullptr;

        FreeBuffer(m_initialStates);
        m_initialStates = nullptr;

        FreeBuffer(m_literalRuns);
        m_literalRuns = nullptr;

        FreeBuffer(m_literalRunDescs);
        m_literalRunDescs = nullptr;

        WildcardNfaDetail::ScratchPool* pool = m_scratchPool.exchange(nullptr, std::memory_order_relaxed);
        WildcardNfaDetail::ScratchPool::Destroy(pool);

        // Reset all compiled execution scalars, dispatch pointer, and precomputed SWAR/SIMD masks
        m_strippedStartCount         = 0;
        m_stateWords64               = 0;
        m_prefixLength               = 0;
        m_stateCount                 = 0;
        m_initialTopMask             = 0;
        m_steadyStateWord0           = 0;
        m_word0DefaultStarMask       = 0;
        m_word0PermanentAcceptMask   = 0;
        m_executeVmFn                = ResolveExecuteVmFn(m_activeSimdMode, false);
        m_starExitBroadcast1         = 0;
        m_starExitBroadcast2         = 0;
        m_rootSteadyStateKind        = RootSteadyStateKind::None;
        m_rootStarStopOnNonAscii     = false;
        m_rootStarNextStopOnNonAscii = false;
        m_hasStart0Patterns          = false;
        std::memset(m_rootStarAsciiLut, 0, sizeof(m_rootStarAsciiLut));
    }

    // ---------------------------------------------------------------------------------
    // Recursively computes the epsilon-closure of a Trie node's outgoing transitions.
    // Whenever a child state is Op::Star, it can match zero characters, so its own
    // children are immediately added to the target bitvector as well.
    // When touchedWords and touchedCount are provided, records each newly non-zero
    // state word index once for O(touched) sparse scanning and cleanup.
    // ---------------------------------------------------------------------------------
    static void ComputeChildrenEpsilonClosure(const TrieNode* NFA_RESTRICT trieNodes,
                                              uint32_t                     parentNodeIdx,
                                              uint64_t* NFA_RESTRICT       targetBits,
                                              uint32_t* NFA_RESTRICT       touchedWords = nullptr,
                                              uint32_t* NFA_RESTRICT       touchedCount = nullptr) noexcept
    {
        uint32_t childIdx = trieNodes[parentNodeIdx].firstChild;

        while (childIdx != UINT32_MAX)
        {
            // Map linear state index to its 64-bit word index (>> 6) and bit position (& 63)
            uint32_t stateIdx = trieNodes[childIdx].stateIdx;
            uint32_t wordIdx  = stateIdx >> 6;
            uint64_t bitMask  = 1ULL << (stateIdx & 63);

            // Guard against cycles and redundant traversal if already visited
            if ((targetBits[wordIdx] & bitMask) == 0)
            {
                if (touchedWords != nullptr && touchedCount != nullptr && targetBits[wordIdx] == 0)
                {
                    touchedWords[(*touchedCount)++] = wordIdx;
                }

                targetBits[wordIdx] |= bitMask;

                // Op::Star matches zero or more characters, so propagate epsilon transition to its children
                if (trieNodes[childIdx].op == Op::Star)
                {
                    ComputeChildrenEpsilonClosure(trieNodes,
                                                  childIdx,
                                                  targetBits,
                                                  touchedWords,
                                                  touchedCount);
                }
            }

            childIdx = trieNodes[childIdx].nextSibling;
        }
    }

    // ---------------------------------------------------------------------------------
    // Computes the full outgoing transition bitvector for a single Trie node, including
    // its self-loop bit when the node is Op::Star, plus its children's epsilon-closure.
    // Expects targetBits to be pre-zeroed and records all touched word indices in
    // touchedWords[0..outTouchedCount-1] for O(touched) sparse scanning and cleanup.
    // ---------------------------------------------------------------------------------
    void ComputeNodeTransitionClosure(const TrieNode* NFA_RESTRICT trieNodes,
                                      uint32_t                     nodeIdx,
                                      uint64_t* NFA_RESTRICT       targetBits,
                                      uint32_t* NFA_RESTRICT       touchedWords,
                                      uint32_t& NFA_RESTRICT       outTouchedCount) const noexcept
    {
        uint32_t touchedCount = 0;

        // Op::Star states re-activate themselves upon consuming a valid character
        if (trieNodes[nodeIdx].op == Op::Star)
        {
            uint32_t selfState = trieNodes[nodeIdx].stateIdx;
            uint32_t selfWord  = selfState >> 6;

            touchedWords[touchedCount++] = selfWord;
            targetBits[selfWord]        |= (1ULL << (selfState & 63));
        }

        ComputeChildrenEpsilonClosure(trieNodes,
                                      nodeIdx,
                                      targetBits,
                                      touchedWords,
                                      &touchedCount);

        outTouchedCount = touchedCount;
    }

    // ---------------------------------------------------------------------------------
    // Computes the epsilon-closure of a starting Trie node (such as virtual root 0 or
    // the end of a shared root prefix) and populates its hierarchy masks:
    //   - Path A / Path B (<= 4,096 state words): populates wordsMask[M] and sets
    //     outTopMask to the 3rd-level superMask (superMask parameter is nullptr).
    //   - Path C (> 4,096 state words): populates wordsMask[M], superMask[S], and sets
    //     outTopMask to the 4th-level hyperMask.
    // ---------------------------------------------------------------------------------
    void ComputeClosureAndHierarchyMasks(const TrieNode* NFA_RESTRICT trieNodes,
                                         uint32_t                     startNodeIdx,
                                         uint64_t* NFA_RESTRICT       states,
                                         uint64_t* NFA_RESTRICT       wordsMask,
                                         uint64_t* NFA_RESTRICT       superMask,
                                         uint64_t& NFA_RESTRICT       outTopMask) const noexcept
    {
        ComputeChildrenEpsilonClosure(trieNodes,
                                      startNodeIdx,
                                      states);

        uint64_t topMask = 0;

        // Roll up non-zero 64-bit state words into 2nd-level (wordsMask), optional
        // 3rd-level (superMask in Path C), and top-level (topMask) hierarchy masks.
        for (uint32_t w = 0; w < m_stateWords64; w++)
        {
            if (states[w] != 0)
            {
                uint32_t maskWordIdx    = w >> 6;
                wordsMask[maskWordIdx] |= (1ULL << (w & 63));

                if (superMask == nullptr)
                {
                    topMask |= (1ULL << maskWordIdx);
                }
                else
                {
                    uint32_t superWordIdx    = maskWordIdx >> 6;
                    superMask[superWordIdx] |= (1ULL << (maskWordIdx & 63));
                    topMask                 |= (1ULL << superWordIdx);
                }
            }
        }

        outTopMask = topMask;
    }

    // ---------------------------------------------------------------------------------
    // Determines whether a Trie node is eligible for compact TChar literal-run storage.
    // In fixed-width modes, every Op::Literal qualifies. In UTF-8 mode, only ASCII
    // literals (< 0x80) qualify so m_literalRuns stores compact 1-byte ASCII runs.
    // In UTF-16 mode, only non-surrogate BMP literals (<= 0xFFFF) qualify so
    // m_literalRuns stores compact 1-TChar BMP runs (supplementary scalars > 0xFFFF
    // and lone-surrogate sentinels > 0x10FFFF stay normal NFA states).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool IsLiteralRunEligible(const TrieNode& node) noexcept
    {
        if (node.op != Op::Literal)
        {
            return false;
        }

        if constexpr (IS_UTF8)
        {
            return (node.literal < 0x80U);
        }
        else if constexpr (IS_UTF16)
        {
            return (node.literal <= 0xFFFFU);
        }
        else
        {
            return true;
        }
    }

    // ---------------------------------------------------------------------------------
    // Walks a maximal unbranched chain of literal-run-eligible Op::Literal Trie nodes
    // starting at startNodeIdx, stopping before any branching node, ineligible node,
    // already Radix-compressed chain head, or intermediate accepting node.
    // Returns the chain length and sets outEndNodeIdx.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t WalkUnbranchedLiteralChain(const TrieNode* NFA_RESTRICT trieNodes,
                                                               uint32_t                     startNodeIdx,
                                                               uint32_t& NFA_RESTRICT       outEndNodeIdx) noexcept
    {
        uint32_t runLen     = 1;
        uint32_t curRunNode = startNodeIdx;

        // Do not fast-forward past intermediate accepting nodes or into Radix-compressed heads
        while (trieNodes[curRunNode].firstMatchIdx == UINT32_MAX)
        {
            uint32_t child = trieNodes[curRunNode].firstChild;
            // Halt if leaf reached, node branches into multiple siblings, child is Radix-compressed, or ineligible
            if (child == UINT32_MAX ||
                trieNodes[child].nextSibling != UINT32_MAX ||
                trieNodes[child].compressedEndNode != UINT32_MAX ||
                !IsLiteralRunEligible(trieNodes[child]))
            {
                break;
            }

            runLen++;
            curRunNode = child;
        }

        outEndNodeIdx = curRunNode;
        return runLen;
    }

    // ---------------------------------------------------------------------------------
    // Detects a shared anchored root Op::Literal chain of length >= CHARS_PER_QUAD.
    // Returns the prefix length (0 if none qualifies) and sets outLastPrefNode to the
    // final Trie node of the prefix (or 0 if no qualifying prefix exists).
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t FindSharedRootLiteralPrefix(const TrieNode* NFA_RESTRICT trieNodes,
                                                                uint32_t& NFA_RESTRICT       outLastPrefNode) noexcept
    {
        outLastPrefNode = 0;

        // Virtual root 0 never holds matches directly (even empty patterns insert an Op::Accept
        // child under root 0, preventing rootChild from being a single eligible Op::Literal).
        uint32_t rootChild = trieNodes[0].firstChild;
        if (rootChild != UINT32_MAX &&
            trieNodes[rootChild].nextSibling == UINT32_MAX &&
            IsLiteralRunEligible(trieNodes[rootChild]))
        {
            uint32_t lastNode  = 0;
            uint32_t prefixLen = WalkUnbranchedLiteralChain(trieNodes,
                                                            rootChild,
                                                            lastNode);
            if (prefixLen >= CHARS_PER_QUAD)
            {
                outLastPrefNode = lastNode;
                return prefixLen;
            }
        }

        return 0;
    }

    // ---------------------------------------------------------------------------------
    // Helper returning true if a normalized pattern begins with an unescaped Op::Star.
    // Note: Escaped literal '*' starts with ESCAPE_CHAR at index 0, never STAR_CHAR.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool IsPatternLeadingStar(const PatternEntry& entry) noexcept
    {
        return (entry.length > 0 && entry.pattern[0] == STAR_CHAR);
    }

    // ---------------------------------------------------------------------------------
    // Counts consecutive leading unescaped '?' (Op::Any) tokens in a normalized pattern.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t CountPatternLeadingAny(const PatternEntry& entry) noexcept
    {
        uint32_t k = 0;
        while (k < entry.length && entry.pattern[k] == QUESTION_CHAR)
        {
            k++;
        }

        return k;
    }

    // ---------------------------------------------------------------------------------
    // Sets bit(s) in a 128-bit ASCII first-character mask inside StrippedStartInfo.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE void SetStrippedStartAsciiBit(StrippedStartInfo& info,
                                                         uint32_t           code) noexcept
    {
        if (code < 64U)
        {
            info.firstAsciiMaskLo |= (1ULL << code);
        }
        else if (code < 128U)
        {
            info.firstAsciiMaskHi |= (1ULL << (code - 64U));
        }
    }

    // ---------------------------------------------------------------------------------
    // O(1) first-character prefilter for stripped leading-'?' start offsets.
    // Rejects non-matching start offsets in ~1 cycle without touching the NFA VM.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool MatchesStrippedStartFirstChar(const StrippedStartInfo& info,
                                                              TChar                    ch) noexcept
    {
        uint32_t code = ToUnsignedCode(ch);
        if (code < 64U)
        {
            return ((info.firstAsciiMaskLo >> code) & 1ULL) != 0;
        }

        if (code < 128U)
        {
            return ((info.firstAsciiMaskHi >> (code - 64U)) & 1ULL) != 0;
        }

        return info.hasNonAsciiStart;
    }

    // ---------------------------------------------------------------------------------
    // Incrementally advances (pos, cpPos, prefixHadSep) up to targetCodePoints across
    // ascending stripped leading-'?' start offsets, respecting exact UTF-8 / UTF-16
    // code-point boundaries and tracking whether any path separator was crossed.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool AdvanceCodePointsForStart(const TChar* NFA_RESTRICT text,
                                                   size_t                    length,
                                                   uint32_t                  targetCodePoints,
                                                   size_t& NFA_RESTRICT      pos,
                                                   uint32_t& NFA_RESTRICT    cpPos,
                                                   bool& NFA_RESTRICT        prefixHadSep) const noexcept
    {
        while (cpPos < targetCodePoints)
        {
            if (pos >= length)
            {
                return false;
            }

            if constexpr (IS_UTF8)
            {
                uint8_t lead = static_cast<uint8_t>(text[pos]);
                if (lead < 0x80U) [[likely]]
                {
                    if (IsPathSeparatorAscii(lead))
                    {
                        prefixHadSep = true;
                    }

                    pos += 1;
                }
                else [[unlikely]]
                {
                    pos += WildcardNfaDetail::DecodeUtf8NonAscii(text, length, pos).units;
                }
            }
            else if constexpr (IS_UTF16)
            {
                uint16_t u0 = static_cast<uint16_t>(text[pos]);
                if ((u0 & 0xF800U) != 0xD800U) [[likely]]
                {
                    if (u0 < 0x80U && IsPathSeparatorAscii(u0))
                    {
                        prefixHadSep = true;
                    }

                    pos += 1;
                }
                else [[unlikely]]
                {
                    pos += WildcardNfaDetail::DecodeUtf16Surrogate(text, length, pos).units;
                }
            }
            else
            {
                uint32_t code = ToUnsignedCode(text[pos]);
                if (code < 0x80U && IsPathSeparatorAscii(code))
                {
                    prefixHadSep = true;
                }

                pos += 1;
            }

            cpPos++;
        }

        return true;
    }

    // ---------------------------------------------------------------------------------
    // Analyzes a pattern subset at Compile() time to decide whether leading '?' tokens
    // should be stripped so remaining suffixes merge into one Radix-compressed Trie:
    //   - Uniform shared leading '?': all patterns share one k in [1..63] (even if the
    //     suffix starts with '*', unlocking root '*' SIMD skippers and Radix).
    //   - Mixed deterministic leading '?': no k == 0 pattern starts with '*', no
    //     stripped k > 0 suffix starts with '*', all leading-'?' patterns are eligible
    //     (k <= 63), and distinct k > 0 counts <= MAX_STRIPPED_STARTS (e.g., 10,000
    //     exact literals + ?ZZZ_PATHC_GUARD -> single 30,650-state Path B Radix Trie).
    // Populates m_matchStartReqs, m_strippedStarts, m_strippedStartCount, and
    // m_hasStart0Patterns when activated; leaves them null/zero otherwise.
    // ---------------------------------------------------------------------------------
    Status AnalyzeAndConfigureLeadingAnyStripping(const PatternEntry* NFA_RESTRICT patterns,
                                                  const uint32_t* NFA_RESTRICT     subsetIndices,
                                                  uint32_t                         subsetCount) noexcept
    {
        uint64_t strippedMask           = 0;
        bool     hasStart0              = false;
        bool     hasRootStar            = false;
        bool     strippedStartsWithStar = false;
        bool     anyUnstrippable        = false;

        for (uint32_t i = 0; i < subsetCount; i++)
        {
            const PatternEntry& entry    = (subsetIndices != nullptr) ? patterns[subsetIndices[i]] : patterns[i];
            uint32_t            leadingQ = CountPatternLeadingAny(entry);

            if (leadingQ == 0)
            {
                hasStart0 = true;
                if (IsPatternLeadingStar(entry))
                {
                    hasRootStar = true;
                }

                continue;
            }

            // Cap stripped depth to 1..63 and keep PathSegment under arbitrary custom
            // policies inside the VM (where a custom functor could map non-ASCII to '/').
            bool pathSegCustomBlock = false;
            if constexpr (IS_CASE_INSENSITIVE && !USES_BUILTIN_UNICODE_FOLD && !IS_PURE_ASCII_FOLD)
            {
                pathSegCustomBlock = (entry.scope == WildcardScope::PathSegment);
            }

            if (leadingQ > MAX_STRIPPED_LEADING_ANY || pathSegCustomBlock)
            {
                anyUnstrippable = true;
                break;
            }

            if (leadingQ < entry.length && entry.pattern[leadingQ] == STAR_CHAR)
            {
                strippedStartsWithStar = true;
            }

            strippedMask |= (1ULL << leadingQ);
        }

        // Bail out without modifying member state if no leading '?' exists or any pattern is ineligible
        if (strippedMask == 0 || anyUnstrippable)
        {
            return Status::Success;
        }

        // Activate stripping only when either all patterns share one leading-'?' depth (uniformShared)
        // or the mixed set has no root/stripped '*' wildcards and <= MAX_STRIPPED_STARTS distinct offsets
        uint32_t distinctStarts = static_cast<uint32_t>(std::popcount(strippedMask));
        bool     uniformShared  = (!hasStart0 && distinctStarts == 1U);
        bool     mixedDeterm    = (!hasRootStar && !strippedStartsWithStar && distinctStarts <= MAX_STRIPPED_STARTS);

        if (!uniformShared && !mixedDeterm)
        {
            return Status::Success;
        }

        uint8_t* NFA_RESTRICT           matchStartReqs = AllocateBuffer<uint8_t>(static_cast<size_t>(subsetCount), false);
        StrippedStartInfo* NFA_RESTRICT strippedStarts = AllocateBuffer<StrippedStartInfo>(static_cast<size_t>(distinctStarts), true);

        if (matchStartReqs == nullptr || strippedStarts == nullptr)
        {
            FreeBuffer(matchStartReqs);
            FreeBuffer(strippedStarts);
            return Status::InsufficientResources;
        }

        // Map each k in 1..63 to its compact slot in strippedStarts[0..distinctStarts-1]
        uint8_t  kToSlot[64];
        std::memset(kToSlot, 0xFF, sizeof(kToSlot));

        uint64_t maskWalk = strippedMask;
        uint32_t slotIdx  = 0;
        while (maskWalk != 0)
        {
            uint32_t k = BitScanForward64(maskWalk);
            maskWalk &= (maskWalk - 1);

            strippedStarts[slotIdx].startCodePoints = static_cast<uint8_t>(k);
            kToSlot[k]                              = static_cast<uint8_t>(slotIdx);
            slotIdx++;
        }

        // Precompute ASCII folding map once if using a non-standard custom case policy
        CodePointT foldedAscii[128];
        if constexpr (IS_CASE_INSENSITIVE && !IS_ASCII_STANDARD_FOLD)
        {
            for (uint32_t code = 0; code < 128; code++)
            {
                foldedAscii[code] = m_policy(static_cast<CodePointT>(code));
            }
        }

        for (uint32_t i = 0; i < subsetCount; i++)
        {
            const PatternEntry& entry    = (subsetIndices != nullptr) ? patterns[subsetIndices[i]] : patterns[i];
            uint32_t            leadingQ = CountPatternLeadingAny(entry);

            if (leadingQ == 0)
            {
                matchStartReqs[i] = 0U;
                continue;
            }

            uint8_t req = static_cast<uint8_t>(leadingQ & MATCH_REQ_START_MASK);
            if (entry.scope == WildcardScope::PathSegment)
            {
                req |= MATCH_REQ_PATH_SEG_BIT;
            }

            matchStartReqs[i] = req;

            StrippedStartInfo& info = strippedStarts[kToSlot[leadingQ]];
            if (entry.scope == WildcardScope::PathSegment)
            {
                info.hasPathSegPattern = true;
            }
            else
            {
                info.hasDefaultPattern = true;
            }

            if (leadingQ == entry.length)
            {
                // Pure "??..." pattern accepts immediately when pos == length
                info.canAcceptAtStart = true;
                continue;
            }

            CodePointT firstTok         = entry.pattern[leadingQ];
            bool       isEscapedLiteral = false;
            if (firstTok == ESCAPE_CHAR && (leadingQ + 1U) < entry.length)
            {
                CodePointT nextChar = entry.pattern[leadingQ + 1U];
                if (nextChar == STAR_CHAR || nextChar == QUESTION_CHAR || nextChar == ESCAPE_CHAR)
                {
                    firstTok         = nextChar;
                    isEscapedLiteral = true;
                }
            }

            if (!isEscapedLiteral && firstTok == STAR_CHAR)
            {
                // Suffix starts with '*': can match any leading character or zero remaining chars
                info.firstAsciiMaskLo = ~0ULL;
                info.firstAsciiMaskHi = ~0ULL;
                info.hasNonAsciiStart = true;
                info.canAcceptAtStart = true;
            }
            else
            {
                uint32_t code = ToUnsignedCode(firstTok);

                if constexpr (IS_CASE_INSENSITIVE && !IS_ASCII_STANDARD_FOLD)
                {
                    for (uint32_t c = 0; c < 128; c++)
                    {
                        if (foldedAscii[c] == firstTok)
                        {
                            SetStrippedStartAsciiBit(info, c);
                        }
                    }

                    info.hasNonAsciiStart = true;
                }
                else
                {
                    if (code < 0x80U)
                    {
                        SetStrippedStartAsciiBit(info, code);
                        if constexpr (IS_CASE_INSENSITIVE)
                        {
                            if (code >= 'A' && code <= 'Z')
                            {
                                SetStrippedStartAsciiBit(info, code + ('a' - 'A'));
                            }

                            if constexpr (!IS_PURE_ASCII_FOLD)
                            {
                                // Non-ASCII scalars such as U+017F may fold into ASCII
                                info.hasNonAsciiStart = true;
                            }
                        }
                    }
                    else
                    {
                        info.hasNonAsciiStart = true;
                    }
                }
            }
        }

        m_matchStartReqs     = matchStartReqs;
        m_strippedStarts     = strippedStarts;
        m_strippedStartCount = static_cast<uint8_t>(distinctStarts);
        m_hasStart0Patterns  = hasStart0;
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Outlined cold helper expanding the transient prefix Trie buffer geometrically
    // up to maxTrieNodes so small/medium prefix-merged NFAs never pay the 100 MiB
    // worst-case allocation cap introduced by Path C.
    // ---------------------------------------------------------------------------------
    static NFA_NOINLINE bool GrowTrieNodes(TrieNode*& trieNodes,
                                           size_t&    trieNodeCapacity,
                                           size_t     maxTrieNodes) noexcept
    {
        if (trieNodeCapacity >= maxTrieNodes)
        {
            return false;
        }

        // Grow 2x up to 64K nodes, then 1.5x to limit peak reallocation headroom on large compiles
        size_t increment = (trieNodeCapacity < 65536U) ? trieNodeCapacity : (trieNodeCapacity >> 1);
        if (increment == 0)
        {
            increment = 1U;
        }

        size_t newCap = (increment > (maxTrieNodes - trieNodeCapacity))
            ? maxTrieNodes
            : (trieNodeCapacity + increment);

        TrieNode* grown = ReallocateBuffer<TrieNode>(trieNodes, newCap);
        if (grown == nullptr)
        {
            return false;
        }

        trieNodes        = grown;
        trieNodeCapacity = newCap;
        return true;
    }

    // ---------------------------------------------------------------------------------
    // Searches for an existing Trie child matching (op, scope, literal) under
    // parentIdx, or initializes and links a new Trie node if none exists.
    // Returns UINT32_MAX if allocating a new node would exceed MAX_INSTRUCTIONS states
    // or if transient Trie buffer growth fails.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE uint32_t FindOrInsertTrieChild(TrieNode*&    trieNodes,
                                                          size_t&       trieNodeCapacity,
                                                          size_t        maxTrieNodes,
                                                          uint32_t&     trieNodeCount,
                                                          uint32_t      parentIdx,
                                                          Op            op,
                                                          WildcardScope scope,
                                                          CodePointT    literal) noexcept
    {
        uint32_t cur  = trieNodes[parentIdx].firstChild;
        uint32_t last = UINT32_MAX;

        // Scan sibling list under parentIdx to reuse an identical existing prefix transition
        while (cur != UINT32_MAX)
        {
            if (trieNodes[cur].op == op &&
                trieNodes[cur].scope == scope &&
                trieNodes[cur].literal == literal)
            {
                return cur;
            }

            last = cur;
            cur  = trieNodes[cur].nextSibling;
        }

        // Node 0 is the virtual root, so trieNodeCount > MAX_INSTRUCTIONS means all
        // MAX_INSTRUCTIONS state slots (nodes 1..MAX_INSTRUCTIONS) are already in use.
        if (trieNodeCount > MAX_INSTRUCTIONS)
        {
            return UINT32_MAX;
        }

        // Grow transient Trie storage lazily on demand up to maxTrieNodes
        if (static_cast<size_t>(trieNodeCount) == trieNodeCapacity &&
            !GrowTrieNodes(trieNodes, trieNodeCapacity, maxTrieNodes))
        {
            return UINT32_MAX;
        }

        uint32_t newIdx = trieNodeCount++;

        trieNodes[newIdx].op                = op;
        trieNodes[newIdx].scope             = scope;
        trieNodes[newIdx].flags             = 0;
        trieNodes[newIdx].literal           = literal;
        trieNodes[newIdx].firstChild        = UINT32_MAX;
        trieNodes[newIdx].nextSibling       = UINT32_MAX;
        trieNodes[newIdx].firstMatchIdx     = UINT32_MAX;
        trieNodes[newIdx].stateIdx          = UINT32_MAX;
        trieNodes[newIdx].compressedEndNode = UINT32_MAX;

        // Link the newly allocated node at the end of the parent's child list
        if (last == UINT32_MAX)
        {
            trieNodes[parentIdx].firstChild = newIdx;
        }
        else
        {
            trieNodes[last].nextSibling = newIdx;
        }

        return newIdx;
    }

    // ---------------------------------------------------------------------------------
    // Allocates the transient prefix Trie and runtime match-link table, inserts all
    // normalized patterns (skipping stripped leading '?' counts recorded in
    // m_matchStartReqs when active), and enforces MAX_INSTRUCTIONS online.
    // ---------------------------------------------------------------------------------
    Status BuildPrefixTrie(const PatternEntry* NFA_RESTRICT patterns,
                           const uint32_t* NFA_RESTRICT     subsetIndices,
                           uint32_t                         subsetCount,
                           TrieNode*& NFA_RESTRICT          outTrieNodes,
                           uint32_t& NFA_RESTRICT           outTrieNodeCount) noexcept
    {
        outTrieNodes     = nullptr;
        outTrieNodeCount = 0;

        // Calculate upper bound on Trie nodes: 1 root + sum(pattern length + 1).
        // Guarded against size_t wraparound on immense pathological workloads, and
        // capped at (MAX_INSTRUCTIONS + 1) since FindOrInsertTrieChild enforces the
        // MAX_INSTRUCTIONS state limit online during prefix-merging.
        constexpr size_t MAX_TRIE_NODES_CAP = static_cast<size_t>(MAX_INSTRUCTIONS) + 1U;
        size_t           maxTrieNodes       = 1;

        for (uint32_t i = 0; i < subsetCount; i++)
        {
            const PatternEntry& entry  = (subsetIndices != nullptr) ? patterns[subsetIndices[i]] : patterns[i];
            uint32_t            stripK = (m_matchStartReqs != nullptr) ? static_cast<uint32_t>(m_matchStartReqs[i] & MATCH_REQ_START_MASK) : 0U;
            uint32_t            patLen = entry.length - stripK;
            if (patLen >= MAX_INSTRUCTIONS ||
                (MAX_TRIE_NODES_CAP - maxTrieNodes) <= static_cast<size_t>(patLen))
            {
                maxTrieNodes = MAX_TRIE_NODES_CAP;
                break;
            }

            maxTrieNodes += static_cast<size_t>(patLen) + 1U;
        }

        // Allocate the transient Trie lazily (starting at <= 8,192 nodes and growing
        // geometrically on demand up to maxTrieNodes) alongside the runtime match-link table.
        // We do not block compilation if raw pattern lengths exceed MAX_INSTRUCTIONS here,
        // because Trie prefix-merging will collapse thousands of identical paths down to
        // a footprint that safely fits inside the engine limits.
        size_t                      trieNodeCapacity = (maxTrieNodes < 8192U) ? maxTrieNodes : 8192U;
        TrieNode*                   trieNodes        = AllocateBuffer<TrieNode>(trieNodeCapacity, false);
        MatchLinkNode* NFA_RESTRICT matchLinks       = AllocateBuffer<MatchLinkNode>(static_cast<size_t>(subsetCount), false);

        m_matchLinks = matchLinks;

        if (trieNodes == nullptr || matchLinks == nullptr)
        {
            FreeBuffer(trieNodes);
            FreeCompiledBuffers();
            return Status::InsufficientResources;
        }

        // Initialize virtual Trie root at node 0
        uint32_t trieNodeCount         = 1;
        trieNodes[0].op                = Op::Accept;
        trieNodes[0].scope             = WildcardScope::Default;
        trieNodes[0].flags             = 0;
        trieNodes[0].literal           = 0;
        trieNodes[0].firstChild        = UINT32_MAX;
        trieNodes[0].nextSibling       = UINT32_MAX;
        trieNodes[0].firstMatchIdx     = UINT32_MAX;
        trieNodes[0].stateIdx          = UINT32_MAX;
        trieNodes[0].compressedEndNode = UINT32_MAX;

        // Step 1: Insert all normalized patterns (starting past any stripped leading '?') into the prefix Trie
        for (uint32_t patIdx = 0; patIdx < subsetCount; patIdx++)
        {
            const PatternEntry& entry    = (subsetIndices != nullptr) ? patterns[subsetIndices[patIdx]] : patterns[patIdx];
            uint32_t            stripK   = (m_matchStartReqs != nullptr) ? static_cast<uint32_t>(m_matchStartReqs[patIdx] & MATCH_REQ_START_MASK) : 0U;
            uint32_t            curNode  = 0;
            bool                prevStar = false;

            for (uint32_t c = stripK; c < entry.length; c++)
            {
                CodePointT ch               = entry.pattern[c];
                bool       isEscapedLiteral = false;

                // Support '|' as an escape character for literal '*', '?', and '|'
                if (ch == ESCAPE_CHAR && c + 1 < entry.length)
                {
                    CodePointT nextChar = entry.pattern[c + 1];
                    if (nextChar == STAR_CHAR || nextChar == QUESTION_CHAR || nextChar == ESCAPE_CHAR)
                    {
                        c++;
                        ch               = nextChar;
                        isEscapedLiteral = true;
                    }
                }

                if (!isEscapedLiteral && ch == STAR_CHAR)
                {
                    // Collapse adjacent '*' wildcards into a single self-looping Op::Star state
                    if (!prevStar)
                    {
                        curNode  = FindOrInsertTrieChild(trieNodes,
                                                         trieNodeCapacity,
                                                         maxTrieNodes,
                                                         trieNodeCount,
                                                         curNode,
                                                         Op::Star,
                                                         entry.scope,
                                                         0);
                        prevStar = true;
                    }
                }
                else if (!isEscapedLiteral && ch == QUESTION_CHAR)
                {
                    curNode  = FindOrInsertTrieChild(trieNodes,
                                                     trieNodeCapacity,
                                                     maxTrieNodes,
                                                     trieNodeCount,
                                                     curNode,
                                                     Op::Any,
                                                     entry.scope,
                                                     0);
                    prevStar = false;
                }
                else
                {
                    curNode  = FindOrInsertTrieChild(trieNodes,
                                                     trieNodeCapacity,
                                                     maxTrieNodes,
                                                     trieNodeCount,
                                                     curNode,
                                                     Op::Literal,
                                                     WildcardScope::Default,
                                                     ch);
                    prevStar = false;
                }

                if (curNode == UINT32_MAX)
                {
                    FreeBuffer(trieNodes);
                    FreeCompiledBuffers();
                    return Status::InsufficientResources;
                }
            }

            // Patterns not ending in '*' require a terminal Op::Accept state so they only
            // match when the end of the input string is reached.
            if (!prevStar)
            {
                curNode = FindOrInsertTrieChild(trieNodes,
                                                trieNodeCapacity,
                                                maxTrieNodes,
                                                trieNodeCount,
                                                curNode,
                                                Op::Accept,
                                                WildcardScope::Default,
                                                0);
                if (curNode == UINT32_MAX)
                {
                    FreeBuffer(trieNodes);
                    FreeCompiledBuffers();
                    return Status::InsufficientResources;
                }
            }

            // Each pattern index maps 1:1 to its own MatchLinkNode entry with inlined context.
            // Append in FIFO registration order in O(1) using stateIdx as a transient tail
            // cursor (restored to UINT32_MAX below before AssignStateIndicesBfs).
            matchLinks[patIdx].context      = entry.context;
            matchLinks[patIdx].nextMatchIdx = UINT32_MAX;

            if (trieNodes[curNode].firstMatchIdx == UINT32_MAX)
            {
                trieNodes[curNode].firstMatchIdx = patIdx;
            }
            else
            {
                uint32_t tailIdx = trieNodes[curNode].stateIdx;
                matchLinks[tailIdx].nextMatchIdx = patIdx;
            }

            trieNodes[curNode].stateIdx = patIdx;
        }

        // Restore stateIdx sentinel before returning the Trie to Compile()/AssignStateIndicesBfs.
        // Note: (trieNodeCount - 1) is guaranteed in [1, MAX_INSTRUCTIONS] because subsetCount > 0
        // and FindOrInsertTrieChild enforces trieNodeCount <= MAX_INSTRUCTIONS + 1 online.
        for (uint32_t i = 0; i < trieNodeCount; i++)
        {
            trieNodes[i].stateIdx = UINT32_MAX;
        }

        outTrieNodes     = trieNodes;
        outTrieNodeCount = trieNodeCount;
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Walks top-down from anchorNode across strictly deterministic Trie subtrees
    // (parents with NO Op::Star and NO co-active Op::Any sibling, or a sole Op::Any
    // child with zero siblings). Because normalized Op::Literal siblings under any
    // parent are pairwise distinct and a sole Op::Any has no co-active siblings, at
    // most one child survives any input symbol, guaranteeing its sole eligible
    // Op::Literal descendant enters the VM as the sole active state. Marks qualifying
    // unbranched literal chains (>= CHARS_PER_QUAD) with compressedEndNode = endNode
    // for 1-state Radix compression.
    // ---------------------------------------------------------------------------------
    static void CompressDeterministicLiteralChains(TrieNode* NFA_RESTRICT trieNodes,
                                                   uint32_t* NFA_RESTRICT workQueue,
                                                   uint32_t               anchorNode) noexcept
    {
        uint32_t queueHead     = 0;
        uint32_t queueTail     = 0;
        workQueue[queueTail++] = anchorNode;

        // Attempts to Radix-compress nodeIdx's sole eligible literal child chain;
        // enqueues either the compressed endNode or nodeIdx itself for further traversal.
        auto enqueueWithOptionalCompression = [&](uint32_t nodeIdx) noexcept
        {
            uint32_t head = trieNodes[nodeIdx].firstChild;
            if (head != UINT32_MAX &&
                trieNodes[head].nextSibling == UINT32_MAX &&
                IsLiteralRunEligible(trieNodes[head]))
            {
                uint32_t endNode = head;
                uint32_t runLen  = WalkUnbranchedLiteralChain(trieNodes, head, endNode);

                if (runLen >= CHARS_PER_QUAD)
                {
                    trieNodes[head].compressedEndNode = endNode;
                    // Continue deterministic inspection from endNode's outgoing children
                    workQueue[queueTail++]            = endNode;
                    return;
                }
            }

            workQueue[queueTail++] = nodeIdx;
        };

        while (queueHead < queueTail)
        {
            uint32_t parentIdx  = workQueue[queueHead++];
            uint32_t firstChild = trieNodes[parentIdx].firstChild;

            // A sole Op::Any child under a deterministic parent transitions strictly
            // into its own subtree on match (zero co-active siblings), so deterministic
            // Radix compression can safely continue below it.
            if (firstChild != UINT32_MAX &&
                trieNodes[firstChild].nextSibling == UINT32_MAX &&
                trieNodes[firstChild].op == Op::Any)
            {
                enqueueWithOptionalCompression(firstChild);
                continue;
            }

            // Any Op::Star or co-active Op::Any sibling can stay active alongside literal
            // siblings, breaking the strictly-single-active invariant for descendant subtrees.
            bool     hasWildcardChild = false;
            uint32_t childIdx         = firstChild;

            while (childIdx != UINT32_MAX)
            {
                Op childOp = trieNodes[childIdx].op;
                if (childOp == Op::Star || childOp == Op::Any)
                {
                    hasWildcardChild = true;
                    break;
                }

                childIdx = trieNodes[childIdx].nextSibling;
            }

            if (hasWildcardChild)
            {
                continue;
            }

            // Every Op::Literal child transitions exclusively into its own subtree on match
            childIdx = firstChild;
            while (childIdx != UINT32_MAX)
            {
                if (trieNodes[childIdx].op == Op::Literal)
                {
                    enqueueWithOptionalCompression(childIdx);
                }

                childIdx = trieNodes[childIdx].nextSibling;
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Runs deterministic Radix compression followed by Chain-Contiguous Sibling BFS so
    // sibling branches remain contiguous while single-child chains pack into the same
    // 64-bit state word. When a shared root literal prefix (>= CHARS_PER_QUAD) exists,
    // starts BFS from anchorNode (lastPrefNode) so live post-prefix states occupy Word 0.
    // On large non-deterministic NFAs (> 4,096 nodes), keeps chain heads and ends hot
    // in front BFS order while deferring interior states of long literal chains (>= 8)
    // to the cold tail of stateIdx space (reusing the back of bfsQueue with zero extra
    // allocation). Outputs the compacted live state count in outStateCount; skipped
    // root-prefix and Radix-collapsed interior/end nodes retain stateIdx == UINT32_MAX.
    // ---------------------------------------------------------------------------------
    static Status AssignStateIndicesBfs(TrieNode* NFA_RESTRICT trieNodes,
                                        uint32_t               trieNodeCount,
                                        uint32_t               anchorNode,
                                        uint32_t& NFA_RESTRICT outStateCount) noexcept
    {
        outStateCount = 0;

        // Step 2: Assign state indices using Chain-Contiguous Sibling BFS so sibling
        // branches remain contiguous while single-child chains pack into the same word.
        uint32_t* NFA_RESTRICT bfsQueue = AllocateBuffer<uint32_t>(static_cast<size_t>(trieNodeCount), false);

        if (bfsQueue == nullptr)
        {
            return Status::InsufficientResources;
        }

        // Collapse strictly single-active deterministic literal chains into 1 NFA state each
        CompressDeterministicLiteralChains(trieNodes, bfsQueue, anchorNode);

        // On large NFAs exceeding Path A (> 4,096 nodes), defer interior states of long
        // non-compressed literal chains to the tail so branching nodes, chain heads, chain
        // ends, and accepting leaves pack tightly into L3/STLB.
        constexpr uint32_t MIN_DEFER_RUN_LEN            = (CHARS_PER_QUAD > 8U) ? CHARS_PER_QUAD : 8U;
        const bool         deferLongNonCompressedChains = (trieNodeCount > (STACK_FAST_PATH_WORDS * 64U));

        uint32_t queueHead     = 0;
        uint32_t queueTail     = 0;
        uint32_t deferredStart = trieNodeCount; // Grows backwards from end of bfsQueue (disjoint from [0..queueTail))
        uint32_t nextState     = 0;

        // Seed the BFS queue with anchorNode (lastPrefNode when skipping a shared root
        // prefix, or virtual root 0) so active post-prefix states start at state 0 (Word 0).
        bfsQueue[queueTail++] = anchorNode;

        while (queueHead < queueTail)
        {
            uint32_t nodeIdx = bfsQueue[queueHead++];

            // Pack single-child chains contiguously into the same 64-bit state word
            while (trieNodes[nodeIdx].firstChild != UINT32_MAX &&
                   trieNodes[trieNodes[nodeIdx].firstChild].nextSibling == UINT32_MAX)
            {
                uint32_t singleChild = trieNodes[nodeIdx].firstChild;

                // Radix-compressed deterministic chain: assign stateIdx only to the head
                // and jump straight to endNode so its children (e.g., Op::Accept) pack beside it.
                if (trieNodes[singleChild].compressedEndNode != UINT32_MAX)
                {
                    trieNodes[singleChild].stateIdx = nextState++;
                    nodeIdx                         = trieNodes[singleChild].compressedEndNode;
                    continue;
                }

                // Long non-compressed literal chain on large NFAs: keep head and end hot
                // in front BFS order and defer interior states (k = 1..runLen-2) to the tail.
                if (deferLongNonCompressedChains && IsLiteralRunEligible(trieNodes[singleChild]))
                {
                    uint32_t endNode = singleChild;
                    uint32_t runLen  = WalkUnbranchedLiteralChain(trieNodes, singleChild, endNode);

                    if (runLen >= MIN_DEFER_RUN_LEN)
                    {
                        trieNodes[singleChild].stateIdx = nextState++;
                        trieNodes[endNode].stateIdx     = nextState++;
                        bfsQueue[--deferredStart]       = trieNodes[singleChild].firstChild;
                        nodeIdx                         = endNode;
                        continue;
                    }

                    // Short chain (< MIN_DEFER_RUN_LEN): assign contiguously in one O(runLen) pass
                    uint32_t walk = singleChild;
                    for (uint32_t k = 0; k < runLen; k++)
                    {
                        trieNodes[walk].stateIdx = nextState++;
                        walk                     = trieNodes[walk].firstChild;
                    }

                    nodeIdx = endNode;
                    continue;
                }

                trieNodes[singleChild].stateIdx = nextState++;
                nodeIdx                         = singleChild;
            }

            // Assign remaining sibling branches contiguously before queueing
            uint32_t childIdx = trieNodes[nodeIdx].firstChild;
            while (childIdx != UINT32_MAX)
            {
                trieNodes[childIdx].stateIdx = nextState++;

                uint32_t nextExpandNode = (trieNodes[childIdx].compressedEndNode != UINT32_MAX)
                    ? trieNodes[childIdx].compressedEndNode
                    : childIdx;

                bfsQueue[queueTail++] = nextExpandNode;
                childIdx              = trieNodes[childIdx].nextSibling;
            }
        }

        // Assign deferred non-compressed interior states sequentially at the cold tail
        for (uint32_t i = trieNodeCount; i > deferredStart; )
        {
            uint32_t cur = bfsQueue[--i];
            while (cur != UINT32_MAX && trieNodes[cur].stateIdx == UINT32_MAX)
            {
                trieNodes[cur].stateIdx = nextState++;
                cur                     = trieNodes[cur].firstChild;
            }
        }

        FreeBuffer(bfsQueue);
        outStateCount = nextState;
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Allocates runtime NFA instruction, state metadata, SWAR filter, consolidated
    // bitvectors, and overflow target tables sized to the deduplicated/compressed Trie.
    // Path B / Path C scratch buffers are allocated lazily via m_scratchPool (or
    // supplied by the caller via WildcardNfaScratch).
    // ---------------------------------------------------------------------------------
    Status AllocateRuntimeTables(const TrieNode* NFA_RESTRICT trieNodes,
                                 uint32_t                     trieNodeCount,
                                 uint32_t                     stateCount,
                                 uint64_t*& NFA_RESTRICT      outScratchTargetBits,
                                 uint32_t*& NFA_RESTRICT      outTouchedWords) noexcept
    {
        outScratchTargetBits = nullptr;
        outTouchedWords      = nullptr;

        // Step 3: Allocate runtime NFA instruction, cold state metadata, and SWAR filter tables
        m_stateCount               = stateCount;
        m_stateWords64             = (stateCount + 63U) / 64U;
        uint32_t activeMaskWords64 = GetActiveMaskWords64();
        uint32_t superMaskWords64  = GetSuperMaskWords64();
        size_t   bitvectorWords    = (static_cast<size_t>(m_stateWords64) * 2) +
                                     activeMaskWords64 +
                                     superMaskWords64;

        m_instructions  = AllocateBuffer<NfaInstruction>(static_cast<size_t>(stateCount), false);
        m_stateMetadata = AllocateBuffer<NfaStateMetadata>(static_cast<size_t>(stateCount), false);
        m_wordFilters   = AllocateBuffer<WordSwarFilter>(static_cast<size_t>(m_stateWords64), true);

        // Consolidate InitialStates (W words), AcceptStates (W words), InitialWordsMask (M words),
        // and (in Path C) InitialSuperMask (S words) into a single contiguous zero-initialized heap allocation.
        m_initialStates = AllocateBuffer<uint64_t>(bitvectorWords, true);

        // Zero-initialized once and maintained pre-zeroed via O(touched) sparse cleanup
        uint64_t* NFA_RESTRICT scratchTargetBits = AllocateBuffer<uint64_t>(static_cast<size_t>(m_stateWords64), true);
        uint32_t* NFA_RESTRICT touchedWords      = AllocateBuffer<uint32_t>(static_cast<size_t>(m_stateWords64), false);

        if (m_instructions == nullptr ||
            m_stateMetadata == nullptr ||
            m_wordFilters == nullptr ||
            m_initialStates == nullptr ||
            scratchTargetBits == nullptr ||
            touchedWords == nullptr)
        {
            FreeBuffer(touchedWords);
            FreeBuffer(scratchTargetBits);
            return Status::InsufficientResources;
        }

        // Count overflow target words for states whose target closure spans > 1 state word.
        // Accumulated in uint64_t to enforce bit-31 safety on NfaInstruction::extraOffset.
        uint64_t totalExtraWords = 0;

        for (uint32_t nodeIdx = 1; nodeIdx < trieNodeCount; nodeIdx++)
        {
            if (trieNodes[nodeIdx].stateIdx == UINT32_MAX)
            {
                continue;
            }

            // Radix-compressed heads carry their endNode's outgoing closure
            uint32_t closureNode = (trieNodes[nodeIdx].compressedEndNode != UINT32_MAX)
                ? trieNodes[nodeIdx].compressedEndNode
                : nodeIdx;

            uint32_t wordsUsed = 0;
            ComputeNodeTransitionClosure(trieNodes,
                                         closureNode,
                                         scratchTargetBits,
                                         touchedWords,
                                         wordsUsed);

            // First non-zero target word fits inline in NfaInstruction; remaining words spill into m_extraTargets
            if (wordsUsed > 1)
            {
                totalExtraWords += static_cast<uint64_t>(wordsUsed - 1U);
            }

            // Sparse-zero only touched words so scratchTargetBits remains pre-zeroed in O(touched)
            for (uint32_t t = 0; t < wordsUsed; t++)
            {
                scratchTargetBits[touchedWords[t]] = 0;
            }
        }

        // Bit 31 of NfaInstruction::extraOffset is reserved for NFA_INST_LITERAL_RUN_FLAG
        if (totalExtraWords > static_cast<uint64_t>(NFA_INST_LITERAL_RUN_FLAG - 1U))
        {
            FreeBuffer(touchedWords);
            FreeBuffer(scratchTargetBits);
            return Status::InsufficientResources;
        }

        if (totalExtraWords > 0)
        {
            m_extraTargets = AllocateBuffer<ExtraTargetWord>(static_cast<size_t>(totalExtraWords), false);
            if (m_extraTargets == nullptr)
            {
                FreeBuffer(touchedWords);
                FreeBuffer(scratchTargetBits);
                return Status::InsufficientResources;
            }
        }

        outScratchTargetBits = scratchTargetBits;
        outTouchedWords      = touchedWords;
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Populates compiled instructions, cold state metadata, overflow transition targets,
    // per-word SWAR character filter masks, and post-dominating Word-0 '*' metadata.
    // ---------------------------------------------------------------------------------
    void PopulateInstructionsAndFilters(const TrieNode* NFA_RESTRICT trieNodes,
                                        uint32_t                     trieNodeCount,
                                        uint32_t                     stateCount,
                                        uint64_t* NFA_RESTRICT       scratchTargetBits,
                                        uint32_t* NFA_RESTRICT       touchedWords) noexcept
    {
        // For arbitrary non-standard CustomCasePolicy functors (e.g., Turkish 'i' -> '?'),
        // precompute how all 128 ASCII values map under m_policy once so asciiMatchMask[128]
        // resolves every ASCII input in O(1) without calling m_policy() during matching.
        CodePointT foldedAscii[128];
        if constexpr (IS_CASE_INSENSITIVE && !IS_ASCII_STANDARD_FOLD)
        {
            for (uint32_t code = 0; code < 128; code++)
            {
                foldedAscii[code] = m_policy(static_cast<CodePointT>(code));
            }
        }

        // For large NFAs (> 16,384 live states), opportunistically build a transient inverse
        // stateToNode map so m_instructions, m_stateMetadata, m_wordFilters, and m_extraTargets
        // are written sequentially in ascending stateIdx order (keeping each 1,040-byte
        // WordSwarFilter L1-resident across all 64 consecutive states in its word).
        // Falls back to nodeIdx order if memory is tight (zero OOM regression).
        uint32_t* stateToNode = (stateCount > 16384U)
            ? AllocateBuffer<uint32_t>(static_cast<size_t>(stateCount), false)
            : nullptr;

        if (stateToNode != nullptr)
        {
            for (uint32_t nodeIdx = 1; nodeIdx < trieNodeCount; nodeIdx++)
            {
                uint32_t s = trieNodes[nodeIdx].stateIdx;
                if (s != UINT32_MAX)
                {
                    stateToNode[s] = nodeIdx;
                }
            }
        }

        // Populate hot 16-byte instructions, cold state metadata, and per-word SWAR filter masks
        uint32_t                       extraCursor   = 0;
        uint64_t* NFA_RESTRICT         acceptStates  = GetAcceptStates();
        NfaInstruction* NFA_RESTRICT   instructions  = m_instructions;
        NfaStateMetadata* NFA_RESTRICT stateMetadata = m_stateMetadata;
        WordSwarFilter* NFA_RESTRICT   wordFilters   = m_wordFilters;
        ExtraTargetWord* NFA_RESTRICT  extraTargets  = m_extraTargets;
        uint32_t                       loopEnd       = (stateToNode != nullptr) ? stateCount : (trieNodeCount - 1U);

        for (uint32_t iter = 0; iter < loopEnd; iter++)
        {
            uint32_t nodeIdx  = (stateToNode != nullptr) ? stateToNode[iter] : (iter + 1U);
            uint32_t stateIdx = trieNodes[nodeIdx].stateIdx;
            if (stateIdx == UINT32_MAX)
            {
                continue;
            }

            const TrieNode&   node      = trieNodes[nodeIdx];
            NfaInstruction&   inst      = instructions[stateIdx];
            NfaStateMetadata& meta      = stateMetadata[stateIdx];
            Op                nodeOp    = node.op;
            WildcardScope     nodeScope = node.scope;
            CodePointT        literal   = node.literal;
            bool              isRadix   = (node.compressedEndNode != UINT32_MAX);

            inst.targetBits      = 0;
            inst.extraOffset     = extraCursor;
            inst.targetWord      = 0;
            inst.extraCount      = 0;

            meta.firstMatchIdx   = node.firstMatchIdx;
            meta.literal         = literal;
            meta.op              = nodeOp;
            meta.domWord0StarBit = 0xFFU;

            // Mark accepting state bitvector and check if it qualifies as a permanent Word-0 accepting '*' state
            if (meta.firstMatchIdx != UINT32_MAX)
            {
                acceptStates[stateIdx >> 6] |= (1ULL << (stateIdx & 63));

                // A WildcardScope::Default Op::Star state that is also accepting can never be killed by subsequent input
                if ((stateIdx >> 6) == 0 &&
                    nodeOp == Op::Star &&
                    nodeScope == WildcardScope::Default)
                {
                    m_word0PermanentAcceptMask |= (1ULL << (stateIdx & 63));
                }
            }

            uint32_t closureNode = isRadix ? node.compressedEndNode : nodeIdx;
            uint32_t wordsUsed   = 0;
            ComputeNodeTransitionClosure(trieNodes,
                                         closureNode,
                                         scratchTargetBits,
                                         touchedWords,
                                         wordsUsed);

            // Store the first non-zero target state word inline in inst and spill any additional words to m_extraTargets
            for (uint32_t t = 0; t < wordsUsed; t++)
            {
                uint32_t wordIdx           = touchedWords[t];
                uint64_t bits              = scratchTargetBits[wordIdx];
                scratchTargetBits[wordIdx] = 0;

                if (t == 0)
                {
                    inst.targetWord = static_cast<uint16_t>(wordIdx);
                    inst.targetBits = bits;
                }
                else
                {
                    ExtraTargetWord& extra = extraTargets[extraCursor++];
                    extra.targetBits       = bits;
                    extra.targetWord       = wordIdx;
                    inst.extraCount++;
                }
            }

            // Record Word-0 WildcardScope::Default Op::Star states whose closure stays in Word 0
            if ((stateIdx >> 6) == 0 &&
                nodeOp == Op::Star &&
                nodeScope == WildcardScope::Default &&
                inst.targetWord == 0 &&
                inst.extraCount == 0)
            {
                m_word0DefaultStarMask |= (1ULL << (stateIdx & 63));
            }

            // Populate SWAR 64-state word compatibility masks for non-Radix states with valid targets.
            // Radix-compressed states are strictly single-active and intercepted by
            // TryAdvanceLiteralRunForBackend before FilterActiveStatesSwar.
            if (inst.targetBits != 0 && !isRadix)
            {
                uint32_t        wordIdx  = stateIdx >> 6;
                uint64_t        stateBit = 1ULL << (stateIdx & 63);
                WordSwarFilter& filter   = wordFilters[wordIdx];

                if (nodeOp == Op::Literal)
                {
                    uint32_t code = ToUnsignedCode(literal);

                    if constexpr (IS_CASE_INSENSITIVE && !IS_ASCII_STANDARD_FOLD)
                    {
                        // Bake arbitrary custom policy mappings directly into all matching ASCII slots
                        for (uint32_t c = 0; c < 128; c++)
                        {
                            if (foldedAscii[c] == literal)
                            {
                                filter.asciiMatchMask[c] |= stateBit;
                            }
                        }

                        if (code >= 0x80U)
                        {
                            filter.nonAsciiLiteralMask |= stateBit;
                        }
                    }
                    else
                    {
                        if (code < 0x80U)
                        {
                            filter.asciiMatchMask[code] |= stateBit;

                            // Pre-populate lowercase ASCII slot ('a'..'z') so FilterActiveStatesSwar is natively
                            // case-insensitive for 0x00..0x7F without calling m_policy() per character.
                            if constexpr (IS_CASE_INSENSITIVE)
                            {
                                if (code >= 'A' && code <= 'Z')
                                {
                                    filter.asciiMatchMask[code + ('a' - 'A')] |= stateBit;
                                }
                            }
                        }
                        else
                        {
                            filter.nonAsciiLiteralMask |= stateBit;
                        }
                    }
                }
                else if (nodeOp == Op::Any || nodeOp == Op::Star)
                {
                    filter.nonAsciiWildcardMask |= stateBit;

                    for (uint32_t code = 0; code < 128; code++)
                    {
                        // PathSegment wildcards cannot match or cross configured path separators
                        if (nodeScope == WildcardScope::PathSegment &&
                            IsPathSeparatorAscii(code))
                        {
                            continue;
                        }

                        filter.asciiMatchMask[code] |= stateBit;
                    }
                }
            }
        }

        FreeBuffer(stateToNode);

        // Compute nearest post-dominating Word-0 Default Op::Star bit in reverse topological
        // order (BuildPrefixTrie guarantees childIdx > parentIdx). Used by
        // ClassifyWord0DynamicSteadyState to prune exits whose entire unbranched
        // non-accepting subtree exclusively leads to a Word-0 Default Op::Star already
        // permanently active.
        for (uint32_t nodeIdx = trieNodeCount - 1; nodeIdx >= 1; nodeIdx--)
        {
            const TrieNode& node     = trieNodes[nodeIdx];
            uint32_t        stateIdx = node.stateIdx;
            if (stateIdx == UINT32_MAX || node.compressedEndNode != UINT32_MAX)
            {
                continue;
            }

            NfaStateMetadata& meta = stateMetadata[stateIdx];

            if (stateIdx < 64 && ((m_word0DefaultStarMask & (1ULL << stateIdx)) != 0))
            {
                meta.domWord0StarBit = static_cast<uint8_t>(stateIdx);
            }
            else if (node.firstMatchIdx == UINT32_MAX &&
                     node.firstChild != UINT32_MAX &&
                     trieNodes[node.firstChild].nextSibling == UINT32_MAX)
            {
                uint32_t childState = trieNodes[node.firstChild].stateIdx;
                if (childState != UINT32_MAX)
                {
                    meta.domWord0StarBit = stateMetadata[childState].domWord0StarBit;
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Configures SWAR / SIMD Optimization 2 (Steady-State '*' Fast-Forward) when the
    // starting anchor node (virtual root 0 or end of a shared root prefix) has a single
    // default-scope '*' child whose exits are all literals:
    //   - 1 valid non-ASCII exact UTF-8 exit: precomputes 2-byte UTF-8 digraph scan 
    //     (SingleExitWithNextChar on (b0, b1)).
    //   - 1 literal exit with 1 literal child: precomputes 2-char SIMD / SWAR digraph
    //     (SingleExitWithNextChar) rejecting false 1st-char hits in vector registers.
    //   - 1 literal exit with multiple literal children: precomputes 1st-char broadcast +
    //     2nd-char 16-byte nibble LUT (SingleExitWithNextLut) to reject false 1st-char
    //     hits directly inside the SIMD/SWAR loop without waking the NFA VM.
    //   - 1 or 2 literal exits (or 1-2 deduplicated exact UTF-8 lead bytes): precomputes
    //     dual-broadcast SIMD / SWAR.
    //   - Strictly non-ASCII UTF-8 exits (exact 3+ lead bytes or standard-ASCII CI):
    //     precomputes RootSteadyStateKind::SkipToNonAscii at Compile() time.
    //   - 3+ literal exits (or custom policy / mixed exits): precomputes either a 2-char
    //     8-bucket Teddy LUT (AsciiSetTeddy2, packed into m_rootStarAsciiLut) when every
    //     exit is non-accepting with literal-only children, or a pre-replicated 64-byte
    //     1-char nibble LUT (AsciiSetLut) otherwise.
    // ---------------------------------------------------------------------------------
    void ConfigureStarSteadyStateSkip(const TrieNode* NFA_RESTRICT trieNodes,
                                      uint32_t                     anchorNode) noexcept
    {
        uint32_t rootChild = trieNodes[anchorNode].firstChild;
        if (rootChild == UINT32_MAX ||
            trieNodes[rootChild].nextSibling != UINT32_MAX ||
            trieNodes[rootChild].op != Op::Star ||
            trieNodes[rootChild].scope != WildcardScope::Default ||
            !HasOnlyWord0InitialStates())
        {
            return;
        }

        constexpr bool              CAN_USE_UTF8_SKIP_NON_ASCII = IS_UTF8 && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD);
        [[maybe_unused]] CodePointT exitChar1                   = 0;
        [[maybe_unused]] CodePointT exitChar2                   = 0;
        uint32_t                    exitCount                   = 0;
        bool                        allLiterals                 = true;
        [[maybe_unused]] bool       hasNonAsciiExit             = false;
        [[maybe_unused]] bool       hasAsciiExit                = false;
        bool                        anyExitRequiresNonAsciiStop = false;
        [[maybe_unused]] bool       hasSuppOrSurrExit           = false;
        [[maybe_unused]] bool       hasInvalidUtf8Exit          = false;
        [[maybe_unused]] uint8_t    leadByte1                   = 0;
        [[maybe_unused]] uint8_t    leadByte2                   = 0;
        [[maybe_unused]] uint32_t   distinctLeadBytes           = 0;

        // Inspect all children of the root '*' node.
        // Note: Op::Star never has Op::Accept children (patterns ending in '*' attach directly to Op::Star).
        uint32_t starChild = trieNodes[rootChild].firstChild;
        while (starChild != UINT32_MAX)
        {
            if (trieNodes[starChild].op == Op::Literal)
            {
                CodePointT lit  = trieNodes[starChild].literal;
                uint32_t   code = ToUnsignedCode(lit);
                if (LiteralRequiresNonAsciiStop(lit))
                {
                    anyExitRequiresNonAsciiStop = true;
                }

                if (code >= 0x80U)
                {
                    hasNonAsciiExit = true;
                    if constexpr (IS_UTF16)
                    {
                        if (code > 0xFFFFU)
                        {
                            hasSuppOrSurrExit = true;
                        }
                    }
                }
                else if constexpr (CAN_USE_UTF8_SKIP_NON_ASCII)
                {
                    hasAsciiExit = true;
                }

                if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
                {
                    if (code > 0x10FFFFU)
                    {
                        hasInvalidUtf8Exit = true;
                    }
                    else
                    {
                        uint8_t b0 = 0;
                        uint8_t b1 = 0;
                        (void)WildcardNfaDetail::GetUtf8LeadBytes(code, b0, b1);

                        if (distinctLeadBytes == 0)
                        {
                            leadByte1         = b0;
                            distinctLeadBytes = 1;
                        }
                        else if (b0 != leadByte1)
                        {
                            if (distinctLeadBytes == 1)
                            {
                                leadByte2         = b0;
                                distinctLeadBytes = 2;
                            }
                            else if (b0 != leadByte2)
                            {
                                distinctLeadBytes = 3;
                            }
                        }
                    }
                }

                if (exitCount == 0)
                {
                    exitChar1 = lit;
                }
                else if (exitCount == 1)
                {
                    exitChar2 = lit;
                }

                exitCount++;
            }
            else
            {
                allLiterals = false;
                break;
            }

            starChild = trieNodes[starChild].nextSibling;
        }

        if (!allLiterals || exitCount == 0)
        {
            return;
        }

        // Case 0: Exact UTF-8 single valid non-ASCII exit:
        // scan directly for its exact first 2 UTF-8 bytes (b0, b1) even if accepting/branching.
        if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
        {
            if (exitCount == 1 && hasNonAsciiExit && !hasInvalidUtf8Exit)
            {
                uint8_t b0 = 0;
                uint8_t b1 = 0;
                (void)WildcardNfaDetail::GetUtf8LeadBytes(ToUnsignedCode(exitChar1), b0, b1);

                m_steadyStateWord0       = m_initialStates[0];
                m_starExitBroadcast1     = static_cast<uint64_t>(b0) * SWAR_LANE_ONES;
                m_starExitBroadcast2     = static_cast<uint64_t>(b1) * SWAR_LANE_ONES;
                m_rootStarStopOnNonAscii = false;
                m_rootSteadyStateKind    = RootSteadyStateKind::SingleExitWithNextChar;
                return;
            }
        }

        // Case 1: Single single-unit literal exit whose children are all Op::Literal
        if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
        {
            if (exitCount == 1 &&
                (!IS_UTF8 || !hasNonAsciiExit) &&
                (!IS_UTF16 || !hasSuppOrSurrExit))
            {
                uint32_t exitNodeIdx = trieNodes[rootChild].firstChild;
                uint32_t nextChild   = trieNodes[exitNodeIdx].firstChild;

                if (trieNodes[exitNodeIdx].firstMatchIdx == UINT32_MAX &&
                    nextChild != UINT32_MAX)
                {
                    // Case 1A: Single single-unit literal child (e.g., *allocation*, *random*, *error*)
                    // or exact UTF-8 single valid child (ASCII or non-ASCII lead byte)
                    // -> true 2-char SIMD / SWAR digraph scan (zero false 1st-char hits).
                    if (trieNodes[nextChild].nextSibling == UINT32_MAX &&
                        trieNodes[nextChild].op == Op::Literal)
                    {
                        CodePointT nextLit  = trieNodes[nextChild].literal;
                        uint32_t   nextCode = ToUnsignedCode(nextLit);

                        if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
                        {
                            if (nextCode <= 0x10FFFFU)
                            {
                                uint8_t nextB0 = 0;
                                uint8_t nextB1 = 0;
                                (void)WildcardNfaDetail::GetUtf8LeadBytes(nextCode, nextB0, nextB1);

                                m_steadyStateWord0       = m_initialStates[0];
                                m_starExitBroadcast1     = ToUint64Code(exitChar1) * SWAR_LANE_ONES;
                                m_starExitBroadcast2     = static_cast<uint64_t>(nextB0) * SWAR_LANE_ONES;
                                m_rootStarStopOnNonAscii = false;
                                m_rootSteadyStateKind    = RootSteadyStateKind::SingleExitWithNextChar;
                                return;
                            }
                        }
                        else if ((!IS_UTF8 || nextCode < 0x80U) &&
                                 (!IS_UTF16 || nextCode <= 0xFFFFU))
                        {
                            m_steadyStateWord0       = m_initialStates[0];
                            m_starExitBroadcast1     = ToUint64Code(exitChar1) * SWAR_LANE_ONES;
                            m_starExitBroadcast2     = ToUint64Code(nextLit) * SWAR_LANE_ONES;
                            // Check BOTH exitChar1 and nextLit so UTF-8 CI catches digraphs like *as* on "a?"
                            m_rootStarStopOnNonAscii = LiteralRequiresNonAsciiStop(exitChar1) ||
                                                       LiteralRequiresNonAsciiStop(nextLit);
                            m_rootSteadyStateKind    = RootSteadyStateKind::SingleExitWithNextChar;
                            return;
                        }
                    }

                    // Case 1B: Multiple literal children (e.g., *A%dB*, *.exe/*.dll/*.sys)
                    // or single UTF-16 supplementary child -> 2-char prefilter with 16-byte next-LUT.
                    bool                allNextLiterals             = true;
                    bool                anyNextRequiresNonAsciiStop = false;
                    alignas(16) uint8_t nextLut[16]                 = {};

                    while (nextChild != UINT32_MAX)
                    {
                        if (trieNodes[nextChild].op != Op::Literal)
                        {
                            allNextLiterals = false;
                            break;
                        }

                        CodePointT nextLit  = trieNodes[nextChild].literal;
                        uint32_t   nextCode = ToUnsignedCode(nextLit);
                        if (LiteralRequiresNonAsciiStop(nextLit))
                        {
                            anyNextRequiresNonAsciiStop = true;
                        }

                        if (nextCode < 0x80U)
                        {
                            AddAsciiCodeToNibbleLut(nextLut, nextCode);
                        }

                        nextChild = trieNodes[nextChild].nextSibling;
                    }

                    if (allNextLiterals)
                    {
                        std::memcpy(m_rootStarAsciiLut, nextLut, sizeof(nextLut));
                        m_steadyStateWord0           = m_initialStates[0];
                        m_starExitBroadcast1         = ToUint64Code(exitChar1) * SWAR_LANE_ONES;
                        m_starExitBroadcast2         = m_starExitBroadcast1;
                        m_rootStarStopOnNonAscii     = LiteralRequiresNonAsciiStop(exitChar1);
                        m_rootStarNextStopOnNonAscii = anyNextRequiresNonAsciiStop;
                        m_rootSteadyStateKind        = RootSteadyStateKind::SingleExitWithNextLut;
                        return;
                    }
                }
            }

            // Case 2: Exact UTF-8 1-2 deduplicated valid lead bytes (ASCII, non-ASCII, or mixed),
            // or 1-2 single-unit literal exits compatible with 64-bit SWAR / SIMD dual-broadcast.
            if constexpr (IS_UTF8 && !IS_CASE_INSENSITIVE)
            {
                if (!hasInvalidUtf8Exit && (distinctLeadBytes == 1 || distinctLeadBytes == 2))
                {
                    m_steadyStateWord0       = m_initialStates[0];
                    m_starExitBroadcast1     = static_cast<uint64_t>(leadByte1) * SWAR_LANE_ONES;
                    m_starExitBroadcast2     = (distinctLeadBytes == 2)
                        ? (static_cast<uint64_t>(leadByte2) * SWAR_LANE_ONES)
                        : m_starExitBroadcast1;
                    m_rootStarStopOnNonAscii = false;
                    m_rootSteadyStateKind    = RootSteadyStateKind::DualBroadcast;
                    return;
                }
            }
            else if ((exitCount == 1 || exitCount == 2) &&
                     (!IS_UTF8 || !hasNonAsciiExit) &&
                     (!IS_UTF16 || !hasSuppOrSurrExit))
            {
                m_steadyStateWord0       = m_initialStates[0];
                m_starExitBroadcast1     = ToUint64Code(exitChar1) * SWAR_LANE_ONES;
                m_starExitBroadcast2     = (exitCount == 2) ? (ToUint64Code(exitChar2) * SWAR_LANE_ONES) : m_starExitBroadcast1;
                m_rootStarStopOnNonAscii = anyExitRequiresNonAsciiStop;
                m_rootSteadyStateKind    = RootSteadyStateKind::DualBroadcast;
                return;
            }
        }

        // Case 3A: UTF-8 exact/standard-ASCII-fold mode with strictly non-ASCII exits (!hasAsciiExit):
        // precompute RootSteadyStateKind::SkipToNonAscii at Compile() time so both SIMD and
        // Scalar/<64B SWAR paths skip pure-ASCII stretches without per-call dynamic classification.
        if constexpr (CAN_USE_UTF8_SKIP_NON_ASCII)
        {
            if (!hasAsciiExit)
            {
                m_steadyStateWord0       = m_initialStates[0];
                m_rootStarStopOnNonAscii = true;
                m_rootSteadyStateKind    = RootSteadyStateKind::SkipToNonAscii;
                return;
            }
        }

        // Case 3B: 3+ literal exits (or custom policy / mixed exits).
        // Prefer 2-char 8-bucket Teddy (4x16B packed into m_rootStarAsciiLut) whenever
        // every exit is non-accepting with literal-only children, rejecting false 1st-char
        // hits and cross-pattern pairs inside SIMD registers; otherwise fall back to the
        // pre-replicated 64-byte 1-char nibble LUT (AsciiSetLut).
        if (m_activeSimdMode != SimdMode::Scalar)
        {
            std::memset(m_rootStarAsciiLut, 0, sizeof(m_rootStarAsciiLut));

            auto addNodeToTeddy = [&](uint8_t* lo, uint8_t* hi, const TrieNode& node, uint8_t bucketBit) noexcept
            {
                if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
                {
                    uint32_t code = ToUnsignedCode(node.literal);
                    if (code < 0x80U)
                    {
                        lo[code & 0x0FU] |= bucketBit;
                        hi[code >> 4]    |= bucketBit;
                        if constexpr (IS_CASE_INSENSITIVE)
                        {
                            if (code >= 'A' && code <= 'Z')
                            {
                                uint32_t lower    = code + ('a' - 'A');
                                lo[lower & 0x0FU] |= bucketBit;
                                hi[lower >> 4]    |= bucketBit;
                            }
                        }
                    }
                }
                else
                {
                    uint32_t              s       = node.stateIdx;
                    uint64_t              sBit    = 1ULL << (s & 63);
                    const WordSwarFilter& filterW = m_wordFilters[s >> 6];
                    for (uint32_t c = 0; c < 128; c++)
                    {
                        if ((filterW.asciiMatchMask[c] & sBit) != 0)
                        {
                            lo[c & 0x0FU] |= bucketBit;
                            hi[c >> 4]    |= bucketBit;
                        }
                    }
                }
            };

            bool     canUseTeddy2                = true;
            bool     anyNextRequiresNonAsciiStop = false;
            uint32_t exitIdx                     = 0;

            for (uint32_t exitWalk = trieNodes[rootChild].firstChild;
                 exitWalk != UINT32_MAX && canUseTeddy2;
                 exitWalk = trieNodes[exitWalk].nextSibling, exitIdx++)
            {
                const TrieNode& exitNode = trieNodes[exitWalk];
                if (exitNode.firstMatchIdx != UINT32_MAX || exitNode.firstChild == UINT32_MAX)
                {
                    canUseTeddy2 = false;
                    break;
                }

                // Pack 4x16B Teddy tables into m_rootStarAsciiLut: [0..15]=lo1, [16..31]=hi1, [32..47]=lo2, [48..63]=hi2
                // Assign each exit round-robin to one of 8 bit-buckets so unrelated (char1, char2) pairs cancel on AND
                uint8_t bucketBit = static_cast<uint8_t>(1U << (exitIdx & 7U));
                addNodeToTeddy(m_rootStarAsciiLut, m_rootStarAsciiLut + 16, exitNode, bucketBit);

                for (uint32_t nextWalk = exitNode.firstChild; nextWalk != UINT32_MAX; nextWalk = trieNodes[nextWalk].nextSibling)
                {
                    const TrieNode& nextNode = trieNodes[nextWalk];
                    if (nextNode.op != Op::Literal || nextNode.stateIdx == UINT32_MAX)
                    {
                        canUseTeddy2 = false;
                        break;
                    }

                    if (LiteralRequiresNonAsciiStop(nextNode.literal))
                    {
                        anyNextRequiresNonAsciiStop = true;
                    }

                    addNodeToTeddy(m_rootStarAsciiLut + 32, m_rootStarAsciiLut + 48, nextNode, bucketBit);
                }
            }

            m_steadyStateWord0       = m_initialStates[0];
            m_rootStarStopOnNonAscii = anyExitRequiresNonAsciiStop;

            if (canUseTeddy2)
            {
                m_rootStarNextStopOnNonAscii = anyNextRequiresNonAsciiStop;
                m_rootSteadyStateKind        = RootSteadyStateKind::AsciiSetTeddy2;
                return;
            }

            uint32_t starStateIdx = trieNodes[rootChild].stateIdx;
            BuildWord0AsciiSetLut(m_initialStates[0] & ~(1ULL << starStateIdx), m_rootStarAsciiLut);
            m_rootSteadyStateKind = RootSteadyStateKind::AsciiSetLut;
        }
    }

    // ---------------------------------------------------------------------------------
    // Allocates exact-sized m_literalRuns and m_literalRunDescs tables, populates any
    // shared anchored root literal prefix (SWAR / SIMD Optimization 3), and builds
    // compact 24-byte LiteralRunDesc entries (inlining endState's NfaInstruction) for
    // both Radix-compressed deterministic chains and non-compressed unbranched chains.
    // Packs all chain-head (k == 0) descriptors contiguously at the front of
    // m_literalRunDescs for L2-cache residency, placing sparse mid-chain restart
    // checkpoints (post-separator or every 64 chars) at the tail.
    // ---------------------------------------------------------------------------------
    Status BuildLiteralRunsAndDescriptors(TrieNode* NFA_RESTRICT trieNodes,
                                          uint32_t               trieNodeCount,
                                          uint32_t               rootPrefixLen) noexcept
    {
        // Shared sparse mid-chain restart checkpoint predicate (immediately after a path
        // separator for PathSegment wildcard death, or every 64 chars) so parallel
        // wildcards dying mid-chain re-enter SIMD quickly without bloating descriptors.
        auto isRestartCheckpoint = [&](uint32_t prevCode, uint32_t k) noexcept -> bool
        {
            return ((prevCode < 0x80U) && IsPathSeparatorAscii(prevCode)) || ((k & 63U) == 0);
        };

        // Mark root prefix nodes visited so mid-Trie literal-run scans ignore them
        if (rootPrefixLen > 0)
        {
            uint32_t walk = 0;
            for (uint32_t idx = 0; idx < rootPrefixLen; idx++)
            {
                walk                   = trieNodes[walk].firstChild;
                trieNodes[walk].flags |= TRIE_FLAG_LITERAL_VISITED;
            }
        }

        // Pass 1: Count exact literal-run character storage, front-loaded chain-head
        // descriptors, and sparse mid-chain restart checkpoints (non-compressed chains).
        uint64_t totalChars64    = static_cast<uint64_t>(rootPrefixLen);
        uint32_t headDescCount   = 0;
        uint32_t checkpointCount = 0;

        for (uint32_t nodeIdx = 1; nodeIdx < trieNodeCount; nodeIdx++)
        {
            TrieNode& node = trieNodes[nodeIdx];
            if (node.stateIdx == UINT32_MAX || (node.flags & TRIE_FLAG_LITERAL_VISITED) != 0)
            {
                continue;
            }

            if (node.compressedEndNode != UINT32_MAX)
            {
                uint32_t runLen = 1;
                uint32_t walk   = nodeIdx;
                while (walk != node.compressedEndNode)
                {
                    walk = trieNodes[walk].firstChild;
                    runLen++;
                }

                totalChars64  += runLen;
                headDescCount += 1;
                node.flags    |= TRIE_FLAG_LITERAL_RUN_HEAD;
                continue;
            }

            if (!IsLiteralRunEligible(node))
            {
                continue;
            }

            // Walk the maximal unbranched Op::Literal chain starting at nodeIdx
            uint32_t endNode = nodeIdx;
            uint32_t runLen  = WalkUnbranchedLiteralChain(trieNodes, nodeIdx, endNode);

            // Mark all nodes in this chain visited so sub-chains are not rescanned
            uint32_t walk = nodeIdx;
            for (uint32_t k = 0; k < runLen; k++)
            {
                trieNodes[walk].flags |= TRIE_FLAG_LITERAL_VISITED;
                walk                   = trieNodes[walk].firstChild;
            }

            if (runLen >= CHARS_PER_QUAD)
            {
                totalChars64  += runLen;
                headDescCount += 1;
                node.flags    |= TRIE_FLAG_LITERAL_RUN_HEAD;

                uint32_t prevCode = ToUnsignedCode(node.literal);
                walk              = node.firstChild;
                for (uint32_t k = 1; k + CHARS_PER_QUAD <= runLen; k++)
                {
                    if (isRestartCheckpoint(prevCode, k))
                    {
                        checkpointCount++;
                    }

                    prevCode = ToUnsignedCode(trieNodes[walk].literal);
                    walk     = trieNodes[walk].firstChild;
                }
            }
        }

        // Enforce 32-bit char offset cap and 31-bit descriptor index cap (bit 31 is NFA_INST_LITERAL_RUN_FLAG)
        uint64_t totalDescs64 = static_cast<uint64_t>(headDescCount) + static_cast<uint64_t>(checkpointCount);
        if (totalChars64 > static_cast<uint64_t>(UINT32_MAX) ||
            totalDescs64 > static_cast<uint64_t>(NFA_INST_LITERAL_RUN_FLAG - 1U))
        {
            return Status::InsufficientResources;
        }

        if (totalChars64 == 0)
        {
            m_prefixLength = 0;
            return Status::Success;
        }

        TChar* NFA_RESTRICT literalRuns = AllocateBuffer<TChar>(static_cast<size_t>(totalChars64), false);
        if (literalRuns == nullptr)
        {
            return Status::InsufficientResources;
        }

        m_literalRuns = literalRuns;

        LiteralRunDesc* NFA_RESTRICT runDescs = nullptr;
        if (totalDescs64 > 0)
        {
            runDescs = AllocateBuffer<LiteralRunDesc>(static_cast<size_t>(totalDescs64), false);
            if (runDescs == nullptr)
            {
                return Status::InsufficientResources;
            }

            m_literalRunDescs = runDescs;
        }

        // Populate shared anchored root literal prefix at m_literalRuns[0 .. rootPrefixLen - 1]
        uint32_t runCharCursor = 0;
        if (rootPrefixLen > 0)
        {
            uint32_t walk = 0;
            for (uint32_t idx = 0; idx < rootPrefixLen; idx++)
            {
                walk                         = trieNodes[walk].firstChild;
                literalRuns[runCharCursor++] = static_cast<TChar>(trieNodes[walk].literal);
            }

            m_prefixLength = rootPrefixLen;
        }

        if (totalDescs64 == 0)
        {
            return Status::Success;
        }

        // Pass 2: Populate m_literalRuns and front-loaded m_literalRunDescs.
        // Chain heads pack contiguously in runDescs[0 .. headDescCount - 1];
        // sparse mid-chain checkpoints pack in runDescs[headDescCount .. totalDescs - 1].
        NfaInstruction* NFA_RESTRICT instructions     = m_instructions;
        uint32_t                     headCursor       = 0;
        uint32_t                     checkpointCursor = headDescCount;

        auto emitRunDesc = [&](uint32_t              stateIdx,
                               uint32_t              descIdx,
                               const NfaInstruction& endInst,
                               uint32_t              runOffset,
                               uint32_t              runLength) noexcept
        {
            LiteralRunDesc& desc               = runDescs[descIdx];
            desc.endInst                       = endInst;
            desc.runOffset                     = runOffset;
            desc.runLength                     = runLength;
            instructions[stateIdx].extraOffset = NFA_INST_LITERAL_RUN_FLAG | descIdx;
        };

        for (uint32_t nodeIdx = 1; nodeIdx < trieNodeCount; nodeIdx++)
        {
            const TrieNode& node = trieNodes[nodeIdx];
            if ((node.flags & TRIE_FLAG_LITERAL_RUN_HEAD) == 0)
            {
                continue;
            }

            uint32_t baseOffset = runCharCursor;

            if (node.compressedEndNode != UINT32_MAX)
            {
                uint32_t runLen = 0;
                uint32_t walk   = nodeIdx;
                while (true)
                {
                    literalRuns[runCharCursor++] = static_cast<TChar>(trieNodes[walk].literal);
                    runLen++;
                    if (walk == node.compressedEndNode)
                    {
                        break;
                    }

                    walk = trieNodes[walk].firstChild;
                }

                // Move endNode's precomputed transition into desc.endInst and flag headState
                // as a pure Radix literal-run dispatcher.
                uint32_t             headState     = node.stateIdx;
                const NfaInstruction endInstCopy   = instructions[headState];
                instructions[headState].targetBits = 0;
                instructions[headState].targetWord = 0;
                instructions[headState].extraCount = 0;
                emitRunDesc(headState, headCursor++, endInstCopy, baseOffset, runLen);
            }
            else
            {
                uint32_t endNode  = nodeIdx;
                uint32_t runLen   = WalkUnbranchedLiteralChain(trieNodes, nodeIdx, endNode);
                uint32_t endState = trieNodes[endNode].stateIdx;

                uint32_t walk = nodeIdx;
                for (uint32_t k = 0; k < runLen; k++)
                {
                    literalRuns[runCharCursor++] = static_cast<TChar>(trieNodes[walk].literal);
                    walk                         = trieNodes[walk].firstChild;
                }

                // Snapshot endState's outgoing instruction (never carries NFA_INST_LITERAL_RUN_FLAG);
                // preserve targetBits/targetWord (extraCount == 0) for multi-state stepping.
                const NfaInstruction endInstCopy = instructions[endState];
                emitRunDesc(node.stateIdx, headCursor++, endInstCopy, baseOffset, runLen);

                // Emit sparse mid-chain restart checkpoints at the tail of m_literalRunDescs
                uint32_t prevCode = ToUnsignedCode(node.literal);
                walk              = node.firstChild;
                for (uint32_t k = 1; k + CHARS_PER_QUAD <= runLen; k++)
                {
                    if (isRestartCheckpoint(prevCode, k))
                    {
                        emitRunDesc(trieNodes[walk].stateIdx, checkpointCursor++, endInstCopy, baseOffset + k, runLen - k);
                    }

                    prevCode = ToUnsignedCode(trieNodes[walk].literal);
                    walk     = trieNodes[walk].firstChild;
                }
            }
        }

        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Cold code-point-stepping fallback for verifying an expected literal run in
    // UTF-8 or UTF-16 case-insensitive mode when the input contains multi-unit
    // sequences (e.g., 2-byte UTF-8 U+017F -> 'S', UTF-16 surrogate pairs) or under a 
    // custom non-standard policy.
    // Returns the exact number of input TChar units consumed (>= 0) on match, or -1 on
    // mismatch (avoids out-parameter stack spills in callers).
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE int64_t VerifyMultiUnitRunFallback(const TChar* NFA_RESTRICT text,
                                                    size_t                    remainingUnits,
                                                    const TChar* NFA_RESTRICT expected,
                                                    uint32_t                  runLen,
                                                    size_t                    verifiedPrefix) const noexcept
    {
        static_assert((IS_UTF8 || IS_UTF16) && IS_CASE_INSENSITIVE);

        const TChar* tailText      = text + verifiedPrefix;
        size_t       tailRemaining = remainingUnits - verifiedPrefix;
        const TChar* tailExpected  = expected + verifiedPrefix;
        uint32_t     tailRunLen    = runLen - static_cast<uint32_t>(verifiedPrefix);
        size_t       unitPos       = 0;

        for (uint32_t i = 0; i < tailRunLen; i++)
        {
            if (unitPos >= tailRemaining)
            {
                return -1;
            }

            uint32_t cp = DecodeAndFoldMultiUnitSymbol(tailText, tailRemaining, unitPos);
            if (cp != ToUnsignedCode(tailExpected[i]))
            {
                return -1;
            }
        }

        return static_cast<int64_t>(verifiedPrefix + unitPos);
    }

    // ---------------------------------------------------------------------------------
    // Inline wrapper converting VerifyMultiUnitRunFallback()'s signed register return
    // into (bool, outConsumed) for VerifyLiteralRunSwarOnly and VerifyLiteralRunForBackend.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool FinishMultiUnitRunFallback(const TChar* NFA_RESTRICT text,
                                                    size_t                    remainingLen,
                                                    const TChar* NFA_RESTRICT expected,
                                                    uint32_t                  runLen,
                                                    size_t                    verifiedPrefix,
                                                    size_t& NFA_RESTRICT      outConsumed) const noexcept
    {
        int64_t consumed = VerifyMultiUnitRunFallback(text, remainingLen, expected, runLen, verifiedPrefix);
        if (consumed < 0)
        {
            outConsumed = 0;
            return false;
        }

        outConsumed = static_cast<size_t>(consumed);
        return true;
    }

    // ---------------------------------------------------------------------------------
    // Inline 64-bit SWAR literal-run verifier used for < MIN_SIMD_BYTES runs, custom
    // non-standard policies, and SimdMode::Scalar.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool VerifyLiteralRunSwarOnly(const TChar* NFA_RESTRICT text,
                                                  size_t                    remainingLen,
                                                  const TChar* NFA_RESTRICT expected,
                                                  uint32_t                  runLen,
                                                  size_t& NFA_RESTRICT      outConsumed) const noexcept
    {
        if constexpr (IS_CASE_INSENSITIVE && !IS_ASCII_STANDARD_FOLD)
        {
            if constexpr (IS_UTF8 || IS_UTF16)
            {
                return FinishMultiUnitRunFallback(text, remainingLen, expected, runLen, 0, outConsumed);
            }
            else
            {
                // Fixed-width non-standard CustomCasePolicy: tight scalar run bypassing NFA bitsets
                for (uint32_t i = 0; i < runLen; i++)
                {
                    if (m_policy(text[i]) != expected[i])
                    {
                        outConsumed = 0;
                        return false;
                    }
                }

                outConsumed = runLen;
                return true;
            }
        }
        else
        {
            // Unified 64-bit SWAR loop covering full quads and overlapping unaligned tail
            // (runLen >= CHARS_PER_QUAD is guaranteed, so tail load at runLen - CHARS_PER_QUAD is always in-bounds)
            uint32_t i = 0;
            while (true)
            {
                uint32_t idx    = i;
                bool     isTail = false;

                if (i + CHARS_PER_QUAD > runLen)
                {
                    if ((runLen & CHARS_PER_QUAD_MASK) == 0)
                    {
                        break;
                    }

                    idx    = runLen - CHARS_PER_QUAD;
                    isTail = true;
                }

                uint64_t lhs = 0;
                if constexpr (IS_UTF8 || IS_UTF16)
                {
                    uint64_t quad = Read64Safe(text + idx);
                    if constexpr (IS_CASE_INSENSITIVE)
                    {
                        // Non-ASCII UTF-8 / UTF-16 under CI may change code-unit length (e.g., U+017F -> 'S');
                        // resume exact code-point verification from the already-verified boundary i.
                        if (!IsAsciiSwar(quad)) [[unlikely]]
                        {
                            return FinishMultiUnitRunFallback(text, remainingLen, expected, runLen, i, outConsumed);
                        }

                        lhs = ToUpperSwarAscii(quad);
                    }
                    else
                    {
                        lhs = quad;
                    }
                }
                else
                {
                    lhs = ReadNormalizedQuad(text + idx);
                }

                if (lhs != Read64Safe(expected + idx))
                {
                    outConsumed = 0;
                    return false;
                }

                if (isTail)
                {
                    break;
                }

                i += CHARS_PER_QUAD;
            }

            outConsumed = runLen;
            return true;
        }
    }

    // ---------------------------------------------------------------------------------
    // Tests whether a stripped leading-'?' pattern requirement byte matches startReqKey.
    // ---------------------------------------------------------------------------------
    static NFA_FORCEINLINE bool MatchesStartRequirement(uint8_t  req,
                                                        uint32_t startReqKey) noexcept
    {
        // Bits 0..5 must match the active start offset exactly; if startReqKey has bit 6 set
        // (prefixHadSep == true), reject patterns requiring PathSegment (req bit 6 == 1) while
        // allowing Default patterns (req bit 6 == 0).
        return static_cast<uint32_t>(req & MATCH_REQ_START_MASK) == (startReqKey & MATCH_REQ_START_MASK) &&
               (static_cast<uint32_t>(req) & (startReqKey & MATCH_REQ_PATH_SEG_BIT)) == 0;
    }

    // ---------------------------------------------------------------------------------
    // Walks stateIdx's MatchLinkNode chain and returns the first match-link index
    // satisfying startReqKey, or UINT32_MAX if none matches (used only when
    // m_strippedStartCount != 0).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE uint32_t FindFirstMatchingLinkForStart(uint32_t stateIdx,
                                                           uint32_t startReqKey) const noexcept
    {
        const MatchLinkNode* NFA_RESTRICT matchLinks   = m_matchLinks;
        const uint8_t* NFA_RESTRICT       startReqs    = m_matchStartReqs;
        uint32_t                          matchNodeIdx = m_stateMetadata[stateIdx].firstMatchIdx;

        while (matchNodeIdx != UINT32_MAX)
        {
            if (MatchesStartRequirement(startReqs[matchNodeIdx], startReqKey))
            {
                return matchNodeIdx;
            }

            matchNodeIdx = matchLinks[matchNodeIdx].nextMatchIdx;
        }

        return UINT32_MAX;
    }

    // ---------------------------------------------------------------------------------
    // Cold helper restricting m_word0PermanentAcceptMask to states possessing at least
    // one MatchLinkNode valid for startReqKey (used only when m_strippedStartCount != 0).
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE uint64_t FilterPermAcceptMaskForStart(uint32_t startReqKey) const noexcept
    {
        uint64_t walk     = m_word0PermanentAcceptMask;
        uint64_t filtered = 0;

        while (walk != 0)
        {
            uint32_t bit = BitScanForward64(walk);
            walk &= (walk - 1);

            if (FindFirstMatchingLinkForStart(bit, startReqKey) != UINT32_MAX)
            {
                filtered |= (1ULL << bit);
            }
        }

        return filtered;
    }

    // ---------------------------------------------------------------------------------
    // Cold outlined helper resolving an active permanent Word-0 accepting state's first
    // pattern context satisfying startReqKey when compile-time leading-'?' stripping is
    // active (m_strippedStartCount != 0). Outlined so the filtered loop and Cache Line 3
    // m_matchStartReqs access never bloat hot VM frames on normal NFAs.
    // ---------------------------------------------------------------------------------
    NFA_NOINLINE bool CheckWord0PermanentAcceptFiltered(uint64_t               permAcceptBits,
                                                        TContext* NFA_RESTRICT outContext,
                                                        uint32_t               startReqKey) const noexcept
    {
        while (permAcceptBits != 0)
        {
            uint32_t stateBit = BitScanForward64(permAcceptBits);
            permAcceptBits &= (permAcceptBits - 1);

            uint32_t matchNodeIdx = FindFirstMatchingLinkForStart(stateBit, startReqKey);
            if (matchNodeIdx != UINT32_MAX)
            {
                if (outContext != nullptr)
                {
                    *outContext = m_matchLinks[matchNodeIdx].context;
                }

                return true;
            }
        }

        return false;
    }

    // ---------------------------------------------------------------------------------
    // Resolves an active un-killable Word-0 WildcardScope::Default Op::Star accepting
    // state during a MatchFirst query, returning its first pattern context satisfying
    // startReqKey. Caller passes pre-masked permAcceptBits = (states0 & permAcceptMask)
    // != 0. Tests Cache Line 0 m_strippedStartCount == 0 to avoid touching Cache Line 3
    // (m_matchStartReqs) on normal NFAs.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool CheckWord0PermanentAccept(uint64_t               permAcceptBits,
                                                   TContext* NFA_RESTRICT outContext,
                                                   uint32_t               startReqKey) const noexcept
    {
        if (m_strippedStartCount == 0) [[likely]]
        {
            // Resolve the lowest-numbered active permanent accepting state's first context
            if (outContext != nullptr)
            {
                uint32_t stateBit     = BitScanForward64(permAcceptBits);
                uint32_t matchNodeIdx = m_stateMetadata[stateBit].firstMatchIdx;
                *outContext           = m_matchLinks[matchNodeIdx].context;
            }

            return true;
        }

        return CheckWord0PermanentAcceptFiltered(permAcceptBits, outContext, startReqKey);
    }

    // ---------------------------------------------------------------------------------
    // Reads the next input code unit (or decodes the next UTF-8 / UTF-16 code point)
    // from text[offset..length), advances offset, and folds non-ASCII values via TPolicy.
    // ASCII values (< 0x80) are returned raw because asciiMatchMask[128] pre-folds them.
    // Uses value-returning DecodedCodePoint helpers (and fused DecodeAndFoldUtf8NonAscii
    // for built-in UTF-8 Unicode folding) so offset never becomes address-taken inside
    // hot scalar VM loops.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE CodePointT ReadNextNormalizedSymbol(const TChar* NFA_RESTRICT text,
                                                        size_t                    length,
                                                        size_t& NFA_RESTRICT      offset) const noexcept
    {
        if constexpr (IS_UTF8)
        {
            uint8_t lead = static_cast<uint8_t>(text[offset]);
            if (lead < 0x80U) [[likely]]
            {
                offset += 1;
                return static_cast<uint32_t>(lead);
            }

            if constexpr (IS_CASE_INSENSITIVE && USES_BUILTIN_UNICODE_FOLD)
            {
                // Single out-of-line fused decode + delta-trie fold minimizes call overhead on non-ASCII UTF-8
                WildcardNfaDetail::DecodedCodePoint dec =
                    WildcardNfaDetail::DecodeAndFoldUtf8NonAscii<IS_TURKISH_FOLD>(text, length, offset);
                offset += dec.units;
                return dec.cp;
            }
            else
            {
                WildcardNfaDetail::DecodedCodePoint dec = WildcardNfaDetail::DecodeUtf8NonAscii(text, length, offset);
                offset += dec.units;
                uint32_t cp = dec.cp;
                if constexpr (IS_CASE_INSENSITIVE)
                {
                    cp = FoldNonAsciiCodePoint(cp);
                }

                return cp;
            }
        }
        else if constexpr (IS_UTF16)
        {
            uint16_t u0 = static_cast<uint16_t>(text[offset]);

            if constexpr (!IS_CASE_INSENSITIVE || IS_PURE_ASCII_FOLD)
            {
                // Non-surrogate BMP unit: avoid surrogate decode call; ASCII folding is baked into asciiMatchMask[128]
                if ((u0 & 0xF800U) != 0xD800U) [[likely]]
                {
                    offset += 1;
                    return static_cast<uint32_t>(u0);
                }

                WildcardNfaDetail::DecodedCodePoint dec = WildcardNfaDetail::DecodeUtf16Surrogate(text, length, offset);
                offset += dec.units;
                return dec.cp;
            }
            else
            {
                if (u0 < 0x80U) [[likely]]
                {
                    offset += 1;
                    return static_cast<uint32_t>(u0);
                }

                uint32_t cp = 0;
                if ((u0 & 0xF800U) != 0xD800U) [[likely]]
                {
                    offset += 1;
                    cp = static_cast<uint32_t>(u0);
                }
                else [[unlikely]]
                {
                    WildcardNfaDetail::DecodedCodePoint dec = WildcardNfaDetail::DecodeUtf16Surrogate(text, length, offset);
                    offset += dec.units;
                    cp      = dec.cp;
                }

                return FoldNonAsciiCodePoint(cp);
            }
        }
        else
        {
            (void)length;
            TChar ch = text[offset++];

            // ASCII characters (0x00..0x7F) are already pre-folded inside asciiMatchMask[128].
            // Only non-ASCII characters (>= 0x80) under non-ASCII-only CI policies require folding.
            if constexpr (IS_CASE_INSENSITIVE && !IS_PURE_ASCII_FOLD)
            {
                if (ToUnsignedCode(ch) >= 0x80U) [[unlikely]]
                {
                    ch = FoldNonAsciiCodePoint(ch);
                }
            }

            return ch;
        }
    }

    // ---------------------------------------------------------------------------------
    // Iterates over an instruction's primary target word and any overflow target words
    // in m_extraTargets, invoking apply(wordIdx, targetBits) inline for each target.
    // ---------------------------------------------------------------------------------
    template <typename TApplyFn>
    NFA_FORCEINLINE void ForEachInstructionTarget(const NfaInstruction& NFA_RESTRICT inst,
                                                  TApplyFn&&                         apply) const noexcept
    {
        apply(static_cast<uint32_t>(inst.targetWord), inst.targetBits);

        // Apply any overflow target words. Bit 31 (NFA_INST_LITERAL_RUN_FLAG) is strictly 0
        // whenever extraCount != 0 because literal-run states have extraCount == 0.
        if (inst.extraCount != 0)
        {
            const ExtraTargetWord* NFA_RESTRICT extra = &m_extraTargets[inst.extraOffset];
            for (uint32_t e = 0; e < inst.extraCount; e++)
            {
                apply(extra[e].targetWord, extra[e].targetBits);
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Applies all outgoing target state bits (primary target word + any overflow target
    // words) of inst into the Path A (<= 64 state words) state and mask buffers.
    // Derives the 64-bit word-mask bit in-register via (1ULL << (targetWord & 63)).
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE void ApplyInstructionTargetsStack(const NfaInstruction& NFA_RESTRICT inst,
                                                      uint64_t* NFA_RESTRICT             targetStates,
                                                      uint64_t& NFA_RESTRICT             wordsMask) const noexcept
    {
        ForEachInstructionTarget(inst, [&](uint32_t word, uint64_t bits) noexcept
        {
            targetStates[word] |= bits;
            wordsMask          |= (1ULL << (word & 63));
        });
    }

    // ---------------------------------------------------------------------------------
    // Applies all outgoing target state bits (primary target word + any overflow target
    // words) of inst into the Path B (65..4,096 state words) 3-level hierarchy buffers.
    // Derives 2-level and 3-level hierarchy mask bits in-register from targetWord.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE void ApplyInstructionTargetsSuper(const NfaInstruction& NFA_RESTRICT inst,
                                                      uint64_t* NFA_RESTRICT             targetStates,
                                                      uint64_t* NFA_RESTRICT             targetWordsMask,
                                                      uint64_t& NFA_RESTRICT             superMask) const noexcept
    {
        ForEachInstructionTarget(inst, [&](uint32_t word, uint64_t bits) noexcept
        {
            uint32_t maskIdx          = word >> 6;
            targetStates[word]       |= bits;
            targetWordsMask[maskIdx] |= (1ULL << (word & 63));
            superMask                |= (1ULL << (maskIdx & 63));
        });
    }

    // ---------------------------------------------------------------------------------
    // Applies all outgoing target state bits (primary target word + any overflow target
    // words) of inst into the Path C (> 4,096 state words) 4-level hierarchy buffers.
    // Derives L2 wordsMask, L3 superMask, and L4 hyperMask bits in-register from 
    // targetWord.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE void ApplyInstructionTargetsHyper(const NfaInstruction& NFA_RESTRICT inst,
                                                      uint64_t* NFA_RESTRICT             targetStates,
                                                      uint64_t* NFA_RESTRICT             targetWordsMask,
                                                      uint64_t* NFA_RESTRICT             targetSuperMask,
                                                      uint64_t& NFA_RESTRICT             hyperMask) const noexcept
    {
        ForEachInstructionTarget(inst, [&](uint32_t word, uint64_t bits) noexcept
        {
            uint32_t maskIdx           = word >> 6;
            uint32_t superIdx          = word >> 12;
            targetStates[word]        |= bits;
            targetWordsMask[maskIdx]  |= (1ULL << (word & 63));
            targetSuperMask[superIdx] |= (1ULL << (maskIdx & 63));
            hyperMask                 |= (1ULL << (superIdx & 63));
        });
    }

    // ---------------------------------------------------------------------------------
    // Extracts all matching pattern contexts from a surviving state word at the end of
    // input evaluation, enforcing m_matchStartReqs when compile-time leading-'?'
    // stripping is active (checked via Cache Line 0 m_strippedStartCount != 0 to avoid
    // touching Cache Line 3 on normal NFAs). Returns true if matchFirst is set and a
    // match was resolved.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool HarvestWordMatches(uint32_t               wordIdx,
                                            uint64_t               wordStates,
                                            TContext* NFA_RESTRICT outContexts,
                                            uint32_t               maxMatches,
                                            uint32_t& NFA_RESTRICT matched,
                                            bool                   matchFirst,
                                            uint32_t               startReqKey) const noexcept
    {
        // Filter surviving active states in this word down to accepting states only
        const uint64_t* NFA_RESTRICT         acceptStates  = GetAcceptStates();
        const NfaStateMetadata* NFA_RESTRICT stateMetadata = m_stateMetadata;
        const MatchLinkNode* NFA_RESTRICT    matchLinks    = m_matchLinks;
        const bool                           hasStartReqs  = (m_strippedStartCount != 0);
        uint64_t                             acceptBits    = wordStates & acceptStates[wordIdx];
        uint32_t                             baseStateIdx  = wordIdx << 6;

        while (acceptBits != 0)
        {
            uint32_t stateBit = BitScanForward64(acceptBits);
            acceptBits &= (acceptBits - 1);

            // Walk the singly-linked list of pattern contexts associated with this accepting state
            uint32_t matchNodeIdx = stateMetadata[baseStateIdx + stateBit].firstMatchIdx;

            while (matchNodeIdx != UINT32_MAX)
            {
                const MatchLinkNode& matchLink = matchLinks[matchNodeIdx];

                if (hasStartReqs) [[unlikely]]
                {
                    if (!MatchesStartRequirement(m_matchStartReqs[matchNodeIdx], startReqKey))
                    {
                        matchNodeIdx = matchLink.nextMatchIdx;
                        continue;
                    }
                }

                if (matchFirst)
                {
                    if (outContexts != nullptr)
                    {
                        *outContexts = matchLink.context;
                    }

                    return true;
                }

                // Store up to maxMatches contexts while still counting total matches in matched
                if (outContexts != nullptr && matched < maxMatches)
                {
                    outContexts[matched] = matchLink.context;
                }

                matched++;
                matchNodeIdx = matchLink.nextMatchIdx;
            }
        }

        return false;
    }

    // ---------------------------------------------------------------------------------
    // Compiles a contiguous or indexed subset of normalized PatternEntry records into
    // this NFA instance's runtime tables without copying raw pattern buffers.
    // ---------------------------------------------------------------------------------
    Status CompilePatternSubset(const PatternEntry* NFA_RESTRICT patterns,
                                const uint32_t* NFA_RESTRICT     subsetIndices,
                                uint32_t                         subsetCount) noexcept
    {
        // Step 0: Decide whether compile-time leading-'?' stripping activates on this subset
        Status status = AnalyzeAndConfigureLeadingAnyStripping(patterns, subsetIndices, subsetCount);
        if (status != Status::Success)
        {
            return status;
        }

        // Step 1: Insert all normalized patterns (past any stripped leading '?') into the prefix Trie
        TrieNode* trieNodes     = nullptr;
        uint32_t  trieNodeCount = 0;
        status                  = BuildPrefixTrie(patterns, subsetIndices, subsetCount, trieNodes, trieNodeCount);
        if (status != Status::Success)
        {
            return status;
        }

        // Step 2: Detect any shared anchored root literal prefix, Radix-compress strictly
        // deterministic literal chains, and assign state indices using Chain-Contiguous
        // Sibling BFS + tail deferral of cold interior states on large NFAs (> 4,096 nodes).
        uint32_t lastPrefNode  = 0;
        uint32_t rootPrefixLen = FindSharedRootLiteralPrefix(trieNodes, lastPrefNode);
        uint32_t anchorNode    = (rootPrefixLen > 0) ? lastPrefNode : 0;
        uint32_t stateCount    = 0;

        status = AssignStateIndicesBfs(trieNodes,
                                       trieNodeCount,
                                       anchorNode,
                                       stateCount);
        if (status != Status::Success)
        {
            FreeBuffer(trieNodes);
            return status;
        }

        // Step 3: Allocate and populate runtime NFA instruction, cold state metadata, and SWAR filter tables
        uint64_t* scratchTargetBits = nullptr;
        uint32_t* touchedWords      = nullptr;
        status = AllocateRuntimeTables(trieNodes,
                                       trieNodeCount,
                                       stateCount,
                                       scratchTargetBits,
                                       touchedWords);
        if (status != Status::Success)
        {
            FreeBuffer(trieNodes);
            return status;
        }

        PopulateInstructionsAndFilters(trieNodes,
                                       trieNodeCount,
                                       stateCount,
                                       scratchTargetBits,
                                       touchedWords);
        FreeBuffer(touchedWords);
        FreeBuffer(scratchTargetBits);

        // Step 4: Build exact-sized literal-run buffer (including shared anchored root prefix)
        // and front-loaded L2-hot LiteralRunDesc table for Radix and mid-Trie literal runs.
        status = BuildLiteralRunsAndDescriptors(trieNodes,
                                                trieNodeCount,
                                                rootPrefixLen);
        if (status != Status::Success)
        {
            FreeBuffer(trieNodes);
            return status;
        }

        // Step 5: Compute initial active states and hierarchy masks from anchorNode
        uint64_t* initSuperMask = (m_stateWords64 > SUPERMASK_FAST_PATH_WORDS)
            ? GetInitialSuperMask()
            : nullptr;

        ComputeClosureAndHierarchyMasks(trieNodes,
                                        anchorNode,
                                        m_initialStates,
                                        GetInitialWordsMask(),
                                        initSuperMask,
                                        m_initialTopMask);

        // Step 6: Configure SWAR / SIMD Optimization 2 (Steady-State '*' 2-Char / Dual-Broadcast / Teddy2 / LUT / SkipToNonAscii)
        ConfigureStarSteadyStateSkip(trieNodes, anchorNode);

        FreeBuffer(trieNodes);
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Templated VM Execution Engine (Path A tiered stack fast-paths, Path B superMask,
    // and Path C 4-level hyperMask)
    // ---------------------------------------------------------------------------------
    #include "wild_card_nfa_vm_backend.inl"

    // ---------------------------------------------------------------------------------
    // Resolves the single-entry ISA-specialized VM dispatch function pointer based on
    // m_activeSimdMode and whether partitioned / stripped-leading-'?' dispatch is needed.
    // Normal automata dispatch straight into ExecuteVmDispatch with zero extra branches.
    // ---------------------------------------------------------------------------------
    template <typename TTraits>
    static constexpr ExecuteVmFn SelectVmDispatchFn(bool useExtendedDispatch) noexcept
    {
        return useExtendedDispatch ? &ExecuteVmDispatchExtended<TTraits>
                                   : &ExecuteVmDispatch<TTraits>;
    }

    static ExecuteVmFn ResolveExecuteVmFn(SimdMode activeMode,
                                          bool     useExtendedDispatch) noexcept
    {
        switch (activeMode)
        {
#if defined(NFA_HAS_X86)
            case SimdMode::Sse41:
                return SelectVmDispatchFn<WildcardNfaDetail::TraitsSse41>(useExtendedDispatch);
            case SimdMode::Avx2:
                return SelectVmDispatchFn<WildcardNfaDetail::TraitsAvx2>(useExtendedDispatch);
            case SimdMode::Avx512:
                return SelectVmDispatchFn<WildcardNfaDetail::TraitsAvx512>(useExtendedDispatch);
#elif defined(NFA_HAS_NEON)
            case SimdMode::Neon:
                return SelectVmDispatchFn<WildcardNfaDetail::TraitsNeon>(useExtendedDispatch);
#endif
            default:
                return SelectVmDispatchFn<WildcardNfaDetail::TraitsScalar>(useExtendedDispatch);
        }
    }

    // ---------------------------------------------------------------------------------
    // Core VM entry point shared by MatchFirst and MatchAll.
    // Dispatches ONCE into the ISA-specialized VM backend so all SIMD prefix checks,
    // steady-state skippers, and mid-Trie literal runs use direct non-indirect calls.
    // ---------------------------------------------------------------------------------
    NFA_FORCEINLINE bool ExecuteVm(const TChar* NFA_RESTRICT text,
                                   size_t                    length,
                                   TContext* NFA_RESTRICT    outContexts,
                                   uint32_t                  maxMatches,
                                   uint32_t* NFA_RESTRICT    outMatchCount,
                                   bool                      matchFirst,
                                   WildcardNfaScratch*       externalScratch = nullptr) const noexcept
    {
        return m_executeVmFn(this, text, length, outContexts, maxMatches, outMatchCount, matchFirst, externalScratch);
    }

public:

    // ---------------------------------------------------------------------------------
    // Runtime SIMD Capability Introspection Helpers
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Detects and returns the highest SIMD backend supported by both the host CPU and
    // operating system (checked via CPUID/OSXSAVE/XCR0 on x64 or NEON on ARM64).
    //
    // Return:
    //   The highest executable SimdMode on the current host (Avx512, Avx2, Sse41,
    //   Neon, or Scalar).
    // ---------------------------------------------------------------------------------
    static SimdMode DetectBestSimdMode() noexcept
    {
        return WildcardNfaDetail::DetectBestSimdMode();
    }

    // ---------------------------------------------------------------------------------
    // Queries whether a specific SimdMode can execute safely on the current host CPU
    // and operating system.
    //
    // Parameters:
    //   mode - The SIMD backend mode to check for host support.
    //
    // Return:
    //   True if mode is executable on the current host, false otherwise.
    // ---------------------------------------------------------------------------------
    static bool IsSimdModeSupported(SimdMode mode) noexcept
    {
        return WildcardNfaDetail::IsSimdModeSupported(mode);
    }

    // ---------------------------------------------------------------------------------
    // Returns the concrete SIMD backend resolved and bound to this WildcardNfa instance
    // at construction time (never returns SimdMode::Auto).
    //
    // Return:
    //   The active resolved SimdMode (Scalar, Sse41, Avx2, Avx512, or Neon).
    // ---------------------------------------------------------------------------------
    SimdMode GetActiveSimdMode() const noexcept
    {
        return m_activeSimdMode;
    }

    // ---------------------------------------------------------------------------------
    // Returns the number of uint64_t scratch words required for Path B / Path C
    // execution (0 for Path A or uncompiled NFAs). Can be passed to
    // WildcardNfaScratch::Reserve() to pre-warm caller-owned workspaces at startup and
    // eliminate first-call allocation or internal ScratchPool atomics. When anchored /
    // leading-'*' partitioning is active, returns the maximum required across both NFAs.
    //
    // Return:
    //   Required scratch buffer size in uint64_t words, or 0 if Path A / uncompiled.
    // ---------------------------------------------------------------------------------
    size_t GetScratchWordsRequired() const noexcept
    {
        if (!m_compiled.load(std::memory_order_acquire))
        {
            return 0;
        }

        size_t primaryWords = (m_stateWords64 <= STACK_FAST_PATH_WORDS)
            ? 0U
            : static_cast<size_t>(m_stateWords64 + GetActiveMaskWords64() + GetSuperMaskWords64()) * 2;
        size_t starWords    = (m_starSubNfa != nullptr) ? m_starSubNfa->GetScratchWordsRequired() : 0U;

        return (primaryWords > starWords) ? primaryWords : starWords;
    }

    // ---------------------------------------------------------------------------------
    // Lock-freely releases idle Path B / Path C buffers from the internal ScratchPool
    // outside slot latches and shrinks the active probe window to match live
    // concurrency. Up to maxRetainedIdleSlots warm idle slots in [0 .. maxRetained - 1]
    // are kept allocated (pass 0 to shed all idle buffers). Also trims the partitioned
    // leading-'*' sub-NFA if present.
    //
    // Concurrency:
    //   Lock-free and safe concurrently with MatchFirst() / MatchAll(). Callers must
    //   synchronize externally against AddPattern(), Compile(), Clear(), and ~WildcardNfa().
    //
    // Parameters:
    //   maxRetainedIdleSlots - Number of low-indexed idle pool slots to keep warm
    //                          (default 0 releases all currently idle buffers).
    // ---------------------------------------------------------------------------------
    void TrimScratchBuffers(uint32_t maxRetainedIdleSlots = 0U) const noexcept
    {
        if (!m_compiled.load(std::memory_order_acquire))
        {
            return;
        }

        WildcardNfaDetail::ScratchPool* pool = m_scratchPool.load(std::memory_order_acquire);
        if (pool != nullptr)
        {
            pool->Trim(maxRetainedIdleSlots);
        }

        if (m_starSubNfa != nullptr)
        {
            m_starSubNfa->TrimScratchBuffers(maxRetainedIdleSlots);
        }
    }

    // ---------------------------------------------------------------------------------
    // Constructors & Destructor
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Constructs an empty NFA instance configured with path separator policy, runtime
    // SIMD backend mode (defaulting to SimdMode::Auto), and an optional TPolicy instance.
    //
    // Parameters:
    //   separatorMode - Path delimiter(s) halting WildcardScope::PathSegment wildcards
    //                   (default PathSeparatorMode::Native).
    //   simdMode      - Desired SIMD backend or SimdMode::Auto for CPUID/OS detection.
    //   policy        - Case/encoding policy instance (default-constructed if omitted).
    // ---------------------------------------------------------------------------------
    explicit WildcardNfa(PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                         SimdMode          simdMode      = SimdMode::Auto,
                         TPolicy           policy        = TPolicy{}) noexcept(std::is_nothrow_move_constructible_v<TPolicy>)
        : m_compiled(false),
          m_separatorMode(separatorMode),
          m_activeSimdMode(WildcardNfaDetail::ResolveSimdMode(simdMode)),
          m_strippedStartCount(0),
          m_stateWords64(0),
          m_prefixLength(0),
          m_stateCount(0),
          m_instructions(nullptr),
          m_stateMetadata(nullptr),
          m_wordFilters(nullptr),
          m_extraTargets(nullptr),
          m_matchLinks(nullptr),
          m_initialStates(nullptr),
          m_literalRuns(nullptr),
          m_literalRunDescs(nullptr),
          m_initialTopMask(0),
          m_steadyStateWord0(0),
          m_word0DefaultStarMask(0),
          m_word0PermanentAcceptMask(0),
          m_scratchPool(nullptr),
          m_executeVmFn(ResolveExecuteVmFn(m_activeSimdMode, false)),
          m_starExitBroadcast1(0),
          m_starExitBroadcast2(0),
          m_rootSteadyStateKind(RootSteadyStateKind::None),
          m_rootStarStopOnNonAscii(false),
          m_rootStarNextStopOnNonAscii(false),
          m_hasStart0Patterns(false),
          m_rootStarAsciiLut{},
          m_starSubNfa(nullptr),
          m_strippedStarts(nullptr),
          m_matchStartReqs(nullptr),
          m_patterns(nullptr),
          m_patternCount(0),
          m_patternCapacity(0),
          m_policy(std::move(policy))
    {
    }

    // ---------------------------------------------------------------------------------
    // Convenience constructor selecting a specific SimdMode directly as the first argument.
    //
    // Parameters:
    //   simdMode      - Desired SIMD backend or SimdMode::Auto for automatic detection.
    //   separatorMode - Path delimiter(s) halting WildcardScope::PathSegment wildcards.
    //   policy        - Case/encoding policy instance (default-constructed if omitted).
    // ---------------------------------------------------------------------------------
    explicit WildcardNfa(SimdMode          simdMode,
                         PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                         TPolicy           policy        = TPolicy{}) noexcept(std::is_nothrow_move_constructible_v<TPolicy>)
        : WildcardNfa(separatorMode, simdMode, std::move(policy))
    {
    }

    // ---------------------------------------------------------------------------------
    // Convenience constructor accepting a custom TPolicy instance directly as the first
    // argument (suitable for stateful NfaCustomCasePolicy functors).
    //
    // Parameters:
    //   policy        - Custom case/encoding policy instance to move into the engine.
    //   separatorMode - Path delimiter(s) halting WildcardScope::PathSegment wildcards.
    //   simdMode      - Desired SIMD backend or SimdMode::Auto for automatic detection.
    // ---------------------------------------------------------------------------------
    explicit WildcardNfa(TPolicy           policy,
                         PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                         SimdMode          simdMode      = SimdMode::Auto) noexcept(std::is_nothrow_move_constructible_v<TPolicy>)
        : WildcardNfa(separatorMode, simdMode, std::move(policy))
    {
    }

    // ---------------------------------------------------------------------------------
    // Destructor freeing all pattern staging allocations, compiled NFA state tables,
    // partitioned sub-NFAs, and any lazily materialized ScratchPool buffers.
    //
    // WARNING: Callers must ensure no concurrent MatchFirst(), MatchAll(), or
    // TrimScratchBuffers() calls are in flight before destroying this instance.
    // ---------------------------------------------------------------------------------
    ~WildcardNfa() noexcept
    {
        Clear();
    }

    WildcardNfa(const WildcardNfa&)            = delete;
    WildcardNfa& operator=(const WildcardNfa&) = delete;

    // ---------------------------------------------------------------------------------
    // Compiled Automaton Diagnostics
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Returns the total number of live compiled NFA states across the primary automaton
    // and any partitioned leading-'*' sub-NFA (after Trie prefix merging, root prefix
    // extraction, and deterministic Radix compression).
    //
    // Return:
    //   Total compiled live NFA state count, or 0 if not compiled.
    // ---------------------------------------------------------------------------------
    uint32_t GetStateCount() const noexcept
    {
        if (!m_compiled.load(std::memory_order_acquire))
        {
            return 0U;
        }

        return m_stateCount + ((m_starSubNfa != nullptr) ? m_starSubNfa->m_stateCount : 0U);
    }

    // ---------------------------------------------------------------------------------
    // Returns the maximum number of 64-bit state words required across the primary
    // automaton and any partitioned leading-'*' sub-NFA (reflecting execution tier:
    // <= 64 -> Path A stack, 65..4,096 -> Path B superMask, > 4,096 -> Path C hyperMask).
    //
    // Return:
    //   Maximum 64-bit state word count, or 0 if not compiled.
    // ---------------------------------------------------------------------------------
    uint32_t GetStateWordCount() const noexcept
    {
        if (!m_compiled.load(std::memory_order_acquire))
        {
            return 0U;
        }

        uint32_t starWords = (m_starSubNfa != nullptr) ? m_starSubNfa->m_stateWords64 : 0U;
        return (m_stateWords64 > starWords) ? m_stateWords64 : starWords;
    }

    // ---------------------------------------------------------------------------------
    // Pattern Lifecycle & Compilation API
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Clears all registered patterns and frees compiled state, returning the engine
    // to a clean slate without requiring destruction and reallocation.
    //
    // WARNING: Not thread-safe. Callers must synchronize externally against concurrent
    // MatchFirst(), MatchAll(), TrimScratchBuffers(), AddPattern(), and Compile() calls.
    // ---------------------------------------------------------------------------------
    void Clear() noexcept
    {
        FreeCompiledBuffers();

        // Free each pattern's individual buffer followed by the staging array
        if (m_patterns != nullptr)
        {
            for (uint32_t i = 0; i < m_patternCount; i++)
            {
                FreeBuffer(m_patterns[i].pattern);
            }

            FreeBuffer(m_patterns);
            m_patterns = nullptr;
        }

        m_patternCount    = 0;
        m_patternCapacity = 0;
    }

    // ---------------------------------------------------------------------------------
    // Adds a wildcard pattern and associated context to the staging array.
    // Enforces TPolicy::IsValid(), decodes UTF-8 / UTF-16 code points (when IS_UTF8
    // or IS_UTF16 is true), and pre-normalizes pattern casing at insertion time via
    // TPolicy / 64-bit SWAR. Adding a pattern invalidates any previously compiled
    // runtime tables; Compile() must be called before querying.
    //
    // Pattern Syntax:
    //   '*' matches 0+ code units/points, '?' matches 1 code unit/point, and '|' escapes
    //   literal '*', '?', and '|' ('|*', '|?', '||'). An empty pattern (length == 0) is
    //   valid and matches only empty input strings.
    //
    // WARNING: Not thread-safe. Do not call AddPattern() concurrently with MatchFirst(),
    // MatchAll(), Compile(), Clear(), or other AddPattern() calls.
    //
    // Parameters:
    //   pattern - Pointer to the pattern code-unit buffer (may be nullptr iff length == 0).
    //   length  - Number of TChar code units in pattern.
    //   scope   - Wildcard boundary behavior (WildcardScope::Default or PathSegment).
    //   context - Trivially copyable caller payload associated with this pattern.
    //
    // Return:
    //   Status::Success on registration;
    //   Status::InvalidParameter if pattern is null with length > 0, length overflows
    //     limits, scope is invalid, or TPolicy::IsValid() rejects the pattern;
    //   Status::InsufficientResources if heap allocation fails or pattern capacity overflows.
    // ---------------------------------------------------------------------------------
    Status AddPattern(const TChar* NFA_RESTRICT    pattern,
                      size_t                       length,
                      WildcardScope                scope,
                      const TContext& NFA_RESTRICT context) noexcept
    {
        // Validate pointer, byte-size overflow limits, and wildcard scope enumerator
        if ((pattern == nullptr && length > 0) ||
            length > (UINT32_MAX / sizeof(CodePointT)) ||
            (scope != WildcardScope::Default && scope != WildcardScope::PathSegment))
        {
            return Status::InvalidParameter;
        }

        // Enforce compile-time CasePolicy input validation (e.g., ASCII-only guard)
        StringViewType patternView = (length > 0) ? StringViewType(pattern, length) : StringViewType{};
        if (!TPolicy::IsValid(patternView))
        {
            return Status::InvalidParameter;
        }

        // Adding a new pattern invalidates any previously compiled NFA tables
        if (m_compiled.load(std::memory_order_acquire))
        {
            FreeCompiledBuffers();
        }

        // Grow the pattern staging array geometrically (starting at 16 entries) when full
        if (m_patternCount == m_patternCapacity)
        {
            if (m_patternCapacity > (UINT32_MAX / 2))
            {
                return Status::InsufficientResources;
            }

            uint32_t                   newCapacity = (m_patternCapacity == 0) ? 16U : (m_patternCapacity * 2U);
            PatternEntry* NFA_RESTRICT newPatterns = AllocateBuffer<PatternEntry>(static_cast<size_t>(newCapacity), false);
            if (newPatterns == nullptr)
            {
                return Status::InsufficientResources;
            }

            if (m_patterns != nullptr)
            {
                std::memcpy(newPatterns,
                            m_patterns,
                            static_cast<size_t>(m_patternCount) * sizeof(PatternEntry));
                FreeBuffer(m_patterns);
            }

            m_patterns        = newPatterns;
            m_patternCapacity = newCapacity;
        }

        CodePointT* NFA_RESTRICT patternCopy = nullptr;
        uint32_t                 storedLen   = 0;

        // Allocate and decode / copy / case-fold the pattern into heap storage
        if (length > 0)
        {
            if constexpr (IS_UTF8 || IS_UTF16)
            {
                size_t cpCount = 0;
                if constexpr (IS_UTF8)
                {
                    cpCount = WildcardNfaDetail::CountUtf8CodePoints(pattern, length);
                }
                else
                {
                    cpCount = WildcardNfaDetail::CountUtf16CodePoints(pattern, length);
                }

                patternCopy = AllocateBuffer<CodePointT>(cpCount, false);
                if (patternCopy == nullptr)
                {
                    return Status::InsufficientResources;
                }

                size_t pos    = 0;
                size_t outIdx = 0;

                while (pos < length)
                {
                    patternCopy[outIdx++] = DecodeAndFoldMultiUnitSymbol(pattern, length, pos);
                }

                storedLen = static_cast<uint32_t>(outIdx);
            }
            else
            {
                patternCopy = AllocateBuffer<CodePointT>(length, false);
                if (patternCopy == nullptr)
                {
                    return Status::InsufficientResources;
                }

                if constexpr (IS_CASE_INSENSITIVE)
                {
                    NormalizeFixedPatternBuffer(patternCopy, pattern, length);
                }
                else
                {
                    std::memcpy(patternCopy, pattern, length * sizeof(TChar));
                }

                storedLen = static_cast<uint32_t>(length);
            }
        }

        m_patterns[m_patternCount].pattern = patternCopy;
        m_patterns[m_patternCount].length  = storedLen;
        m_patterns[m_patternCount].scope   = scope;
        m_patterns[m_patternCount].context = context;
        m_patternCount++;

        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // C++20 std::basic_string_view overload for AddPattern(), forwarding directly to
    // the pointer + length implementation.
    //
    // WARNING: Not thread-safe. Callers must synchronize mutations externally.
    //
    // Parameters:
    //   pattern - String view representing the wildcard pattern.
    //   scope   - Wildcard boundary behavior (WildcardScope::Default or PathSegment).
    //   context - Trivially copyable caller payload associated with this pattern.
    //
    // Return:
    //   Status::Success, Status::InvalidParameter, or Status::InsufficientResources.
    // ---------------------------------------------------------------------------------
    Status AddPattern(StringViewType               pattern,
                      WildcardScope                scope,
                      const TContext& NFA_RESTRICT context) noexcept
    {
        return AddPattern(pattern.data(), pattern.size(), scope, context);
    }

    // ---------------------------------------------------------------------------------
    // Compiles all staged patterns into a prefix-deduplicated Trie NFA (applying
    // compile-time Anchored / Leading-'*' partitioning and leading-'?' stripping into
    // a single Radix-compressed Trie when applicable), builds all SWAR / SIMD tables,
    // and publishes the compiled state with Release memory ordering.
    // If no patterns are registered, succeeds immediately and leaves the NFA uncompiled
    // (queries safely return false). On failure, frees partial compiled tables while
    // preserving staged patterns.
    //
    // WARNING: Not thread-safe. Do not call Compile() concurrently with MatchFirst(),
    // MatchAll(), TrimScratchBuffers(), AddPattern(), or Clear().
    //
    // Return:
    //   Status::Success if compilation succeeded (or 0 patterns were staged);
    //   Status::InsufficientResources if allocation failed or the compiled automaton
    //     exceeded MAX_INSTRUCTIONS (4,194,304 states) or table index limits.
    // ---------------------------------------------------------------------------------
    Status Compile() noexcept
    {
        FreeCompiledBuffers();

        if (m_patternCount == 0)
        {
            return Status::Success;
        }

        // Partition mixed anchored + leading-'*' pattern sets so anchored patterns retain
        // full Radix compression, shared literal prefixes, and mid-Trie literal runs while
        // leading-'*' patterns compile into a compact dedicated sub-NFA with full SIMD skip.
        // Gated on nothrow copy-constructible TPolicy so m_policy can be copied into starSub safely.
        if constexpr (std::is_nothrow_copy_constructible_v<TPolicy>)
        {
            uint32_t starCount = 0;
            for (uint32_t i = 0; i < m_patternCount; i++)
            {
                if (IsPatternLeadingStar(m_patterns[i]))
                {
                    starCount++;
                }
            }

            uint32_t nonStarCount = m_patternCount - starCount;
            if (starCount > 0 && nonStarCount > 0)
            {
                uint32_t* NFA_RESTRICT anchoredIndices = AllocateBuffer<uint32_t>(static_cast<size_t>(nonStarCount), false);
                uint32_t* NFA_RESTRICT starIndices     = AllocateBuffer<uint32_t>(static_cast<size_t>(starCount), false);
                WildcardNfa*           starSub         = new (std::nothrow) WildcardNfa(m_separatorMode, m_activeSimdMode, m_policy);

                if (anchoredIndices == nullptr || starIndices == nullptr || starSub == nullptr)
                {
                    FreeBuffer(anchoredIndices);
                    FreeBuffer(starIndices);
                    delete starSub;
                    FreeCompiledBuffers();
                    return Status::InsufficientResources;
                }

                uint32_t anchoredCursor = 0;
                uint32_t starCursor     = 0;
                for (uint32_t i = 0; i < m_patternCount; i++)
                {
                    if (IsPatternLeadingStar(m_patterns[i]))
                    {
                        starIndices[starCursor++] = i;
                    }
                    else
                    {
                        anchoredIndices[anchoredCursor++] = i;
                    }
                }

                Status starStatus = starSub->CompilePatternSubset(m_patterns, starIndices, starCount);
                FreeBuffer(starIndices);

                if (starStatus != Status::Success)
                {
                    FreeBuffer(anchoredIndices);
                    delete starSub;
                    FreeCompiledBuffers();
                    return starStatus;
                }

                starSub->m_executeVmFn = ResolveExecuteVmFn(starSub->m_activeSimdMode, false);
                starSub->m_compiled.store(true, std::memory_order_release);

                Status anchoredStatus = CompilePatternSubset(m_patterns, anchoredIndices, nonStarCount);
                FreeBuffer(anchoredIndices);

                if (anchoredStatus != Status::Success)
                {
                    delete starSub;
                    FreeCompiledBuffers();
                    return anchoredStatus;
                }

                m_starSubNfa  = starSub;
                m_executeVmFn = ResolveExecuteVmFn(m_activeSimdMode, true);
                m_compiled.store(true, std::memory_order_release);
                return Status::Success;
            }
        }

        Status status = CompilePatternSubset(m_patterns, nullptr, m_patternCount);
        if (status != Status::Success)
        {
            FreeCompiledBuffers();
            return status;
        }

        // Select pure ExecuteVmDispatch (zero overhead) when no stripped leading-'?'
        // offsets exist, or ExecuteVmDispatchExtended when multi-start stripping is active.
        m_executeVmFn = ResolveExecuteVmFn(m_activeSimdMode, (m_strippedStartCount > 0));

        // Publish compiled state with Release semantics so all populated NFA tables
        // are globally visible on ARM64 before concurrent readers observe m_compiled == true.
        m_compiled.store(true, std::memory_order_release);
        return Status::Success;
    }

    // ---------------------------------------------------------------------------------
    // Single-Match Query API (MatchFirst)
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Evaluates input text against all compiled patterns and returns immediately upon
    // resolving the first matching pattern context (including early-exit when an
    // un-killable permanent Word-0 '*' accepting state activates mid-scan).
    // Uses the internal lock-free ScratchPool automatically if Path B / Path C is active.
    //
    // Concurrency:
    //   Lock-free and safe for concurrent execution across multiple threads after
    //   Compile() succeeds.
    //
    // Parameters:
    //   text       - Pointer to the target code-unit buffer (may be nullptr iff length == 0).
    //   length     - Number of TChar code units in text.
    //   outContext - Optional out-pointer receiving the matched TContext on success;
    //                may be nullptr for boolean existence-only checks.
    //
    // Return:
    //   True if at least one compiled pattern matched (populating *outContext if non-null);
    //   false if uncompiled, text is null with length > 0, no pattern matched, or Path B/C
    //   scratch allocation failed.
    // ---------------------------------------------------------------------------------
    bool MatchFirst(const TChar* NFA_RESTRICT text,
                    size_t                    length,
                    TContext* NFA_RESTRICT    outContext) const noexcept
    {
        return ExecuteVm(text, length, outContext, 1, nullptr, true, nullptr);
    }

    // ---------------------------------------------------------------------------------
    // C++20 std::basic_string_view overload for MatchFirst().
    //
    // Concurrency:
    //   Lock-free and safe for concurrent execution across multiple threads after Compile().
    //
    // Parameters:
    //   text       - String view representing the target text to evaluate.
    //   outContext - Optional out-pointer receiving the matched TContext on success
    //                (may be nullptr for boolean existence-only checks).
    //
    // Return:
    //   True if a compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchFirst(StringViewType         text,
                    TContext* NFA_RESTRICT outContext) const noexcept
    {
        return ExecuteVm(text.data(), text.size(), outContext, 1, nullptr, true, nullptr);
    }

    // ---------------------------------------------------------------------------------
    // Zero-atomic MatchFirst() overload accepting a caller-owned thread-confined
    // WildcardNfaScratch workspace to bypass internal ScratchPool atomics and TLS
    // lookups on Path B / Path C automata.
    //
    // Concurrency:
    //   Lock-free on this WildcardNfa instance; scratch must be confined to the calling
    //   thread (same-thread re-entrancy safely falls back to the internal ScratchPool).
    //
    // Parameters:
    //   text       - Pointer to the target code-unit buffer (may be nullptr iff length == 0).
    //   length     - Number of TChar code units in text.
    //   outContext - Optional out-pointer receiving the matched TContext on success
    //                (may be nullptr for boolean existence-only checks).
    //   scratch    - Caller-owned reusable WildcardNfaScratch workspace (auto-grows if needed).
    //
    // Return:
    //   True if a compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchFirst(const TChar* NFA_RESTRICT text,
                    size_t                    length,
                    TContext* NFA_RESTRICT    outContext,
                    WildcardNfaScratch&       scratch) const noexcept
    {
        return ExecuteVm(text, length, outContext, 1, nullptr, true, &scratch);
    }

    // ---------------------------------------------------------------------------------
    // C++20 std::basic_string_view zero-atomic MatchFirst() overload accepting a
    // caller-owned WildcardNfaScratch workspace.
    //
    // Concurrency:
    //   Lock-free on this WildcardNfa instance; scratch must be thread-confined.
    //
    // Parameters:
    //   text       - String view representing the target text to evaluate.
    //   outContext - Optional out-pointer receiving the matched TContext on success
    //                (may be nullptr for boolean existence-only checks).
    //   scratch    - Caller-owned reusable WildcardNfaScratch workspace.
    //
    // Return:
    //   True if a compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchFirst(StringViewType         text,
                    TContext* NFA_RESTRICT outContext,
                    WildcardNfaScratch&    scratch) const noexcept
    {
        return ExecuteVm(text.data(), text.size(), outContext, 1, nullptr, true, &scratch);
    }

    // ---------------------------------------------------------------------------------
    // Multi-Match Query API (MatchAll)
    // ---------------------------------------------------------------------------------

    // ---------------------------------------------------------------------------------
    // Evaluates input text against all compiled patterns, writing up to maxMatches
    // matching contexts into outContexts and reporting the total number of matched
    // patterns via outMatchCount (even if total matches exceed maxMatches or outContexts
    // is nullptr, allowing overflow detection and count-only queries).
    //
    // Concurrency:
    //   Lock-free and safe for concurrent execution across multiple threads after
    //   Compile() succeeds.
    //
    // Parameters:
    //   text          - Pointer to the target code-unit buffer (may be nullptr iff length == 0).
    //   length        - Number of TChar code units in text.
    //   outContexts   - Optional caller-allocated array receiving up to maxMatches matched
    //                   contexts (may be nullptr to count matches without copying).
    //   maxMatches    - Capacity (in TContext elements) of outContexts.
    //   outMatchCount - Optional out-pointer set to 0 on entry and updated with the total
    //                   number of matching patterns discovered (may exceed maxMatches).
    //
    // Return:
    //   True if at least one compiled pattern matched (*outMatchCount > 0);
    //   false if uncompiled, text is null with length > 0, zero patterns matched, or
    //   Path B/C scratch allocation failed.
    // ---------------------------------------------------------------------------------
    bool MatchAll(const TChar* NFA_RESTRICT text,
                  size_t                    length,
                  TContext* NFA_RESTRICT    outContexts,
                  uint32_t                  maxMatches,
                  uint32_t* NFA_RESTRICT    outMatchCount) const noexcept
    {
        return ExecuteVm(text, length, outContexts, maxMatches, outMatchCount, false, nullptr);
    }

    // ---------------------------------------------------------------------------------
    // C++20 std::basic_string_view overload for MatchAll().
    //
    // Concurrency:
    //   Lock-free and safe for concurrent execution across multiple threads after Compile().
    //
    // Parameters:
    //   text          - String view representing the target text to evaluate.
    //   outContexts   - Optional array receiving up to maxMatches matched contexts.
    //   maxMatches    - Capacity (in TContext elements) of outContexts.
    //   outMatchCount - Optional out-pointer receiving the total match count.
    //
    // Return:
    //   True if at least one compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchAll(StringViewType         text,
                  TContext* NFA_RESTRICT outContexts,
                  uint32_t               maxMatches,
                  uint32_t* NFA_RESTRICT outMatchCount) const noexcept
    {
        return ExecuteVm(text.data(), text.size(), outContexts, maxMatches, outMatchCount, false, nullptr);
    }

    // ---------------------------------------------------------------------------------
    // Zero-atomic MatchAll() overload accepting a caller-owned thread-confined
    // WildcardNfaScratch workspace for Path B / Path C execution.
    //
    // Concurrency:
    //   Lock-free on this WildcardNfa instance; scratch must be thread-confined.
    //
    // Parameters:
    //   text          - Pointer to the target code-unit buffer (may be nullptr iff length == 0).
    //   length        - Number of TChar code units in text.
    //   outContexts   - Optional array receiving up to maxMatches matched contexts.
    //   maxMatches    - Capacity (in TContext elements) of outContexts.
    //   outMatchCount - Optional out-pointer receiving the total match count.
    //   scratch       - Caller-owned reusable WildcardNfaScratch workspace.
    //
    // Return:
    //   True if at least one compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchAll(const TChar* NFA_RESTRICT text,
                  size_t                    length,
                  TContext* NFA_RESTRICT    outContexts,
                  uint32_t                  maxMatches,
                  uint32_t* NFA_RESTRICT    outMatchCount,
                  WildcardNfaScratch&       scratch) const noexcept
    {
        return ExecuteVm(text, length, outContexts, maxMatches, outMatchCount, false, &scratch);
    }

    // ---------------------------------------------------------------------------------
    // C++20 std::basic_string_view zero-atomic MatchAll() overload accepting a
    // caller-owned WildcardNfaScratch workspace.
    //
    // Concurrency:
    //   Lock-free on this WildcardNfa instance; scratch must be thread-confined.
    //
    // Parameters:
    //   text          - String view representing the target text to evaluate.
    //   outContexts   - Optional array receiving up to maxMatches matched contexts.
    //   maxMatches    - Capacity (in TContext elements) of outContexts.
    //   outMatchCount - Optional out-pointer receiving the total match count.
    //   scratch       - Caller-owned reusable WildcardNfaScratch workspace.
    //
    // Return:
    //   True if at least one compiled pattern matched, false otherwise.
    // ---------------------------------------------------------------------------------
    bool MatchAll(StringViewType         text,
                  TContext* NFA_RESTRICT outContexts,
                  uint32_t               maxMatches,
                  uint32_t* NFA_RESTRICT outMatchCount,
                  WildcardNfaScratch&    scratch) const noexcept
    {
        return ExecuteVm(text.data(), text.size(), outContexts, maxMatches, outMatchCount, false, &scratch);
    }
};

// -------------------------------------------------------------------------------------
// Convenience Semantic Typedefs
// -------------------------------------------------------------------------------------

// Narrow strings (raw 8-bit char): Default is exact case-sensitive byte matching with
// zero transformation overhead. Suitable for binary streams, raw byte signatures, and
// case-sensitive ASCII/POSIX strings where '?' operates on individual bytes.
template <typename TContext>
using WildcardNfaA = WildcardNfa<TContext, char, NfaCaseSensitivePolicy<char>>;

// Narrow strings (raw 8-bit char): Explicit 7-bit ASCII case-insensitive folding
// ('a'..'z' -> 'A'..'Z'), rejecting non-ASCII patterns (> 0x7F) at AddPattern() time.
// 100% branchless SIMD/SWAR; suitable for HTTP/MIME headers, DNS names, and ASCII paths.
template <typename TContext>
using AsciiWildcardNfaA = WildcardNfa<TContext, char, NfaAsciiCaseFoldPolicy<char>>;

// UTF-8 strings (char): Full RFC 3629 code-point-aware case-sensitive UTF-8 matching.
// '?' matches 1 complete Unicode scalar value (1..4 bytes), '*' respects code-point
// boundaries, and malformed bytes are preserved losslessly without heap transcoding.
template <typename TContext>
using Utf8WildcardNfa = WildcardNfa<TContext, char, NfaUtf8CaseSensitivePolicy<char>>;

// UTF-8 strings (char): Full RFC 3629 code-point-aware UTF-8 matching with
// locale-independent 1:1 Unicode uppercase folding across BMP and supplementary planes,
// including folds that alter UTF-8 byte length (e.g., U+017F <-> 'S').
template <typename TContext>
using Utf8CaseInsensitiveWildcardNfa = WildcardNfa<TContext, char, NfaUtf8CaseFoldPolicy<char>>;

// C++20 char8_t UTF-8 strings: Real RFC 3629 code-point-aware case-sensitive UTF-8
// matching for strongly typed u8"..." literals and std::u8string_view inputs.
template <typename TContext>
using WildcardNfaU8 = WildcardNfa<TContext, char8_t, NfaUtf8CaseSensitivePolicy<char8_t>>;

// C++20 char8_t UTF-8 strings: Real RFC 3629 code-point-aware UTF-8 matching with
// locale-independent 1:1 Unicode case-folding for strongly typed u8"..." strings.
template <typename TContext>
using CaseInsensitiveWildcardNfaU8 = WildcardNfa<TContext, char8_t, NfaUtf8CaseFoldPolicy<char8_t>>;

// Wide strings (wchar_t): Exact case-sensitive matching. Automatically uses
// surrogate-pair-aware UTF-16 on Windows (16-bit wchar_t) and native UTF-32 on
// macOS/Linux (32-bit wchar_t) with identical Unicode code-point wildcard semantics.
template <typename TContext>
using WildcardNfaW = WildcardNfa<TContext, wchar_t, NfaCaseSensitivePolicy<wchar_t>>;

// Wide strings (wchar_t): Locale-independent 1:1 Unicode case-insensitive matching
// across Windows (UTF-16 wchar_t) and macOS/Linux (UTF-32 wchar_t) using built-in
// runtime delta tries with zero CRT setlocale dependency.
template <typename TContext>
using CaseInsensitiveWildcardNfaW = WildcardNfa<TContext, wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t>>;

// UTF-16 strings (char16_t): Exact case-sensitive code-point-aware UTF-16 matching
// with full surrogate-pair handling and lossless private sentinels for lone surrogates.
template <typename TContext>
using WildcardNfaU16 = WildcardNfa<TContext, char16_t, NfaCaseSensitivePolicy<char16_t>>;

// UTF-16 strings (char16_t): Locale-independent 1:1 Unicode case-insensitive UTF-16
// matching across BMP and supplementary planes via built-in BMP / Plane 1 delta tries.
template <typename TContext>
using CaseInsensitiveWildcardNfaU16 = WildcardNfa<TContext, char16_t, NfaUnicodeCaseFoldPolicy<char16_t>>;

// UTF-32 strings (char32_t): Exact case-sensitive 32-bit Unicode scalar matching.
template <typename TContext>
using WildcardNfaU32 = WildcardNfa<TContext, char32_t, NfaCaseSensitivePolicy<char32_t>>;

// UTF-32 strings (char32_t): Locale-independent 1:1 Unicode case-insensitive UTF-32
// matching across BMP and supplementary planes via built-in delta tries.
template <typename TContext>
using CaseInsensitiveWildcardNfaU32 = WildcardNfa<TContext, char32_t, NfaUnicodeCaseFoldPolicy<char32_t>>;

// Wide strings (wchar_t): Turkish/Azerbaijani locale-aware Unicode case-insensitive
// matching ('i' <-> [U+0130], [U+0131] <-> 'I') for NFC-normalized text.
template <typename TContext>
using TurkishCaseInsensitiveWildcardNfaW = WildcardNfa<TContext, wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t, true>>;

// UTF-16 strings (char16_t): Turkish/Azerbaijani Unicode case-insensitive matching
// ('i' <-> [U+0130], [U+0131] <-> 'I') with full surrogate-pair awareness.
template <typename TContext>
using TurkishCaseInsensitiveWildcardNfaU16 = WildcardNfa<TContext, char16_t, NfaUnicodeCaseFoldPolicy<char16_t, true>>;

// UTF-32 strings (char32_t): Turkish/Azerbaijani Unicode case-insensitive matching
// ('i' <-> [U+0130], [U+0131] <-> 'I') for 32-bit Unicode scalar text.
template <typename TContext>
using TurkishCaseInsensitiveWildcardNfaU32 = WildcardNfa<TContext, char32_t, NfaUnicodeCaseFoldPolicy<char32_t, true>>;

// UTF-8 strings (char): Turkish/Azerbaijani code-point-aware UTF-8 case-insensitive
// matching handling cross-byte-length folds ('i' [1B] <-> [U+0130] [2B], [U+0131] [2B] <-> 'I' [1B]).
template <typename TContext>
using TurkishUtf8CaseInsensitiveWildcardNfa = WildcardNfa<TContext, char, NfaUtf8CaseFoldPolicy<char, true>>;

// C++20 char8_t UTF-8 strings: Turkish/Azerbaijani code-point-aware UTF-8
// case-insensitive matching for strongly typed u8"..." literals and std::u8string_view.
template <typename TContext>
using TurkishCaseInsensitiveWildcardNfaU8 = WildcardNfa<TContext, char8_t, NfaUtf8CaseFoldPolicy<char8_t, true>>;

#undef NFA_HAS_X86
#undef NFA_HAS_NEON
#undef NFA_TARGET_SSE41
#undef NFA_TARGET_AVX2
#undef NFA_TARGET_AVX512
#undef NFA_TARGET_NEON
#undef NFA_FORCEINLINE
#undef NFA_NOINLINE
#undef NFA_RESTRICT
#undef NFA_NO_UNIQUE_ADDRESS
