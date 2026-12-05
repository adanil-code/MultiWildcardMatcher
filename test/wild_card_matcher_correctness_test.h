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

// -------------------------------------------------------------------------------------
// File:    wild_card_matcher_correctness_test.h
// Purpose: Self-contained functional correctness test suite and shared test definitions
//          for WildcardNfa across narrow (char), wide (wchar_t / char16_t / char32_t),
//          and code-point-aware UTF-8 (char / char8_t) engines. Covers wildcard scopes,
//          escape handling, Unicode / Turkish / custom case-folding policies, malformed
//          UTF-8 & UTF-16 surrogates, Radix compression, compile-time leading-'?'
//          stripping, anchored / leading-'*' partitioning, Path B superMask, Path C
//          hyperMask (up to 4,194,304 states), lock-free ScratchPool / WildcardNfaScratch
//          re-entrancy, and cross-ISA SIMD backend parity.
//
//          Can be included standalone by correctness-only test targets, or transitively
//          via wild_card_matcher_test.h to run both correctness and performance suites.
// -------------------------------------------------------------------------------------
#pragma once

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <atomic>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "wild_card_nfa.h"

extern std::atomic<int> g_abortTests;

#define LOG_INFO(...) std::printf(__VA_ARGS__)
#define LOG_ERR(...) std::printf(__VA_ARGS__)

// Configuration structure allowing callers to selectively run modules
enum class StringTestType
{
    All = 0,
    Both,
    Char,
    WChar,
    Utf8
};

struct TestSuiteConfig
{
    bool           runCorrectness; // Flag to execute the functional correctness test suite
    bool           runPerformance; // Flag to execute the high-throughput performance test suite
    StringTestType stringType;     // Specifies which character/encoding types to evaluate
    SimdMode       simdMode;       // Runtime SIMD backend mode to apply to the NFA engine
};

extern TestSuiteConfig g_testConfig;

inline void FlushLogs()
{
    std::fflush(stdout);
}

// -------------------------------------------------------------------------------------
// Converts a SimdMode enumerator into a printable string label.
// -------------------------------------------------------------------------------------
inline const char* SimdModeToString(SimdMode mode)
{
    switch (mode)
    {
        case SimdMode::Auto:   return "Auto";
        case SimdMode::Scalar: return "Scalar";
        case SimdMode::Sse41:  return "SSE4.1";
        case SimdMode::Avx2:   return "AVX2";
        case SimdMode::Avx512: return "AVX-512";
        case SimdMode::Neon:   return "NEON";
        default:               return "Unknown";
    }
}

// -------------------------------------------------------------------------------------
// String Literal Mapping Utility for Cross-Type Templates
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT>
struct StrLiteral;

template <>
struct StrLiteral<char>
{
    static constexpr const char* get(const char*    c,
                                     const wchar_t* w)
    {
        (void)w;
        return c;
    }
};

template <>
struct StrLiteral<wchar_t>
{
    static constexpr const wchar_t* get(const char*    c,
                                        const wchar_t* w)
    {
        (void)c;
        return w;
    }
};

// -------------------------------------------------------------------------------------
// Macros dynamically wrapping string literals based on the character type (char vs wchar_t)
// -------------------------------------------------------------------------------------
#define WIDEN_STRING_IMPL(x) L##x
#define WIDEN_STRING(x) WIDEN_STRING_IMPL(x)
#define NARROW_STRING(x) x

// -------------------------------------------------------------------------------------
// OS-Specific Correctness Path Fixtures
// -------------------------------------------------------------------------------------
#if defined(_WIN32)
#define PATH_SEP_CHAR        '\\'
#define PATH_OTHER_SEP_CHAR  '/'
#define PATH_FILE            "C:\\Temp\\Sub\\file.txt"
#define PATH_FILE_SINGLE     "C:\\Temp\\file.txt"
#define PATH_FILE_EMPTY_SEG  "C:\\\\file.txt"
#define PATH_FILE_PAT        "C:\\*\\file.txt"
#define PATH_TEST            "C:\\Temp\\Sub\\test.txt"
#define PATH_TEST_SINGLE     "C:\\Temp\\test.txt"
#define PATH_TEST_PAT        "C:\\*\\*.txt"
#define PATH_AB              "a\\b"
#define PATH_AB_OTHER        "a/b"
#else
#define PATH_SEP_CHAR        '/'
#define PATH_OTHER_SEP_CHAR  '\\'
#define PATH_FILE            "/tmp/Sub/file.txt"
#define PATH_FILE_SINGLE     "/tmp/file.txt"
#define PATH_FILE_EMPTY_SEG  "//file.txt"
#define PATH_FILE_PAT        "/*/file.txt"
#define PATH_TEST            "/tmp/Sub/test.txt"
#define PATH_TEST_SINGLE     "/tmp/test.txt"
#define PATH_TEST_PAT        "/*/*.txt"
#define PATH_AB              "a/b"
#define PATH_AB_OTHER        "a\\b"
#endif

// -------------------------------------------------------------------------------------
// Target Context
// -------------------------------------------------------------------------------------
struct PatternContext
{
    uint32_t patternId; // Unique identifier linked to the matched pattern rule
};

// -------------------------------------------------------------------------------------
// Shared test result tallying, reporting, and pattern-registration helpers.
// -------------------------------------------------------------------------------------
inline void RecordTestResult(bool      result,
                             uint32_t& passedCount,
                             uint32_t& failedCount)
{
    if (result)
    {
        passedCount++;
    }
    else
    {
        failedCount++;
    }
}

inline void ReportTestResult(bool        ok,
                             const char* testName,
                             uint32_t&   passedCount,
                             uint32_t&   failedCount)
{
    if (ok)
    {
        LOG_INFO("[+] PASS: %s\n", testName);
    }
    else
    {
        LOG_ERR("[!] FAIL: %s\n", testName);
    }

    RecordTestResult(ok, passedCount, failedCount);
}

// Pattern + explicit context ID pair for AddTaggedPatternsAndCompile().
// Places id before pattern so { id, literal } can never collide with
// std::basic_string_view<CharT>(const CharT*, size_t).
template <SupportedNfaChar CharT>
struct TaggedPatternSpec
{
    uint32_t                      id;      // Explicit PatternContext::patternId
    std::basic_string_view<CharT> pattern; // Pattern text registered under WildcardScope::Default
};

// Registers sequential WildcardScope::Default patterns (IDs baseId .. baseId + N - 1)
// and compiles the engine. Uses std::type_identity_t<CharT> so string literals and
// std::basic_string values convert cleanly without breaking template argument deduction.
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool AddDefaultPatternsAndCompile(WildcardNfa<PatternContext, CharT, TPolicy>&                               engine,
                                         std::initializer_list<std::basic_string_view<std::type_identity_t<CharT>>> patterns,
                                         uint32_t                                                                   baseId = 1U)
{
    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    uint32_t id = baseId;
    for (std::basic_string_view<CharT> pat : patterns)
    {
        PatternContext ctx = { id++ };
        if (engine.AddPattern(pat, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    return engine.Compile() == Engine::Status::Success;
}

// Registers WildcardScope::Default patterns with explicit PatternContext IDs and compiles.
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool AddTaggedPatternsAndCompile(WildcardNfa<PatternContext, CharT, TPolicy>&                          engine,
                                        std::initializer_list<TaggedPatternSpec<std::type_identity_t<CharT>>> patterns)
{
    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    for (const TaggedPatternSpec<CharT>& spec : patterns)
    {
        PatternContext ctx = { spec.id };
        if (engine.AddPattern(spec.pattern, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    return engine.Compile() == Engine::Status::Success;
}

// Builds a long single-char padded pattern (e.g., "S?Z" + N 'Q's) for Path B / Path C tests.
inline std::string BuildPadPattern(const char* prefix,
                                   size_t      fillCount,
                                   char        fillChar)
{
    std::string pat;
    pat.reserve(std::strlen(prefix) + fillCount);
    pat.append(prefix);
    pat.append(fillCount, fillChar);
    return pat;
}

// Registers count numbered wildcard patterns formatted with two %u occurrences (i, i).
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RegisterNumberedWildcardPatterns(WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                             uint32_t                                     count,
                                             const CharT*                                 fmt,
                                             uint32_t                                     baseId)
{
    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    CharT buf[96];
    for (uint32_t i = 0; i < count; i++)
    {
        if constexpr (std::is_same_v<CharT, char>)
        {
            std::snprintf(buf, sizeof(buf), fmt, i, i);
        }
        else
        {
            std::swprintf(buf, sizeof(buf) / sizeof(CharT), fmt, i, i);
        }

        PatternContext ctx = { baseId + i };
        if (engine.AddPattern(buf, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    return true;
}

// Generates a genuinely distinct exact-literal pattern for index idx using letters 'A'..'Y'
// (reserving 'Z' exclusively for guaranteed near-miss mutations). Encodes idx in base-25 at
// the leading positions so every pattern diverges across the Trie cleanly.
template <SupportedNfaChar CharT>
inline void FillDistinctExactPattern(CharT*   dst,
                                     uint32_t textLengthChars,
                                     uint32_t idx)
{
    uint32_t rem   = idx;
    uint32_t idLen = (textLengthChars < 5U) ? textLengthChars : 5U;

    for (uint32_t p = 0; p < idLen; ++p)
    {
        dst[p] = static_cast<CharT>('A' + (rem % 25U));
        rem /= 25U;
    }

    for (uint32_t p = idLen; p < textLengthChars; ++p)
    {
        dst[p] = static_cast<CharT>('A' + ((p + (idx * 7U)) % 25U));
    }
}

// Registers patternCount distinct exact literals (IDs baseId .. baseId + patternCount - 1)
// plus optional depth-1 Op::Any guards when forcePathC is true (forcing uncompressed Path C
// without triggering leading-'?' stripping or leading-'*' partitioning). Returns the guard
// count in outAddedGuards. Shared by both correctness and performance suites.
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RegisterDistinctExactPatterns(WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                          uint32_t                                     patternCount,
                                          uint32_t                                     textLengthChars,
                                          bool                                         forcePathC,
                                          uint32_t&                                    outAddedGuards,
                                          uint32_t                                     baseId = 0U)
{
    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    outAddedGuards      = 0U;
    auto patternScratch = std::make_unique<CharT[]>(textLengthChars);

    for (uint32_t i = 0; i < patternCount; ++i)
    {
        FillDistinctExactPattern(patternScratch.get(), textLengthChars, i);
        PatternContext ctx = { baseId + i };

        if (engine.AddPattern(std::basic_string_view<CharT>(patternScratch.get(), textLengthChars),
                              Engine::WildcardScope::Default,
                              ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    if (forcePathC)
    {
        // Depth-1 '?' sibling under each 'A'..'Y' root branch prevents Radix compression
        // without triggering leading-'?' stripping or leading-'*' partitioning.
        const CharT* suffix = StrLiteral<CharT>::get("?ZZ_PATHC_GUARD", L"?ZZ_PATHC_GUARD");
        CharT        guardBuf[32];

        for (uint32_t chIdx = 0; chIdx < 25U; ++chIdx)
        {
            guardBuf[0] = static_cast<CharT>('A' + chIdx);
            size_t sLen = std::char_traits<CharT>::length(suffix);
            std::memcpy(guardBuf + 1, suffix, (sLen + 1U) * sizeof(CharT));

            PatternContext guardCtx = { baseId + patternCount + chIdx };
            if (engine.AddPattern(std::basic_string_view<CharT>(guardBuf, sLen + 1U),
                                  Engine::WildcardScope::Default,
                                  guardCtx) != Engine::Status::Success)
            {
                return false;
            }
        }

        outAddedGuards = 25U;
    }

    return true;
}

template <typename TSuiteFunc>
inline void RunPolicySuite(const char*  policyName,
                           uint32_t&    passedCount,
                           uint32_t&    failedCount,
                           TSuiteFunc&& suiteFunc)
{
    const uint32_t passedBefore = passedCount;
    const uint32_t failedBefore = failedCount;

    suiteFunc();

    const uint32_t policyPassed = passedCount - passedBefore;
    const uint32_t policyFailed = failedCount - failedBefore;

    if (policyFailed == 0)
    {
        LOG_INFO("[=] SUITE PASS: %s (%u passed)\n", policyName, policyPassed);
    }
    else
    {
        LOG_ERR("[=] SUITE FAIL: %s (%u passed, %u failed)\n", policyName, policyPassed, policyFailed);
    }
}

// -------------------------------------------------------------------------------------
// Validates initialization, compilation, and simultaneously checks MatchAll and
// MatchFirst results for an arbitrary explicit-length text and pattern view.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunSingleCorrectnessTestView(std::basic_string_view<CharT> text,
                                         std::basic_string_view<CharT> pattern,
                                         uint8_t                       scope,
                                         bool                          shouldMatch,
                                         const char*                   testName,
                                         typename WildcardNfa<PatternContext, CharT, TPolicy>::PathSeparatorMode sepMode =
                                             WildcardNfa<PatternContext, CharT, TPolicy>::PathSeparatorMode::Native,
                                         SimdMode                      simdMode = g_testConfig.simdMode,
                                         TPolicy                       policy   = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine         engine(sepMode, simdMode, std::move(policy));
    PatternContext ctx = {100};

    if (engine.AddPattern(pattern,
                          static_cast<typename Engine::WildcardScope>(scope),
                          ctx) != Engine::Status::Success)
    {
        LOG_ERR("[!] FAIL: %s (AddPattern Failed)\n", testName);
        return false;
    }

    if (engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] FAIL: %s (Compile Failed)\n", testName);
        return false;
    }

    PatternContext matchedCtxAll[4] = {};
    uint32_t       matchCount       = 0;
    bool           matchedAll       = engine.MatchAll(text, matchedCtxAll, 4, &matchCount);

    PatternContext matchedCtxFirst  = {0};
    bool           matchedFirst     = engine.MatchFirst(text, &matchedCtxFirst);

    bool ctxValid = !shouldMatch ||
                    (matchCount == 1 && matchedCtxAll[0].patternId == 100 && matchedCtxFirst.patternId == 100);

    if (matchedAll == shouldMatch && matchedFirst == shouldMatch && ctxValid)
    {
        LOG_INFO("[+] PASS: %s\n", testName);
        return true;
    }

    LOG_ERR("[!] FAIL: %s (Expected %d, Got MatchAll: %d [count=%u], MatchFirst: %d)\n",
            testName,
            shouldMatch ? 1 : 0,
            matchedAll ? 1 : 0,
            matchCount,
            matchedFirst ? 1 : 0);

    return false;
}

// -------------------------------------------------------------------------------------
// Convenience overload taking null-terminated C strings.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunSingleCorrectnessTest(const CharT* text,
                                     const CharT* pattern,
                                     uint8_t      scope,
                                     bool         shouldMatch,
                                     const char*  testName,
                                     TPolicy      policy = TPolicy{})
{
    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    return RunSingleCorrectnessTestView<CharT, TPolicy>(std::basic_string_view<CharT>(text),
                                                        std::basic_string_view<CharT>(pattern),
                                                        scope,
                                                        shouldMatch,
                                                        testName,
                                                        Engine::PathSeparatorMode::Native,
                                                        g_testConfig.simdMode,
                                                        std::move(policy));
}

// -------------------------------------------------------------------------------------
// Validates overlapping rules to ensure MatchFirst properly extracts a single context
// and MatchAll resolves every matching pattern.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunMultiPatternCorrectnessTest(const CharT* pattern1,
                                           const CharT* pattern2,
                                           const CharT* text,
                                           TPolicy      policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!AddDefaultPatternsAndCompile(engine, { pattern1, pattern2 }, 1U))
    {
        LOG_ERR("[!] FAIL: Multi-Pattern MatchAll & MatchFirst Overlap (Setup/Compile Failed)\n");
        return false;
    }

    PatternContext results[4]  = {};
    uint32_t       matchCount  = 0;
    bool           matchedAll  = engine.MatchAll(text, results, 4, &matchCount);

    PatternContext firstResult  = {0};
    bool           matchedFirst = engine.MatchFirst(text, &firstResult);

    if (matchedAll && matchCount == 2 && matchedFirst &&
        (firstResult.patternId == 1 || firstResult.patternId == 2))
    {
        LOG_INFO("[+] PASS: Multi-Pattern MatchAll & MatchFirst Overlap\n");
        return true;
    }

    LOG_ERR("[!] FAIL: Multi-Pattern MatchAll & MatchFirst Overlap\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Matches several overlapping patterns concurrently and validates all expected results,
// including count-only (maxMatches == 0), truncated output buffers (maxMatches < actual),
// and MatchFirst with nullptr outContext.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunMatchAllSeveralPatternsTest(const CharT* pattern1,
                                           const CharT* pattern2,
                                           const CharT* pattern3,
                                           const CharT* pattern4,
                                           const CharT* text,
                                           TPolicy      policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!AddTaggedPatternsAndCompile(engine, { { 10U, pattern1 }, { 20U, pattern2 }, { 30U, pattern3 }, { 40U, pattern4 } }))
    {
        LOG_ERR("[!] FAIL: MatchAll Failed to Resolve Multiple Expected Patterns (Setup/Compile Failed)\n");
        return false;
    }

    PatternContext results[8] = {};
    uint32_t       matchCount = 0;
    bool           matchedAll = engine.MatchAll(text, results, 8, &matchCount);

    // Verify two-pass counting when outContexts == nullptr and maxMatches == 0
    uint32_t countOnly  = 0;
    bool     matchedCnt = engine.MatchAll(text, nullptr, 0, &countOnly);

    // Verify truncated output buffer reports full count without overwriting past maxMatches
    PatternContext truncResults[3] = { {0}, {0}, {0xDEADBEEFU} };
    uint32_t       truncCount      = 0;
    bool           matchedTrunc    = engine.MatchAll(text, truncResults, 2, &truncCount) &&
                                     (truncCount == 3) &&
                                     (truncResults[2].patternId == 0xDEADBEEFU);

    // Verify MatchFirst tolerates nullptr outContext cleanly
    bool matchedNullFirst = engine.MatchFirst(text, nullptr);

    if (matchedAll && matchedCnt && matchedTrunc && matchedNullFirst &&
        matchCount == 3 && countOnly == 3)
    {
        bool hasPattern1 = false;
        bool hasPattern2 = false;
        bool hasPattern4 = false;

        for (uint32_t i = 0; i < matchCount; i++)
        {
            if (results[i].patternId == 10) hasPattern1 = true;
            if (results[i].patternId == 20) hasPattern2 = true;
            if (results[i].patternId == 40) hasPattern4 = true;
        }

        if (hasPattern1 && hasPattern2 && hasPattern4)
        {
            LOG_INFO("[+] PASS: MatchAll Successfully Resolved Several Overlapping Patterns\n");
            return true;
        }
    }

    LOG_ERR("[!] FAIL: MatchAll Failed to Resolve Multiple Expected Patterns\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Validates the engine correctly handles queries when zero patterns are registered
// or before Compile() is invoked, executing the early O(1) fast-fail branch.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunEmptyEngineTest(const CharT* text,
                               TPolicy      policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    PatternContext firstResult = {0};
    uint32_t       matchCount  = 99;

    if (engine.GetStateCount() != 0U ||
        engine.GetStateWordCount() != 0U ||
        engine.MatchFirst(text, &firstResult) ||
        engine.MatchAll(text, &firstResult, 1, &matchCount) ||
        matchCount != 0)
    {
        LOG_ERR("[!] FAIL: Empty Engine Fast-Fail (Unexpected Pre-Compile Match or State Count)\n");
        return false;
    }

    if (engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] FAIL: Empty Engine Fast-Fail (Compile Failed)\n");
        return false;
    }

    if (engine.GetStateCount() == 0U &&
        engine.GetStateWordCount() == 0U &&
        !engine.MatchFirst(text, &firstResult) &&
        !engine.MatchAll(text, &firstResult, 1, &matchCount) &&
        matchCount == 0)
    {
        LOG_INFO("[+] PASS: Empty Engine Fast-Fail\n");
        return true;
    }

    LOG_ERR("[!] FAIL: Empty Engine Fast-Fail (Unexpected Match)\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Validates explicit engine state reset via Clear() and recompilation lifecycle,
// ensuring compiled NFA tables and pattern staging buffers flush cleanly.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunClearLifecycleTest(const CharT* pattern,
                                  const CharT* text,
                                  TPolicy      policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!AddDefaultPatternsAndCompile(engine, { pattern }, 100U) ||
        engine.GetStateCount() == 0U ||
        engine.GetStateWordCount() == 0U)
    {
        LOG_ERR("[!] FAIL: Engine Clear Lifecycle (Initial Compile Failed)\n");
        return false;
    }

    PatternContext matchedContext = {0};

    if (!engine.MatchFirst(text, &matchedContext) || matchedContext.patternId != 100)
    {
        LOG_ERR("[!] FAIL: Engine Clear Lifecycle (Initial Match Failed)\n");
        return false;
    }

    engine.Clear();

    if (engine.GetStateCount() != 0U ||
        engine.GetStateWordCount() != 0U ||
        engine.MatchFirst(text, &matchedContext))
    {
        LOG_ERR("[!] FAIL: Engine Clear Lifecycle (Ghost Match or Stale State Count)\n");
        return false;
    }

    // Re-register and recompile after Clear() to verify full lifecycle reuse
    if (!AddDefaultPatternsAndCompile(engine, { pattern }, 200U) ||
        engine.GetStateCount() == 0U ||
        engine.GetStateWordCount() == 0U)
    {
        LOG_ERR("[!] FAIL: Engine Clear Lifecycle (Re-Compile Failed)\n");
        return false;
    }

    if (engine.MatchFirst(text, &matchedContext) && matchedContext.patternId == 200)
    {
        LOG_INFO("[+] PASS: Engine Clear Lifecycle\n");
        return true;
    }

    LOG_ERR("[!] FAIL: Engine Clear Lifecycle (Post-Clear Reuse Failed)\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Validates that NfaAsciiCaseFoldPolicy rejects patterns containing non-ASCII bytes
// via Status::InvalidParameter (noexcept API) and handles null-pointer validation.
// -------------------------------------------------------------------------------------
inline bool RunAsciiPolicyRejectionTest()
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = AsciiWildcardNfaA<PatternContext>;

    Engine         engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
    PatternContext ctx = {100};

    const char* invalidPattern = "caf\xC3\xA9*";
    auto        statusNonAscii = engine.AddPattern(invalidPattern, Engine::WildcardScope::Default, ctx);
    auto        statusNullPtr  = engine.AddPattern(nullptr, 5, Engine::WildcardScope::Default, ctx);

    if (statusNonAscii == Engine::Status::InvalidParameter &&
        statusNullPtr  == Engine::Status::InvalidParameter)
    {
        LOG_INFO("[+] PASS: NfaAsciiCaseFoldPolicy Non-ASCII & Null Parameter Rejection\n");
        return true;
    }

    LOG_ERR("[!] FAIL: NfaAsciiCaseFoldPolicy Permitted Invalid Pattern Registration\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Helper functors for RunCustomFunctorCorrectnessTest().
// -------------------------------------------------------------------------------------
struct CustomLowercaseFunctor
{
    inline wchar_t operator()(wchar_t character) const noexcept
    {
        if (character >= L'A' && character <= L'Z')
        {
            return static_cast<wchar_t>(character + 32);
        }

        return static_cast<wchar_t>(std::towlower(static_cast<wint_t>(character)));
    }
};

struct TurkishCustomFunctor
{
    inline wchar_t operator()(wchar_t character) const noexcept
    {
        if (character == L'i')
        {
            return static_cast<wchar_t>(0x0130); // Turkish dotted capital I (U+0130)
        }

        if (character == static_cast<wchar_t>(0x0131)) // Turkish dotless lowercase i (U+0131)
        {
            return L'I';
        }

        if (character >= L'a' && character <= L'z')
        {
            return static_cast<wchar_t>(character - 32);
        }

        return character;
    }
};

// -------------------------------------------------------------------------------------
// Validates that custom normalization functors are honored across short/long runs,
// root '*' steady-state skipping, and non-standard ASCII mappings (e.g., Turkish casing).
// -------------------------------------------------------------------------------------
inline bool RunCustomFunctorCorrectnessTest()
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using CustomPolicy = NfaCustomCasePolicy<wchar_t, CustomLowercaseFunctor>;
    using Engine       = WildcardNfa<PatternContext, wchar_t, CustomPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native,
                  g_testConfig.simdMode,
                  CustomPolicy(CustomLowercaseFunctor{}));

    std::wstring shortPattern = L"HeLlo*";
    std::wstring longPattern  = L"WoRld_1234567890_ABCDEFGHIJKLMNOPQRST*";

    if (!AddDefaultPatternsAndCompile(engine, { shortPattern, longPattern }, 999U))
    {
        LOG_ERR("[!] FAIL: SIMD Custom Functor - AddPattern/Compile Failed\n");
        return false;
    }

    std::wstring shortText = L"hElLo_world";
    std::wstring longText  = L"wOrLd_1234567890_abcdefghijklmnopqrst_test";

    PatternContext shortResult = {0};
    PatternContext longResult  = {0};

    bool matchedShort = engine.MatchFirst(shortText, &shortResult);
    bool matchedLong  = engine.MatchFirst(longText, &longResult);

    // Also validate non-standard ASCII folding (Turkish 'i' -> U+0130, 'I' != 'i')
    using TurkishPolicy = NfaCustomCasePolicy<wchar_t, TurkishCustomFunctor, false, false>;
    using TurkishEngine = WildcardNfa<PatternContext, wchar_t, TurkishPolicy>;

    TurkishEngine turkishEngine(TurkishEngine::PathSeparatorMode::Native,
                                g_testConfig.simdMode,
                                TurkishPolicy(TurkishCustomFunctor{}));

    if (!AddDefaultPatternsAndCompile(turkishEngine, { L"*istanbul" }, 2000U))
    {
        LOG_ERR("[!] FAIL: Turkish Custom Functor - Compile Failed\n");
        return false;
    }

    std::wstring   dottedCapitalInput = std::wstring(40, L'x') + static_cast<wchar_t>(0x0130) + L"STANBUL";
    std::wstring   asciiCapitalInput  = std::wstring(40, L'x') + L"ISTANBUL";
    PatternContext turkishOut         = {0};

    bool turkishMatch    = turkishEngine.MatchFirst(dottedCapitalInput, &turkishOut);
    bool turkishMismatch = !turkishEngine.MatchFirst(asciiCapitalInput, &turkishOut);

    if (matchedShort && shortResult.patternId == 999 &&
        matchedLong  && longResult.patternId  == 1000 &&
        turkishMatch && turkishOut.patternId  == 2000 &&
        turkishMismatch)
    {
        LOG_INFO("[+] PASS: Custom Functor Case Policy (Lowercase & Turkish Mapping)\n");
        return true;
    }

    LOG_ERR("[!] FAIL: Custom Functor Case Policy (False Positive/Negative)\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Validates Unicode (wchar_t, char16_t, and char32_t) correctness across Windows
// (16-bit wchar_t) and macOS/Linux (32-bit wchar_t):
//   - Non-ASCII BMP scripts (Latin-1, Cyrillic, Greek, CJK, Fullwidth, distant deltas)
//   - Supplementary-plane (U+10000+) wildcard '?' and Plane 1 case-folding parity
//   - Surrogate-pair splitting and unpaired/reversed/truncated surrogate preservation
//   - Non-ASCII wchar_t across every SIMD/SWAR fast path (root prefix, unaligned tail,
//     Radix chain, digraph, next-LUT, dual-broadcast, AsciiSetLut, dynamic steady-state)
//   - Turkish wchar_t short tail-call (< 32/16 wchars), Radix chains, BMP & NFC semantics
//   - NfaAsciiCaseFoldPolicy<wchar_t> non-ASCII rejection & decoy input safety
//   - Embedded L'\0', U+FFFF, negative/WEOF 32-bit wchar_t, and PathSeparatorMode variants
// -------------------------------------------------------------------------------------
inline void RunWCharSpecificCorrectnessTests(uint32_t& passedCount,
                                             uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    LOG_INFO("\n--- Unicode (wchar_t / char16_t / char32_t) Specific Correctness Tests ---\n");

    using WideCS   = NfaCaseSensitivePolicy<wchar_t>;
    using WideCI   = NfaUnicodeCaseFoldPolicy<wchar_t, false>;
    using WideTr   = NfaUnicodeCaseFoldPolicy<wchar_t, true>;
    using WideAsc  = NfaAsciiCaseFoldPolicy<wchar_t>;
    using EngineCI = WildcardNfa<PatternContext, wchar_t, WideCI>;

    // 1. Non-ASCII BMP Coverage (Latin-1, Cyrillic, Greek, CJK, Fullwidth, Distant Delta)
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"caf\u00E9.txt", L"caf\u00E9.txt", 0, true,  "WChar [CS] BMP Latin-1 Exact Match")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"CAF\u00C9.TXT", L"caf\u00E9.txt", 0, false, "WChar [CS] BMP Latin-1 Case Mismatch")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"CAF\u00C9.TXT", L"caf\u00E9.txt", 0, true,  "WChar [CI] BMP Latin-1 Case-Fold Match (cafe)")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"M\u00DCnchen_\u00D1_\u0178.LOG", L"m\u00FCnchen_\u00F1_\u00FF.log", 0, true, "WChar [CI] BMP Latin-1 & U+00FF -> U+0178 Match")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\u4E2D\u6587.txt", L"??.txt",  0, true,  "WChar [CS] Two '?' Match 2 CJK BMP Code Units")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\u4E2D\u6587.txt", L"???.txt", 0, false, "WChar [CS] Three '?' Reject 2 CJK BMP Code Units")), passedCount, failedCount);

    // Fullwidth Latin (U+FF41..U+FF5A <-> U+FF21..U+FF3A) exercises negative modular delta in BmpUpcaseTrie
    if (WideCI{}(static_cast<wchar_t>(0xFF41U)) == static_cast<wchar_t>(0xFF21U))
    {
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"\uFF21\uFF22\uFF23_file", L"\uFF41\uFF42\uFF43_FILE", 0, true,
                                                                    "WChar [CI] Fullwidth Latin (U+FF41 <-> U+FF21)")), passedCount, failedCount);
    }

    // Cyrillic & Greek BMP
    if (WideCI{}(static_cast<wchar_t>(0x043FU)) == static_cast<wchar_t>(0x041FU))
    {
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\u041F\u0420\u0418\u0412\u0415\u0422", L"\u043F\u0440\u0438\u0432\u0435\u0442", 0, false, "WChar [CS] Cyrillic Case Mismatch")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"\u041F\u0420\u0418\u0412\u0415\u0422", L"\u043F\u0440\u0438\u0432\u0435\u0442", 0, true,  "WChar [CI] Cyrillic Case-Fold Match")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"\u03A3", L"\u03C3", 0, true, "WChar [CI] Greek Sigma Case-Fold Match")), passedCount, failedCount);
    }

    // Distant BMP modular delta wrap-around (Cherokee U+AB70 -> U+13A0, delta = +0x6830 mod 65536)
    if (WideCI{}(static_cast<wchar_t>(0xAB70U)) == static_cast<wchar_t>(0x13A0U))
    {
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"\u13A0_test", L"\uAB70_TEST", 0, true,
                                                                    "WChar [CI] Distant BMP Modular Delta (U+AB70 <-> U+13A0)")), passedCount, failedCount);
    }

    // 2. Supplementary Plane (U+10000+) & UTF-16 Surrogate-Pair Tests
    {
        // 2A. Wildcard '?' against supplementary emoji U+1F600
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\U0001F600", L"?",  0, true,  "WChar [CodePointExpect] '?' Matches Supplementary Emoji U+1F600")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\U0001F600", L"??", 0, false, "WChar [CodePointExpect] '?" "?' Does Not Split Supplementary Emoji U+1F600")), passedCount, failedCount);

        // 2B. Plane 1 supplementary case folding: Deseret U+10428 <-> U+10400
        const bool osFoldsDeseret = (NfaUnicodeCaseFoldPolicy<char32_t>{}(U'\U00010428') == U'\U00010400');
        if (osFoldsDeseret)
        {
            RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCS>(L"\U00010400", L"\U00010428", 0, false, "WChar [CS] Deseret Plane 1 Case Mismatch")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"\U00010400", L"\U00010428", 0, true,  "WChar [CodePointExpect] [CI] Deseret Plane 1 Case-Fold (U+10428 <-> U+10400)")), passedCount, failedCount);

            // Long SIMD prefix (> 64 bytes) with Plane 1 supplementary character near the end
            std::wstring deseretLongText = std::wstring(40, L'a') + L"\U00010400_end";
            std::wstring deseretLongPat  = std::wstring(40, L'A') + L"\U00010428_END";
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(deseretLongText, deseretLongPat, 0, true,
                                                                            "WChar [CodePointExpect] [CI] SIMD Prefix With Plane 1 Deseret")), passedCount, failedCount);
        }

        // 2C. Surrogate-pair splitting & WTF-16 unpaired surrogate checks (16-bit wchar_t)
        if constexpr (sizeof(wchar_t) == 2)
        {
            const wchar_t loneHighStar[] = { static_cast<wchar_t>(0xD83DU), L'*' };
            const wchar_t loneLowStar[]  = { L'*', static_cast<wchar_t>(0xDE00U) };
            const wchar_t loneHighQ[]    = { static_cast<wchar_t>(0xD83DU), L'?' };
            const wchar_t emojiStr[]     = { static_cast<wchar_t>(0xD83DU), static_cast<wchar_t>(0xDE00U) };
            const wchar_t revSurr[]      = { L'a', static_cast<wchar_t>(0xDFFFU), static_cast<wchar_t>(0xD800U), L'z' };
            const wchar_t revSurrPat[]   = { L'A', static_cast<wchar_t>(0xDFFFU), static_cast<wchar_t>(0xD800U), L'Z' };
            const wchar_t truncHigh[]    = { L'a', static_cast<wchar_t>(0xD83DU) };

            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCS>(std::wstring_view(emojiStr, 2), std::wstring_view(loneHighStar, 2), 0, false,
                                                                            "WChar [CodePointExpect] Lone High Surrogate + '*' Must Not Split Surrogate Pair")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCS>(std::wstring_view(emojiStr, 2), std::wstring_view(loneLowStar, 2),  0, false,
                                                                            "WChar [CodePointExpect] '*' + Lone Low Surrogate Must Not Split Surrogate Pair")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCS>(std::wstring_view(emojiStr, 2), std::wstring_view(loneHighQ, 2),    0, false,
                                                                            "WChar [CodePointExpect] Lone High Surrogate + '?' Must Not Match Valid Pair")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(std::wstring_view(revSurr, 4),  std::wstring_view(revSurrPat, 4),   0, true,
                                                                            "WChar [CI] Reversed Unpaired Surrogates Preserved Losslessly")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCS>(std::wstring_view(revSurr, 4),  L"????",                            0, true,
                                                                            "WChar [CS] Reversed Unpaired Surrogates Count As 2 Code Points")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCS>(std::wstring_view(truncHigh, 2), L"a?",                             0, true,
                                                                            "WChar [CS] Truncated High Surrogate At EOF Safe")), passedCount, failedCount);
        }

        // 2D. Surrogate code units preserved safely as identity (no crash/corruption in BmpUpcaseTrie)
        {
            const wchar_t loneSurr[] = { L'a', static_cast<wchar_t>(0xD800U), static_cast<wchar_t>(0xDFFFU), L'z' };
            const wchar_t lonePat[]  = { L'A', static_cast<wchar_t>(0xD800U), static_cast<wchar_t>(0xDFFFU), L'Z' };
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(std::wstring_view(loneSurr, 4), std::wstring_view(lonePat, 4), 0, true,
                                                                            "WChar [CI] Lone Surrogates Preserved Safely As Identity")), passedCount, failedCount);
        }

        // 2E. Explicit char16_t & char32_t verification (exercises BOTH 16-bit and 32-bit paths on every OS)
        {
            using U16CS = NfaCaseSensitivePolicy<char16_t>;
            using U16CI = NfaUnicodeCaseFoldPolicy<char16_t>;
            using U32CS = NfaCaseSensitivePolicy<char32_t>;
            using U32CI = NfaUnicodeCaseFoldPolicy<char32_t>;

            RecordTestResult((RunSingleCorrectnessTest<char32_t, U32CS>(U"\U0001F600", U"?",  0, true,  "char32_t [CS] '?' Matches U+1F600")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTest<char32_t, U32CS>(U"\U0001F600", U"??", 0, false, "char32_t [CS] '?" "?' Rejects U+1F600")), passedCount, failedCount);
            RecordTestResult((RunSingleCorrectnessTest<char16_t, U16CS>(u"\U0001F600", u"?",  0, true,  "char16_t [CodePointExpect] '?' Matches U+1F600")), passedCount, failedCount);
            if (osFoldsDeseret)
            {
                RecordTestResult((RunSingleCorrectnessTest<char32_t, U32CI>(U"\U00010400", U"\U00010428", 0, true, "char32_t [CI] SmpUpcaseTrie Deseret Match")), passedCount, failedCount);
                RecordTestResult((RunSingleCorrectnessTest<char16_t, U16CI>(u"\U00010400", u"\U00010428", 0, true, "char16_t [CodePointExpect] [CI] Deseret Match")), passedCount, failedCount);
            }
        }
    }

    // 3. Unicode Case-Folding vs OS Uppercase Edge Cases & NFC/NFD Semantics
    {
        // U+017F (Long S) -> 'S' across root '*' digraph and multi-exit LUT when supported by OS
        if (WideCI{}(static_cast<wchar_t>(0x017FU)) == L'S')
        {
            std::wstring longSText = std::wstring(40, L'x') + L"\u017Fystem_end";
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(longSText, L"*system_end", 0, true,
                                                                            "WChar [CI] Root '*' Digraph Catches U+017F -> 'S'")), passedCount, failedCount);

            EngineCI       lutEng(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext out = {0};
            bool           ok  = AddDefaultPatternsAndCompile(lutEng, { L"*alpha", L"*beta", L"*gamma", L"*system_end" }) &&
                                 lutEng.MatchFirst(longSText, &out) && (out.patternId == 4);
            ReportTestResult(ok, "WChar [CI] Multi-Exit AsciiSetLut Catches U+017F -> 'S'", passedCount, failedCount);
        }

        // Cross-platform / Unicode CaseFolding.txt diagnostic probes (OS uppercase != full CaseFolding.txt)
        LOG_INFO("     [Info] WChar OS Case-Map Probes: Long-S(017F->S)=%d, Dotless-i(0131->I)=%d, FinalSigma(03C2->03A3)=%d, Kelvin(212A->K)=%d, SharpS(00DF==1E9E)=%d\n",
                 WideCI{}(static_cast<wchar_t>(0x017FU)) == L'S' ? 1 : 0,
                 WideCI{}(static_cast<wchar_t>(0x0131U)) == L'I' ? 1 : 0,
                 WideCI{}(static_cast<wchar_t>(0x03C2U)) == static_cast<wchar_t>(0x03A3U) ? 1 : 0,
                 WideCI{}(static_cast<wchar_t>(0x212AU)) == L'K' ? 1 : 0,
                 WideCI{}(static_cast<wchar_t>(0x00DFU)) == WideCI{}(static_cast<wchar_t>(0x1E9EU)) ? 1 : 0);

        // NFC vs NFD (combining marks are distinct code units; engine does not normalize)
        RecordTestResult((RunSingleCorrectnessTest<wchar_t, WideCI>(L"caf\u00E9", L"cafe\u0301", 0, false,
                                                                    "WChar [CI] NFC (U+00E9) Does Not Match NFD (e + U+0301)")), passedCount, failedCount);
    }

    // 4. Non-ASCII wchar_t Through EVERY SIMD & SWAR Fast Path
    //    (Root Prefix, Unaligned Tail, Radix Chain, Digraph, NextLut, DualBroadcast,
    //     AsciiSetLut, and Dynamic Word-0 Steady-State Skip)
    {
        // 4A. Shared root literal prefix (>= 64 bytes) with non-ASCII in first vector, middle, and unaligned tail
        std::wstring longPrefixPat  = L"prefix_\u00E9_0123456789_abcdefghijklmnop_\u00FC_0123456789_end_\u00F1*";
        std::wstring longPrefixHit  = L"PREFIX_\u00C9_0123456789_ABCDEFGHIJKLMNOP_\u00DC_0123456789_END_\u00D1_tail";
        std::wstring longPrefixMiss = L"PREFIX_\u00C9_0123456789_ABCDEFGHIJKLMNOP_\u00DC_0123456789_END_\u00E9_tail";
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(longPrefixHit,  longPrefixPat, 0, true,  "WChar [CI] Long SIMD Root Prefix With Non-ASCII Tail (Match)")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(longPrefixMiss, longPrefixPat, 0, false, "WChar [CI] Long SIMD Root Prefix With Non-ASCII Tail (Mismatch)")), passedCount, failedCount);

        // 4B. Mid-Trie Radix-compressed literal run containing non-ASCII BMP characters
        {
            EngineCI       radixEng(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext out  = {0};
            std::wstring   patA = L"a_radix_\u00E9_0123456789_abcdefghijklmnop_\u00FC_end";
            std::wstring   patB = L"b_other_\u00E9_0123456789_abcdefghijklmnop_\u00FC_end";
            std::wstring   hitA = L"A_RADIX_\u00C9_0123456789_ABCDEFGHIJKLMNOP_\u00DC_END";
            std::wstring   misA = L"A_RADIX_\u00C9_0123456789_ABCDEFGHIJKLMNOP_\u00E9_END";

            bool ok = AddDefaultPatternsAndCompile(radixEng, { patA, patB }) &&
                      (radixEng.GetStateCount() == 6U) &&
                      radixEng.MatchFirst(hitA, &out) && (out.patternId == 1) &&
                      !radixEng.MatchFirst(misA, &out);
            ReportTestResult(ok, "WChar [CI] Mid-Trie Radix Chain With Non-ASCII BMP", passedCount, failedCount);
        }

        // 4C. SingleExitWithNextChar digraph with non-ASCII 1st char, 2nd char, both, and overlapping chars
        std::wstring pad50(50, L'q');
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(pad50 + L"\u00E9a_ok",      L"*\u00C9A_ok",      0, true, "WChar [CI] Root '*' Digraph Non-ASCII 1st Char")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(pad50 + L"a\u00E9_ok",      L"*A\u00C9_ok",      0, true, "WChar [CI] Root '*' Digraph Non-ASCII 2nd Char")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(pad50 + L"\u00E9\u00FC_ok", L"*\u00C9\u00DC_ok", 0, true, "WChar [CI] Root '*' Digraph Both Non-ASCII")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(pad50 + L"\u00E9\u00E9b",   L"*\u00C9\u00C9B",   0, true, "WChar [CI] Root '*' Digraph Overlapping Non-ASCII")), passedCount, failedCount);

        // 4D. SingleExitWithNextLut (non-ASCII exit1 + ASCII nextLut, and ASCII exit1 + non-ASCII nextLut)
        {
            EngineCI       eng1(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            EngineCI       eng2(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext out = {0};

            bool ok1 = AddDefaultPatternsAndCompile(eng1, { L"*\u00E9a", L"*\u00E9b" }) &&
                       eng1.MatchFirst(pad50 + L"\u00C9c\u00E9\u00E9B", &out) && (out.patternId == 2) &&
                       !eng1.MatchFirst(pad50 + L"\u00C9c", &out);

            bool ok2 = AddDefaultPatternsAndCompile(eng2, { L"*a\u00E9", L"*ab" }) &&
                       eng2.MatchFirst(pad50 + L"axaa\u00C9", &out) && (out.patternId == 1) &&
                       !eng2.MatchFirst(pad50 + L"ax\u00FC", &out);

            ReportTestResult(ok1 && ok2, "WChar [CI] Root '*' SingleExitWithNextLut With Non-ASCII", passedCount, failedCount);
        }

        // 4E. DualBroadcast with 2 distinct non-ASCII exits + Dynamic Word-0 steady state with non-ASCII prose
        {
            EngineCI       dualEng(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext out    = {0};
            bool           okDual = AddTaggedPatternsAndCompile(dualEng, { { 10U, L"*\u00E9_end" }, { 20U, L"*\u00FC_end" } }) &&
                                    dualEng.MatchFirst(pad50 + L"\u00DC_END", &out) && (out.patternId == 20) &&
                                    !dualEng.MatchFirst(pad50 + L"\u00F1_END", &out);

            EngineCI     dynEng(EngineCI::PathSeparatorMode::Native, g_testConfig.simdMode);
            std::wstring dynText = pad50 + L"start_" + std::wstring(80, L'\u4E2D') + L"\u00C9_final";
            bool         okDyn   = AddTaggedPatternsAndCompile(dynEng, { { 10U, L"*start*\u00E9_final" }, { 20U, L"*start*other" } }) &&
                                   dynEng.MatchFirst(dynText, &out) && (out.patternId == 10);

            ReportTestResult(okDual && okDyn, "WChar [CI] DualBroadcast & Dynamic Steady-State With Non-ASCII", passedCount, failedCount);
        }

        // 4F. Case-Sensitive AsciiSetLut skipping over non-ASCII CJK text (stopOnNonAscii == false)
        {
            using EngineCS = WildcardNfa<PatternContext, wchar_t, WideCS>;
            EngineCS       csLut(EngineCS::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext out     = {0};
            std::wstring   cjkText = std::wstring(70, L'\u4E2D') + L"gamma";
            std::wstring   cjkMiss = std::wstring(70, L'\u4E2D') + L"delta";

            bool ok = AddDefaultPatternsAndCompile(csLut, { L"*alpha", L"*beta", L"*gamma" }) &&
                      csLut.MatchFirst(cjkText, &out) && (out.patternId == 3) &&
                      !csLut.MatchFirst(cjkMiss, &out);
            ReportTestResult(ok, "WChar [CS] Multi-Exit AsciiSetLut Skips Over Non-ASCII CJK", passedCount, failedCount);
        }
    }

    // 5. Turkish wchar_t Edge Cases (Short < 16/32 TraitsScalar Tail-Call, Radix, Dynamic, BMP, NFC)
    {
        using TurkishEng = WildcardNfa<PatternContext, wchar_t, WideTr>;
        TurkishEng     eng(TurkishEng::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext out = {0};

        // Short (< 16/32 wchars -> TraitsScalar tail-call) + BMP + NFD rejection
        bool okStar = AddDefaultPatternsAndCompile(eng, { L"*istanbul*", L"*ISPARTA*", L"*caf\u00E9" }) &&
                      eng.MatchFirst(L"xx\u0130STANBUL", &out) && (out.patternId == 1) &&
                      eng.MatchFirst(L"xx\u0131sparta", &out)  && (out.patternId == 2) &&
                      eng.MatchFirst(L"xxCAF\u00C9", &out)     && (out.patternId == 3) &&
                      !eng.MatchFirst(L"xxI\u0307STANBUL", &out);

        // Radix-compressed Turkish literal chains
        TurkishEng radixTr(TurkishEng::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool       okRadix = AddDefaultPatternsAndCompile(radixTr, { L"a_istanbul_01234567", L"b_ISPARTA_01234567" }) &&
                             (radixTr.GetStateCount() == 6U) &&
                             radixTr.MatchFirst(L"A_\u0130STANBUL_01234567", &out) && (out.patternId == 1) &&
                             !radixTr.MatchFirst(L"A_ISTANBUL_01234567", &out) &&
                             radixTr.MatchFirst(L"B_\u0131sparta_01234567", &out) && (out.patternId == 2) &&
                             !radixTr.MatchFirst(L"B_isparta_01234567", &out);

        // Dynamic Word-0 steady state under Turkish policy
        TurkishEng   dynTr(TurkishEng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::wstring dynTrHit  = std::wstring(40, L'q') + L"foo_" + std::wstring(80, L'z') + L"\u0130STANBUL_tail";
        std::wstring dynTrMiss = std::wstring(40, L'q') + L"foo_" + std::wstring(80, L'z') + L"ISTANBUL_tail";
        bool         okDyn     = AddDefaultPatternsAndCompile(dynTr, { L"*foo*istanbul*" }) &&
                                 dynTr.MatchFirst(dynTrHit, &out) && (out.patternId == 1) &&
                                 !dynTr.MatchFirst(dynTrMiss, &out);

        ReportTestResult(okStar && okRadix && okDyn, "WChar [Turkish] Short Tail-Call, Radix, Dynamic, BMP & NFC Semantics", passedCount, failedCount);
    }

    // 6. NfaAsciiCaseFoldPolicy<wchar_t> (Non-ASCII Pattern Rejection & Input Decoy Safety)
    {
        using AsciiWideEng = WildcardNfa<PatternContext, wchar_t, WideAsc>;
        AsciiWideEng   eng(AsciiWideEng::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext c1 = {1}, out = {0};

        bool rejectedNonAscii = (eng.AddPattern(L"caf\u00E9*", AsciiWideEng::WildcardScope::Default, c1) == AsciiWideEng::Status::InvalidParameter);
        bool rejectedNeg32    = true;
        if constexpr (sizeof(wchar_t) == 4)
        {
            const wchar_t negPat[2] = { static_cast<wchar_t>(0xFFFFFFFFU), L'*' };
            rejectedNeg32 = (eng.AddPattern(std::wstring_view(negPat, 2), AsciiWideEng::WildcardScope::Default, c1) == AsciiWideEng::Status::InvalidParameter);
        }

        // Verify non-ASCII wchar_t sharing low byte 0x61 ('a') such as 0x0161 / 0x8061 NEVER falsely matches 'a'
        std::wstring nonAsciiDecoy(70, static_cast<wchar_t>(0x0161U));
        nonAsciiDecoy.append(L"TARGET_0123456789_END");
        std::wstring falseDecoy(70, static_cast<wchar_t>(0x8061U));
        falseDecoy.push_back(L'T');
        falseDecoy.push_back(static_cast<wchar_t>(0x0161U));
        falseDecoy.append(L"RGET_0123456789_END");

        bool okInput = AddDefaultPatternsAndCompile(eng, { L"*target_0123456789_end" }) &&
                       eng.MatchFirst(nonAsciiDecoy, &out) && (out.patternId == 1) &&
                       !eng.MatchFirst(falseDecoy, &out);

        ReportTestResult(rejectedNonAscii && rejectedNeg32 && okInput,
                         "NfaAsciiCaseFoldPolicy<wchar_t> Rejection & Non-ASCII Input Safety", passedCount, failedCount);
    }

    // 7. Embedded NUL (L'\0'), Extreme Code Units (U+FFFF / Negative 32-Bit / WEOF),
    //    and Explicit PathSeparatorMode With Unicode Paths
    {
        // Embedded NUL inside root '*' broadcast scan and literal verification
        std::wstring nulPat(1, L'*');
        nulPat.push_back(L'\0');
        nulPat.append(L"abc");
        std::wstring nulHit(70, L'x');
        nulHit.push_back(L'\0');
        nulHit.append(L"ABC");
        std::wstring nulMiss(70, L'x');
        nulMiss.append(L"ABC");
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(nulHit,  nulPat, 0, true,  "WChar [CI] Embedded NUL In Root '*' Broadcast (Match)")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(nulMiss, nulPat, 0, false, "WChar [CI] Embedded NUL In Root '*' Broadcast (Mismatch)")), passedCount, failedCount);

        // U+FFFF noncharacter preserved across 16-bit & 32-bit wchar_t
        const wchar_t ffffStr[] = { L'a', static_cast<wchar_t>(0xFFFFU), L'b' };
        const wchar_t ffffPat[] = { L'A', static_cast<wchar_t>(0xFFFFU), L'B' };
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(std::wstring_view(ffffStr, 3), std::wstring_view(ffffPat, 3), 0, true,
                                                                        "WChar [CI] U+FFFF Noncharacter Preserved")), passedCount, failedCount);

        // Out-of-Unicode / negative / WEOF 32-bit wchar_t values (Linux/macOS)
        if constexpr (sizeof(wchar_t) == 4)
        {
            const wchar_t extremeStr[] = {
                static_cast<wchar_t>(0x00110000U),
                static_cast<wchar_t>(0x80000000U),
                static_cast<wchar_t>(0xFFFFFFFFU) // WEOF / -1
            };
            std::wstring extremeHit = std::wstring(40, L'x') + std::wstring(extremeStr, 3);
            std::wstring extremePat = std::wstring(L"*") + std::wstring(extremeStr, 3);
            RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(extremeHit, extremePat, 0, true,
                                                                            "WChar [CI] 32-Bit Extreme / Negative / WEOF Values Safe")), passedCount, failedCount);
        }

        // Explicit PathSeparatorMode::Backslash, Slash, Both + Fullwidth slashes (U+FF0F / U+FF3C are NOT separators)
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(L"C:\\\u4E2D\\Sub\\caf\u00E9.txt", L"C:\\*\\CAF\u00C9.TXT", 1, false,
                                                                        "WChar [Backslash] PathSegment Blocks '\\\\'", EngineCI::PathSeparatorMode::Backslash)), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(L"/home/\u4E2D/Sub/caf\u00E9.txt", L"/home/*/CAF\u00C9.TXT", 1, false,
                                                                        "WChar [Slash] PathSegment Blocks '/'", EngineCI::PathSeparatorMode::Slash)), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(L"C:\\\u4E2D/Sub\\caf\u00E9.txt", L"C:\\*\\CAF\u00C9.TXT", 1, false,
                                                                        "WChar [Both] PathSegment Blocks '/' & '\\\\'", EngineCI::PathSeparatorMode::Both)), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTestView<wchar_t, WideCI>(L"dir/\uFF0F\uFF3C/caf\u00E9.txt", L"dir/*/CAF\u00C9.TXT", 1, true,
                                                                        "WChar [Both] Fullwidth Slashes (U+FF0F/U+FF3C) Allowed In PathSegment", EngineCI::PathSeparatorMode::Both)), passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates that identical duplicate patterns attached to the same accepting state are
// resolved in strict FIFO registration order during MatchFirst and MatchAll execution.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunFifoCollisionOrderTest(TPolicy policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine       engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));
    const CharT* dupPattern = StrLiteral<CharT>::get("service_*_start", L"service_*_start");
    const CharT* text       = StrLiteral<CharT>::get("service_api_start", L"service_api_start");

    if (!AddDefaultPatternsAndCompile(engine, { dupPattern, dupPattern, dupPattern }, 101U))
    {
        LOG_ERR("[!] FAIL: FIFO Duplicate Pattern Collision Chain Order (Setup/Compile Failed)\n");
        return false;
    }

    PatternContext firstResult   = {0};
    PatternContext allResults[4] = {};
    uint32_t       matchCount    = 0;

    bool okFirst = engine.MatchFirst(text, &firstResult) && firstResult.patternId == 101;
    bool okAll   = engine.MatchAll(text, allResults, 4, &matchCount) &&
                   matchCount == 3 &&
                   allResults[0].patternId == 101 &&
                   allResults[1].patternId == 102 &&
                   allResults[2].patternId == 103;

    if (okFirst && okAll)
    {
        LOG_INFO("[+] PASS: FIFO Duplicate Pattern Collision Chain Order Preserved\n");
        return true;
    }

    LOG_ERR("[!] FAIL: FIFO Duplicate Pattern Collision Chain Order Violated\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Registers patterns with literal prefix lengths 2, 4, 7, 16, and 65 to evaluate
// transitions across scalar, 64-bit SWAR, 128-bit SSE4.1/NEON, 256-bit AVX2, and
// 512-bit AVX-512 boundaries, plus multi-exit root '*' ASCII-set LUT skipping (5 exits).
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunSimdBoundaryAndMultiExitLutTest(TPolicy policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, policy);

    if (!AddDefaultPatternsAndCompile(engine,
                                      {
                                          StrLiteral<CharT>::get("ab*", L"ab*"),
                                          StrLiteral<CharT>::get("abcd*", L"abcd*"),
                                          StrLiteral<CharT>::get("abcdefg*", L"abcdefg*"),
                                          StrLiteral<CharT>::get("abcdefghijklmnop*", L"abcdefghijklmnop*"),
                                          StrLiteral<CharT>::get("abcdefghijklmnopqrstuvwxyz0123456789_0123456789_0123456789_012345*",
                                                                 L"abcdefghijklmnopqrstuvwxyz0123456789_0123456789_0123456789_012345*")
                                      }))
    {
        LOG_ERR("[!] FAIL: SIMD Boundary Progression (Setup/Compile Failed)\n");
        return false;
    }

    PatternContext results[8] = {};
    uint32_t       matchCount = 0;
    const CharT*   text       = StrLiteral<CharT>::get("abcdefghijklmnopqrstuvwxyz0123456789_0123456789_0123456789_012345_extra",
                                                       L"abcdefghijklmnopqrstuvwxyz0123456789_0123456789_0123456789_012345_extra");
    bool matchedPrefix = engine.MatchAll(text, results, 8, &matchCount) && matchCount == 5;

    // Test multi-exit root '*' 64-byte pshufb / vqtbl1q_u8 ASCII-set LUT (5 distinct literal exits)
    Engine lutEngine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!AddDefaultPatternsAndCompile(lutEngine,
                                      {
                                          StrLiteral<CharT>::get("*alpha", L"*alpha"),
                                          StrLiteral<CharT>::get("*beta",  L"*beta"),
                                          StrLiteral<CharT>::get("*gamma", L"*gamma"),
                                          StrLiteral<CharT>::get("*delta", L"*delta"),
                                          StrLiteral<CharT>::get("*omega", L"*omega")
                                      }))
    {
        LOG_ERR("[!] FAIL: Multi-Exit Root '*' LUT Skip (Setup/Compile Failed)\n");
        return false;
    }

    std::basic_string<CharT> lutHit(130, static_cast<CharT>('z'));
    lutHit.append(StrLiteral<CharT>::get("omega", L"omega"));

    std::basic_string<CharT> lutMiss(130, static_cast<CharT>('z'));
    lutMiss.append(StrLiteral<CharT>::get("zeta", L"zeta"));

    PatternContext lutOut     = {0};
    bool           matchedLut = lutEngine.MatchFirst(lutHit, &lutOut) &&
                                lutOut.patternId == 5 &&
                                !lutEngine.MatchFirst(lutMiss, &lutOut);

    if (matchedPrefix && matchedLut)
    {
        LOG_INFO("[+] PASS: SIMD Boundary Progression & Multi-Exit Root '*' LUT Skip\n");
        return true;
    }

    LOG_ERR("[!] FAIL: SIMD Boundary Progression & Multi-Exit Root '*' LUT Skip (PrefixCount=%u, LutOk=%d)\n",
            matchCount,
            matchedLut ? 1 : 0);
    return false;
}


// -------------------------------------------------------------------------------------
// Validates deterministic Radix compression edge cases (empty + literal, nested/prefix-
// overlapping Radix chains, Radix prefix ending in '*', multi-word endNode overflow
// targets [extraCount > 0], and exact compressed state counts) plus built-in Turkish
// case-folding policies (wchar_t & UTF-8).
// -------------------------------------------------------------------------------------
inline void RunRadixAndTurkishCorrectnessTests(uint32_t& passedCount,
                                               uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    // 1. Empty pattern "" alongside Radix-compressed exact literals + truncated inputs
    //    (47 uncompressed nodes collapse to exactly 7 live states / 1 state word)
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        Engine         engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext out = {0};

        bool ok = AddDefaultPatternsAndCompile(engine, { "", "a_radix_0123456789_end", "b_radix_0123456789_end" }) &&
                  (engine.GetStateCount() == 7U) &&
                  (engine.GetStateWordCount() == 1U) &&
                  engine.MatchFirst("", &out) && (out.patternId == 1) &&
                  engine.MatchFirst("A_RADIX_0123456789_END", &out) && (out.patternId == 2) &&
                  !engine.MatchFirst("a", &out) &&
                  !engine.MatchFirst("a_radix_01234567", &out) &&
                  !engine.MatchFirst("a_radix_0123456789_end_x", &out);

        ReportTestResult(ok, "Radix Edge Case: Empty Pattern + Truncated Inputs (7 States)", passedCount, failedCount);
    }

    // 2. Prefix-overlapping & nested Radix chains + deterministic Radix prefix ending in '*'
    //    (all 5 Radix chains compress down to exactly 15 live states / 1 state word)
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        Engine         engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext out = {0};

        bool ok = AddTaggedPatternsAndCompile(engine,
                                              {
                                                  { 10U, "a_segment_01234567" },
                                                  { 20U, "a_segment_01234567X_tail_0123456789" },
                                                  { 30U, "a_segment_01234567Y_tail_0123456789" },
                                                  { 40U, "b_star_prefix_0123456789*" },
                                                  { 50U, "c_star_prefix_0123456789*" }
                                              }) &&
                  (engine.GetStateCount() == 15U) &&
                  (engine.GetStateWordCount() == 1U) &&
                  engine.MatchFirst("a_segment_01234567", &out) && (out.patternId == 10) &&
                  engine.MatchFirst("a_segment_01234567x_tail_0123456789", &out) && (out.patternId == 20) &&
                  engine.MatchFirst("a_segment_01234567y_tail_0123456789", &out) && (out.patternId == 30) &&
                  !engine.MatchFirst("a_segment_01234567x", &out) &&
                  !engine.MatchFirst("a_segment_01234567z", &out) &&
                  engine.MatchFirst("b_star_prefix_0123456789", &out) && (out.patternId == 40) &&
                  engine.MatchFirst("b_star_prefix_0123456789_trailing_data", &out) && (out.patternId == 40) &&
                  !engine.MatchFirst("b_star_prefix_012345678", &out);

        ReportTestResult(ok, "Radix Edge Case: Nested/Prefix Overlap & Trailing '*' Early-Exit (15 States)", passedCount, failedCount);
    }

    // 3. Multi-word endNode overflow targets (extraCount > 0) immediately following a Radix chain
    //    (75 sibling branches span Word 0 & Word 1 -> exact 155 live states / 3 words)
    {
        using Engine = WildcardNfaA<PatternContext>;
        Engine            engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::vector<char> branchChars;
        branchChars.reserve(75);

        for (int ch = 33; ch <= 126 && branchChars.size() < 75; ++ch)
        {
            if (ch == '*' || ch == '?' || ch == '|')
            {
                continue;
            }

            branchChars.push_back(static_cast<char>(ch));
        }

        const std::string radixStem = "a_radix_overflow_chain_0123456789_";
        bool              ok        = true;

        for (size_t i = 0; i < branchChars.size(); ++i)
        {
            std::string    pat = radixStem + branchChars[i];
            PatternContext ctx = { static_cast<uint32_t>(i + 1) };
            if (engine.AddPattern(pat, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
            {
                ok = false;
                break;
            }
        }

        // Disjoint branch keeps rootPrefixLen == 0 so radixStem compiles as a mid-Trie Radix state
        PatternContext cDisjoint = { 999 };
        ok = ok &&
             (engine.AddPattern("b_disjoint_0123456789", Engine::WildcardScope::Default, cDisjoint) == Engine::Status::Success) &&
             (engine.Compile() == Engine::Status::Success) &&
             (engine.GetStateCount() == 155U) &&
             (engine.GetStateWordCount() == 3U);

        for (size_t i = 0; ok && i < branchChars.size(); ++i)
        {
            std::string    probe = radixStem + branchChars[i];
            PatternContext out   = {0};
            if (!engine.MatchFirst(probe, &out) || out.patternId != static_cast<uint32_t>(i + 1))
            {
                ok = false;
            }
        }

        PatternContext missOut = {0};
        ok = ok && !engine.MatchFirst(radixStem + "~", &missOut);

        ReportTestResult(ok, "Radix Edge Case: Multi-Word endNode Overflow Targets (155 States)", passedCount, failedCount);
    }

    // 4. Built-in Turkish case-folding policies (wchar_t & UTF-8, including root '*' & Radix)
    {
        using TurkishWide = TurkishCaseInsensitiveWildcardNfaW<PatternContext>;
        using TurkishUtf8 = TurkishUtf8CaseInsensitiveWildcardNfa<PatternContext>;

        TurkishWide    wEng(TurkishWide::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext wOut = {0};

        bool okWide = AddDefaultPatternsAndCompile(wEng, { L"*istanbul*", L"*ISPARTA*" }) &&
                      wEng.MatchFirst(std::wstring(40, L'x') + static_cast<wchar_t>(0x0130) + L"STANBUL_tail", &wOut) && (wOut.patternId == 1) &&
                      !wEng.MatchFirst(std::wstring(40, L'x') + L"ISTANBUL_tail", &wOut) &&
                      wEng.MatchFirst(std::wstring(40, L'x') + static_cast<wchar_t>(0x0131) + L"sparta_tail", &wOut) && (wOut.patternId == 2) &&
                      !wEng.MatchFirst(std::wstring(40, L'x') + L"isparta_tail", &wOut);

        TurkishUtf8    u8Star(TurkishUtf8::PathSeparatorMode::Native, g_testConfig.simdMode);
        TurkishUtf8    u8Radix(TurkishUtf8::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext uOut = {0};

        bool okUtf8 = AddTaggedPatternsAndCompile(u8Star, { { 10U, "*istanbul*" }, { 20U, "*ISPARTA*" } }) &&
                      u8Star.MatchFirst(std::string(40, 'x') + "\xC4\xB0" "STANBUL_tail", &uOut) && (uOut.patternId == 10) &&
                      !u8Star.MatchFirst(std::string(40, 'x') + "ISTANBUL_tail", &uOut) &&
                      u8Star.MatchFirst(std::string(40, 'x') + "\xC4\xB1" "sparta_tail", &uOut) && (uOut.patternId == 20) &&
                      !u8Star.MatchFirst(std::string(40, 'x') + "isparta_tail", &uOut) &&
                      // Byte-length-changing 2-byte U+0131 (C4 B1) -> 1-byte 'I' inside a mid-Trie Radix chain
                      AddTaggedPatternsAndCompile(u8Radix, { { 10U, "a_ISPARTA_01234567" }, { 20U, "b_OTHER_01234567" } }) &&
                      (u8Radix.GetStateCount() == 6U) &&
                      u8Radix.MatchFirst("a_\xC4\xB1" "sparta_01234567", &uOut) && (uOut.patternId == 10) &&
                      !u8Radix.MatchFirst("a_isparta_01234567", &uOut);

        ReportTestResult(okWide && okUtf8, "Built-In Turkish Case-Fold Policies (wchar_t & UTF-8 Radix/Star)", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates Compile-Time Leading-'?' Stripping (merged Radix Trie + offset/scope leaf
// verification), Compile-Time Anchored / Leading-'*' Partitioning, Triple-Mixed sets,
// permanent-'*' start-offset isolation, UTF-8/UTF-16 multi-unit leading '?', and
// mid-Trie sole-child '?' Radix continuation across 10 individually counted sub-tests.
// -------------------------------------------------------------------------------------
inline void RunPartitionAndLeadingAnyStrippingTests(uint32_t& passedCount,
                                                    uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    // 1. Mixed 10,000 exact literals + leading-'?' guard collapses into Path B Radix (~479 words)
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        Engine         engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        uint32_t       addedGuards = 0U;
        char           lastPat[128];
        FillDistinctExactPattern(lastPat, 128U, 9999U);

        PatternContext qCtx = { 99999U };
        bool           ok   = RegisterDistinctExactPatterns(engine, 10000U, 128U, false, addedGuards, 1U) &&
                              (engine.AddPattern("?ZZZ_PATHC_GUARD", Engine::WildcardScope::Default, qCtx) == Engine::Status::Success) &&
                              (engine.Compile() == Engine::Status::Success) &&
                              (engine.GetStateWordCount() <= 4096U);

        PatternContext out       = {0};
        PatternContext allOut[4] = {};
        uint32_t       cnt       = 0;

        ok = ok &&
             engine.MatchFirst(std::string_view(lastPat, 128U), &out) && (out.patternId == 10000U) &&
             engine.MatchFirst("aZZZ_PATHC_GUARD", &out) && (out.patternId == 99999U) &&
             engine.MatchAll("aZZZ_PATHC_GUARD", allOut, 4, &cnt) && (cnt == 1) && (allOut[0].patternId == 99999U) &&
             !engine.MatchFirst("ZZZ_PATHC_GUARD", &out) && // start == 0 must NOT match reqStart == 1
             !engine.MatchFirst("aaZZZ_PATHC_GUARD", &out);

        ReportTestResult(ok, "Leading-'?' Stripping: 10,000 Literals + '?Guard' Collapses To Path B Radix", passedCount, failedCount);
    }

    // 2. Mixed 10,000 exact literals + leading-'*' guard partitions into Path B Radix + Path A-16
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        Engine         engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        uint32_t       addedGuards = 0U;
        char           lastPat[128];
        FillDistinctExactPattern(lastPat, 128U, 9999U);

        PatternContext starCtx1 = { 88888U };
        PatternContext starCtx2 = { 88889U };
        bool           ok       = RegisterDistinctExactPatterns(engine, 10000U, 128U, false, addedGuards, 1U) &&
                                  (engine.AddPattern("*ZZZ_PATHC_GUARD", Engine::WildcardScope::Default, starCtx1) == Engine::Status::Success) &&
                                  (engine.AddPattern("*GUARD",           Engine::WildcardScope::Default, starCtx2) == Engine::Status::Success) &&
                                  (engine.Compile() == Engine::Status::Success) &&
                                  (engine.GetStateWordCount() <= 4096U);

        PatternContext out       = {0};
        PatternContext allOut[4] = {};
        uint32_t       cnt       = 0;
        uint32_t       cntOnly   = 0;

        ok = ok &&
             engine.MatchFirst(std::string_view(lastPat, 128U), &out) && (out.patternId == 10000U) &&
             engine.MatchFirst("prefix_ZZZ_PATHC_GUARD", &out) && (out.patternId == 88888U || out.patternId == 88889U) &&
             engine.MatchAll("prefix_ZZZ_PATHC_GUARD", allOut, 4, &cnt) && (cnt == 2) &&
             engine.MatchAll("prefix_ZZZ_PATHC_GUARD", nullptr, 0, &cntOnly) && (cntOnly == 2) &&
             !engine.MatchFirst("prefix_ZZZ_PATHC_GUARX", &out);

        ReportTestResult(ok, "Anchored / Leading-'*' Partitioning: 10,000 Literals + '*Guard' Stays Path B Radix", passedCount, failedCount);
    }

// 3A. Triple-mixed (anchored + leading-'?' + leading-'*'), PathSegment vs Default at k == 1,
    //     and permanent-'*' start-offset isolation (reported as separate independent checks)
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        Engine engine(Engine::PathSeparatorMode::Slash, g_testConfig.simdMode);

        PatternContext c0 = {1}, c1 = {2}, c2 = {3}, c3 = {4}, c4 = {5}, c5 = {6}, c6 = {7}, c7 = {8};
        bool compiled = (engine.AddPattern("",              Engine::WildcardScope::Default,     c0) == Engine::Status::Success) &&
                        (engine.AddPattern("abc",           Engine::WildcardScope::Default,     c1) == Engine::Status::Success) &&
                        (engine.AddPattern("?bc",           Engine::WildcardScope::Default,     c2) == Engine::Status::Success) &&
                        (engine.AddPattern("??c",           Engine::WildcardScope::Default,     c3) == Engine::Status::Success) &&
                        (engine.AddPattern("*c",            Engine::WildcardScope::Default,     c4) == Engine::Status::Success) &&
                        (engine.AddPattern("?foo",          Engine::WildcardScope::Default,     c5) == Engine::Status::Success) &&
                        (engine.AddPattern("?bar",          Engine::WildcardScope::PathSegment, c6) == Engine::Status::Success) &&
                        (engine.AddPattern("?perm_star_*",  Engine::WildcardScope::Default,     c7) == Engine::Status::Success) &&
                        (engine.Compile() == Engine::Status::Success);

        PatternContext out       = {0};
        PatternContext allOut[8] = {};
        uint32_t       cnt       = 0;
        PatternContext trunc[3]  = { {0}, {0}, {0xCAFEBABEU} };
        uint32_t       truncCnt  = 0;

        bool okTriple = compiled &&
                        engine.MatchFirst("", &out) && (out.patternId == 1) &&
                        engine.MatchAll("abc", allOut, 8, &cnt) && (cnt == 4) &&
                        engine.MatchAll("abc", trunc, 2, &truncCnt) && (truncCnt == 4) && (trunc[2].patternId == 0xCAFEBABEU);
        ReportTestResult(okTriple, "Triple-Mixed Partitioning & Truncated MatchAll", passedCount, failedCount);

        bool okPathSeg = compiled &&
                         engine.MatchFirst("/foo", &out) && (out.patternId == 6) &&
                         !engine.MatchFirst("/bar", &out) &&
                         engine.MatchFirst("xbar", &out) && (out.patternId == 7);
        ReportTestResult(okPathSeg, "Leading-'?' PathSegment vs Default Scope Isolation at k == 1", passedCount, failedCount);

        bool okPermStar = compiled &&
                          !engine.MatchFirst("perm_star_tail", &out) &&
                          engine.MatchFirst("Xperm_star_tail", &out) && (out.patternId == 8);
        ReportTestResult(okPermStar, "Leading-'?' Permanent-'*' Start-Offset Isolation", passedCount, failedCount);

        // 3B. UTF-8 4-byte emoji + UTF-16 wchar_t surrogate pair with mixed leading '?'
        using Utf8Eng = Utf8CaseInsensitiveWildcardNfa<PatternContext>;
        using WideEng = CaseInsensitiveWildcardNfaW<PatternContext>;

        Utf8Eng u8Eng(Utf8Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        WideEng wEng(WideEng::PathSeparatorMode::Native, g_testConfig.simdMode);

        bool okUtf8LeadQ = AddDefaultPatternsAndCompile(u8Eng, { "exact_0123456789", "?caf\xC3\xA9_end" }) &&
                           u8Eng.MatchFirst("\xF0\x9F\x98\x80" "CAF\xC3\x89_END", &out) && (out.patternId == 2) &&
                           !u8Eng.MatchFirst("CAF\xC3\x89_END", &out);
        ReportTestResult(okUtf8LeadQ, "Leading-'?' Mixed UTF-8 4-Byte Emoji Code-Point Boundary", passedCount, failedCount);

        bool okWideLeadQ = AddDefaultPatternsAndCompile(wEng, { L"exact_0123456789", L"?caf\u00E9_end" }) &&
                           wEng.MatchFirst(L"\U0001F600CAF\u00C9_END", &out) && (out.patternId == 2) &&
                           !wEng.MatchFirst(L"CAF\u00C9_END", &out);
        ReportTestResult(okWideLeadQ, "Leading-'?' Mixed UTF-16/UTF-32 Supplementary Code-Point Boundary", passedCount, failedCount);
    }

    // 4. Uniform shared leading '?' (?:\\Windows\\..., ?*allocation*) & mid-Trie sole-child '?' Radix
    {
        using Engine = AsciiWildcardNfaA<PatternContext>;
        PatternContext out = {0};

        Engine winDrive(Engine::PathSeparatorMode::Backslash, g_testConfig.simdMode);
        bool   okDrive = AddDefaultPatternsAndCompile(winDrive,
                                                      {
                                                          "?:\\Windows\\System32\\alpha_0123456789.dll",
                                                          "?:\\Windows\\System32\\bravo_0123456789.sys"
                                                      }) &&
                         (winDrive.GetStateCount() == 6U) &&
                         winDrive.MatchFirst("C:\\Windows\\System32\\ALPHA_0123456789.DLL", &out) && (out.patternId == 1) &&
                         winDrive.MatchFirst("D:\\Windows\\System32\\BRAVO_0123456789.SYS", &out) && (out.patternId == 2) &&
                         !winDrive.MatchFirst(":\\Windows\\System32\\alpha_0123456789.dll", &out);
        ReportTestResult(okDrive, "Uniform Leading-'?' Shared Root Prefix & Radix Compression", passedCount, failedCount);

        Engine      leadQStar(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string prose   = "X" + std::string(100, 'z') + "allocation_ok";
        bool        okQStar = AddDefaultPatternsAndCompile(leadQStar, { "?*allocation*" }) &&
                              leadQStar.MatchFirst(prose, &out) && (out.patternId == 1) &&
                              !leadQStar.MatchFirst("allocation", &out) &&
                              leadQStar.MatchFirst("xallocation", &out) && (out.patternId == 1);
        ReportTestResult(okQStar, "Uniform Leading-'?' With Root '*' Steady-State Digraph", passedCount, failedCount);

        Engine midQ(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool   okMidQ = AddDefaultPatternsAndCompile(midQ, { "a?radix_chain_0123456789_end", "b?other_chain_0123456789_end" }) &&
                        (midQ.GetStateCount() == 8U) &&
                        midQ.MatchFirst("a9RADIX_CHAIN_0123456789_END", &out) && (out.patternId == 1) &&
                        !midQ.MatchFirst("aRADIX_CHAIN_0123456789_END", &out);
        ReportTestResult(okMidQ, "Mid-Trie Sole-Child '?' Radix Compression Continuation", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates permanent-star exit subsumption in dynamic Word-0 steady states:
//   1. Subsumed upstream exits (*allocation*0*, *allocation*42*, *allocation*) still
//      resolve all downstream matches after multiple repeated prose hits.
//   2. Non-subsumed sibling branches (*allocation*0* + *allocated) are never pruned so
//      *allocated still matches even after *allocation* has already activated Star2.
// -------------------------------------------------------------------------------------
inline bool RunPermanentStarSubsumptionTest()
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using WideEngine = CaseInsensitiveWildcardNfaW<PatternContext>;

    // Part 1: Subsumed chain (*allocation*0*, *allocation*4*, *allocation*42*, *allocation*)
    {
        WideEngine engine(WideEngine::PathSeparatorMode::Native, g_testConfig.simdMode);

        if (!AddTaggedPatternsAndCompile(engine,
                                         {
                                             { 10U, L"*allocation*0*" },
                                             { 20U, L"*allocation*4*" },
                                             { 30U, L"*allocation*42*" },
                                             { 50U, L"*allocation*2*" },
                                             { 40U, L"*allocation*" }
                                         }))
        {
            LOG_ERR("[!] FAIL: Permanent-Star Exit Subsumption (Part 1 Compile Failed)\n");
            return false;
        }

        std::wstring   text       = L"manager aggressive allocation demand paging and lookaside satisfy allocation 42 efficiently";
        PatternContext results[8] = {};
        uint32_t       matchCount = 0;

        bool ok   = engine.MatchAll(text, results, 8, &matchCount) && (matchCount == 4);
        bool has4 = false, has42 = false, has2 = false, hasBase = false;
        for (uint32_t i = 0; i < matchCount; i++)
        {
            if (results[i].patternId == 20) has4    = true;
            if (results[i].patternId == 30) has42   = true;
            if (results[i].patternId == 40) hasBase = true;
            if (results[i].patternId == 50) has2    = true;
        }

        if (!ok || !has4 || !has42 || !has2 || !hasBase)
        {
            LOG_ERR("[!] FAIL: Permanent-Star Exit Subsumption (MatchAll Count=%u)\n", matchCount);
            return false;
        }
    }

    // Part 2: Branching sibling (*allocated) must NOT be pruned when *allocation* activates Star2
    {
        WideEngine engine(WideEngine::PathSeparatorMode::Native, g_testConfig.simdMode);

        if (!AddDefaultPatternsAndCompile(engine, { L"*allocation*0*", L"*allocation*", L"*allocated" }))
        {
            LOG_ERR("[!] FAIL: Permanent-Star Subsumption Branch Preservation (Compile Failed)\n");
            return false;
        }

        std::wstring   text       = L"prefix allocation manager aggressive demand paging allocated";
        PatternContext results[8] = {};
        uint32_t       matchCount = 0;

        bool ok      = engine.MatchAll(text, results, 8, &matchCount) && (matchCount == 2);
        bool hasBase = false, hasBranch = false;
        for (uint32_t i = 0; i < matchCount; i++)
        {
            if (results[i].patternId == 2) hasBase   = true;
            if (results[i].patternId == 3) hasBranch = true;
        }

        if (!ok || !hasBase || !hasBranch)
        {
            LOG_ERR("[!] FAIL: Permanent-Star Subsumption Branch Preservation (Count=%u)\n", matchCount);
            return false;
        }
    }

    LOG_INFO("[+] PASS: Permanent-Star Exit Subsumption & Branch Preservation\n");
    return true;
}

// -------------------------------------------------------------------------------------
// Validates Path B (> 64 state words / > 4,096 states) 3-level superMask execution
// under multi-threaded concurrent queries (lock-free scratch buffer contention).
// -------------------------------------------------------------------------------------
inline bool RunSuperMaskConcurrencyStressTest()
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = AsciiWildcardNfaA<PatternContext>;

    Engine             engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
    constexpr uint32_t patternCount = 600;

    // 600 wildcard-tail patterns produce > 64 and <= 4,096 state words (Path B)
    if (!RegisterNumberedWildcardPatterns(engine, patternCount, "P%04u_branch_*_tail_%04u", 1U) ||
        engine.Compile() != Engine::Status::Success ||
        engine.GetStateWordCount() <= 64U ||
        engine.GetStateWordCount() > 4096U)
    {
        LOG_ERR("[!] FAIL: Path B SuperMask Concurrency - Setup/Compile Failed\n");
        return false;
    }

    std::atomic<bool>        failed{false};
    constexpr uint32_t       numThreads = 4;
    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    for (uint32_t t = 0; t < numThreads; t++)
    {
        workers.emplace_back([&, t]()
        {
            for (uint32_t iter = 0; iter < 500 && !failed.load(std::memory_order_relaxed); iter++)
            {
                uint32_t idx = (t * 137 + iter) % patternCount;
                char     hitBuf[96];
                char     missBuf[96];
                std::snprintf(hitBuf,  sizeof(hitBuf),  "p%04u_branch_middle_payload_tail_%04u", idx, idx);
                std::snprintf(missBuf, sizeof(missBuf), "p%04u_branch_middle_payload_tail_9999", idx);

                PatternContext out = {0};
                if (!engine.MatchFirst(hitBuf, &out) || out.patternId != (idx + 1) ||
                    engine.MatchFirst(missBuf, &out))
                {
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }

    for (auto& w : workers)
    {
        w.join();
    }

    if (!failed.load())
    {
        LOG_INFO("[+] PASS: Path B (> 64 State Words) Multi-Threaded SuperMask Stress\n");
        return true;
    }

    LOG_ERR("[!] FAIL: Path B (> 64 State Words) Multi-Threaded SuperMask Stress\n");
    return false;
}

// -------------------------------------------------------------------------------------
// Validates Path C (> 4,096 state words / > 262,144 states) 4-level hyperMask execution
// across 3 individually counted sub-tests:
//   1. Exact tier boundary parity at 262,144 states (Path B max = 4,096 words) vs.
//      262,145 states (Path C min = 4,097 words), including MatchAll context ordering.
//   2. Word-0 steady-state skip guard (currentSuperMask[0] == 1ULL) when active states
//      exist simultaneously in Word 0 and Word 64+ under hyperMask == 1ULL.
//   3. Multi-threaded Path C stress exercising cross-L3 transitions, Word-0 permanent
//      accept early-exit, literal-run fast-forward/mismatch, dead-end exits, empty
//      input, and sparse 4-level cleanup reuse across shared scratch slots.
// -------------------------------------------------------------------------------------
inline void RunHyperMaskPathCCorrectnessTests(uint32_t& passedCount,
                                              uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    using Engine = AsciiWildcardNfaA<PatternContext>;

    // Part 1: Exact Path B (262,144 states / 4,096 words) vs Path C (262,145 states / 4,097 words) parity
    {
        bool ok = [&]() -> bool
        {
            auto BuildBoundaryEngine = [](Engine& engine, uint32_t totalStates, std::string& outPadPattern) -> bool
            {
                // Core patterns share anchored 'b' (depth-1 '*' child disables Radix under 'b'
                // without triggering leading-'*' partitioning) and contribute exactly 26 states:
                //   "b_hit_target" (12 + Accept = 13)
                //   "b_hit_*"      (shares 6 chars + Star = 1)
                //   "b*hit_target" (shares 'b' + Star + 10 + Accept = 12)
                // Pad pattern "b" + padLen 'p's + Accept shares 'b' and contributes (padLen + 1) states
                outPadPattern = BuildPadPattern("b", totalStates - 26U - 1U, 'p');

                return AddTaggedPatternsAndCompile(engine,
                                                   {
                                                       { 10U, "b_hit_target" },
                                                       { 20U, "b_hit_*" },
                                                       { 30U, "b*hit_target" },
                                                       { 40U, outPadPattern }
                                                   });
            };

            Engine      pathBMax(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            Engine      pathCMin(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            std::string padPatB;
            std::string padPatC;

            // Verify exact Path B max (262,144 states / 4,096 words / 8,320 scratch words)
            // vs Path C min (262,145 states / 4,097 words / 8,328 scratch words)
            if (!BuildBoundaryEngine(pathBMax, 262144U, padPatB) ||
                !BuildBoundaryEngine(pathCMin, 262145U, padPatC) ||
                pathBMax.GetStateCount() != 262144U || pathBMax.GetStateWordCount() != 4096U || pathBMax.GetScratchWordsRequired() != 8320U ||
                pathCMin.GetStateCount() != 262145U || pathCMin.GetStateWordCount() != 4097U || pathCMin.GetScratchWordsRequired() != 8328U)
            {
                return false;
            }

            const char* probes[] = { "b_hit_target", "b_hit_other", "bxxxHIT_TARGET", "nomatch", "" };

            for (const char* probe : probes)
            {
                PatternContext firstB  = {0}, firstC = {0};
                PatternContext allB[8] = {},  allC[8] = {};
                uint32_t       cntB    = 0,   cntC    = 0;

                bool mFirstB = pathBMax.MatchFirst(probe, &firstB);
                bool mFirstC = pathCMin.MatchFirst(probe, &firstC);
                bool mAllB   = pathBMax.MatchAll(probe, allB, 8, &cntB);
                bool mAllC   = pathCMin.MatchAll(probe, allC, 8, &cntC);

                if (mFirstB != mFirstC || firstB.patternId != firstC.patternId ||
                    mAllB != mAllC || cntB != cntC)
                {
                    return false;
                }

                for (uint32_t i = 0; i < cntB; i++)
                {
                    if (allB[i].patternId != allC[i].patternId)
                    {
                        return false;
                    }
                }
            }

            // Verify pad pattern reaching Word 4,096 (superIdx == 1) in Path C min
            PatternContext padOut = {0};
            if (!pathCMin.MatchFirst(padPatC, &padOut) || padOut.patternId != 40)
            {
                return false;
            }

            padPatC.back() = 'q';
            return !pathCMin.MatchFirst(padPatC, &padOut);
        }();

        ReportTestResult(ok, "Path C Tier Boundary Parity (262,144 vs 262,145 States)", passedCount, failedCount);
    }

    // Part 2: Word-0 steady-state skip guard when Word 0 and Word 64+ are active simultaneously (hyperMask == 1ULL, currentSuperMask[0] == 3ULL)
    {
        bool ok = [&]() -> bool
        {
            Engine      engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            std::string patWord64 = BuildPadPattern("*a", 4200U, 'x') + "z";
            std::string patPathC  = BuildPadPattern("*q", 265000U, 'p') + "r";

            if (!AddDefaultPatternsAndCompile(engine, { patWord64, patPathC }) ||
                engine.GetStateWordCount() <= 4096U)
            {
                return false;
            }

            std::string    inputWord64 = BuildPadPattern("____a", 4200U, 'x') + "z";
            std::string    inputPathC  = BuildPadPattern("____q", 265000U, 'p') + "r";
            PatternContext out         = {0};

            if (!engine.MatchFirst(inputWord64, &out) || out.patternId != 1 ||
                !engine.MatchFirst(inputPathC,  &out) || out.patternId != 2)
            {
                return false;
            }

            inputWord64.back() = 'w';
            return !engine.MatchFirst(inputWord64, &out);
        }();

        ReportTestResult(ok, "Path C Word-0 Steady-State Skip Guard (currentSuperMask[0])", passedCount, failedCount);
    }

    // Part 3: Multi-threaded Path C stress (~295K states / ~4,620 words) across all exit paths & sparse cleanup reuse
    {
        bool ok = [&]() -> bool
        {
            Engine             engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            constexpr uint32_t patternCount = 5000;
            PatternContext     permCtx      = {999999U};

            // Anchored "H*perm_hyper_accept*" registered first puts its terminal Op::Star in Word 0
            // (exercising permanent accept early-exit) while keeping all ~295K "H%04u_..." states uncompressed (Path C)
            if (engine.AddPattern("H*perm_hyper_accept*", Engine::WildcardScope::Default, permCtx) != Engine::Status::Success ||
                !RegisterNumberedWildcardPatterns(engine, patternCount, "H%04u_branch_0123456789_payload_0123456789_segment_*_tail_%04u", 1U) ||
                engine.Compile() != Engine::Status::Success ||
                engine.GetStateWordCount() <= 4096U)
            {
                return false;
            }

            std::atomic<bool>        failed{false};
            constexpr uint32_t       numThreads = 4;
            std::vector<std::thread> workers;
            workers.reserve(numThreads);

            for (uint32_t t = 0; t < numThreads; t++)
            {
                workers.emplace_back([&, t]()
                {
                    for (uint32_t iter = 0; iter < 200 && !failed.load(std::memory_order_relaxed); iter++)
                    {
                        uint32_t idx = (t * 977U + iter * 13U) % patternCount;
                        char     hitBuf[128];
                        char     missBuf[128];
                        std::snprintf(hitBuf,  sizeof(hitBuf),  "h%04u_branch_0123456789_payload_0123456789_segment_mid_tail_%04u", idx, idx);
                        std::snprintf(missBuf, sizeof(missBuf), "h%04u_branch_0123456789_PAYLOAD_0123456789_segment_mid_tail_9999", idx);

                        PatternContext out       = {0};
                        PatternContext allOut[4] = {};
                        uint32_t       cnt       = 0;

                        if (!engine.MatchFirst(hitBuf, &out) || out.patternId != (idx + 1U) ||
                            !engine.MatchAll(hitBuf, allOut, 4, &cnt) || cnt != 1 || allOut[0].patternId != (idx + 1U) ||
                            !engine.MatchFirst("H_leading_text_PERM_HYPER_ACCEPT_trailing_text", &out) || out.patternId != 999999U ||
                            engine.MatchFirst(missBuf, &out) ||
                            engine.MatchFirst("ZZZZ_dead_end", &out) ||
                            engine.MatchFirst("", &out))
                        {
                            failed.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
            }

            for (auto& w : workers)
            {
                w.join();
            }

            return !failed.load();
        }();

        ReportTestResult(ok, "Path C (> 4,096 State Words) Multi-Threaded HyperMask Stress", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates the exact Path C upper capacity ceiling (4,194,304 live states / wordIdx
// 65,535 / superIdx 15), sentinel-free uint16_t 0xFFFF addressing across both
// step-by-step VM transitions and literal-run fast-forwarding, and deterministic
// rejection at 4,194,305 states (MAX_INSTRUCTIONS + 1) across 3 sub-tests.
// -------------------------------------------------------------------------------------
inline void RunHyperMaskMaxCapacityTests(uint32_t& passedCount,
                                         uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    using Engine = WildcardNfaA<PatternContext>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);

    // Pattern 1: 'a' + 4,194,297 'x's + 'y' + Accept = 4,194,300 states
    // Pattern 2: "a?bd" + Accept                     = 4 additional states (shares 'a'; depth-1 Op::Any
    //                                                                       disables Radix under 'a' without
    //                                                                       triggering leading-'?' stripping)
    // Total                                          = 4,194,304 live states (65,536 words / 133,152 scratch words)
    std::string pat1 = BuildPadPattern("a", 4194297U, 'x') + "y";

    bool compiled = AddTaggedPatternsAndCompile(engine, { { 1001U, pat1 }, { 2002U, "a?bd" } }) &&
                    (engine.GetStateCount() == 4194304U) &&
                    (engine.GetStateWordCount() == 65536U) &&
                    (engine.GetScratchWordsRequired() == 133152U);

    PatternContext out       = {0};
    PatternContext allOut[4] = {};
    uint32_t       cnt       = 0;

    // Sub-test 1: Verify step-by-step transition across the 4,194,304-state Path C automaton
    bool okWord65535 = compiled &&
                       engine.MatchFirst("aQbd", &out) && (out.patternId == 2002) &&
                       engine.MatchAll("aQbd", allOut, 4, &cnt) && (cnt == 1) && (allOut[0].patternId == 2002) &&
                       !engine.MatchFirst("aQbe", &out);
    ReportTestResult(okWord65535, "Path C Max Capacity (4,194,304 States / Word 0xFFFF Transition)", passedCount, failedCount);

    // Sub-test 2: Verify 4.19M-char mid-Trie literal run spanning Word 65,535 (0xFFFF) and rejecting tail mismatch
    bool okLiteralRun = compiled && engine.MatchFirst(pat1, &out) && (out.patternId == 1001);
    pat1.back()       = 'z';
    okLiteralRun      = okLiteralRun && !engine.MatchFirst(pat1, &out);
    ReportTestResult(okLiteralRun, "Path C Max Capacity (4.19M-Char Mid-Trie Literal Run)", passedCount, failedCount);

    // Sub-test 3: Adding 1 more state ("a*" -> 4,194,305 states) must deterministically return InsufficientResources
    // and leave the engine uncompiled with zero ghost matches or stale state counts
    PatternContext cOverflow     = {3003};
    bool           okCapEnforced = compiled &&
                                   (engine.AddPattern("a*", Engine::WildcardScope::Default, cOverflow) == Engine::Status::Success) &&
                                   (engine.Compile() == Engine::Status::InsufficientResources) &&
                                   (engine.GetStateCount() == 0U) &&
                                   (engine.GetStateWordCount() == 0U) &&
                                   !engine.MatchFirst("aQbd", &out);
    ReportTestResult(okCapEnforced, "Path C Capacity Cap Rejection (4,194,305 States)", passedCount, failedCount);
}

// -------------------------------------------------------------------------------------
// Validates Lock-Free Segmented ScratchPool concurrency, on-demand segment growth,
// concurrent TrimScratchBuffers() reclamation, and post-spike thread churn across
// 3 individually counted sub-tests (Uncompiled/Path A, Path B < 128 KiB, Path C >= 128 KiB).
// -------------------------------------------------------------------------------------
inline void RunScratchPoolConcurrentTrimAndChurnTests(uint32_t& passedCount,
                                                      uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    using Engine = AsciiWildcardNfaA<PatternContext>;

    // Part 1: Verify safe TrimScratchBuffers() & introspection on uncompiled & Path A engines
    {
        bool ok = [&]() -> bool
        {
            Engine pathA(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            pathA.TrimScratchBuffers();
            if (pathA.GetScratchWordsRequired() != 0 ||
                pathA.GetStateCount() != 0U ||
                pathA.GetStateWordCount() != 0U)
            {
                return false;
            }

            if (!AddDefaultPatternsAndCompile(pathA, { "path_a_*_rule" }) ||
                pathA.GetScratchWordsRequired() != 0 ||
                pathA.GetStateCount() == 0U ||
                pathA.GetStateWordCount() > 64U)
            {
                return false;
            }

            pathA.TrimScratchBuffers(0);
            pathA.TrimScratchBuffers(10000); // Exercises clamping above 512 slots

            PatternContext out = {0};
            return pathA.MatchFirst("path_a_ok_rule", &out) && (out.patternId == 1);
        }();

        ReportTestResult(ok, "ScratchPool Trim & Introspection Safety (Uncompiled & Path A)", passedCount, failedCount);
    }

    // Shared stress runner exercising cold-burst growth (16 threads), 2 concurrent trimmers,
    // and post-spike short-lived thread churn (48 fresh thread seeds) on any Path B or Path C engine.
    auto RunPoolStress = [](const Engine& engine,
                            uint32_t      patternCount) -> bool
    {
        constexpr uint32_t workerThreads  = 16;
        constexpr uint32_t trimmerThreads = 2;
        constexpr uint32_t itersPerWorker = 400;

        std::atomic<uint32_t> readyCount{0};
        std::atomic<bool>     startGo{false};
        std::atomic<bool>     workersDone{false};
        std::atomic<bool>     failed{false};

        std::vector<std::thread> workers;
        workers.reserve(workerThreads);

        // 16 workers synchronize on a cold barrier to race CreateAndPublish + TryGrowSegment
        for (uint32_t t = 0; t < workerThreads; t++)
        {
            workers.emplace_back([&, t]()
            {
                readyCount.fetch_add(1U, std::memory_order_release);
                while (!startGo.load(std::memory_order_acquire))
                {
                    std::this_thread::yield();
                }

                for (uint32_t iter = 0; iter < itersPerWorker && !failed.load(std::memory_order_relaxed); iter++)
                {
                    uint32_t idx = (t * 131U + iter * 7U) % patternCount;
                    char     hitBuf[96];
                    char     missBuf[96];
                    std::snprintf(hitBuf,  sizeof(hitBuf),  "s%04u_pool_branch_mid_tail_%04u", idx, idx);
                    std::snprintf(missBuf, sizeof(missBuf), "s%04u_pool_branch_mid_tail_9999", idx);

                    PatternContext out       = {0};
                    PatternContext allOut[4] = {};
                    uint32_t       cnt       = 0;

                    if (!engine.MatchFirst(hitBuf, &out) || out.patternId != (idx + 1U) ||
                        !engine.MatchAll(hitBuf, allOut, 4, &cnt) || cnt != 1 || allOut[0].patternId != (idx + 1U) ||
                        engine.MatchFirst(missBuf, &out))
                    {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }

        // 2 concurrent trimmers exercise detach-then-free, window shrinking, and trimmer-vs-trimmer races
        std::vector<std::thread> trimmers;
        trimmers.reserve(trimmerThreads);
        for (uint32_t tr = 0; tr < trimmerThreads; tr++)
        {
            trimmers.emplace_back([&, tr]()
            {
                while (!startGo.load(std::memory_order_acquire))
                {
                    std::this_thread::yield();
                }

                uint32_t pass = 0;
                while (!workersDone.load(std::memory_order_acquire) && !failed.load(std::memory_order_relaxed))
                {
                    uint32_t retain = ((pass + tr) % 3U == 0U) ? 0U : (((pass + tr) % 3U == 1U) ? 4U : 8U);
                    engine.TrimScratchBuffers(retain);
                    pass++;
                    std::this_thread::yield();
                }
            });
        }

        while (readyCount.load(std::memory_order_acquire) < workerThreads)
        {
            std::this_thread::yield();
        }

        startGo.store(true, std::memory_order_release);

        for (auto& w : workers)
        {
            w.join();
        }

        workersDone.store(true, std::memory_order_release);

        for (auto& tr : trimmers)
        {
            tr.join();
        }

        if (failed.load())
        {
            return false;
        }

        // Post-spike trim to shrink activeWindowLog2 back to 4 slots, then churn 48 short-lived threads
        // (2 concurrent per wave) to exercise fresh thread seeds and out-of-window buffer stealing
        engine.TrimScratchBuffers(0);

        auto runWaveCheck = [&](uint32_t idx)
        {
            char           hitBuf[96];
            PatternContext out = {0};
            std::snprintf(hitBuf, sizeof(hitBuf), "s%04u_pool_branch_mid_tail_%04u", idx, idx);
            if (!engine.MatchFirst(hitBuf, &out) || out.patternId != (idx + 1U))
            {
                failed.store(true, std::memory_order_relaxed);
            }
        };

        for (uint32_t wave = 0; wave < 24 && !failed.load(std::memory_order_relaxed); wave++)
        {
            std::thread t0(runWaveCheck, (wave * 2U) % patternCount);
            std::thread t1(runWaveCheck, (wave * 2U + 1U) % patternCount);
            t0.join();
            t1.join();
        }

        engine.TrimScratchBuffers(4);
        engine.TrimScratchBuffers(0);

        return !failed.load();
    };

    // Part 2: Path B (< 128 KiB cache-line-aligned tier)
    {
        bool ok = [&]() -> bool
        {
            Engine             engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            constexpr uint32_t patternCount = 600;

            if (!RegisterNumberedWildcardPatterns(engine, patternCount, "S%04u_pool_branch_*_tail_%04u", 1U) ||
                engine.Compile() != Engine::Status::Success ||
                engine.GetStateWordCount() <= 64U ||
                engine.GetStateWordCount() > 4096U ||
                engine.GetScratchWordsRequired() == 0)
            {
                return false;
            }

            return RunPoolStress(engine, patternCount);
        }();

        ReportTestResult(ok, "ScratchPool Cold Burst, Concurrent Trim & Churn (Path B < 128 KiB)", passedCount, failedCount);
    }

    // Part 3: Path C (>= 128 KiB demand-zero std::calloc tier)
    {
        bool ok = [&]() -> bool
        {
            Engine             engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode);
            constexpr uint32_t patternCount = 600;
            // Anchored "S?Z..." puts a depth-1 Op::Any sibling under 'S' to keep ~525K live Path C
            // states uncompressed without ever matching "s%04u_..." probes (3rd char 'Z' != '0'..'9').
            std::string        padPat       = BuildPadPattern("S?Z", 524997U, 'Q');
            PatternContext     padCtx       = {900000U};

            if (!RegisterNumberedWildcardPatterns(engine, patternCount, "S%04u_pool_branch_*_tail_%04u", 1U) ||
                engine.AddPattern(padPat, Engine::WildcardScope::Default, padCtx) != Engine::Status::Success ||
                engine.Compile() != Engine::Status::Success ||
                engine.GetStateWordCount() <= 4096U ||
                (engine.GetScratchWordsRequired() * sizeof(uint64_t)) < WildcardNfaDetail::SCRATCH_CALLOC_THRESHOLD_BYTES)
            {
                return false;
            }

            return RunPoolStress(engine, patternCount);
        }();

        ReportTestResult(ok, "ScratchPool Cold Burst, Concurrent Trim & Churn (Path C >= 128 KiB)", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Custom case-folding functor triggering recursive MatchFirst() inside active Path B
// execution to verify both ScratchPool slot probing and WildcardNfaScratch m_inUse
// re-entrancy guards (Reserve/Release refusal + ScratchPool fallback).
// -------------------------------------------------------------------------------------
struct ReentrantPolicyState
{
    const void*         enginePtr    = nullptr;
    WildcardNfaScratch* scratchPtr   = nullptr;
    bool                (*invokeFn)(const void* engine, WildcardNfaScratch* scratch, bool& outGuardsHeld) noexcept = nullptr;
    int                 depth        = 0;
    int                 reentryCount = 0;
    bool                innerMatched = false;
    bool                guardsHeld   = false;
};

struct ReentrantCaseFunctor
{
    ReentrantPolicyState* state = nullptr;

    inline wchar_t operator()(wchar_t ch) const noexcept
    {
        // Trigger recursive MatchFirst() when non-ASCII U+00E9 is folded mid-VM
        if (state != nullptr &&
            state->invokeFn != nullptr &&
            state->depth == 0 &&
            ch == static_cast<wchar_t>(0x00E9))
        {
            state->depth++;
            bool guarded = false;
            if (state->invokeFn(state->enginePtr, state->scratchPtr, guarded))
            {
                state->innerMatched = true;
            }

            if (guarded)
            {
                state->guardsHeld = true;
            }

            state->reentryCount++;
            state->depth--;
        }

        if (ch >= L'a' && ch <= L'z')
        {
            return static_cast<wchar_t>(ch - 32);
        }

        if (ch == static_cast<wchar_t>(0x00E9))
        {
            return static_cast<wchar_t>(0x00C9);
        }

        return ch;
    }
};

// -------------------------------------------------------------------------------------
// Validates WildcardNfaScratch lifecycle, cross-NFA / cross-tier reuse (Path A ->
// Path B < 128 KiB -> Path C >= 128 KiB -> wide Path B -> Path B, plus short < 64 B
// inputs), move semantics, and same-thread recursive re-entrancy across 3 individually
// counted sub-tests.
// -------------------------------------------------------------------------------------
inline void RunWildcardNfaScratchAndReentrancyTests(uint32_t& passedCount,
                                                    uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    // Sub-test 1: Cross-NFA, cross-type, cross-tier WildcardNfaScratch reuse & move lifecycle
    {
        bool ok = [&]() -> bool
        {
            using NarrowEngine = AsciiWildcardNfaA<PatternContext>;
            using WideEngine   = CaseInsensitiveWildcardNfaW<PatternContext>;

            // Path A engine (<= 64 state words -> 0 scratch required)
            NarrowEngine pathA(NarrowEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            if (!AddTaggedPatternsAndCompile(pathA, { { 11U, "alpha_*_end" } }) ||
                pathA.GetStateWordCount() > 64U ||
                pathA.GetScratchWordsRequired() != 0)
            {
                return false;
            }

            // Small Path B engine (< 128 KiB aligned tier)
            NarrowEngine pathB(NarrowEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            if (!RegisterNumberedWildcardPatterns(pathB, 600U, "B%04u_branch_*_end_%04u", 100U) ||
                pathB.Compile() != NarrowEngine::Status::Success ||
                pathB.GetStateWordCount() <= 64U ||
                pathB.GetStateWordCount() > 4096U)
            {
                return false;
            }

            const size_t pathBWords = pathB.GetScratchWordsRequired();
            if (pathBWords == 0 || (pathBWords * sizeof(uint64_t)) >= WildcardNfaDetail::SCRATCH_CALLOC_THRESHOLD_BYTES)
            {
                return false;
            }

            // Wide Path B engine (wchar_t)
            WideEngine widePathB(WideEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            if (!RegisterNumberedWildcardPatterns(widePathB, 600U, L"W%04u_branch_*_end_%04u", 2000U) ||
                widePathB.Compile() != WideEngine::Status::Success ||
                widePathB.GetStateWordCount() <= 64U ||
                widePathB.GetStateWordCount() > 4096U)
            {
                return false;
            }

            // Path C engine (>= 128 KiB demand-zero std::calloc tier).
            // Depth-1 '?' sibling under 'c' disables Radix under 'c' so padPat genuinely occupies > 8,192 words.
            NarrowEngine pathC(NarrowEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            std::string  padPat = BuildPadPattern("c?z", 524997U, 'q');

            if (!AddTaggedPatternsAndCompile(pathC, { { 5001U, "c_short_*_ok" }, { 5002U, padPat } }) ||
                pathC.GetStateWordCount() <= 4096U)
            {
                return false;
            }

            const size_t pathCWords = pathC.GetScratchWordsRequired();
            if ((pathCWords * sizeof(uint64_t)) < WildcardNfaDetail::SCRATCH_CALLOC_THRESHOLD_BYTES)
            {
                return false;
            }

            // Single WildcardNfaScratch reused across Path A -> Path B (< 128 KiB) -> Path C (>= 128 KiB) -> Wide Path B -> Path B
            WildcardNfaScratch scratch;
            PatternContext     out       = {0};
            PatternContext     allOut[4] = {};
            uint32_t           cnt       = 0;

            // Path A must leave scratch unallocated (0 words)
            if (!scratch.Reserve(0) ||
                !pathA.MatchFirst("alpha_middle_end", &out, scratch) || out.patternId != 11 ||
                scratch.CapacityWords() != 0)
            {
                return false;
            }

            // Pre-reserve for Path B (< 128 KiB over-aligned operator new) and test short (< 64 B) & long inputs
            if (!scratch.Reserve(pathBWords) || scratch.CapacityWords() != pathBWords)
            {
                return false;
            }

            const char* shortPathBHit = "b0123_branch_x_end_0123"; // 23 B (< 64 B scalar tail-call)
            std::string longPathBHit  = "b0456_branch_" + std::string(80, 'm') + "_end_0456";
            if (!pathB.MatchFirst(shortPathBHit, std::strlen(shortPathBHit), &out, scratch) || out.patternId != 223 ||
                !pathB.MatchAll(longPathBHit, allOut, 4, &cnt, scratch) || cnt != 1 || allOut[0].patternId != 556 ||
                pathB.MatchFirst("b0456_branch_miss_end_9999", &out, scratch))
            {
                return false;
            }

            // Auto-grow the SAME scratch from < 128 KiB (operator new) to >= 128 KiB (std::calloc) on Path C
            const char* shortPathCHit = "c_short_123_ok"; // 14 B (< 64 B)
            std::string padInput      = padPat;
            padInput[1]               = 'x';
            if (!pathC.MatchFirst(shortPathCHit, &out, scratch) || out.patternId != 5001 ||
                scratch.CapacityWords() != pathCWords ||
                !pathC.MatchAll(padInput.data(), padInput.size(), allOut, 4, &cnt, scratch) || cnt != 1 || allOut[0].patternId != 5002)
            {
                return false;
            }

            // Reuse the grown Path C scratch across Wide Path B and back to Narrow Path B (no shrink, zero stale bits)
            if (!widePathB.MatchFirst(L"w0321_branch_wide_payload_end_0321", &out, scratch) || out.patternId != 2321 ||
                !pathB.MatchFirst(shortPathBHit, &out, scratch) || out.patternId != 223 ||
                scratch.CapacityWords() != pathCWords)
            {
                return false;
            }

            // Verify move construction, move assignment, self-move, and Release()
            WildcardNfaScratch movedCtor(std::move(scratch));
            if (scratch.CapacityWords() != 0 || movedCtor.CapacityWords() != pathCWords)
            {
                return false;
            }

            WildcardNfaScratch movedAssign;
            movedAssign = std::move(movedCtor);
            if (movedCtor.CapacityWords() != 0 || movedAssign.CapacityWords() != pathCWords)
            {
                return false;
            }

            // Self-move must be a safe no-op
            WildcardNfaScratch& selfRef = movedAssign;
            movedAssign                 = std::move(selfRef);
            if (movedAssign.CapacityWords() != pathCWords ||
                !pathC.MatchFirst(shortPathCHit, &out, movedAssign) || out.patternId != 5001)
            {
                return false;
            }

            movedAssign.Release();
            return (movedAssign.CapacityWords() == 0);
        }();

        ReportTestResult(ok, "WildcardNfaScratch Cross-Tier Reuse (Path A/B/C) & Move Lifecycle", passedCount, failedCount);
    }

    // Sub-tests 2 & 3: Same-thread recursive re-entrancy via NfaCustomCasePolicy (ScratchPool & WildcardNfaScratch)
    {
        using ReentrantPolicy = NfaCustomCasePolicy<wchar_t, ReentrantCaseFunctor, false, false>;
        using ReentrantEngine = WildcardNfa<PatternContext, wchar_t, ReentrantPolicy>;

        ReentrantPolicyState policyState{};
        ReentrantEngine      engine(ReentrantEngine::PathSeparatorMode::Native,
                                    g_testConfig.simdMode,
                                    ReentrantPolicy(ReentrantCaseFunctor{ &policyState }));

        bool compiled = true;        
        // Populate > 64 state words (Path B) with an inner branch and an outer branch containing U+00E9
        for (uint32_t i = 0; i < 600; i++)
        {
            wchar_t      wbuf[64];
            std::wstring pat;
            if (i == 123)
            {
                std::swprintf(wbuf, 64, L"R%04u_*_", i);
                pat = wbuf;
                pat.push_back(static_cast<wchar_t>(0x00E9));
                pat.append(L"_outer_end");
            }
            else
            {
                std::swprintf(wbuf, 64, L"R%04u_branch_*_inner_end", i);
                pat = wbuf;
            }

            PatternContext ctx = {1000U + i};
            if (engine.AddPattern(pat, ReentrantEngine::WildcardScope::Default, ctx) != ReentrantEngine::Status::Success)
            {
                compiled = false;
                break;
            }
        }

        compiled = compiled &&
                   (engine.Compile() == ReentrantEngine::Status::Success) &&
                   (engine.GetStateWordCount() > 64U) &&
                   (engine.GetScratchWordsRequired() > 0);

        auto InvokeInner = [](const void*         engineVoid,
                              WildcardNfaScratch* activeScratch,
                              bool&               outGuardsHeld) noexcept -> bool
        {
            const auto*    nfa       = static_cast<const ReentrantEngine*>(engineVoid);
            std::wstring   innerText = L"r0007_branch_recursive_payload_inner_end";
            PatternContext innerOut  = {0};

            if (activeScratch != nullptr)
            {
                // Reserve() and Release() MUST be blocked while m_inUse == true
                size_t capBefore      = activeScratch->CapacityWords();
                bool   reserveBlocked = !activeScratch->Reserve(capBefore + 1024U);
                activeScratch->Release();
                bool   releaseBlocked = (activeScratch->CapacityWords() == capBefore && capBefore > 0);
                outGuardsHeld         = reserveBlocked && releaseBlocked;

                // Recursive call reusing the SAME active WildcardNfaScratch must fall back to ScratchPool
                return nfa->MatchFirst(innerText, &innerOut, *activeScratch) && (innerOut.patternId == 1007U);
            }

            outGuardsHeld = true;
            return nfa->MatchFirst(innerText, &innerOut) && (innerOut.patternId == 1007U);
        };

        std::wstring outerText = L"r0123_prefix_";
        outerText.push_back(static_cast<wchar_t>(0x00E9));
        outerText.append(L"_outer_end");

        // Sub-test 2: Recursive re-entrancy on Layer 1 internal ScratchPool
        policyState.enginePtr    = &engine;
        policyState.scratchPtr   = nullptr;
        policyState.invokeFn     = InvokeInner;
        policyState.reentryCount = 0;
        policyState.innerMatched = false;
        policyState.guardsHeld   = false;

        PatternContext outerOut      = {0};
        bool           okPoolReentry = compiled &&
                                       engine.MatchFirst(outerText, &outerOut) &&
                                       (outerOut.patternId == 1123U) &&
                                       (policyState.reentryCount > 0) &&
                                       policyState.innerMatched;
        ReportTestResult(okPoolReentry, "ScratchPool Same-Thread Recursive Re-Entrancy", passedCount, failedCount);

        // Sub-test 3: Recursive re-entrancy reusing the SAME active WildcardNfaScratch
        WildcardNfaScratch sharedScratch;
        bool               okScratchReserved = compiled && sharedScratch.Reserve(engine.GetScratchWordsRequired());

        policyState.scratchPtr   = &sharedScratch;
        policyState.reentryCount = 0;
        policyState.innerMatched = false;
        policyState.guardsHeld   = false;
        outerOut.patternId       = 0;

        bool okScratchReentry = okScratchReserved &&
                                engine.MatchFirst(outerText, &outerOut, sharedScratch) &&
                                (outerOut.patternId == 1123U) &&
                                (policyState.reentryCount > 0) &&
                                policyState.innerMatched &&
                                policyState.guardsHeld;
        ReportTestResult(okScratchReentry, "WildcardNfaScratch Same-Thread Recursive Re-Entrancy & m_inUse Guards", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Deterministic differential fuzz oracle comparing WildcardNfa (MatchFirst & MatchAll)
// against an independent O(P*T) DP reference wildcard matcher across random multi-
// pattern sets mixing '*', '?', '|*', '|?', '||', empty patterns, leading '*'/'?',
// Default/PathSegment scopes, long (>= 64B) spans, and multi-byte UTF-8 code points.
// -------------------------------------------------------------------------------------
inline void RunDifferentialFuzzOracleTests(uint32_t& passedCount,
                                           uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    auto nextRand = [](uint64_t& state) noexcept -> uint64_t
    {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };

    // Independent DP reference wildcard matcher operating on decoded, normalized code points
    auto refMatchCp = [](const std::vector<uint32_t>& patCp,
                         const std::vector<uint32_t>& textCp,
                         bool                         isPathSeg,
                         uint32_t                     sepCode) -> bool
    {
        struct Tok
        {
            uint8_t  op;  // 0 = Literal, 1 = Any, 2 = Star
            uint32_t lit;
        };

        std::vector<Tok> toks;
        toks.reserve(patCp.size());

        for (size_t c = 0; c < patCp.size(); ++c)
        {
            uint32_t ch      = patCp[c];
            bool     escaped = false;

            if (ch == static_cast<uint32_t>('|') && c + 1 < patCp.size())
            {
                uint32_t nxt = patCp[c + 1];
                if (nxt == '*' || nxt == '?' || nxt == '|')
                {
                    ++c;
                    ch      = nxt;
                    escaped = true;
                }
            }

            if (!escaped && ch == '*')
            {
                toks.push_back({ 2U, 0U });
            }
            else if (!escaped && ch == '?')
            {
                toks.push_back({ 1U, 0U });
            }
            else
            {
                toks.push_back({ 0U, ch });
            }
        }

        const size_t         tLen = textCp.size();
        std::vector<uint8_t> dp(tLen + 1U, 0U);
        std::vector<uint8_t> nxt(tLen + 1U, 0U);
        dp[0] = 1U;

        for (const Tok& tok : toks)
        {
            std::memset(nxt.data(), 0, nxt.size());

            if (tok.op == 2U)
            {
                for (size_t t = 0; t <= tLen; ++t)
                {
                    if (dp[t] != 0U)
                    {
                        nxt[t] = 1U;
                    }
                    else if (t > 0 && nxt[t - 1] != 0U && (!isPathSeg || textCp[t - 1] != sepCode))
                    {
                        nxt[t] = 1U;
                    }
                }
            }
            else if (tok.op == 1U)
            {
                for (size_t t = 1; t <= tLen; ++t)
                {
                    if (dp[t - 1] != 0U && (!isPathSeg || textCp[t - 1] != sepCode))
                    {
                        nxt[t] = 1U;
                    }
                }
            }
            else
            {
                for (size_t t = 1; t <= tLen; ++t)
                {
                    if (dp[t - 1] != 0U && textCp[t - 1] == tok.lit)
                    {
                        nxt[t] = 1U;
                    }
                }
            }

            dp.swap(nxt);
        }

        return dp[tLen] != 0U;
    };

    // 1. ASCII Case-Insensitive & Case-Sensitive Differential Fuzz (150 random engines x 20 probes)
    {
        uint64_t       rng    = 0x9E3779B97F4A7C15ULL;
        constexpr char sep    = PATH_SEP_CHAR;
        bool           okAsc  = true;

        auto makeAsciiAlphabet = [&](uint64_t r, bool allowWildcards) -> char
        {
            if (allowWildcards)
            {
                static const char kPatChars[] = { 'a', 'b', 'c', 'A', 'B', sep, '*', '?', '|', 'a', 'b', '*' };
                return kPatChars[r % sizeof(kPatChars)];
            }

            static const char kTxtChars[] = { 'a', 'b', 'c', 'A', 'B', sep, '*', '?', '|', 'z' };
            return kTxtChars[r % sizeof(kTxtChars)];
        };

        auto toCp = [](const std::string& s, bool foldAscii) -> std::vector<uint32_t>
        {
            std::vector<uint32_t> out;
            out.reserve(s.size());
            for (char ch : s)
            {
                uint32_t c = static_cast<uint8_t>(ch);
                if (foldAscii && c >= 'a' && c <= 'z')
                {
                    c -= 32U;
                }

                out.push_back(c);
            }

            return out;
        };

        for (uint32_t trial = 0; trial < 150U && okAsc; ++trial)
        {
            const bool     caseFold = (trial & 1U) != 0U;
            const SimdMode mode     = ((trial & 2U) != 0U) ? SimdMode::Scalar : g_testConfig.simdMode;
            const uint32_t patCount = 1U + static_cast<uint32_t>(nextRand(rng) % 10U);

            std::vector<std::string> patterns(patCount);
            std::vector<bool>        isPathSeg(patCount, false);

            for (uint32_t p = 0; p < patCount; ++p)
            {
                size_t len = static_cast<size_t>(nextRand(rng) % 18U);
                // Periodically inject long literal runs (>= 12 chars) to exercise Radix compression
                if ((nextRand(rng) % 5U) == 0U)
                {
                    len += 10U;
                }

                patterns[p].reserve(len);
                for (size_t k = 0; k < len; ++k)
                {
                    patterns[p].push_back(makeAsciiAlphabet(nextRand(rng), true));
                }

                isPathSeg[p] = ((nextRand(rng) & 3U) == 0U);
            }

            auto verifyEngine = [&](auto& engine, bool fold) -> bool
            {
                using EngT = std::decay_t<decltype(engine)>;

                for (uint32_t p = 0; p < patCount; ++p)
                {
                    PatternContext ctx = { p + 1U };
                    auto           sc  = isPathSeg[p] ? EngT::WildcardScope::PathSegment : EngT::WildcardScope::Default;
                    if (engine.AddPattern(patterns[p], sc, ctx) != EngT::Status::Success)
                    {
                        return false;
                    }
                }

                if (engine.Compile() != EngT::Status::Success)
                {
                    return false;
                }

                std::vector<std::vector<uint32_t>> patCps(patCount);
                for (uint32_t p = 0; p < patCount; ++p)
                {
                    patCps[p] = toCp(patterns[p], fold);
                }

                for (uint32_t q = 0; q < 20U; ++q)
                {
                    // Mix short (< 20B) and long (>= 70B) inputs to exercise both SWAR and SIMD paths
                    size_t      tLen = (q < 16U) ? static_cast<size_t>(nextRand(rng) % 24U)
                                                 : (70U + static_cast<size_t>(nextRand(rng) % 40U));
                    std::string text;
                    text.reserve(tLen);
                    for (size_t k = 0; k < tLen; ++k)
                    {
                        text.push_back(makeAsciiAlphabet(nextRand(rng), false));
                    }

                    std::vector<uint32_t> textCp       = toCp(text, fold);
                    uint32_t              expectedMask = 0U;
                    uint32_t              expectedCnt  = 0U;

                    for (uint32_t p = 0; p < patCount; ++p)
                    {
                        if (refMatchCp(patCps[p], textCp, isPathSeg[p], static_cast<uint8_t>(sep)))
                        {
                            expectedMask |= (1U << p);
                            expectedCnt++;
                        }
                    }

                    PatternContext firstOut   = {0};
                    PatternContext allOut[16] = {};
                    uint32_t       actualCnt  = 0U;

                    bool mFirst = engine.MatchFirst(text, &firstOut);
                    bool mAll   = engine.MatchAll(text, allOut, 16U, &actualCnt);

                    if (mFirst != (expectedMask != 0U) || mAll != (expectedMask != 0U) || actualCnt != expectedCnt)
                    {
                        return false;
                    }

                    if (mFirst && (firstOut.patternId == 0U || firstOut.patternId > patCount ||
                                   ((expectedMask >> (firstOut.patternId - 1U)) & 1U) == 0U))
                    {
                        return false;
                    }

                    uint32_t actualMask = 0U;
                    for (uint32_t i = 0; i < actualCnt; ++i)
                    {
                        if (allOut[i].patternId == 0U || allOut[i].patternId > patCount)
                        {
                            return false;
                        }

                        actualMask |= (1U << (allOut[i].patternId - 1U));
                    }

                    if (actualMask != expectedMask)
                    {
                        return false;
                    }
                }

                return true;
            };

            if (caseFold)
            {
                AsciiWildcardNfaA<PatternContext> eng(AsciiWildcardNfaA<PatternContext>::PathSeparatorMode::Native, mode);
                okAsc = verifyEngine(eng, true);
            }
            else
            {
                WildcardNfaA<PatternContext> eng(WildcardNfaA<PatternContext>::PathSeparatorMode::Native, mode);
                okAsc = verifyEngine(eng, false);
            }
        }

        ReportTestResult(okAsc, "Differential Fuzz Oracle: 150 Random ASCII (CS/CI) Multi-Pattern Engines", passedCount, failedCount);
    }

    // 2. Multi-Byte UTF-8 Differential Fuzz (1B ASCII + 2B Latin-1 + 3B CJK + 4B Emoji)
    {
        using Utf8Eng = Utf8CaseInsensitiveWildcardNfa<PatternContext>;
        uint64_t       rng    = 0xD1B54A32D192ED03ULL;
        constexpr char sep    = PATH_SEP_CHAR;
        bool           okUtf8 = true;

        static const char* kUtf8Tokens[] =
        {
            "a", "A", "s", "S", "*", "?", "|",
            "\xC3\xA9",         // 2B U+00E9
            "\xC3\x89",         // 2B U+00C9
            "\xE4\xB8\xAD",     // 3B U+4E2D
            "\xF0\x9F\x98\x80", // 4B U+1F600
            nullptr
        };

        auto appendTok = [&](std::string& dst, uint64_t r, bool allowWild)
        {
            size_t idx = static_cast<size_t>(r % 12U);
            if (!allowWild && (idx == 4U || idx == 5U || idx == 6U))
            {
                idx = 0U;
            }

            if (idx == 11U)
            {
                dst.push_back(sep);
            }
            else
            {
                dst.append(kUtf8Tokens[idx]);
            }
        };

        auto decodeFoldUtf8 = [](const std::string& s) -> std::vector<uint32_t>
        {
            NfaUtf8CaseFoldPolicy<char> policy;
            std::vector<uint32_t>       out;
            size_t                      pos = 0;

            while (pos < s.size())
            {
                uint8_t lead = static_cast<uint8_t>(s[pos]);
                if (lead < 0x80U)
                {
                    out.push_back(policy(static_cast<uint32_t>(lead)));
                    pos += 1U;
                }
                else
                {
                    auto dec = WildcardNfaDetail::DecodeUtf8NonAscii(s.data(), s.size(), pos);
                    pos += dec.units;
                    out.push_back((dec.cp <= 0x10FFFFU) ? policy(dec.cp) : dec.cp);
                }
            }

            return out;
        };

        for (uint32_t trial = 0; trial < 80U && okUtf8; ++trial)
        {
            const uint32_t           patCount = 1U + static_cast<uint32_t>(nextRand(rng) % 8U);
            std::vector<std::string> patterns(patCount);
            std::vector<bool>        isPathSeg(patCount, false);
            Utf8Eng                  eng(Utf8Eng::PathSeparatorMode::Native, g_testConfig.simdMode);

            for (uint32_t p = 0; p < patCount; ++p)
            {
                size_t tokCount = static_cast<size_t>(nextRand(rng) % 10U);
                for (size_t k = 0; k < tokCount; ++k)
                {
                    appendTok(patterns[p], nextRand(rng), true);
                }

                isPathSeg[p]       = ((nextRand(rng) & 3U) == 0U);
                PatternContext ctx = { p + 1U };
                auto           sc  = isPathSeg[p] ? Utf8Eng::WildcardScope::PathSegment : Utf8Eng::WildcardScope::Default;
                if (eng.AddPattern(patterns[p], sc, ctx) != Utf8Eng::Status::Success)
                {
                    okUtf8 = false;
                    break;
                }
            }

            if (!okUtf8 || eng.Compile() != Utf8Eng::Status::Success)
            {
                okUtf8 = false;
                break;
            }

            std::vector<std::vector<uint32_t>> patCps(patCount);
            for (uint32_t p = 0; p < patCount; ++p)
            {
                patCps[p] = decodeFoldUtf8(patterns[p]);
            }

            for (uint32_t q = 0; q < 15U && okUtf8; ++q)
            {
                size_t      tokCount = (q < 12U) ? static_cast<size_t>(nextRand(rng) % 12U)
                                                 : (35U + static_cast<size_t>(nextRand(rng) % 25U));
                std::string text;
                for (size_t k = 0; k < tokCount; ++k)
                {
                    appendTok(text, nextRand(rng), false);
                }

                std::vector<uint32_t> textCp       = decodeFoldUtf8(text);
                uint32_t              expectedMask = 0U;
                uint32_t              expectedCnt  = 0U;

                for (uint32_t p = 0; p < patCount; ++p)
                {
                    if (refMatchCp(patCps[p], textCp, isPathSeg[p], static_cast<uint8_t>(sep)))
                    {
                        expectedMask |= (1U << p);
                        expectedCnt++;
                    }
                }

                PatternContext firstOut   = {0};
                PatternContext allOut[16] = {};
                uint32_t       actualCnt  = 0U;

                bool mFirst = eng.MatchFirst(text, &firstOut);
                bool mAll   = eng.MatchAll(text, allOut, 16U, &actualCnt);

                if (mFirst != (expectedMask != 0U) || mAll != (expectedMask != 0U) || actualCnt != expectedCnt)
                {
                    okUtf8 = false;
                    break;
                }

                uint32_t actualMask = 0U;
                for (uint32_t i = 0; i < actualCnt; ++i)
                {
                    actualMask |= (1U << (allOut[i].patternId - 1U));
                }

                if (actualMask != expectedMask)
                {
                    okUtf8 = false;
                    break;
                }
            }
        }

        ReportTestResult(okUtf8, "Differential Fuzz Oracle: 80 Random Multi-Byte UTF-8 CI Multi-Pattern Engines", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates SIMD/SWAR boundary invariants for UTF-16 surrogate pairs & multi-byte UTF-8:
//   1. UTF-16 surrogate pairs straddling offsets (3,4), (7,8), (15,16), (31,32), (63,64)
//      across CS, AsciiCI, and UnicodeCI (exercises low-surrogate offset-- rewind guards)
//   2. Long (>= 64-unit) UTF-16 lone-surrogate & supplementary-plane exits
//   3. Exact UTF-8 multi-byte root '*' skippers (Case 0 2B/3B/4B + decoys, Case 1A,
//      Case 2 dual lead-byte broadcast) & malformed UTF-8 exits on >= 64B spans
//   4. UTF-8 CI StopOnNonAscii precision (NextChar char-2 'S', NextLut 'S', and
//      non-{'I','S','K'} multi-exit skipping past straddling multi-byte UTF-8)
// -------------------------------------------------------------------------------------
inline void RunUtf16AndUtf8SimdBoundaryTests(uint32_t& passedCount,
                                             uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    const SimdMode modes[] = { SimdMode::Scalar, SimdMode::Sse41, SimdMode::Avx2, SimdMode::Avx512, SimdMode::Neon };

    // 1. UTF-16 surrogate pairs straddling every SIMD/SWAR boundary across CS, AsciiCI, and UnicodeCI
    {
        bool             ok        = true;
        const size_t     offsets[] = { 3U, 7U, 15U, 31U, 63U };
        const char16_t   hiSurr    = static_cast<char16_t>(0xD83DU); // U+1F600 high
        const char16_t   loSurr    = static_cast<char16_t>(0xDE00U); // U+1F600 low
        std::u16string   loneLoPat = { u'*', loSurr };
        std::u16string   loneHiPat = { u'*', hiSurr };
        std::u16string   emojiPat  = { u'*', hiSurr, loSurr };
        std::u16string   aEmojiPat = { u'*', u'a', hiSurr, loSurr };

        for (SimdMode mode : modes)
        {
            if (!WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                continue;
            }

            using U16CS  = WildcardNfaU16<PatternContext>;
            using U16Asc = WildcardNfa<PatternContext, char16_t, NfaAsciiCaseFoldPolicy<char16_t>>;
            using U16CI  = CaseInsensitiveWildcardNfaU16<PatternContext>;

            PatternContext out = {0};

            // Lone low/high surrogate patterns must NEVER match a valid straddling surrogate pair
            U16CS loneEng(U16CS::PathSeparatorMode::Native, mode);
            U16CS emojiEng(U16CS::PathSeparatorMode::Native, mode);
            U16CI lutEng(U16CI::PathSeparatorMode::Native, mode);
            U16Asc ascEng(U16Asc::PathSeparatorMode::Native, mode);

            ok = ok &&
                 AddDefaultPatternsAndCompile(loneEng,  { loneLoPat, loneHiPat }) &&
                 AddDefaultPatternsAndCompile(emojiEng, { emojiPat, aEmojiPat }) &&
                 AddDefaultPatternsAndCompile(lutEng,   { u"*alpha", u"*beta", u"*gamma", u"*omega_end" }) &&
                 AddDefaultPatternsAndCompile(ascEng,   { u"*target_end" });

            for (size_t off : offsets)
            {
                // Valid surrogate pair at [off, off+1]
                std::u16string pairAtBoundary(off, u'z');
                pairAtBoundary.push_back(hiSurr);
                pairAtBoundary.push_back(loSurr);

                // Must NOT split valid pair to match lone low/high surrogate
                ok = ok &&
                     !loneEng.MatchFirst(pairAtBoundary, &out) &&
                     emojiEng.MatchFirst(pairAtBoundary, &out) && (out.patternId == 1);

                // Unpaired lone low surrogate at [off] MUST match loneLoPat
                std::u16string trueLoneLo(off, u'z');
                trueLoneLo.push_back(loSurr);
                ok = ok && loneEng.MatchFirst(trueLoneLo, &out) && (out.patternId == 1);

                // Straddling pair followed by AsciiSetLut & AsciiCI target
                std::u16string withOmega = pairAtBoundary + u"OMEGA_END";
                std::u16string withTarg  = pairAtBoundary + u"TARGET_END";
                ok = ok &&
                     lutEng.MatchFirst(withOmega, &out) && (out.patternId == 4) &&
                     ascEng.MatchFirst(withTarg,  &out) && (out.patternId == 1);
            }
        }

        ReportTestResult(ok, "UTF-16 SIMD/SWAR Boundaries: Straddling Surrogate Pairs & Lone-Surrogate Exits", passedCount, failedCount);
    }

    // 2. Exact UTF-8 multi-byte root '*' skippers (Case 0/1A/2) & malformed exits on >= 64B spans
    {
        bool ok = true;

        // Dense 4-byte decoy sharing (b0, b1) = (F0, 9F) with U+1F600 (F0 9F 98 80)
        std::string emojiDecoys;
        for (int i = 0; i < 25; ++i)
        {
            emojiDecoys.append("\xF0\x9F\x98\x81"); // U+1F601 (100 bytes)
        }

        for (SimdMode mode : modes)
        {
            if (!WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                continue;
            }

            using Utf8CS = Utf8WildcardNfa<PatternContext>;
            PatternContext out = {0};

            // Case 0: 2-byte (*U+00E9), 3-byte (*U+6771 U+4EAC), 4-byte (*U+1F600)
            Utf8CS e2(Utf8CS::PathSeparatorMode::Native, mode);
            Utf8CS e3(Utf8CS::PathSeparatorMode::Native, mode);
            Utf8CS e4(Utf8CS::PathSeparatorMode::Native, mode);

            // Case 1A: ASCII + non-ASCII lead (*a + U+00E9)
            Utf8CS e1a(Utf8CS::PathSeparatorMode::Native, mode);

            // Case 2: Dual non-ASCII lead-byte broadcast (*U+00E9, *U+4E2D)
            Utf8CS e2dual(Utf8CS::PathSeparatorMode::Native, mode);

            // Malformed UTF-8 exits on >= 64B inputs
            Utf8CS eBad(Utf8CS::PathSeparatorMode::Native, mode);

            ok = ok &&
                 AddDefaultPatternsAndCompile(e2,     { "*\xC3\xA9" }) &&
                 AddDefaultPatternsAndCompile(e3,     { "*\xE6\x9D\xB1\xE4\xBA\xAC" }) &&
                 AddDefaultPatternsAndCompile(e4,     { "*\xF0\x9F\x98\x80" }) &&
                 AddDefaultPatternsAndCompile(e1a,    { "*a\xC3\xA9" }) &&
                 AddDefaultPatternsAndCompile(e2dual, { "*\xC3\xA9", "*\xE4\xB8\xAD" }) &&
                 AddDefaultPatternsAndCompile(eBad,   { "*\xFF", "*foo*\xFE" });

            ok = ok &&
                 e2.MatchFirst(std::string(70, 'x') + "\xC3\x89\xC3\xA9", &out) && (out.patternId == 1) &&
                 !e2.MatchFirst(std::string(70, 'x') + "\xC3\x89", &out) &&
                 e3.MatchFirst(std::string(70, 'x') + "\xE6\x9D\xB1\xE4\xBA\xAC", &out) && (out.patternId == 1) &&
                 e4.MatchFirst(emojiDecoys + "\xF0\x9F\x98\x80", &out) && (out.patternId == 1) &&
                 !e4.MatchFirst(emojiDecoys, &out) &&
                 e1a.MatchFirst(std::string(70, 'x') + "aa\xC3\xA9", &out) && (out.patternId == 1) &&
                 !e1a.MatchFirst(std::string(70, 'x') + "a\xC3\x89", &out) &&
                 e2dual.MatchFirst(std::string(70, 'x') + "\xE4\xB8\xAD", &out) && (out.patternId == 2) &&
                 !e2dual.MatchFirst(std::string(70, 'x') + "\xE4\xB8\xAA", &out) &&
                 eBad.MatchFirst(std::string(70, 'x') + "\xFF", &out) && (out.patternId == 1) &&
                 eBad.MatchFirst(std::string(40, 'x') + "foo" + std::string(70, 'y') + "\xFE", &out) && (out.patternId == 2) &&
                 !eBad.MatchFirst(std::string(70, 'x') + "\xEF\xBF\xBD", &out);
        }

        ReportTestResult(ok, "UTF-8 [CS] SIMD Skippers: Multi-Byte Case 0/1A/2, 4B Decoys & Malformed Exits", passedCount, failedCount);
    }

    // 3. UTF-8 CI StopOnNonAscii precision (NextChar 2nd-char 'S', NextLut 'S', non-ISK straddling skip)
    {
        struct DeterministicLongSFunctor
        {
            inline uint32_t operator()(uint32_t cp) const noexcept
            {
                if (cp >= 'a' && cp <= 'z') return cp - 32U;
                if (cp == 0x017FU)          return static_cast<uint32_t>('S');
                return cp;
            }
        };

        using LongSPol = NfaCustomCasePolicy<char, DeterministicLongSFunctor, true, true>;
        using LongSEng = WildcardNfa<PatternContext, char, LongSPol>;
        using Utf8CI   = Utf8CaseInsensitiveWildcardNfa<PatternContext>;

        bool ok = true;

        // Build multi-byte non-ASCII buffer where 3-byte U+4E2D straddles bytes 31/32 and 63/64
        std::string straddlingCjk = "x";
        for (int i = 0; i < 30; ++i)
        {
            straddlingCjk.append("\xE4\xB8\xAD"); // 1 + 90 = 91 bytes
        }

        for (SimdMode mode : modes)
        {
            if (!WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                continue;
            }

            PatternContext out = {0};

            // NextChar where 2nd char is 'S': 'a' sits at offset 31 (STEP - 1), Long-S (C5 BF) at 32
            LongSEng digEng(LongSEng::PathSeparatorMode::Native, mode);
            // NextLut where exit1 is 'S' (*sa, *sb) tested in SIMD (>= 64B) and SWAR tail (< 64B)
            LongSEng nextLutEng(LongSEng::PathSeparatorMode::Native, mode);
            // Built-in UTF-8 CI with non-{'I','S','K'} exits scanning past straddling multi-byte UTF-8
            Utf8CI nonIskEng(Utf8CI::PathSeparatorMode::Native, mode);

            ok = ok &&
                 AddDefaultPatternsAndCompile(digEng,     { "*as_end" }) &&
                 AddDefaultPatternsAndCompile(nextLutEng, { "*sa_end", "*sb_end" }) &&
                 AddDefaultPatternsAndCompile(nonIskEng,  { "*alpha_end", "*beta_end", "*gamma_end" }) &&
                 digEng.MatchFirst(std::string(31, 'x') + "a\xC5\xBF_END", &out) && (out.patternId == 1) &&
                 digEng.MatchFirst(std::string(63, 'x') + "a\xC5\xBF_END", &out) && (out.patternId == 1) &&
                 nextLutEng.MatchFirst(std::string(70, 'x') + "s\xC5\xBF" "a_END", &out) && (out.patternId == 1) &&
                 nextLutEng.MatchFirst("xxxs\xC5\xBF" "b_END", &out) && (out.patternId == 2) &&
                 nonIskEng.MatchFirst(straddlingCjk + "GAMMA_END", &out) && (out.patternId == 3) &&
                 !nonIskEng.MatchFirst(straddlingCjk + "DELTA_END", &out);
        }

        ReportTestResult(ok, "UTF-8 [CI] StopOnNonAscii Precision: Digraph Char-2, NextLut & Straddling CJK", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates C++20 type-trait & API contract edge cases:
//   1. Over-aligned TContext (alignas(64)) exercising std::align_val_t AllocateBuffer/FreeBuffer
//   2. Non-default-constructible trivially copyable TContext
//   3. Move-only (non-copyable) TPolicy on mixed anchored + leading-'*' sets
//   4. Post-Compile AddPattern invalidation, nullptr/0 vs nullptr/N, invalid WildcardScope,
//      MatchAll null-output combinations, and unsupported SimdMode clamping
// -------------------------------------------------------------------------------------
inline void RunApiLifecycleAndTypeTraitTests(uint32_t& passedCount,
                                             uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }
    
    // 1. Over-aligned TContext (alignas(64)) in Path B
    {
        struct alignas(64) AlignedContext
        {
            uint64_t id;
            uint64_t tag;
        };

        using AlignedEng = AsciiWildcardNfaA<AlignedContext>;
        AlignedEng     eng(AlignedEng::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool           ok = true;
        char           pat[64];

        for (uint32_t i = 0; i < 600U; ++i)
        {
            std::snprintf(pat, sizeof(pat), "A%04u_branch_*_end_%04u", i, i);
            AlignedContext ctx{ i + 1ULL, 0xABCD0000ULL + i };
            if (eng.AddPattern(pat, AlignedEng::WildcardScope::Default, ctx) != AlignedEng::Status::Success)
            {
                ok = false;
                break;
            }
        }

        AlignedContext out{ 0ULL, 0ULL };
        ok = ok &&
             (eng.Compile() == AlignedEng::Status::Success) &&
             (eng.GetStateWordCount() > 64U) &&
             eng.MatchFirst("a0250_branch_mid_end_0250", &out) &&
             (out.id == 251ULL) && (out.tag == 0xABCD0000ULL + 250ULL);

        ReportTestResult(ok, "Type Traits: Over-Aligned TContext (alignas(64)) In Path B", passedCount, failedCount);
    }

    // 2. Non-default-constructible TContext & move-only TPolicy on mixed anchored + leading-'*' sets
    {
        struct NonDefaultContext
        {
            uint32_t id;
            NonDefaultContext() = delete;
            explicit NonDefaultContext(uint32_t v) noexcept : id(v) {}
        };

        struct MoveOnlyFoldFunctor
        {
            int state = 1; // Non-empty stateful move-only functor
            MoveOnlyFoldFunctor() noexcept = default;
            MoveOnlyFoldFunctor(const MoveOnlyFoldFunctor&)            = delete;
            MoveOnlyFoldFunctor& operator=(const MoveOnlyFoldFunctor&) = delete;
            MoveOnlyFoldFunctor(MoveOnlyFoldFunctor&&) noexcept        = default;
            MoveOnlyFoldFunctor& operator=(MoveOnlyFoldFunctor&&) noexcept = default;

            inline char operator()(char ch) const noexcept
            {
                return (ch >= 'a' && ch <= 'z') ? static_cast<char>(ch - 32) : ch;
            }
        };

        using MoveOnlyPolicy = NfaCustomCasePolicy<char, MoveOnlyFoldFunctor, false, true>;
        using CustomEng      = WildcardNfa<NonDefaultContext, char, MoveOnlyPolicy>;

        CustomEng         eng(MoveOnlyPolicy(MoveOnlyFoldFunctor{}),
                              CustomEng::PathSeparatorMode::Native,
                              g_testConfig.simdMode);
        NonDefaultContext c1(10U), c2(20U), out(0U);

        // Mixed anchored + leading-'*' exercises the non-partitioned Compile() fallback when !is_nothrow_copy_constructible
        bool ok = (eng.AddPattern("exact_0123456789", CustomEng::WildcardScope::Default, c1) == CustomEng::Status::Success) &&
                  (eng.AddPattern("*tail_end",        CustomEng::WildcardScope::Default, c2) == CustomEng::Status::Success) &&
                  (eng.Compile() == CustomEng::Status::Success) &&
                  eng.MatchFirst("EXACT_0123456789", &out) && (out.id == 10U) &&
                  eng.MatchFirst(std::string(70, 'q') + "TAIL_END", &out) && (out.id == 20U) &&
                  !eng.MatchFirst("no_match", &out);

        ReportTestResult(ok, "Type Traits: Non-Default-Constructible TContext & Move-Only TPolicy", passedCount, failedCount);
    }

    // 3. API lifecycle, post-Compile invalidation, nullptr/invalid params, MatchAll null combos & SIMD clamping
    {
        using Eng = AsciiWildcardNfaA<PatternContext>;
        Eng            eng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext c1 = {1}, c2 = {2}, c3 = {3}, out = {0};

        // Invalid scope & nullptr/N rejection, plus nullptr/0 accepted as empty pattern ""
        bool ok = (eng.AddPattern("abc", static_cast<Eng::WildcardScope>(99), c1) == Eng::Status::InvalidParameter) &&
                  (eng.AddPattern(nullptr, 5U, Eng::WildcardScope::Default, c1) == Eng::Status::InvalidParameter) &&
                  (eng.AddPattern(nullptr, 0U, Eng::WildcardScope::Default, c1) == Eng::Status::Success) &&
                  (eng.AddPattern("alpha*",    Eng::WildcardScope::Default, c2) == Eng::Status::Success) &&
                  (eng.Compile() == Eng::Status::Success) &&
                  eng.MatchFirst(nullptr, 0U, &out) && (out.patternId == 1) &&
                  eng.MatchFirst("alpha_1", &out) && (out.patternId == 2);

        // Post-Compile AddPattern MUST immediately invalidate compiled tables until re-Compile()
        uint32_t cnt = 99U;
        ok = ok &&
             (eng.AddPattern("*beta", Eng::WildcardScope::Default, c3) == Eng::Status::Success) &&
             (eng.GetStateCount() == 0U) &&
             !eng.MatchFirst("alpha_1", &out) &&
             (eng.Compile() == Eng::Status::Success) &&
             eng.MatchFirst("xxbeta", &out) && (out.patternId == 3) &&
             // nullptr with non-zero length must safely fail and zero *outMatchCount
             !eng.MatchFirst(nullptr, 5U, &out) &&
             !eng.MatchAll(nullptr, 5U, &out, 1U, &cnt) && (cnt == 0U) &&
             // MatchAll null-output combinations on ExecuteVmDispatchExtended (partitioned engine)
             eng.MatchAll("alpha_beta", nullptr, 4U, &cnt) && (cnt == 2U) &&
             eng.MatchAll("alpha_beta", &out, 1U, nullptr) &&
             eng.MatchAll("alpha_beta", nullptr, 0U, nullptr);

        // Unsupported explicit SimdMode clamping (Neon on x64, Avx512 on ARM64)
        SimdMode unsupportedMode = WildcardNfaDetail::IsSimdModeSupported(SimdMode::Neon)
            ? SimdMode::Avx512
            : SimdMode::Neon;
        Eng clampedEng(unsupportedMode);
        ok = ok &&
             (clampedEng.GetActiveSimdMode() == WildcardNfaDetail::DetectBestSimdMode()) &&
             AddDefaultPatternsAndCompile(clampedEng, { "*clamped_ok" }) &&
             clampedEng.MatchFirst(std::string(70, 'x') + "CLAMPED_OK", &out) && (out.patternId == 1);

        ReportTestResult(ok, "API Lifecycle: Post-Compile Invalidation, Null/Invalid Args & SimdMode Clamping", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates structural & VM transition boundaries:
//   1. Exact Path A-16 / A-64 / B tier transitions (1,024 vs 1,025 and 4,096 vs 4,097 states)
//   2. Leading-'?' stripping caps (k == 63 vs 64, distinctStarts == 8 vs 9) & post-strip root prefix
//   3. Dynamic Word-0 steady-state SwarFilter (co-active '?' + 4B UTF-8 emoji) & Absorbing mode
//   4. Exponential-backtracking-killer (ReDoS immunity)
// -------------------------------------------------------------------------------------
inline void RunTierAndDynamicSkipBoundaryTests(uint32_t& passedCount,
                                               uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    // 1. Exact Path A-16 (1,024) vs Path A-64 (1,025) and Path A-64 (4,096) vs Path B (4,097) parity
    {
        using Eng = AsciiWildcardNfaA<PatternContext>;

        auto buildExact = [](Eng& eng, uint32_t totalStates, std::string& outPad) -> bool
        {
            outPad = BuildPadPattern("b", totalStates - 26U - 1U, 'p');
            return AddTaggedPatternsAndCompile(eng,
                                               {
                                                   { 10U, "b_hit_target" },
                                                   { 20U, "b_hit_*" },
                                                   { 30U, "b*hit_target" },
                                                   { 40U, outPad }
                                               });
        };

        Eng         a16Max(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng         a64Min(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng         a64Max(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng         pathBMin(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string pad1, pad2, pad3, pad4;

        bool ok = buildExact(a16Max,   1024U, pad1) && a16Max.GetStateWordCount()   == 16U && a16Max.GetScratchWordsRequired()   == 0U &&
                  buildExact(a64Min,   1025U, pad2) && a64Min.GetStateWordCount()   == 17U && a64Min.GetScratchWordsRequired()   == 0U &&
                  buildExact(a64Max,   4096U, pad3) && a64Max.GetStateWordCount()   == 64U && a64Max.GetScratchWordsRequired()   == 0U &&
                  buildExact(pathBMin, 4097U, pad4) && pathBMin.GetStateWordCount() == 65U && pathBMin.GetScratchWordsRequired() == 134U;

        PatternContext out = {0};
        ok = ok &&
             a16Max.MatchFirst(pad1, &out)   && (out.patternId == 40) &&
             a64Min.MatchFirst(pad2, &out)   && (out.patternId == 40) &&
             a64Max.MatchFirst(pad3, &out)   && (out.patternId == 40) &&
             pathBMin.MatchFirst(pad4, &out) && (out.patternId == 40) &&
             pathBMin.MatchFirst("bxxxHIT_TARGET", &out) && (out.patternId == 30);

        pad4.back() = 'z';
        ok = ok && !pathBMin.MatchFirst(pad4, &out);

        ReportTestResult(ok, "Tier Boundaries: Path A-16 (1024) / Path A-64 (1025..4096) / Path B (4097)", passedCount, failedCount);
    }

    // 2. Leading-'?' hard caps (k == 63 vs 64, distinctStarts == 8 vs 9) & post-strip root prefix
    {
        using Eng = AsciiWildcardNfaA<PatternContext>;
        PatternContext out = {0};

        // k == 63 (exercises 1ULL << 63) vs k == 64 (in-Trie fallback)
        Eng         cap63(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng         cap64(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string p63 = std::string(63U, '?') + "end_63";
        std::string p64 = std::string(64U, '?') + "end_64";

        bool ok = AddDefaultPatternsAndCompile(cap63, { p63 }) &&
                  cap63.MatchFirst(std::string(63U, 'x') + "END_63", &out) && (out.patternId == 1) &&
                  !cap63.MatchFirst(std::string(62U, 'x') + "END_63", &out) &&
                  AddDefaultPatternsAndCompile(cap64, { p64 }) &&
                  cap64.MatchFirst(std::string(64U, 'x') + "END_64", &out) && (out.patternId == 1) &&
                  !cap64.MatchFirst(std::string(63U, 'x') + "END_64", &out);

        // distinctStarts == 8 (stripped) vs 9 (in-Trie fallback)
        Eng starts8(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng starts9(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        for (uint32_t k = 1U; k <= 9U && ok; ++k)
        {
            std::string    pat = std::string(k, '?') + "tag_" + std::to_string(k);
            PatternContext ctx = { k };
            if (k <= 8U)
            {
                ok = ok && (starts8.AddPattern(pat, Eng::WildcardScope::Default, ctx) == Eng::Status::Success);
            }

            ok = ok && (starts9.AddPattern(pat, Eng::WildcardScope::Default, ctx) == Eng::Status::Success);
        }

        ok = ok &&
             (starts8.Compile() == Eng::Status::Success) &&
             (starts9.Compile() == Eng::Status::Success) &&
             starts8.MatchFirst(std::string(8U, 'a') + "TAG_8", &out) && (out.patternId == 8U) &&
             !starts8.MatchFirst(std::string(7U, 'a') + "TAG_8", &out) &&
             starts9.MatchFirst(std::string(9U, 'a') + "TAG_9", &out) && (out.patternId == 9U) &&
             !starts9.MatchFirst(std::string(8U, 'a') + "TAG_9", &out);

        // Shared root literal prefix (> 8 chars) formed AFTER stripping distinct leading-'?' counts
        Eng postStripPref(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        ok = ok &&
             AddDefaultPatternsAndCompile(postStripPref, { "?abcdefghij_1", "??abcdefghij_2" }) &&
             postStripPref.MatchFirst("Xabcdefghij_1", &out) && (out.patternId == 1) &&
             postStripPref.MatchFirst("XYabcdefghij_2", &out) && (out.patternId == 2) &&
             !postStripPref.MatchFirst("abcdefghij_1", &out) &&
             !postStripPref.MatchFirst("Xabcdefghij_2", &out);

        ReportTestResult(ok, "Leading-'?' Boundaries: k=63/64, 8/9 Distinct Starts & Post-Strip Root Prefix", passedCount, failedCount);
    }

    // 3. Dynamic Word-0 SwarFilter (co-active '?' + UTF-8 emoji), Absorbing mode & ReDoS immunity
    {
        using Utf8Eng = Utf8CaseInsensitiveWildcardNfa<PatternContext>;
        using Eng     = AsciiWildcardNfaA<PatternContext>;
        PatternContext out       = {0};
        PatternContext allOut[4] = {};
        uint32_t       cnt       = 0;

        // DynamicSkipKind::SwarFilter with Op::Any ('?') must NOT skip 4-byte UTF-8 emoji
        Utf8Eng     swarAny(Utf8Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string emojiHit  = std::string(70, 'x') + "foo" + std::string(80, 'y') + "\xF0\x9F\x98\x80" + "bar";
        std::string emojiMiss = std::string(70, 'x') + "foo" + std::string(80, 'y') + "bar"; // Missing '?' char? Wait: 'y' satisfies '?'!

        // "*foo*?bar" rejects "foobar" (0 code points between foo and bar) and matches 4B emoji before bar
        bool okAny = AddDefaultPatternsAndCompile(swarAny, { "*foo*?bar" }) &&
                     swarAny.MatchFirst(emojiHit, &out) && (out.patternId == 1) &&
                     !swarAny.MatchFirst(std::string(70, 'x') + "foobar", &out) &&
                     swarAny.MatchFirst(std::string(70, 'x') + "foo\xF0\x9F\x98\x80" "bar", &out) && (out.patternId == 1);

        // DynamicSkipKind::Absorbing in MatchAll (Star1 permanently active, zero remaining exits)
        Eng         absEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string absText = "xxfoo" + std::string(200, 'z');
        bool        okAbs   = AddDefaultPatternsAndCompile(absEng, { "*foo*", "*bar" }) &&
                              absEng.MatchAll(absText, allOut, 4U, &cnt) && (cnt == 1U) && (allOut[0].patternId == 1U);

        // ReDoS backtracking-killer (must finish in microseconds with exact result)
        Eng         redosEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        std::string redosPat = "a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*a*b";
        bool        okRedos  = AddDefaultPatternsAndCompile(redosEng, { redosPat }) &&
                               !redosEng.MatchFirst(std::string(200, 'a') + "c", &out) &&
                               redosEng.MatchFirst(std::string(200, 'a') + "b", &out) && (out.patternId == 1U);

        ReportTestResult(okAny && okAbs && okRedos, "VM Dynamic Word-0 (SwarFilter '?', Absorbing) & ReDoS Immunity", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates remaining NfaCustomCasePolicy template combinations:
//   1. UTF-16 + IsAsciiStandardFold=true (supplementary U+10428 -> 'A' in prefix & skip)
//   2. Single-byte non-UTF-8 + IsAsciiStandardFold=true (Win-1252-style 0xE9->0xC9 & 0xB5->'U')
//   3. UTF-8 + IsAsciiStandardFold=false (non-standard ASCII mapping in Radix & AsciiSetLut)
// -------------------------------------------------------------------------------------
inline void RunCustomPolicyMatrixTests(uint32_t& passedCount,
                                       uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    PatternContext out = {0};

    // 1. UTF-16 + IsAsciiStandardFold=true (supplementary scalar folding to ASCII 'A')
    {
        struct Utf16StdFoldFunctor
        {
            inline uint32_t operator()(uint32_t cp) const noexcept
            {
                if (cp >= 'a' && cp <= 'z') return cp - 32U;
                if (cp == 0x10428U)         return static_cast<uint32_t>('A');
                return cp;
            }
        };

        using Pol = NfaCustomCasePolicy<char16_t, Utf16StdFoldFunctor, false, true, true>;
        using Eng = WildcardNfa<PatternContext, char16_t, Pol>;

        Eng prefEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng starEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);

        std::u16string longPat = u"prefix_0123456789_abcdefghijklmnop_a_end*";
        std::u16string longHit = u"PREFIX_0123456789_ABCDEFGHIJKLMNOP_\U00010428_END_ok";
        
        constexpr std::u16string_view kStarTail = u"\U00010428_tail";
        std::u16string                starHit(70U + kStarTail.size(), u'q');
        std::char_traits<char16_t>::copy(starHit.data() + 70U, kStarTail.data(), kStarTail.size());

        bool ok = AddDefaultPatternsAndCompile(prefEng, { longPat }) &&
                  prefEng.MatchFirst(longHit, &out) && (out.patternId == 1) &&
                  AddDefaultPatternsAndCompile(starEng, { u"*a_tail" }) &&
                  starEng.MatchFirst(starHit, &out) && (out.patternId == 1);

        ReportTestResult(ok, "Custom Policy Matrix: UTF-16 + IsAsciiStandardFold=true (Supp -> ASCII)", passedCount, failedCount);
    }

    // 2. Single-byte non-UTF-8 + IsAsciiStandardFold=true (Windows-1252 style 0xE9->0xC9 & 0xB5->'U')
    {
        struct Win1252Functor
        {
            inline char operator()(char ch) const noexcept
            {
                uint8_t b = static_cast<uint8_t>(ch);
                if (b >= 'a' && b <= 'z') return static_cast<char>(b - 32U);
                if (b == 0xE9U)           return static_cast<char>(0xC9U);
                if (b == 0xB5U)           return 'U';
                return ch;
            }
        };

        using Pol = NfaCustomCasePolicy<char, Win1252Functor, false, true, false>;
        using Eng = WildcardNfa<PatternContext, char, Pol>;

        Eng prefEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        Eng starEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);

        std::string longPat = std::string(36, 'a') + "\xE9" "u_end*";
        std::string longHit = std::string(36, 'A') + "\xC9" "\xB5" "_END_ok";

        bool ok = AddDefaultPatternsAndCompile(prefEng, { longPat }) &&
                  prefEng.MatchFirst(longHit, &out) && (out.patternId == 1) &&
                  AddDefaultPatternsAndCompile(starEng, { "*\xE9_end", "*u_end" }) &&
                  starEng.MatchFirst(std::string(70, 'q') + "\xC9_END", &out) && (out.patternId == 1) &&
                  starEng.MatchFirst(std::string(70, 'q') + "\xB5_END", &out) && (out.patternId == 2);

        ReportTestResult(ok, "Custom Policy Matrix: 8-Bit Non-UTF-8 + IsAsciiStandardFold=true (Win-1252)", passedCount, failedCount);
    }

    // 3. UTF-8 + IsAsciiStandardFold=false (non-standard ASCII mapping in Radix & AsciiSetLut)
    {
        struct CustomUtf8NonStdFunctor
        {
            inline uint32_t operator()(uint32_t cp) const noexcept
            {
                if (cp == 'e')      return 0x00C9U;
                if (cp == 0x00E9U)  return 0x00C9U;
                if (cp >= 'a' && cp <= 'z') return cp - 32U;
                return cp;
            }
        };

        using Pol = NfaCustomCasePolicy<char, CustomUtf8NonStdFunctor, true, false, false>;
        using Eng = WildcardNfa<PatternContext, char, Pol>;

        Eng lutEng(Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool ok = AddDefaultPatternsAndCompile(lutEng, { "*alpha", "*beta", "*gamma", "*caf\xC3\xA9" }) &&
                  lutEng.MatchFirst(std::string(70, 'q') + "CAF\xC3\x89", &out) && (out.patternId == 4) &&
                  lutEng.MatchFirst(std::string(70, 'q') + "caf\xC3\xA9", &out) && (out.patternId == 4) &&
                  lutEng.MatchFirst(std::string(70, 'q') + "cafe",       &out) && (out.patternId == 4) &&
                  !lutEng.MatchFirst(std::string(70, 'q') + "CAFE",      &out) &&
                  !lutEng.MatchFirst(std::string(70, 'q') + "cafx",      &out);

        ReportTestResult(ok, "Custom Policy Matrix: UTF-8 + IsAsciiStandardFold=false (Non-Standard ASCII Fold)", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Comprehensive WildcardScope::PathSegment & PathSeparatorMode verification:
//   1. Symmetric PathSeparatorMode (Native, Backslash, Slash, Both) for '*' and '?'
//   2. Trailing PathSegment '*' non-permanent early-exit guard (MatchFirst & MatchAll)
//   3. Long (>= 64-unit) leading/mid PathSegment '*' SIMD non-skip guard across all ISAs
//   4. Mixed Default + PathSegment identical patterns in one NFA & post-separator restart
//   5. Leading-'?' stripping with PathSegment (uniform, multi-k, custom policy block)
//   6. Path B (> 64 state words) PathSegment execution
// -------------------------------------------------------------------------------------
inline void RunPathSegmentComprehensiveTests(uint32_t& passedCount,
                                             uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    constexpr char    nativeSep  = PATH_SEP_CHAR;
    constexpr char    otherSep   = PATH_OTHER_SEP_CHAR;
    constexpr wchar_t wNativeSep = static_cast<wchar_t>(PATH_SEP_CHAR);

    // 1. Symmetric PathSeparatorMode matrix (Backslash, Slash, Both, Native) for '*' and '?'
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        using EngW = CaseInsensitiveWildcardNfaW<PatternContext>;

        auto checkModes = [](EngA::PathSeparatorMode modeA,
                             EngW::PathSeparatorMode modeW,
                             bool                    expectBsBlocked,
                             bool                    expectSlBlocked) -> bool
        {
            EngA           eng(modeA, g_testConfig.simdMode);
            PatternContext c1 = {1}, c2 = {2}, out = {0};

            bool ok = (eng.AddPattern("a*b", EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                      (eng.AddPattern("c?d", EngA::WildcardScope::PathSegment, c2) == EngA::Status::Success) &&
                      (eng.Compile() == EngA::Status::Success);

            ok = ok &&
                 eng.MatchFirst("ab",     &out) && (out.patternId == 1) &&
                 eng.MatchFirst("axxxb",  &out) && (out.patternId == 1) &&
                 eng.MatchFirst("cxd",    &out) && (out.patternId == 2) &&
                 (eng.MatchFirst("a\\b",  &out) == !expectBsBlocked) &&
                 (eng.MatchFirst("c\\d",  &out) == !expectBsBlocked) &&
                 (eng.MatchFirst("a/b",   &out) == !expectSlBlocked) &&
                 (eng.MatchFirst("c/d",   &out) == !expectSlBlocked);

            // Also verify Both/Backslash/Slash with explicit opposite-delimiter surroundings
            EngW wEng(modeW, g_testConfig.simdMode);
            ok = ok &&
                 (wEng.AddPattern(L"/dir/*/file", EngW::WildcardScope::PathSegment, c1) == EngW::Status::Success) &&
                 (wEng.AddPattern(L"C:\\*\\file", EngW::WildcardScope::PathSegment, c2) == EngW::Status::Success) &&
                 (wEng.Compile() == EngW::Status::Success) &&
                 wEng.MatchFirst(L"/dir/sub/file",    &out) && (out.patternId == 1) &&
                 wEng.MatchFirst(L"C:\\sub\\file",    &out) && (out.patternId == 2) &&
                 (wEng.MatchFirst(L"/dir/a\\b/file",  &out) == !expectBsBlocked) &&
                 (wEng.MatchFirst(L"C:\\a/b\\file",   &out) == !expectSlBlocked);

            return ok;
        };

#if defined(_WIN32)
        constexpr bool nativeBlocksBs = true;
        constexpr bool nativeBlocksSl = false;
#else
        constexpr bool nativeBlocksBs = false;
        constexpr bool nativeBlocksSl = true;
#endif

        bool ok = checkModes(EngA::PathSeparatorMode::Native,    EngW::PathSeparatorMode::Native,    nativeBlocksBs, nativeBlocksSl) &&
                  checkModes(EngA::PathSeparatorMode::Backslash, EngW::PathSeparatorMode::Backslash, true,           false) &&
                  checkModes(EngA::PathSeparatorMode::Slash,     EngW::PathSeparatorMode::Slash,     false,          true) &&
                  checkModes(EngA::PathSeparatorMode::Both,      EngW::PathSeparatorMode::Both,      true,           true);

        ReportTestResult(ok, "PathSegment: Symmetric Mode Matrix (Native/Backslash/Slash/Both, '*' & '?')", passedCount, failedCount);
    }

    // 2. Trailing PathSegment '*' MUST NOT trigger permanent early-exit in MatchFirst
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA           eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext c1 = {10}, out = {0};
        uint32_t       cnt = 0;

        std::string pat        = std::string("prefix") + nativeSep + "*";
        std::string hitEmpty   = std::string("prefix") + nativeSep;
        std::string hitSingle  = std::string("prefix") + nativeSep + std::string(80, 'a') + ".txt";
        std::string hitOther   = std::string("prefix") + nativeSep + "dir" + otherSep + "file.txt";
        std::string missNested = std::string("prefix") + nativeSep + "sub" + nativeSep + std::string(80, 'a') + ".txt";

        bool ok = (eng.AddPattern(pat, EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                  (eng.Compile() == EngA::Status::Success) &&
                  eng.MatchFirst(hitEmpty,   &out) && (out.patternId == 10) &&
                  eng.MatchFirst(hitSingle,  &out) && (out.patternId == 10) &&
                  eng.MatchFirst(hitOther,   &out) && (out.patternId == 10) &&
                  !eng.MatchFirst(missNested, &out) &&
                  !eng.MatchAll(missNested, &out, 1, &cnt) && (cnt == 0);

        ReportTestResult(ok, "PathSegment: Trailing '*' Non-Permanent Early-Exit Guard (MatchFirst & MatchAll)", passedCount, failedCount);
    }

    // 3. Long (>= 64-unit) leading & mid-pattern PathSegment '*' SIMD non-skip guard across all supported ISAs
    {
        const SimdMode modes[] = { SimdMode::Scalar, SimdMode::Sse41, SimdMode::Avx2, SimdMode::Avx512, SimdMode::Neon };
        bool           ok      = true;

        std::string  hitLead(90, 'z');
        hitLead += "delta_end";
        std::string  missLead = std::string(45, 'z') + nativeSep + std::string(45, 'z') + "delta_end";

        std::string  hitMid    = "head_" + std::string(80, 'x') + "_mid_" + std::string(80, 'y') + "_tail";
        std::string  missMid1  = "head_" + std::string(40, 'x') + nativeSep + std::string(40, 'x') + "_mid_" + std::string(80, 'y') + "_tail";
        std::string  missMid2  = "head_" + std::string(80, 'x') + "_mid_" + std::string(40, 'y') + nativeSep + std::string(40, 'y') + "_tail";

        std::wstring wHitLead(90, L'z');
        wHitLead += L"delta_end";
        std::wstring wMissLead = std::wstring(45, L'z') + wNativeSep + std::wstring(45, L'z') + L"delta_end";

        for (SimdMode mode : modes)
        {
            if (!WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                continue;
            }

            using EngA = AsciiWildcardNfaA<PatternContext>;
            using EngW = CaseInsensitiveWildcardNfaW<PatternContext>;
            PatternContext c1 = {1}, c2 = {2}, c3 = {3}, c4 = {4}, out = {0};

            // Multi-exit leading '*' (would use AsciiSetLut if scope guard broke)
            EngA leadEng(EngA::PathSeparatorMode::Native, mode);
            ok = ok &&
                 (leadEng.AddPattern("*alpha_end", EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                 (leadEng.AddPattern("*beta_end",  EngA::WildcardScope::PathSegment, c2) == EngA::Status::Success) &&
                 (leadEng.AddPattern("*gamma_end", EngA::WildcardScope::PathSegment, c3) == EngA::Status::Success) &&
                 (leadEng.AddPattern("*delta_end", EngA::WildcardScope::PathSegment, c4) == EngA::Status::Success) &&
                 (leadEng.Compile() == EngA::Status::Success) &&
                 leadEng.MatchFirst(hitLead, &out) && (out.patternId == 4) &&
                 !leadEng.MatchFirst(missLead, &out);

            // Single leading '*' on wchar_t (would use SingleExitWithNextChar digraph if scope guard broke)
            EngW wLeadEng(EngW::PathSeparatorMode::Native, mode);
            ok = ok &&
                 (wLeadEng.AddPattern(L"*delta_end", EngW::WildcardScope::PathSegment, c4) == EngW::Status::Success) &&
                 (wLeadEng.Compile() == EngW::Status::Success) &&
                 wLeadEng.MatchFirst(wHitLead, &out) && (out.patternId == 4) &&
                 !wLeadEng.MatchFirst(wMissLead, &out);

            // Mid-pattern '*' > 64 units (would trigger dynamic Word-0 skipper if scope guard broke)
            EngA midEng(EngA::PathSeparatorMode::Native, mode);
            ok = ok &&
                 (midEng.AddPattern("head_*_mid_*_tail", EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                 (midEng.Compile() == EngA::Status::Success) &&
                 midEng.MatchFirst(hitMid, &out) && (out.patternId == 1) &&
                 !midEng.MatchFirst(missMid1, &out) &&
                 !midEng.MatchFirst(missMid2, &out);
        }

        ReportTestResult(ok, "PathSegment: Long (>= 64-Unit) Leading/Mid '*' SIMD Non-Skip Guard Across ISAs", passedCount, failedCount);
    }

    // 4. Mixed Default + PathSegment identical patterns in one NFA & post-separator mid-chain restart
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA           eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext c1 = {1}, c2 = {2}, c3 = {3}, c4 = {4}, c5 = {5}, c6 = {6};
        PatternContext allOut[8] = {};
        uint32_t       cnt       = 0;

        std::string litWithSep = std::string("p_0123456789") + nativeSep + "abcdefghijkl_end";

        bool ok = (eng.AddPattern("a*b",      EngA::WildcardScope::Default,     c1) == EngA::Status::Success) &&
                  (eng.AddPattern("a*b",      EngA::WildcardScope::PathSegment, c2) == EngA::Status::Success) &&
                  (eng.AddPattern("c?d",      EngA::WildcardScope::Default,     c3) == EngA::Status::Success) &&
                  (eng.AddPattern("c?d",      EngA::WildcardScope::PathSegment, c4) == EngA::Status::Success) &&
                  (eng.AddPattern("p*",       EngA::WildcardScope::PathSegment, c5) == EngA::Status::Success) &&
                  (eng.AddPattern(litWithSep, EngA::WildcardScope::Default,     c6) == EngA::Status::Success) &&
                  (eng.Compile() == EngA::Status::Success);

        std::string aSepB = std::string("ax") + nativeSep + "xb";
        std::string cSepD = std::string("c")  + nativeSep + "d";

        ok = ok &&
             eng.MatchAll("axxb", allOut, 8, &cnt) && (cnt == 2) &&
             eng.MatchAll(aSepB,  allOut, 8, &cnt) && (cnt == 1) && (allOut[0].patternId == 1) &&
             eng.MatchAll("cxd",  allOut, 8, &cnt) && (cnt == 2) &&
             eng.MatchAll(cSepD,  allOut, 8, &cnt) && (cnt == 1) && (allOut[0].patternId == 3) &&
             // 'p*' (PathSegment) dies on nativeSep mid-chain; literal chain hits restart checkpoint and matches c6
             eng.MatchAll(litWithSep, allOut, 8, &cnt) && (cnt == 1) && (allOut[0].patternId == 6);

        ReportTestResult(ok, "PathSegment: Mixed Default + PathSegment Trie Separation & Post-Separator Restart", passedCount, failedCount);
    }

    // 5. Leading-'?' stripping with PathSegment (uniform '?', '?*', multi-k sep propagation, custom policy block)
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        PatternContext c1 = {1}, c2 = {2}, out = {0};

        // Uniform '?*' with PathSegment
        EngA qStar(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool okQStar = (qStar.AddPattern("?*end", EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                       (qStar.Compile() == EngA::Status::Success) &&
                       qStar.MatchFirst("xend", &out) && (out.patternId == 1) &&
                       qStar.MatchFirst("x_mid_end", &out) && (out.patternId == 1) &&
                       !qStar.MatchFirst(std::string(1, nativeSep) + "end", &out) &&
                       !qStar.MatchFirst(std::string("x") + nativeSep + "end", &out);

        // Multi-k PathSegment with separator between k = 1 and k = 3
        EngA multiK(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool okMultiK = (multiK.AddPattern("?x",     EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                        (multiK.AddPattern("???foo", EngA::WildcardScope::PathSegment, c2) == EngA::Status::Success) &&
                        (multiK.Compile() == EngA::Status::Success) &&
                        multiK.MatchFirst("abcfoo", &out) && (out.patternId == 2) &&
                        !multiK.MatchFirst(std::string("a") + nativeSep + "cfoo", &out) &&
                        !multiK.MatchFirst(std::string(1, nativeSep) + "x", &out);

        // Custom non-standard case policy + PathSegment leading-'?' (exercises pathSegCustomBlock fallback)
        using CustomPol = NfaCustomCasePolicy<wchar_t, CustomLowercaseFunctor>;
        using CustomEng = WildcardNfa<PatternContext, wchar_t, CustomPol>;
        CustomEng custEng(CustomEng::PathSeparatorMode::Native, g_testConfig.simdMode, CustomPol(CustomLowercaseFunctor{}));

        bool okCustom = (custEng.AddPattern(L"?foo", CustomEng::WildcardScope::PathSegment, c1) == CustomEng::Status::Success) &&
                        (custEng.Compile() == CustomEng::Status::Success) &&
                        custEng.MatchFirst(L"xFOO", &out) && (out.patternId == 1) &&
                        !custEng.MatchFirst(std::wstring(1, wNativeSep) + L"FOO", &out);

        ReportTestResult(okQStar && okMultiK && okCustom,
                         "PathSegment: Leading-'?' Stripping (Uniform '?*', Multi-k & Custom Policy Fallback)",
                         passedCount,
                         failedCount);
    }

    // 6. Path B (> 64 state words) PathSegment enforcement
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool ok = true;
        char patBuf[96];

        for (uint32_t i = 0; i < 600U; i++)
        {
            std::snprintf(patBuf, sizeof(patBuf), "P%04u_%c*%ctail_%04u", i, nativeSep, nativeSep, i);
            PatternContext ctx = { i + 1U };
            if (eng.AddPattern(patBuf, EngA::WildcardScope::PathSegment, ctx) != EngA::Status::Success)
            {
                ok = false;
                break;
            }
        }

        PatternContext out = {0};
        char           hitBuf[96];
        char           missSepBuf[96];
        std::snprintf(hitBuf,     sizeof(hitBuf),     "p0321_%csegment%ctail_0321",          nativeSep, nativeSep);
        std::snprintf(missSepBuf, sizeof(missSepBuf), "p0321_%cseg1%cseg2%ctail_0321", nativeSep, nativeSep, nativeSep);

        ok = ok &&
             (eng.Compile() == EngA::Status::Success) &&
             (eng.GetStateWordCount() > 64U) &&
             eng.MatchFirst(hitBuf, &out) && (out.patternId == 322U) &&
             !eng.MatchFirst(missSepBuf, &out);

        ReportTestResult(ok, "PathSegment: Path B (> 64 State Words) SuperMask Enforcement", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Comprehensive Escape Character ('|') edge-case verification:
//   1. Leading escaped wildcards vs Anchored/Leading-'*' partitioning & '?' stripping
//   2. Leading-'?' stripping immediately followed by escaped syntax 
//      (?|*, ?|?, ?||*, ?|, ?|x)
//   3. Long (>= 64-unit) SIMD paths (prefix, Radix, digraph, next-LUT, dual, AsciiSetLut)
//      with escaped '*', '?', '|' across all host-supported SIMD backends
//   4. Overlapping escaped vs unescaped patterns in the same Trie (MatchAll)
//   5. UTF-8 multi-byte & PathSegment combined with escaped wildcards
// -------------------------------------------------------------------------------------
inline void RunEscapeCharacterComprehensiveTests(uint32_t& passedCount,
                                                 uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    // 1. Leading escaped wildcards stay anchored alongside leading '*' and exact literals
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA           eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext out = {0};

        bool ok = AddTaggedPatternsAndCompile(eng,
                                              {
                                                  { 1U, "|*foo" },           // Anchored literal '*foo'
                                                  { 2U, "|?foo" },           // Anchored literal '?foo'
                                                  { 3U, "||*bar" },          // Anchored literal '|' + live '*' + 'bar'
                                                  { 4U, "*baz" },            // Partitioned leading '*'
                                                  { 5U, "exact_0123456789" } // Anchored exact literal
                                              }) &&
                  eng.MatchFirst("*FOO",     &out) && (out.patternId == 1) &&
                  !eng.MatchFirst("x*foo",   &out) &&
                  !eng.MatchFirst("foo",     &out) &&
                  eng.MatchFirst("?FOO",     &out) && (out.patternId == 2) &&
                  !eng.MatchFirst("afoo",    &out) &&
                  eng.MatchFirst("|bar",     &out) && (out.patternId == 3) &&
                  eng.MatchFirst("|xyzBAR",  &out) && (out.patternId == 3) &&
                  !eng.MatchFirst("x|bar",   &out) &&
                  !eng.MatchFirst("bar",     &out) &&
                  eng.MatchFirst("xxxBAZ",   &out) && (out.patternId == 4);

        ReportTestResult(ok, "Escape '|': Leading Escaped Wildcards Stay Anchored Under Partitioning", passedCount, failedCount);
    }

    // 2. Leading-'?' stripping immediately followed by escaped tokens (?|*, ?|?, ?||*, ?|||*, ?|, ?|x)
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA           eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext out = {0};

        bool ok = AddTaggedPatternsAndCompile(eng,
                                              {
                                                  { 1U, "exact_0123456789" },
                                                  { 2U, "?|*foo" },
                                                  { 3U, "?|?foo" },
                                                  { 4U, "?||*foo" },
                                                  { 5U, "?|||*bar" },
                                                  { 6U, "?|" },
                                                  { 7U, "?|x" }
                                              }) &&
                  eng.MatchFirst("a*FOO",     &out) && (out.patternId == 2) &&
                  !eng.MatchFirst("abfoo",    &out) &&
                  !eng.MatchFirst("*foo",     &out) &&
                  eng.MatchFirst("a?FOO",     &out) && (out.patternId == 3) &&
                  !eng.MatchFirst("?foo",     &out) &&
                  eng.MatchFirst("a|FOO",     &out) && (out.patternId == 4) &&
                  eng.MatchFirst("a|xyzFOO",  &out) && (out.patternId == 4) &&
                  !eng.MatchFirst("|foo",     &out) &&
                  eng.MatchFirst("a|*BAR",    &out) && (out.patternId == 5) &&
                  !eng.MatchFirst("a|xyzbar", &out) &&
                  eng.MatchFirst("a|",        &out) && (out.patternId == 6) &&
                  !eng.MatchFirst("|",        &out) &&
                  !eng.MatchFirst("a",        &out) &&
                  eng.MatchFirst("a|X",       &out) && (out.patternId == 7) &&
                  !eng.MatchFirst("ax",       &out);

        ReportTestResult(ok, "Escape '|': Leading-'?' Stripping Followed By Escaped Syntax", passedCount, failedCount);
    }

    // 3. Long (>= 64-unit) SIMD paths (prefix, Radix, digraph, next-LUT, dual, AsciiSetLut) across all ISAs
    {
        const SimdMode modes[] = { SimdMode::Scalar, SimdMode::Sse41, SimdMode::Avx2, SimdMode::Avx512, SimdMode::Neon };
        bool           ok      = true;

        std::string longPrefPat = "prefix_" + std::string(30, 'a') + "|*|?||" + std::string(30, 'b') + "*";
        std::string longPrefHit = "PREFIX_" + std::string(30, 'A') + "*?|"    + std::string(30, 'B') + "_tail";
        std::string longPrefMis = "PREFIX_" + std::string(30, 'A') + "x?|"    + std::string(30, 'B') + "_tail";

        std::string radixPatA = "a_" + std::string(32, 'm') + "|*|?||_end";
        std::string radixPatB = "b_" + std::string(32, 'n') + "|*|?||_end";
        std::string radixHitA = "A_" + std::string(32, 'M') + "*?|_END";
        std::string radixMisA = "A_" + std::string(32, 'M') + "*x|_END";

        // Backslash (0x5C) decoys ensure '|' (0x7C) never collides via bit-5 case masking in CI SIMD
        std::string bsDecoy(90, '\\');

        for (SimdMode mode : modes)
        {
            if (!WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                continue;
            }

            using EngA = AsciiWildcardNfaA<PatternContext>;
            PatternContext out = {0};

            // 3A. Shared root literal prefix (> 64B) with escaped '*', '?', '|'
            EngA prefEng(EngA::PathSeparatorMode::Native, mode);
            ok = ok &&
                 AddDefaultPatternsAndCompile(prefEng, { longPrefPat }) &&
                 prefEng.MatchFirst(longPrefHit, &out) && (out.patternId == 1) &&
                 !prefEng.MatchFirst(longPrefMis, &out);

            // 3B. Mid-Trie Radix chain (> 32B) with escaped '*', '?', '|'
            EngA radixEng(EngA::PathSeparatorMode::Native, mode);
            ok = ok &&
                 AddDefaultPatternsAndCompile(radixEng, { radixPatA, radixPatB }) &&
                 radixEng.MatchFirst(radixHitA, &out) && (out.patternId == 1) &&
                 !radixEng.MatchFirst(radixMisA, &out);

            // 3C. Root '*' SingleExitWithNextChar digraph on escaped '|', '*', '?'
            EngA digPipe(EngA::PathSeparatorMode::Native, mode);
            EngA digStar(EngA::PathSeparatorMode::Native, mode);
            ok = ok &&
                 AddDefaultPatternsAndCompile(digPipe, { "*||end" }) &&
                 digPipe.MatchFirst(bsDecoy + "|END",  &out) && (out.patternId == 1) &&
                 !digPipe.MatchFirst(bsDecoy + "\\END", &out) &&
                 AddDefaultPatternsAndCompile(digStar, { "*|*end" }) &&
                 digStar.MatchFirst(std::string(90, 'q') + "*END", &out) && (out.patternId == 1) &&
                 !digStar.MatchFirst(std::string(90, 'q') + "xEND", &out);

            // 3D. Root '*' SingleExitWithNextLut (*|*a, *|*b), DualBroadcast (*|*end, *|?end),
            //     and AsciiSetLut (tests '|' = 0x7C high-nibble bit 7 = 0x80 in pshufb/vqtbl1q_u8)
            EngA nextLutEng(EngA::PathSeparatorMode::Native, mode);
            EngA dualEng(EngA::PathSeparatorMode::Native, mode);
            EngA lutEng(EngA::PathSeparatorMode::Native, mode);

            ok = ok &&
                 AddDefaultPatternsAndCompile(nextLutEng, { "*|*a_end", "*|*b_end" }) &&
                 nextLutEng.MatchFirst(std::string(90, 'q') + "*c*B_END", &out) && (out.patternId == 2) &&
                 !nextLutEng.MatchFirst(std::string(90, 'q') + "*c_END", &out) &&
                 AddDefaultPatternsAndCompile(dualEng, { "*|*end", "*|?end" }) &&
                 dualEng.MatchFirst(std::string(90, 'q') + "?END", &out) && (out.patternId == 2) &&
                 !dualEng.MatchFirst(std::string(90, 'q') + "xEND", &out) &&
                 AddDefaultPatternsAndCompile(lutEng, { "*|*end", "*|?end", "*||end", "*alpha_end" }) &&
                 lutEng.MatchFirst(bsDecoy + "|END",  &out) && (out.patternId == 3) &&
                 lutEng.MatchFirst(bsDecoy + "*END",  &out) && (out.patternId == 1) &&
                 lutEng.MatchFirst(bsDecoy + "?END",  &out) && (out.patternId == 2) &&
                 !lutEng.MatchFirst(bsDecoy + "\\END", &out);
        }

        ReportTestResult(ok, "Escape '|': Long (>= 64-Unit) Prefix, Radix & Root '*' SIMD Skippers Across ISAs", passedCount, failedCount);
    }

    // 4. Overlapping escaped vs unescaped patterns in the same Trie (MatchAll separation)
    {
        using EngA = AsciiWildcardNfaA<PatternContext>;
        EngA           eng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext results[8] = {};
        uint32_t       cnt        = 0;

        bool ok = AddTaggedPatternsAndCompile(eng,
                                              {
                                                  { 1U, "a*b" },
                                                  { 2U, "a|*b" },
                                                  { 3U, "a?b" },
                                                  { 4U, "a|?b" }
                                              });

        auto hasId = [&](uint32_t id) -> bool
        {
            for (uint32_t i = 0; i < cnt; i++)
            {
                if (results[i].patternId == id) return true;
            }

            return false;
        };

        ok = ok &&
             eng.MatchAll("a*b", results, 8, &cnt) && (cnt == 3) && hasId(1) && hasId(2) && hasId(3) && !hasId(4) &&
             eng.MatchAll("a?b", results, 8, &cnt) && (cnt == 3) && hasId(1) && !hasId(2) && hasId(3) && hasId(4) &&
             eng.MatchAll("axb", results, 8, &cnt) && (cnt == 2) && hasId(1) && hasId(3) &&
             eng.MatchAll("axxb", results, 8, &cnt) && (cnt == 1) && hasId(1);

        ReportTestResult(ok, "Escape '|': Overlapping Escaped vs Unescaped Trie Separation (MatchAll)", passedCount, failedCount);
    }

    // 5. UTF-8 multi-byte adjacent to '|' & WildcardScope::PathSegment with escaped wildcards
    {
        using Utf8Eng = Utf8CaseInsensitiveWildcardNfa<PatternContext>;
        using EngA    = AsciiWildcardNfaA<PatternContext>;
        PatternContext out = {0};

        Utf8Eng u8Eng(Utf8Eng::PathSeparatorMode::Native, g_testConfig.simdMode);
        bool    okU8 = AddDefaultPatternsAndCompile(u8Eng, { "caf\xC3\xA9|*?", "a|\xC3\xA9" }) &&
                       u8Eng.MatchFirst("CAF\xC3\x89*\xF0\x9F\x98\x80", &out) && (out.patternId == 1) &&
                       !u8Eng.MatchFirst("CAF\xC3\x89x\xF0\x9F\x98\x80", &out) &&
                       u8Eng.MatchFirst("A|\xC3\x89", &out) && (out.patternId == 2) &&
                       !u8Eng.MatchFirst("A\xC3\x89", &out);

        constexpr char sep = PATH_SEP_CHAR;
        EngA           psEng(EngA::PathSeparatorMode::Native, g_testConfig.simdMode);
        PatternContext c1 = {1}, c2 = {2};
        std::string    psPat1 = std::string("dir") + sep + "|*_*";

        bool okPs = (psEng.AddPattern(psPat1,   EngA::WildcardScope::PathSegment, c1) == EngA::Status::Success) &&
                    (psEng.AddPattern("a|?b?c", EngA::WildcardScope::PathSegment, c2) == EngA::Status::Success) &&
                    (psEng.Compile() == EngA::Status::Success) &&
                    psEng.MatchFirst(std::string("dir") + sep + "*_file.txt", &out) && (out.patternId == 1) &&
                    !psEng.MatchFirst(std::string("dir") + sep + "x_file.txt", &out) &&
                    !psEng.MatchFirst(std::string("dir") + sep + "*_sub" + sep + "file.txt", &out) &&
                    psEng.MatchFirst("a?bxc", &out) && (out.patternId == 2) &&
                    !psEng.MatchFirst(std::string("a?b") + sep + "c", &out) &&
                    !psEng.MatchFirst("axbxc", &out);

        ReportTestResult(okU8 && okPs, "Escape '|': UTF-8 Multi-Byte Adjacency & PathSegment Interaction", passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates that all host-supported SIMD backends (Scalar, SSE4.1, AVX2, AVX-512, NEON)
// produce identical results across ASCII, wide (ASCII + non-ASCII BMP), and UTF-8 cases.
// -------------------------------------------------------------------------------------
inline bool RunSimdBackendParityTest()
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    const SimdMode modes[] =
    {
        SimdMode::Scalar,
        SimdMode::Sse41,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Neon
    };

    std::string  longHit      = std::string(90, 'q') + "TARGET_0123456789_ABCDEFGHIJKLMNOP_end";
    std::string  longMiss     = std::string(90, 'q') + "TARGET_0123456789_ABCDEFGHIJKLMNOZ_end";
    std::wstring wideLongHit  = std::wstring(90, L'q') + L"TARGET_0123456789_ABCDEFGHIJKLMNOP_end";
    std::wstring wideLongMiss = std::wstring(90, L'q') + L"TARGET_0123456789_ABCDEFGHIJKLMNOZ_end";
    std::string  utf8Hit      = std::string(90, 'q') + "SECRET_CAF\xC3\x89_END";
    std::string  utf8Miss     = std::string(90, 'q') + "SECRET_CAF\xC3\x89_ENZ";
    std::string  utf8LongSHit = std::string(90, 'q') + "\xC5\xBF" "ecret_caf\xC3\x89_end";

    // Exercises adaptive AsciiSetLut backoff (dense short hits) followed by a long clean span (> 128 wchars)
    std::wstring wideAdaptiveHit = L"axxxbxxxdxxxgxxxaxxxbxxxdxxxgxxxaxxxbxxxdxxxgxxx" +
                                   std::wstring(160, L'z') + L"omega_tail";
    std::wstring wideAdaptiveMiss = L"axxxbxxxdxxxgxxxaxxxbxxxdxxxgxxxaxxxbxxxdxxxgxxx" +
                                    std::wstring(160, L'z') + L"zeta_tail";

    // Non-ASCII wchar_t probes exercising VerifyNonAsciiChunk, ScanNonAsciiChunk (all 3 modes),
    // SkipAsciiSet non-ASCII loops, SwarUpcaseQuadFallback, FindFirstMatchingNonAsciiQuad,
    // and short (< 16 wchars) TraitsScalar tail-call paths across every SIMD backend
    std::wstring wideNonAsciiPrefPat  = L"prefix_\u00E9_" + std::wstring(40, L'a') + L"_\u00FC_end*";
    std::wstring wideNonAsciiPrefHit  = L"PREFIX_\u00C9_" + std::wstring(40, L'A') + L"_\u00DC_END_ok";
    std::wstring wideNonAsciiPrefMiss = L"PREFIX_\u00C9_" + std::wstring(40, L'A') + L"_\u00E9_END_ok";
    std::wstring wideNonAsciiDigHit   = std::wstring(70, L'q') + L"\u00E9a_tail";
    std::wstring wideNonAsciiDigMiss  = std::wstring(70, L'q') + L"\u00E9b_tail";
    std::wstring wideNonAsciiLutHit   = std::wstring(70, L'\u4E2D') + L"\u00C9_end";
    std::wstring wideNonAsciiLutMiss  = std::wstring(70, L'\u4E2D') + L"\u00F1_end";
    std::wstring wideAsciiDecoyHit    = std::wstring(70, static_cast<wchar_t>(0x0161U)) + L"TARGET_0123456789_END";
    std::wstring wideAsciiDecoyMiss   = std::wstring(70, static_cast<wchar_t>(0x8061U)) + L"T" +
                                        std::wstring(1, static_cast<wchar_t>(0x0161U)) + L"RGET_0123456789_END";

    const bool supportsLongS = (NfaUtf8CaseFoldPolicy<char>{}(0x017FU) == static_cast<uint32_t>('S'));

    for (SimdMode mode : modes)
    {
        if (!WildcardNfaDetail::IsSimdModeSupported(mode))
        {
            continue;
        }

        // 1. ASCII Case-Insensitive Parity
        {
            using Engine = AsciiWildcardNfaA<PatternContext>;
            Engine engine(Engine::PathSeparatorMode::Native, mode);

            if (engine.GetActiveSimdMode() != mode)
            {
                LOG_ERR("[!] FAIL: SIMD Parity - Mode %s Not Active\n", SimdModeToString(mode));
                return false;
            }

            if (!AddDefaultPatternsAndCompile(engine, { "*alpha*", "*beta*", "*target_0123456789_abcdefghijklmnop_end" }))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (ASCII) Compile Failed on %s\n", SimdModeToString(mode));
                return false;
            }

            PatternContext out = {0};
            if (!engine.MatchFirst(longHit, &out) || out.patternId != 3 ||
                engine.MatchFirst(longMiss, &out))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (ASCII) on %s\n", SimdModeToString(mode));
                return false;
            }
        }

        // 2. Wide (wchar_t) Case-Insensitive Parity (ASCII adaptive + non-ASCII BMP across all fast paths)
        {
            using WideEngine      = WildcardNfa<PatternContext, wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t>>;
            using WideAsciiEngine = WildcardNfa<PatternContext, wchar_t, NfaAsciiCaseFoldPolicy<wchar_t>>;
            using WideTurkishEng  = TurkishCaseInsensitiveWildcardNfaW<PatternContext>;

            WideEngine engine(WideEngine::PathSeparatorMode::Native, mode);

            if (!AddDefaultPatternsAndCompile(engine,
                                              {
                                                  L"*alpha*",
                                                  L"*beta*",
                                                  L"*target_0123456789_abcdefghijklmnop_end",
                                                  L"*gamma*",
                                                  L"*omega_tail",
                                                  L"*\u00E9_end"
                                              }))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (Wide) Compile Failed on %s\n", SimdModeToString(mode));
                return false;
            }

            PatternContext out = {0};
            if (!engine.MatchFirst(wideLongHit, &out) || out.patternId != 3 ||
                engine.MatchFirst(wideLongMiss, &out) ||
                !engine.MatchFirst(wideAdaptiveHit, &out) || out.patternId != 5 ||
                engine.MatchFirst(wideAdaptiveMiss, &out) ||
                !engine.MatchFirst(wideNonAsciiLutHit, &out) || out.patternId != 6 ||
                engine.MatchFirst(wideNonAsciiLutMiss, &out) ||
                !engine.MatchFirst(L"zz\u00C9_END", &out) || out.patternId != 6)
            {
                LOG_ERR("[!] FAIL: SIMD Parity (Wide AsciiSetLut/Adaptive) on %s\n", SimdModeToString(mode));
                return false;
            }

            // 2B. Non-ASCII wchar_t Root Prefix (VerifyLiteralRun) & Root '*' Digraph / NextLut / DualBroadcast
            WideEngine      prefEng(WideEngine::PathSeparatorMode::Native, mode);
            WideEngine      digEng(WideEngine::PathSeparatorMode::Native, mode);
            WideEngine      nextLutEng(WideEngine::PathSeparatorMode::Native, mode);
            WideEngine      dualEng(WideEngine::PathSeparatorMode::Native, mode);
            WideAsciiEngine asciiWideEng(WideAsciiEngine::PathSeparatorMode::Native, mode);
            WideTurkishEng  turkishWideEng(WideTurkishEng::PathSeparatorMode::Native, mode);

            bool setupOk = AddDefaultPatternsAndCompile(prefEng,        { wideNonAsciiPrefPat }) &&
                           AddDefaultPatternsAndCompile(digEng,         { L"*\u00C9A_tail" }) &&
                           AddDefaultPatternsAndCompile(nextLutEng,     { L"*\u00E9a_tail", L"*\u00E9c_tail" }) &&
                           AddDefaultPatternsAndCompile(dualEng,        { L"*\u00E9_end", L"*\u00FC_end" }) &&
                           AddDefaultPatternsAndCompile(asciiWideEng,   { L"*target_0123456789_end" }) &&
                           AddDefaultPatternsAndCompile(turkishWideEng, { L"*istanbul*" });

            if (!setupOk ||
                !prefEng.MatchFirst(wideNonAsciiPrefHit, &out) || out.patternId != 1 ||
                prefEng.MatchFirst(wideNonAsciiPrefMiss, &out) ||
                !digEng.MatchFirst(wideNonAsciiDigHit, &out) || out.patternId != 1 ||
                digEng.MatchFirst(wideNonAsciiDigMiss, &out) ||
                !nextLutEng.MatchFirst(wideNonAsciiDigHit, &out) || out.patternId != 1 ||
                nextLutEng.MatchFirst(wideNonAsciiDigMiss, &out) ||
                !dualEng.MatchFirst(wideNonAsciiLutHit, &out) || out.patternId != 1 ||
                dualEng.MatchFirst(wideNonAsciiLutMiss, &out) ||
                !asciiWideEng.MatchFirst(wideAsciiDecoyHit, &out) || out.patternId != 1 ||
                asciiWideEng.MatchFirst(wideAsciiDecoyMiss, &out) ||
                !turkishWideEng.MatchFirst(L"xx\u0130STANBUL", &out) || out.patternId != 1 ||
                turkishWideEng.MatchFirst(L"xxISTANBUL", &out))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (Wide Non-ASCII / Turkish / AsciiFold) on %s\n", SimdModeToString(mode));
                return false;
            }
        }

        // 3. UTF-8 Case-Insensitive Parity (2-byte Latin-1 on all platforms + optional U+017F -> 'S' fold)
        {
            using Utf8Engine = Utf8CaseInsensitiveWildcardNfa<PatternContext>;
            Utf8Engine engine(Utf8Engine::PathSeparatorMode::Native, mode);

            if (!AddDefaultPatternsAndCompile(engine, { "*alpha", "*beta", "*secret_caf\xC3\xA9_end" }))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (UTF-8) Compile Failed on %s\n", SimdModeToString(mode));
                return false;
            }

            PatternContext out = {0};
            if (!engine.MatchFirst(utf8Hit, &out) || out.patternId != 3 ||
                engine.MatchFirst(utf8Miss, &out))
            {
                LOG_ERR("[!] FAIL: SIMD Parity (UTF-8) on %s\n", SimdModeToString(mode));
                return false;
            }

            if (supportsLongS)
            {
                if (!engine.MatchFirst(utf8LongSHit, &out) || out.patternId != 3)
                {
                    LOG_ERR("[!] FAIL: SIMD Parity (UTF-8 Long-S) on %s\n", SimdModeToString(mode));
                    return false;
                }
            }
        }
    }

    LOG_INFO("[+] PASS: Cross-Backend SIMD Parity (Scalar vs Host SIMD ISAs)\n");
    return true;
}

// -------------------------------------------------------------------------------------
// Validates cross-platform UTF-8 code-point semantics across Windows, macOS, and Linux:
//   - Multi-byte BMP (Latin-1, Cyrillic, Greek, CJK, Currency) & 4-byte supplementary
//   - Code-point-aware '?' and '*' across 1/2/3/4-byte sequences
//   - Byte-length-changing UTF-8 case folds (2-byte U+017F <-> 1-byte ASCII 'S' and
//     3-byte U+2C65 <-> 2-byte U+023A) across root prefixes, mid-Trie Radix
//     chains, dual-broadcast, and multi-exit SIMD LUTs
//   - Windows ('\\'), POSIX ('/'), Native, and Both path separator modes with UTF-8 paths
//   - Malformed RFC 3629 UTF-8 lossless sentinels (overlongs, surrogates, > U+10FFFF, EOF)
//   - C++20 char8_t UTF-8 engine instantiation (WildcardNfaU8 / CaseInsensitiveWildcardNfaU8)
// -------------------------------------------------------------------------------------
inline void RunUtf8SpecificCorrectnessTests(uint32_t& passedCount,
                                            uint32_t& failedCount)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    LOG_INFO("\n--- UTF-8 Specific Correctness Tests (Windows & macOS/Linux) ---\n");

    using Utf8CS   = NfaUtf8CaseSensitivePolicy<char>;
    using Utf8CI   = NfaUtf8CaseFoldPolicy<char>;
    using EngineCI = WildcardNfa<PatternContext, char, Utf8CI>;
    
    // 1. 2-byte Latin-1 Supplement (BMP): U+00E9 (C3 A9) <-> U+00C9 (C3 89), U+00FC (C3 BC) <-> U+00DC (C3 9C), U+00F1 (C3 B1) <-> U+00D1 (C3 91)
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("caf\xC3\xA9.txt", "caf\xC3\xA9.txt", 0, true,  "UTF-8 [CS] 2-Byte Latin-1 Exact Match")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("CAF\xC3\x89.TXT", "caf\xC3\xA9.txt", 0, false, "UTF-8 [CS] 2-Byte Latin-1 Case Mismatch")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("CAF\xC3\x89.TXT", "caf\xC3\xA9.txt", 0, true,  "UTF-8 [CI] 2-Byte Latin-1 Case-Fold Match (cafe)")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("M\xC3\x9C" "nchen_\xC3\x91.LOG", "m\xC3\xBC" "nchen_\xC3\xB1.log", 0, true, "UTF-8 [CI] 2-Byte Latin-1 Case-Fold Match (munchen_n)")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("caf\xC3\xA9", "caf?",  0, true,  "UTF-8 [CS] '?' Matches Single 2-Byte Code Point")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("caf\xC3\xA9", "caf??", 0, false, "UTF-8 [CS] '?" "?' Does Not Split 2-Byte Code Point")), passedCount, failedCount);

    // 2. 2-byte Cyrillic (U+043F..U+0442 <-> U+041F..U+0422) & Greek (U+03C3/U+03C2 <-> U+03A3)
    const char* cyrLower = "\xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82"; // Cyrillic lowercase (6 code points, 12 bytes)
    const char* cyrUpper = "\xD0\x9F\xD0\xA0\xD0\x98\xD0\x92\xD0\x95\xD0\xA2"; // Cyrillic uppercase (6 code points, 12 bytes)
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>(cyrLower, cyrLower, 0, true,  "UTF-8 [CS] 2-Byte Cyrillic Exact Match")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>(cyrUpper, cyrLower, 0, false, "UTF-8 [CS] 2-Byte Cyrillic Case Mismatch")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>(cyrLower, "??????", 0, true,  "UTF-8 [CS] Six '?' Match 6 Cyrillic Code Points (12 Bytes)")), passedCount, failedCount);

    const bool hasFullUnicodeLocale = (Utf8CI{}(0x043FU) == 0x041FU);
    if (hasFullUnicodeLocale)
    {
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>(cyrUpper, cyrLower, 0, true, "UTF-8 [CI] 2-Byte Cyrillic Case-Fold Match")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("\xCE\xA3", "\xCF\x83", 0, true, "UTF-8 [CI] Greek Sigma Case-Fold Match")), passedCount, failedCount);

        // One-way mapping (U+03C2 -> U+03A3) is present in POSIX towupper_l and Windows
        // LCMAP_LINGUISTIC_CASING, but intentionally omitted by Windows NTFS file-system casing.
        if (Utf8CI{}(0x03C2U) == 0x03A3U)
        {
            RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("\xCE\xA3", "\xCF\x82", 0, true, "UTF-8 [CI] Greek Final Sigma Case-Fold Match")), passedCount, failedCount);
        }
    }
    
    // 3. 3-byte CJK (U+4E2D U+6587 = E4 B8 AD E6 96 87) & Euro (U+20AC = E2 82 AC)
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xE4\xB8\xAD\xE6\x96\x87.txt", "??.txt",  0, true,  "UTF-8 [CS] Two '?' Match 2 CJK 3-Byte Code Points")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xE4\xB8\xAD\xE6\x96\x87.txt", "???.txt", 0, false, "UTF-8 [CS] Three '?' Reject 2 CJK 3-Byte Code Points")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("PRICE_100\xE2\x82\xAC", "price_100?", 0, true, "UTF-8 [CI] '?' Matches 3-Byte Euro Sign")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("doc_\xE4\xB8\xAD\xE6\x96\x87_REPORT.PDF", "*\xE4\xB8\xAD\xE6\x96\x87*report.pdf", 0, true, "UTF-8 [CI] Wildcard Surrounding 3-Byte CJK")), passedCount, failedCount);

    // 4. 4-byte Supplementary-Plane Emoji (U+1F600, U+1F680) & Mixed Byte Widths (1B + 2B + 3B + 4B)
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xF0\x9F\x98\x80", "?",    0, true,  "UTF-8 [CS] '?' Matches Single 4-Byte Emoji")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xF0\x9F\x98\x80", "????", 0, false, "UTF-8 [CS] Four '?' Reject Single 4-Byte Emoji")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("a\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x9A\x80", "????",  0, true,  "UTF-8 [CS] Mixed 1B+2B+3B+4B Matches Four '?'")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("a\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x9A\x80", "?????", 0, false, "UTF-8 [CS] Mixed 1B+2B+3B+4B Rejects Five '?'")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("LAUNCH_\xF0\x9F\x9A\x80_OK", "launch_*_ok", 0, true, "UTF-8 [CI] Wildcard Bridges 4-Byte Emoji")), passedCount, failedCount);

    // Supplementary-plane Unicode case-folding: Deseret U+10428 (F0 90 90 A8) <-> U+10400 (F0 90 90 80)
    if (Utf8CI{}(0x10428U) == 0x10400U)
    {
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xF0\x90\x90\x80", "\xF0\x90\x90\xA8", 0, false, "UTF-8 [CS] 4-Byte Deseret Case Mismatch")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("\xF0\x90\x90\x80", "\xF0\x90\x90\xA8", 0, true,  "UTF-8 [CI] 4-Byte Supplementary Deseret Case-Fold Match")), passedCount, failedCount);
    }

    // 5. UTF-8 Byte-Length-Changing Case Folding:
    //    - 2-byte U+017F (C5 BF) <-> 1-byte ASCII 'S'
    //    - 3-byte U+2C65 (E2 B1 A5) <-> 2-byte U+023A (C8 BA)
    // Tested via OS policy when supported, and unconditionally via a deterministic UTF-8
    // custom policy so VerifyMultiUnitRunFallback / Radix / SIMD skip paths always run.
    if (Utf8CI{}(0x017FU) == static_cast<uint32_t>('S'))
    {
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CS>("\xC5\xBF" "ystem", "system", 0, false, "UTF-8 [CS] 2-Byte Long-S Does Not Match ASCII 's'")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8CI>("\xC5\xBF" "ystem", "system", 0, true,  "UTF-8 [CI] 2-Byte Long-S Folds To 1-Byte ASCII 'S'")), passedCount, failedCount);
    }

    {
        struct Utf8ByteLengthChangeFunctor
        {
            inline uint32_t operator()(uint32_t cp) const noexcept
            {
                if (cp >= 'a' && cp <= 'z')
                {
                    return cp - 32U;
                }

                if (cp == 0x017FU) // 2-byte U+017F -> 1-byte ASCII 'S'
                {
                    return static_cast<uint32_t>('S');
                }

                if (cp == 0x2C65U) // 3-byte U+2C65 -> 2-byte U+023A
                {
                    return 0x023AU;
                }

                return cp;
            }
        };

        using Utf8LenChangePolicy = NfaCustomCasePolicy<char, Utf8ByteLengthChangeFunctor, true, true>;
        using LenChangeEngine     = WildcardNfa<PatternContext, char, Utf8LenChangePolicy>;

        RecordTestResult((RunSingleCorrectnessTest<char, Utf8LenChangePolicy>("\xC5\xBF" "ystem", "system", 0, true,
                                                                              "UTF-8 [Custom CI] 2-Byte Long-S Folds To 1-Byte ASCII 'S'")), passedCount, failedCount);
        RecordTestResult((RunSingleCorrectnessTest<char, Utf8LenChangePolicy>("\xC8\xBA" "_test", "\xE2\xB1\xA5" "_TEST", 0, true,
                                                                              "UTF-8 [Custom CI] 3-Byte U+2C65 Folds To 2-Byte U+023A")), passedCount, failedCount);

        // Exercises SIMD/SWAR root literal prefix verification returning -1 -> VerifyMultiUnitRunFallback
        std::string longAsciiPat = "abcdefghijklmnopqrstuvwxyz0123456789_system_prefix_0123456789_secret*";
        std::string longUtf8Hit  = "abcdefghijklmnopqrstuvwxyz0123456789_\xC5\xBF" "y\xC5\xBF" "tem_prefix_0123456789_\xC5\xBF" "ecret_tail";
        RecordTestResult((RunSingleCorrectnessTestView<char, Utf8LenChangePolicy>(longUtf8Hit, longAsciiPat, 0, true,
                                                                                  "UTF-8 [Custom CI] Long SIMD Prefix Fallback With 2-Byte Long-S -> 'S'")), passedCount, failedCount);

        // Exercises 2-byte Long-S -> 1-byte 'S' inside a mid-Trie Radix-compressed chain (2+ patterns -> rootPrefixLen == 0)
        {
            LenChangeEngine radixEngine(LenChangeEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext  out     = {0};
            bool            radixOk = AddDefaultPatternsAndCompile(radixEngine, { "a_ssssssssssss_end", "b_xxxxxxxxxxxx_end" }) &&
                                      (radixEngine.GetStateCount() == 6U) &&
                                      radixEngine.MatchFirst("a_\xC5\xBF\xC5\xBF" "ssssssssss_end", &out) && (out.patternId == 1) &&
                                      !radixEngine.MatchFirst("a_\xC5\xBF\xC5\xBF" "ssssssssss_en", &out);
            ReportTestResult(radixOk, "UTF-8 [Custom CI] Mid-Trie Radix Chain With 2-Byte Long-S -> 'S'", passedCount, failedCount);
        }

        // Exercises Root '*' Dual-Broadcast SIMD/SWAR stopping at non-ASCII lead byte 0xC5
        std::string starDualHit = std::string(70, 'x') + "\xC5\xBF" "ecret";
        RecordTestResult((RunSingleCorrectnessTestView<char, Utf8LenChangePolicy>(starDualHit, "*secret", 0, true,
                                                                                  "UTF-8 [Custom CI] Root '*' Dual-Broadcast Stops At 2-Byte Long-S")), passedCount, failedCount);

        // Exercises Root '*' Multi-Exit 64-byte SIMD LUT stopping at non-ASCII lead byte 0xC5
        {
            LenChangeEngine lutEngine(LenChangeEngine::PathSeparatorMode::Native, g_testConfig.simdMode);
            PatternContext  lutOut     = {0};
            std::string     lutUtf8Hit = std::string(70, 'x') + "\xC5\xBF" "ecret";

            bool lutOk = AddDefaultPatternsAndCompile(lutEngine, { "*alpha", "*beta", "*gamma", "*secret" }) &&
                         lutEngine.MatchFirst(lutUtf8Hit, &lutOut) &&
                         (lutOut.patternId == 4);
            ReportTestResult(lutOk, "UTF-8 [Custom CI] Root '*' Multi-Exit LUT Stops At 2-Byte Long-S", passedCount, failedCount);
        }
    }

    // Exercises SkipToNonAscii SIMD/SWAR when root '*' exits are strictly non-ASCII (>= 0x80)
    std::string skipToNonAsciiHit = std::string(70, 'x') + "\xC3\x89.TXT";
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(skipToNonAsciiHit, "*\xC3\xA9.txt", 0, true,
                                                                 "UTF-8 [CI] SkipToNonAscii SIMD/SWAR Lands On 2-Byte Accent")), passedCount, failedCount);

    // 6. Cross-Platform UTF-8 Path Separators (Windows '\\', POSIX '/', Native, and Both)
    const char* winUtf8Path    = "C:\\Users\\\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82\\Sub\\caf\xC3\xA9.txt";
    const char* winUtf8Pattern = "C:\\Users\\*\\caf\xC3\xA9.txt";
    const char* posixUtf8Path  = "/home/\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82/Sub/caf\xC3\xA9.txt";
    const char* posixUtf8Pat   = "/home/*/caf\xC3\xA9.txt";
    const char* mixedUtf8Path  = "C:\\Users/Sub\\caf\xC3\xA9.txt";
    const char* mixedUtf8Pat   = "C:\\*\\caf\xC3\xA9.txt";

    // Explicit Backslash mode (Windows paths verified on Windows, macOS, and Linux)
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(winUtf8Path, winUtf8Pattern, 0, true,
                                                                 "UTF-8 Windows Path [Backslash] Default Scope",
                                                                 EngineCI::PathSeparatorMode::Backslash)), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(winUtf8Path, winUtf8Pattern, 1, false,
                                                                 "UTF-8 Windows Path [Backslash] PathSegment Blocks '\\\\'",
                                                                 EngineCI::PathSeparatorMode::Backslash)), passedCount, failedCount);

    // Explicit Slash mode (macOS/Linux paths verified on Windows, macOS, and Linux)
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(posixUtf8Path, posixUtf8Pat, 0, true,
                                                                 "UTF-8 POSIX Path [Slash] Default Scope",
                                                                 EngineCI::PathSeparatorMode::Slash)), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(posixUtf8Path, posixUtf8Pat, 1, false,
                                                                 "UTF-8 POSIX Path [Slash] PathSegment Blocks '/'",
                                                                 EngineCI::PathSeparatorMode::Slash)), passedCount, failedCount);

    // Explicit Both mode (blocks both '\\' and '/' on all platforms)
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(mixedUtf8Path, mixedUtf8Pat, 1, false,
                                                                 "UTF-8 Mixed Path [Both] PathSegment Blocks '/' & '\\\\'",
                                                                 EngineCI::PathSeparatorMode::Both)), passedCount, failedCount);

    // OS-Native PathSeparatorMode verification
#if defined(_WIN32)
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(winUtf8Path, winUtf8Pattern, 1, false,
                                                                 "UTF-8 Native Mode (Windows) Blocks '\\\\'",
                                                                 EngineCI::PathSeparatorMode::Native)), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(posixUtf8Path, posixUtf8Pat, 1, true,
                                                                 "UTF-8 Native Mode (Windows) Allows '/' In PathSegment",
                                                                 EngineCI::PathSeparatorMode::Native)), passedCount, failedCount);
#else
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(posixUtf8Path, posixUtf8Pat, 1, false,
                                                                 "UTF-8 Native Mode (macOS/Linux) Blocks '/'",
                                                                 EngineCI::PathSeparatorMode::Native)), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>(winUtf8Path, winUtf8Pattern, 1, true,
                                                                 "UTF-8 Native Mode (macOS/Linux) Allows '\\\\' In PathSegment",
                                                                 EngineCI::PathSeparatorMode::Native)), passedCount, failedCount);
#endif

    // 7. Malformed RFC 3629 UTF-8 Lossless Sentinels & Boundary Rejection
    // Standalone invalid bytes (0xFF, 0x80) match themselves and never collide with U+FFFD (EF BF BD)
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("bad_\xFF_path", "bad_\xFF_path", 0, true,  "UTF-8 Malformed Raw 0xFF Exact Sentinel Match")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("bad_\xFF_path", "bad_\xEF\xBF\xBD_path", 0, false, "UTF-8 Malformed 0xFF Does Not Collide With U+FFFD")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CI>("bad_\x80_path", "BAD_\x80_PATH", 0, true,  "UTF-8 [CI] Malformed Trail Byte 0x80 Preserved")), passedCount, failedCount);

    // Overlong 2-byte '/' (C0 AF) must NOT decode to ASCII '/' and counts as 2 invalid sentinel bytes
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xC0\xAF", "/",  0, false, "UTF-8 Rejects Overlong 2-Byte '/' (C0 AF)")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xC0\xAF", "??", 0, true,  "UTF-8 Overlong Sequence Emits 2 Sentinel Units")), passedCount, failedCount);

    // UTF-16 Surrogate U+D800 (ED A0 80) must be rejected as 3 malformed sentinel bytes
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xED\xA0\x80", "?",   0, false, "UTF-8 Rejects Surrogate U+D800 As Single Code Point")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xED\xA0\x80", "???", 0, true,  "UTF-8 Surrogate U+D800 Emits 3 Sentinel Units")), passedCount, failedCount);

    // Out-of-range > U+10FFFF (F4 90 80 80) must be rejected as 4 malformed sentinel bytes
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xF4\x90\x80\x80", "?",    0, false, "UTF-8 Rejects > U+10FFFF As Single Code Point")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("\xF4\x90\x80\x80", "????", 0, true,  "UTF-8 > U+10FFFF Emits 4 Sentinel Units")), passedCount, failedCount);

    // Truncated 3-byte sequence at EOF (E4 B8) must safely consume 2 bytes without out-of-bounds read
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("abc\xE4\xB8", "abc??", 0, true,  "UTF-8 Truncated Multi-Byte Sequence At EOF Safe")), passedCount, failedCount);
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>("abc\xE4\xB8", "abc?",  0, false, "UTF-8 Truncated Multi-Byte Sequence Not Single '?'")), passedCount, failedCount);

    // Embedded NUL byte safety inside UTF-8 buffers
    const char nulText[] = { 'a', '\0', '\xC3', '\xA9', 'b' };
    const char nulPat[]  = { 'a', '\0', '?', 'b' };
    RecordTestResult((RunSingleCorrectnessTestView<char, Utf8CS>(std::string_view(nulText, sizeof(nulText)),
                                                                 std::string_view(nulPat, sizeof(nulPat)),
                                                                 0,
                                                                 true,
                                                                 "UTF-8 Embedded NUL Byte With Multi-Byte Code Point")), passedCount, failedCount);

    // 8. C++20 char8_t UTF-8 Engine Sanity Check (native char8_t arrays, strict-aliasing safe)
    {
        using U8Engine = CaseInsensitiveWildcardNfaU8<PatternContext>;
        U8Engine u8Engine(U8Engine::PathSeparatorMode::Native, g_testConfig.simdMode);

        constexpr char8_t u8Pat[]  = { u8'c', u8'a', u8'f', static_cast<char8_t>(0xC3), static_cast<char8_t>(0xA9), u8'*' };
        constexpr char8_t u8Text[] = { u8'C', u8'A', u8'F', static_cast<char8_t>(0xC3), static_cast<char8_t>(0x89), u8'_',
                                       static_cast<char8_t>(0xF0), static_cast<char8_t>(0x9F), static_cast<char8_t>(0x9A), static_cast<char8_t>(0x80) };
        PatternContext    ctx      = {777};
        PatternContext    out      = {0};

        bool u8Ok = (u8Engine.AddPattern(u8Pat, sizeof(u8Pat), U8Engine::WildcardScope::Default, ctx) == U8Engine::Status::Success) &&
                    (u8Engine.Compile() == U8Engine::Status::Success) &&
                    u8Engine.MatchFirst(u8Text, sizeof(u8Text), &out) &&
                    (out.patternId == 777);
        ReportTestResult(u8Ok, "C++20 char8_t UTF-8 Case-Insensitive Match", passedCount, failedCount);
    }
}

#define EXECUTE_CORRECTNESS_SUITE(CharType, PolicyType, STR, passedCount, failedCount)                                                                                         \
    do                                                                                                                                                                         \
    {                                                                                                                                                                          \
        constexpr bool isCI = PolicyType::isCaseInsensitive;                                                                                                                   \
        auto check = [&](const CharType* text, const CharType* pat, uint8_t scope, bool expect, const char* name)                                                              \
        {                                                                                                                                                                      \
            RecordTestResult((RunSingleCorrectnessTest<CharType, PolicyType>(text, pat, scope, expect, name)), passedCount, failedCount);                                      \
        };                                                                                                                                                                     \
        check(STR("file.txt"), STR("file.txt"), 0, true, "Exact Literal Match");                                                                                               \
        check(STR("file.txt"), STR("*.txt"), 0, true, "Wildcard Prefix Match");                                                                                                \
        check(STR("prefix_file.txt"), STR("prefix*"), 0, true, "Wildcard Suffix Match");                                                                                       \
        check(STR("my_cool_file.txt"), STR("*cool*"), 0, true, "Wildcard Middle Match");                                                                                       \
        check(STR("a"), STR("?"), 0, true, "Single Any (?) Match");                                                                                                            \
        check(STR("ab"), STR("?"), 0, false, "Single Any (?) Mismatch on Length");                                                                                             \
        check(STR("abc"), STR("a?c"), 0, true, "Single Any (?) Middle");                                                                                                       \
        check(STR("Upper.TXT"), STR("upper.txt"), 0, isCI, isCI ? "Case Insensitivity Check (Match)" : "Case Sensitivity Check (Mismatch)");                                   \
        check(STR(PATH_FILE), STR(PATH_FILE_PAT), 0, true, "Wildcard Default Scope (Allows Path Segment)");                                                                    \
        check(STR(PATH_FILE), STR(PATH_FILE_PAT), 1, false, "Wildcard Path Segment Scope (Blocks Path Segment)");                                                              \
        check(STR("ExactCase.TXT"), STR("ExactCase.TXT"), 0, true, "Mixed-Case Exact Match");                                                                                  \
        check(STR("ExactStringTestMatch"), STR("ExactStringTestMatch"), 0, true, "Exact String Check (Match)");                                                                \
        check(STR("ExactStringTestMatch"), STR("ExactStringMismatch"), 0, false, "Exact String Check (Mismatch)");                                                             \
        check(STR("a_z_test"), STR("A_Z_TEST"), 0, isCI, "Boundary Transformation ('a' and 'z')");                                                                             \
        check(STR("`a{z`a{z"), STR("`A{Z`A{Z"), 0, isCI, "Adjacent Exclusion ('`' and '{')");                                                                                  \
        check(STR("abcdefgh"), STR("ABCDEFGH"), 0, isCI, "Full Block Transformation");                                                                                         \
        check(STR("!@#$[]{}"), STR("!@#$[]{}"), 0, true, "Full Block Exclusion");                                                                                              \
        check(STR(""), STR(""), 0, true, "Zero-Length Exact Match");                                                                                                           \
        check(STR(""), STR("*"), 0, true, "Zero-Length Wildcard Match");                                                                                                       \
        check(STR("a"), STR(""), 0, false, "Zero-Length Pattern Mismatch");                                                                                                    \
        check(STR("a"), STR("a*"), 0, true, "Suffix Wildcard on Single Char");                                                                                                 \
        check(STR("abcdef"), STR("a*f"), 0, true, "Boundary Wildcard Match");                                                                                                  \
        check(STR("abcdef"), STR("a*z"), 0, false, "Boundary Wildcard Mismatch");                                                                                              \
        check(STR("abc"), STR("????"), 0, false, "Too Many Wildcards (?)");                                                                                                    \
        check(STR("abc"), STR("??"), 0, false, "Too Few Wildcards (?)");                                                                                                       \
        check(STR("a1b2c3d4"), STR("a?b?c?d?"), 0, true, "Alternating Wildcards (?)");                                                                                         \
        check(STR("hello"), STR("**hello**"), 0, true, "Redundant Asterisks (*)");                                                                                             \
        check(STR("hello"), STR("*h*e*l*l*o*"), 0, true, "Scattered Asterisks (*)");                                                                                           \
        check(STR(PATH_TEST), STR(PATH_TEST_PAT), 1, false, "Strict Path Wildcard Multiple Slashes (Path Segment Scope)");                                                     \
        check(STR(PATH_TEST), STR(PATH_TEST_PAT), 0, true, "Path Wildcard Multiple Slashes (Default Scope)");                                                                  \
        check(STR("a*b"), STR("a|*b"), 0, true, "Escape Character (Escaped *)");                                                                                               \
        check(STR("a?b"), STR("a|?b"), 0, true, "Escape Character (Escaped ?)");                                                                                               \
        check(STR("a|b"), STR("a||b"), 0, true, "Escape Character (Escaped |)");                                                                                               \
        check(STR("a*b"), STR("a|?b"), 0, false, "Escape Character (Mismatch on Escaped)");                                                                                    \
        check(STR("abc"), STR("a|*c"), 0, false, "Escape Character (Literal mismatch against wildcard)");                                                                      \
        check(STR("abc|"), STR("abc|"), 0, true, "Escape Character (Dangling Escape)");                                                                                        \
        check(STR("a|x"), STR("a|x"), 0, true, "Escape Character (Unrecognized Escape acts as literal)");                                                                      \
        check(STR("a|*b"), STR("a|||*b"), 0, true, "Escape Character (Consecutive Interleaved Escapes)");                                                                      \
        check(STR("A*B"), STR("a|*b"), 0, isCI, "Escape Character (Escaped Wildcard Case Policy)");                                                                            \
        check(STR("a|b"),    STR("a||*b"),  0, true,  "Escape Character (Escaped | + Live * Zero-Length)");                                                                    \
        check(STR("a|xyzb"), STR("a||*b"),  0, true,  "Escape Character (Escaped | + Live * Multi-Char)");                                                                     \
        check(STR("a*b"),    STR("a||*b"),  0, false, "Escape Character (Escaped | + Live * Rejects Missing |)");                                                              \
        check(STR("a|xb"),   STR("a||?b"),  0, true,  "Escape Character (Escaped | + Live ? Match)");                                                                          \
        check(STR("a|b"),    STR("a||?b"),  0, false, "Escape Character (Escaped | + Live ? Rejects Empty)");                                                                  \
        check(STR("|"),      STR("|"),      0, true,  "Escape Character (Standalone Dangling |)");                                                                             \
        check(STR(""),       STR("|"),      0, false, "Escape Character (Standalone | Rejects Empty)");                                                                        \
        check(STR("||"),     STR("|||"),    0, true,  "Escape Character (Escaped || + Dangling |)");                                                                           \
        check(STR("||"),     STR("||||"),   0, true,  "Escape Character (Double Escaped ||||)");                                                                               \
        check(STR("|||"),    STR("||||"),   0, false, "Escape Character (Double Escaped |||| Rejects 3 Pipes)");                                                               \
        check(STR("abc*"),   STR("*|*"),    0, true,  "Escape Character (Live * + Escaped * Match)");                                                                          \
        check(STR("abc"),    STR("*|*"),    0, false, "Escape Character (Live * + Escaped * Does Not Collapse)");                                                              \
        check(STR("*abc"),   STR("|**"),    0, true,  "Escape Character (Escaped * + Live * Match)");                                                                          \
        check(STR("abc"),    STR("|**"),    0, false, "Escape Character (Escaped * + Live * Rejects Missing *)");                                                              \
        check(STR("**"),     STR("|*|*"),   0, true,  "Escape Character (Consecutive Escaped Stars)");                                                                         \
        check(STR("*"),      STR("|*|*"),   0, false, "Escape Character (Consecutive Escaped Stars Rejects Single)");                                                          \
        check(STR("axb"), STR("a*?b"), 0, true, "Mixed Wildcards (*?) Match");                                                                                                 \
        check(STR("ab"), STR("a*?b"), 0, false, "Mixed Wildcards (*?) Length Mismatch");                                                                                       \
        check(STR("axyzb"), STR("a?*b"), 0, true, "Mixed Wildcards (?*) Match");                                                                                               \
        check(STR(""), STR("?"), 0, false, "Single Any (?) against Empty String");                                                                                             \
        check(STR(PATH_AB), STR("a?b"), 1, false, "Scope Path Segment blocks Single Any (?)");                                                                                 \
        check(STR(PATH_FILE_SINGLE),    STR(PATH_FILE_PAT), 1, true,  "Wildcard Path Segment Scope (Matches Single Segment)");                                                 \
        check(STR(PATH_FILE_EMPTY_SEG), STR(PATH_FILE_PAT), 1, true,  "Wildcard Path Segment Scope (Matches Empty Segment)");                                                  \
        check(STR(PATH_TEST_SINGLE),    STR(PATH_TEST_PAT), 1, true,  "Strict Path Wildcard Single Slash (Path Segment Scope)");                                               \
        check(STR("axb"),               STR("a?b"),         1, true,  "Scope Path Segment Allows Non-Separator Single Any (?)");                                               \
        check(STR(PATH_AB_OTHER),       STR("a?b"),         1, true,  "Native Path Segment Allows Non-Native Separator (?)");                                                  \
        check(STR(PATH_AB_OTHER),       STR("a*b"),         1, true,  "Native Path Segment Allows Non-Native Separator (*)");                                                  \
        check(STR("short"), STR("muchlongerpattern"), 0, false, "Length Bounds Fast-Fail");                                                                                    \
        check(STR("123456789"), STR("123456789"), 0, true, "SWAR Unaligned Tail Check (Match)");                                                                               \
        check(STR("123456789"), STR("123456780"), 0, false, "SWAR Unaligned Tail Check (Mismatch)");                                                                           \
        check(STR("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_12_suffix"), STR("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_12*"), 0, true, "65-Char Prefix Boundary Match (AVX-512 Tail + 1)"); \
        check(STR("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_1X_suffix"), STR("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_12*"), 0, false, "65-Char Prefix Boundary Mismatch (Tail Loop Rejection)"); \
        check(STR("abc"), STR("abc*abc"), 0, false, "Prefix/Tail Overlap: Under-Length Fast-Fail");                                                                            \
        check(STR("abcabc"), STR("abc*abc"), 0, true, "Prefix/Tail Overlap: Boundary Minimal Match");                                                                          \
        check(STR("abc_middle_abc"), STR("abc*abc"), 0, true, "Prefix/Tail Overlap: Full Match");                                                                              \
        RecordTestResult((RunEmptyEngineTest<CharType, PolicyType>(STR("FastExitCheck"))), passedCount, failedCount);                                                          \
        RecordTestResult((RunClearLifecycleTest<CharType, PolicyType>(STR("flush.txt"), STR("flush.txt"))), passedCount, failedCount);                                         \
        RecordTestResult((RunMultiPatternCorrectnessTest<CharType, PolicyType>(STR("*.txt"), STR("file.txt"), STR("file.txt"))), passedCount, failedCount);                    \
        RecordTestResult((RunMatchAllSeveralPatternsTest<CharType, PolicyType>(STR("*.txt"), STR("test.*"), STR("*.log"), STR("te*xt"), STR("test.txt"))), passedCount, failedCount); \
        RecordTestResult((RunFifoCollisionOrderTest<CharType, PolicyType>()), passedCount, failedCount);                                                                       \
        RecordTestResult((RunSimdBoundaryAndMultiExitLutTest<CharType, PolicyType>()), passedCount, failedCount);                                                              \
    } while (0)

// -------------------------------------------------------------------------------------
// Validates truth table against multiple wildcard constraints for a specific char type.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT>
inline void RunCorrectnessForType(uint32_t& passedCount,
                                  uint32_t& failedCount)
{
    const char* typeName = std::is_same_v<CharT, char> ? "char" : "wchar_t";
    LOG_INFO("\n--- Correctness Tests (%s) ---\n", typeName);

    if constexpr (std::is_same_v<CharT, wchar_t>)
    {
        RunPolicySuite("NfaUnicodeCaseFoldPolicy<wchar_t>", passedCount, failedCount, [&]()
        {
            EXECUTE_CORRECTNESS_SUITE(wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t>, WIDEN_STRING, passedCount, failedCount);
        });

        RunPolicySuite("NfaCaseSensitivePolicy<wchar_t>", passedCount, failedCount, [&]()
        {
            EXECUTE_CORRECTNESS_SUITE(wchar_t, NfaCaseSensitivePolicy<wchar_t>, WIDEN_STRING, passedCount, failedCount);
        });

        RecordTestResult(RunCustomFunctorCorrectnessTest(), passedCount, failedCount);

        RunPolicySuite("Unicode (wchar_t / char16_t / char32_t) Specific Suite", passedCount, failedCount, [&]()
        {
            RunWCharSpecificCorrectnessTests(passedCount, failedCount);
        });
    }
    else
    {
        RunPolicySuite("NfaCaseSensitivePolicy<char>", passedCount, failedCount, [&]()
        {
            EXECUTE_CORRECTNESS_SUITE(char, NfaCaseSensitivePolicy<char>, NARROW_STRING, passedCount, failedCount);
        });

        RunPolicySuite("NfaAsciiCaseFoldPolicy<char>", passedCount, failedCount, [&]()
        {
            EXECUTE_CORRECTNESS_SUITE(char, NfaAsciiCaseFoldPolicy<char>, NARROW_STRING, passedCount, failedCount);
        });

        RecordTestResult(RunAsciiPolicyRejectionTest(), passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Validates standard and multi-byte UTF-8 correctness suites across both case policies.
// -------------------------------------------------------------------------------------
inline void RunCorrectnessForUtf8(uint32_t& passedCount,
                                  uint32_t& failedCount)
{
    LOG_INFO("\n--- Correctness Tests (UTF-8) ---\n");

    RunPolicySuite("NfaUtf8CaseSensitivePolicy<char>", passedCount, failedCount, [&]()
    {
        EXECUTE_CORRECTNESS_SUITE(char, NfaUtf8CaseSensitivePolicy<char>, NARROW_STRING, passedCount, failedCount);
    });

    RunPolicySuite("NfaUtf8CaseFoldPolicy<char>", passedCount, failedCount, [&]()
    {
        EXECUTE_CORRECTNESS_SUITE(char, NfaUtf8CaseFoldPolicy<char>, NARROW_STRING, passedCount, failedCount);
    });

    RunPolicySuite("UTF-8 Specific & Multi-Byte Suite", passedCount, failedCount, [&]()
    {
        RunUtf8SpecificCorrectnessTests(passedCount, failedCount);
    });
}

// -------------------------------------------------------------------------------------
// Top-level correctness test entry point executing character-type suites (wchar_t,
// char, UTF-8) according to TestSuiteConfig, followed by structural, Radix,
// partitioning, Path B/C, ScratchPool, fuzz, path-scope, escape, and SIMD parity tests.
// -------------------------------------------------------------------------------------
inline void RunAllCorrectnessTests(TestSuiteConfig* config,
                                   uint32_t&        outTotalPassed,
                                   uint32_t&        outTotalFailed)
{
    uint32_t passedCount = 0;
    uint32_t failedCount = 0;

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Both ||
        config->stringType == StringTestType::WChar)
    {
        RunCorrectnessForType<wchar_t>(passedCount, failedCount);
    }

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Both ||
        config->stringType == StringTestType::Char)
    {
        RunCorrectnessForType<char>(passedCount, failedCount);
    }

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Utf8)
    {
        RunCorrectnessForUtf8(passedCount, failedCount);
    }

    LOG_INFO("\n--- NFA Structural, Radix, Partitioning, Path C, ScratchPool & SIMD Parity Tests ---\n");

    RunPolicySuite("NFA Structural, Radix, Partitioning, Path C, ScratchPool, MinMatchLength & SIMD Parity Suite",
                   passedCount,
                   failedCount,
                   [&]()
    {
        RunRadixAndTurkishCorrectnessTests(passedCount, failedCount);
        RunPartitionAndLeadingAnyStrippingTests(passedCount, failedCount);
        RecordTestResult(RunPermanentStarSubsumptionTest(), passedCount, failedCount);
        RecordTestResult(RunSuperMaskConcurrencyStressTest(), passedCount, failedCount);
        RunHyperMaskPathCCorrectnessTests(passedCount, failedCount);
        RunHyperMaskMaxCapacityTests(passedCount, failedCount);
        RunScratchPoolConcurrentTrimAndChurnTests(passedCount, failedCount);
        RunWildcardNfaScratchAndReentrancyTests(passedCount, failedCount);
        RunDifferentialFuzzOracleTests(passedCount, failedCount);
        RunUtf16AndUtf8SimdBoundaryTests(passedCount, failedCount);
        RunApiLifecycleAndTypeTraitTests(passedCount, failedCount);
        RunTierAndDynamicSkipBoundaryTests(passedCount, failedCount);
        RunCustomPolicyMatrixTests(passedCount, failedCount);
        RunPathSegmentComprehensiveTests(passedCount, failedCount);
        RunEscapeCharacterComprehensiveTests(passedCount, failedCount);
        RecordTestResult(RunSimdBackendParityTest(), passedCount, failedCount);
    });

    if (failedCount == 0)
    {
        LOG_INFO("\n[+] ALL CORRECTNESS TESTS SUCCEEDED (%u passed)\n", passedCount);
    }
    else
    {
        LOG_ERR("\n[!] SOME CORRECTNESS TESTS FAILED (%u passed, %u failed)\n", passedCount, failedCount);
    }

    outTotalPassed += passedCount;
    outTotalFailed += failedCount;
}

inline void RunAllCorrectnessTests(TestSuiteConfig* config)
{
    uint32_t totalPassed = 0;
    uint32_t totalFailed = 0;
    RunAllCorrectnessTests(config, totalPassed, totalFailed);
}
