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
// Test suite Entry Point for WildcardNfa
// -------------------------------------------------------------------------------------
#include <atomic>
#include <csignal>
#include <cstring>
#include <thread>
#include <vector>
#include "wild_card_matcher_test.h"

// -------------------------------------------------------------------------------------
// Globals
// -------------------------------------------------------------------------------------
std::atomic<int> g_abortTests{ 0 };
TestSuiteConfig  g_testConfig{ .runCorrectness = true,
                               .runPerformance = true,
                               .stringType     = StringTestType::All,
                               .simdMode       = SimdMode::Auto };

// -------------------------------------------------------------------------------------
// Suite Execution State Aggregating Pass/Fail Counts Across One or More SIMD Runs
// -------------------------------------------------------------------------------------
struct SuiteRunState
{
    TestSuiteConfig* config;       // Active suite configuration
    bool             sweepAllSimd; // When true, runs every host-supported SIMD backend sequentially
    uint32_t         totalPassed;  // Aggregated passing test count across all executed runs
    uint32_t         totalFailed;  // Aggregated failing test count across all executed runs
};

// -------------------------------------------------------------------------------------
// Signal Handling for Graceful Abort
// -------------------------------------------------------------------------------------
void SignalHandler(int signalNumber)
{
    if (signalNumber == SIGINT || signalNumber == SIGTERM)
    {
        LOG_INFO("\n[!] Abort requested. Signaling worker threads...\n");
        g_abortTests.store(1, std::memory_order_release);
    }
}

// -------------------------------------------------------------------------------------
// Prints command-line usage instructions.
// -------------------------------------------------------------------------------------
static void PrintUsage(const char* programName)
{
    LOG_INFO("Usage: %s [options]\n", programName);
    LOG_INFO("Options:\n");
    LOG_INFO("  --type=char|wchar|utf8|both|all                Character/encoding suites to run (default: all)\n");
    LOG_INFO("  --simd=auto|scalar|sse41|avx2|avx512|neon|all  SIMD backend selection or full host sweep (default: auto)\n");    
    LOG_INFO("  --mode=all|correctness|perf                    Test phase selection (default: all)\n");
    LOG_INFO("  --list-simd                                    Display host CPU, P-core topology, and SIMD backends\n");
    LOG_INFO("  --help, -h                                     Show this help message\n\n");
}

// -------------------------------------------------------------------------------------
// Logs host CPU model, detected P-core thread count, and supported SIMD backends.
// -------------------------------------------------------------------------------------
static void PrintHostCapabilities()
{
    const std::vector<PCoreInfo> pCores   = GetPhysicalPCores();
    const SimdMode               bestMode = WildcardNfaDetail::DetectBestSimdMode();

    const SimdMode allModes[] =
    {
        SimdMode::Scalar,
        SimdMode::Sse41,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Neon
    };

    LOG_INFO("\n=========================================================================================\n");
    LOG_INFO("Host CPU         : %s\n", cpu_name().c_str());
    LOG_INFO("P-Core Threads   : %zu\n", pCores.size());
    LOG_INFO("Best SIMD Mode   : %s\n", SimdModeToString(bestMode));
    LOG_INFO("Supported Modes  :");

    for (SimdMode mode : allModes)
    {
        if (WildcardNfaDetail::IsSimdModeSupported(mode))
        {
            LOG_INFO(" %s", SimdModeToString(mode));
        }
    }

    LOG_INFO("\n=========================================================================================\n\n");
}

// -------------------------------------------------------------------------------------
// Executes correctness and/or performance suites for a single SIMD backend and
// accumulates pass/fail counters for CI exit-code reporting.
// -------------------------------------------------------------------------------------
static void ExecuteSingleBackendRun(TestSuiteConfig* config,
                                    uint32_t&        totalPassed,
                                    uint32_t&        totalFailed)
{
    SimdMode requestedMode = config->simdMode;
    SimdMode activeMode    = WildcardNfaDetail::ResolveSimdMode(requestedMode);
    SimdMode bestHostMode  = WildcardNfaDetail::DetectBestSimdMode();

    LOG_INFO("\n");
    LOG_INFO("=========================================================================================\n");
    LOG_INFO("                 CPU: %s\n", cpu_name().c_str());
    LOG_INFO("                 SIMD: Active=%s | Requested=%s | HostBest=%s\n",
             SimdModeToString(activeMode),
             SimdModeToString(requestedMode),
             SimdModeToString(bestHostMode));
    LOG_INFO("=========================================================================================\n");

    LOG_INFO("\n=========================================================================================\n");
    LOG_INFO("                         WILDCARDNFA TEST SUITE\n");
    LOG_INFO("=========================================================================================\n");

    // 1. Correctness Suite (delegates directly to wild_card_matcher_correctness_test.h)
    if (config->runCorrectness && g_abortTests.load(std::memory_order_acquire) == 0)
    {
        RunAllCorrectnessTests(config, totalPassed, totalFailed);
    }

    // 2. Performance Suite
    if (config->runPerformance && g_abortTests.load(std::memory_order_acquire) == 0)
    {
        LOG_INFO("\n=========================================================================================\n");
        LOG_INFO("--- Performance Tests (Throughput) ---\n");
        LOG_INFO("=========================================================================================\n");

        uint32_t perfPassed = 0;
        uint32_t perfFailed = 0;

        if (config->stringType == StringTestType::All ||
            config->stringType == StringTestType::Both ||
            config->stringType == StringTestType::WChar)
        {
            RunPerformanceForType<wchar_t>(perfPassed, perfFailed);
        }

        if (config->stringType == StringTestType::All ||
            config->stringType == StringTestType::Both ||
            config->stringType == StringTestType::Char)
        {
            RunPerformanceForType<char>(perfPassed, perfFailed);
        }

        if (config->stringType == StringTestType::All ||
            config->stringType == StringTestType::Utf8)
        {
            RunPerformanceForUtf8(perfPassed, perfFailed);
        }

        totalPassed += perfPassed;
        totalFailed += perfFailed;

        if (perfFailed == 0)
        {
            LOG_INFO("\n[+] ALL PERFORMANCE TESTS SUCCEEDED (%u passed)\n", perfPassed);
        }
        else
        {
            LOG_ERR("\n[!] SOME PERFORMANCE TESTS FAILED (%u passed, %u failed)\n", perfPassed, perfFailed);
        }
    }
}

// -------------------------------------------------------------------------------------
// Master worker routine executed on a dedicated thread.
// -------------------------------------------------------------------------------------
static void ExecuteSuiteRun(SuiteRunState* state)
{
    set_high_priority();

    std::vector<SimdMode> modesToRun;

    if (state->sweepAllSimd)
    {
        const SimdMode allModes[] =
        {
            SimdMode::Scalar,
            SimdMode::Sse41,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Neon
        };

        for (SimdMode mode : allModes)
        {
            if (WildcardNfaDetail::IsSimdModeSupported(mode))
            {
                modesToRun.push_back(mode);
            }
        }
    }
    else
    {
        modesToRun.push_back(state->config->simdMode);
    }

    for (SimdMode mode : modesToRun)
    {
        if (g_abortTests.load(std::memory_order_acquire) != 0)
        {
            break;
        }

        state->config->simdMode = mode;
        ExecuteSingleBackendRun(state->config, state->totalPassed, state->totalFailed);
    }

    LOG_INFO("\n--- All Tests Finished (Total Passed: %u, Total Failed: %u) ---\n\n",
             state->totalPassed,
             state->totalFailed);

    FlushLogs();
}

// -------------------------------------------------------------------------------------
// Entry Point
// -------------------------------------------------------------------------------------
int main(int   argc,
         char* argv[])
{
    // Register console abort signals
    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    bool sweepAllSimd = false;
    bool listSimdOnly = false;

    // Parse command line arguments for string type, SIMD backend, and test mode selection
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--type=char") == 0)
        {
            g_testConfig.stringType = StringTestType::Char;
        }
        else if (std::strcmp(argv[i], "--type=wchar") == 0)
        {
            g_testConfig.stringType = StringTestType::WChar;
        }
        else if (std::strcmp(argv[i], "--type=utf8") == 0)
        {
            g_testConfig.stringType = StringTestType::Utf8;
        }
        else if (std::strcmp(argv[i], "--type=both") == 0)
        {
            g_testConfig.stringType = StringTestType::Both;
        }
        else if (std::strcmp(argv[i], "--type=all") == 0)
        {
            g_testConfig.stringType = StringTestType::All;
        }
        else if (std::strcmp(argv[i], "--simd=auto") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Auto;
        }
        else if (std::strcmp(argv[i], "--simd=scalar") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Scalar;
        }
        else if (std::strcmp(argv[i], "--simd=sse41") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Sse41;
        }
        else if (std::strcmp(argv[i], "--simd=avx2") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Avx2;
        }
        else if (std::strcmp(argv[i], "--simd=avx512") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Avx512;
        }
        else if (std::strcmp(argv[i], "--simd=neon") == 0)
        {
            sweepAllSimd          = false;
            g_testConfig.simdMode = SimdMode::Neon;
        }
        else if (std::strcmp(argv[i], "--simd=all") == 0)
        {
            sweepAllSimd = true;
        }
        else if (std::strcmp(argv[i], "--mode=correctness") == 0)
        {
            g_testConfig.runCorrectness = true;
            g_testConfig.runPerformance = false;
        }
        else if (std::strcmp(argv[i], "--mode=perf") == 0)
        {
            g_testConfig.runCorrectness = false;
            g_testConfig.runPerformance = true;
        }
        else if (std::strcmp(argv[i], "--mode=all") == 0)
        {
            g_testConfig.runCorrectness = true;
            g_testConfig.runPerformance = true;
        }
        else if (std::strcmp(argv[i], "--list-simd") == 0)
        {
            listSimdOnly = true;
        }
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0)
        {
            PrintUsage(argv[0]);
            return 0;
        }
        else
        {
            LOG_ERR("[!] Unknown argument: %s\n", argv[i]);
            PrintUsage(argv[0]);
            return 2;
        }
    }

    if (listSimdOnly)
    {
        PrintHostCapabilities();
        return 0;
    }

    PrintUsage(argv[0]);
    LOG_INFO("Running WildcardNfa Test Suite.\n");

    // Warn if an explicit SIMD backend is requested that the host CPU/OS does not support
    if (!sweepAllSimd &&
        g_testConfig.simdMode != SimdMode::Auto &&
        !WildcardNfaDetail::IsSimdModeSupported(g_testConfig.simdMode))
    {
        LOG_INFO("[!] WARNING: Requested SIMD mode (%s) is not supported on this host. Engine will clamp to %s mode.\n\n",
                 SimdModeToString(g_testConfig.simdMode),
                 SimdModeToString(WildcardNfaDetail::DetectBestSimdMode()));
    }

    SuiteRunState runState{
        .config       = &g_testConfig,
        .sweepAllSimd = sweepAllSimd,
        .totalPassed  = 0,
        .totalFailed  = 0
    };

    // Launch master test & benchmark execution thread
    std::thread masterThread(ExecuteSuiteRun,
                             &runState);

    if (masterThread.joinable())
    {
        masterThread.join();
    }

    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return 130;
    }

    return (runState.totalFailed == 0) ? 0 : 1;
}