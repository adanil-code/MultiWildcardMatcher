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
// File:    wild_card_matcher_test.h
// Purpose: High-throughput performance benchmark suite, OS/CPU P-core topology & thread
//          affinity harness, and top-level RunTests() entry point for WildcardNfa across
//          narrow (char), wide (wchar_t), and code-point-aware UTF-8 engines. Evaluates
//          single-target hot-cache and >LLC cold-corpus throughput/latency (1T & multi-
//          threaded physical P-core scaling) across pathological wildcards, realistic
//          OS/UTF-8 file paths, prose boundaries, non-ASCII UTF-8 skipping, Radix exact
//          literals, and uncompressed Path C workloads, comparing MatchAll/MatchFirst
//          with both ScratchPool and caller-owned WildcardNfaScratch modes.
//
//          Transitively includes wild_card_matcher_correctness_test.h so existing
//          callers including wild_card_matcher_test.h run both correctness and
//          performance suites with zero caller changes.
// -------------------------------------------------------------------------------------
#pragma once

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <algorithm>
#include <bit>
#include <chrono>

#include "wild_card_matcher_correctness_test.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <pthread.h>
#include <fstream>
#include <map>
#include <sys/resource.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/types.h>
#include <sys/sysctl.h>
#include <sys/resource.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#ifndef COMPILER_BARRIER
// Compiler-only barrier (emits zero hardware fence instructions on x64 and ARM64)
#define COMPILER_BARRIER() std::atomic_signal_fence(std::memory_order_seq_cst)
#endif

constexpr uint32_t MaxTestThreads = 64;

// Context tracking state for individual test worker threads
struct TestWorkerContext
{
    uint32_t           threadId;    // Unique identifier assigned to the worker thread
    std::atomic<bool>* startEvent;  // Event used to synchronize thread startup
    std::atomic<bool>* stopFlag;    // Shared flag signaling all threads to safely terminate
    void*              userContext; // Opaque pointer to user-defined test state data
};

using TestWorkerFunc = void (*)(TestWorkerContext* context);

// Manager handling thread pooling and synchronization
struct TestThreadManager
{
    std::vector<std::thread> threads;                  // Array of thread object handles
    TestWorkerContext        contexts[MaxTestThreads]; // Pre-allocated contexts for each worker
    uint32_t                 threadCount;              // Total number of actively running threads
    std::atomic<bool>        startEvent{false};        // Master event to unblock all workers simultaneously
    std::atomic<bool>        stopFlag{false};          // Master termination signal flag for the pool
};

// -------------------------------------------------------------------------------------
// Maps a compiled 64-bit state word count to its active VM execution tier label.
// -------------------------------------------------------------------------------------
inline const char* NfaExecutionTierToString(uint32_t stateWords64)
{
    if (stateWords64 == 0U)
    {
        return "Uncompiled";
    }

    if (stateWords64 <= 16U)
    {
        return "Path A-16";
    }

    if (stateWords64 <= 64U)
    {
        return "Path A-64";
    }

    if (stateWords64 <= 4096U)
    {
        return "Path B";
    }

    return "Path C";
}

// -------------------------------------------------------------------------------------
// Returns CPU name string for logging and debugging purposes.
// -------------------------------------------------------------------------------------
inline std::string cpu_name()
{
#if (defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)) && !defined(_M_ARM64EC)
    char brand[0x40];
    std::memset(brand, 0, sizeof(brand));

#if defined(_MSC_VER)
    int          cpuInfo[4] = { 0 };
    __cpuid(cpuInfo, 0x80000000);
    unsigned int nExIds = cpuInfo[0];

    if (nExIds >= 0x80000004)
    {
        __cpuid(cpuInfo, 0x80000002);
        std::memcpy(brand, cpuInfo, sizeof(cpuInfo));

        __cpuid(cpuInfo, 0x80000003);
        std::memcpy(brand + 16, cpuInfo, sizeof(cpuInfo));

        __cpuid(cpuInfo, 0x80000004);
        std::memcpy(brand + 32, cpuInfo, sizeof(cpuInfo));
    }
#else
    unsigned int eax;

    __asm__ __volatile__("cpuid" : "=a"(eax) : "a"(0x80000000) : "ebx", "ecx", "edx");

    if (eax >= 0x80000004)
    {
        unsigned int data[12];

        for (unsigned int i = 0; i < 3; ++i)
        {
            __asm__ __volatile__("cpuid"
                : "=a"(data[i * 4 + 0]),
                "=b"(data[i * 4 + 1]),
                "=c"(data[i * 4 + 2]),
                "=d"(data[i * 4 + 3])
                : "a"(0x80000002 + i));
        }

        std::memcpy(brand, data, sizeof(data));
    }
#endif
    return std::string(brand);
#elif defined(_M_ARM64EC)
    return "ARM64EC (Windows)";
#elif defined(_M_ARM64)
    return "ARM64 (Windows)";
#elif defined(__APPLE__)
    char   buf[256] = {};
    size_t size     = sizeof(buf) - 1;

    if (sysctlbyname("machdep.cpu.brand_string", &buf, &size, NULL, 0) == 0)
    {
        buf[sizeof(buf) - 1] = '\0';
        return std::string(buf);
    }

    std::memset(buf, 0, sizeof(buf));
    size = sizeof(buf) - 1;

    if (sysctlbyname("hw.model", &buf, &size, NULL, 0) == 0)
    {
        buf[sizeof(buf) - 1] = '\0';
        return std::string(buf);
    }

    return "Unknown CPU";
#elif defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string   line;

    while (std::getline(f, line))
    {
        if (line.find("model name") != std::string::npos ||
            line.find("Hardware") != std::string::npos)
        {
            std::size_t pos = line.find(':');

            if (pos != std::string::npos)
            {
                pos++;
                while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t'))
                {
                    pos++;
                }

                if (pos < line.size())
                {
                    return line.substr(pos);
                }
            }
        }
    }

    return "Unknown CPU";
#else
    return "Unknown CPU";
#endif
}

// -------------------------------------------------------------------------------------
// Processor Topology P-Core Detector (Excludes E-cores and LP-cores; optionally
// includes SMT/HT logical threads).
// -------------------------------------------------------------------------------------
struct PCoreInfo
{
#if defined(_WIN32)
    WORD      group;             // Processor group index
    KAFFINITY primaryThreadMask; // Isolated 1-bit mask representing a distinct logical processor on a P-core
#else
    int       logicalCpuId;      // Logical CPU identifier
#endif
};

#if defined(_WIN32)

// Returns logical processor threads residing on physical P-cores, ordered with all
// distinct physical P-core primary threads first followed by SMT/HT siblings.
inline std::vector<PCoreInfo> GetPhysicalPCores(bool includeSmtSiblings = true)
{
    std::vector<PCoreInfo> pCores;
    std::vector<PCoreInfo> smtSiblings;

    DWORD length = 0;

    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER)
    {
        return pCores;
    }

    if (length == 0)
    {
        return pCores;
    }

    std::vector<uint8_t> buffer(length);

    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
                                          &length))
    {
        return pCores;
    }

    BYTE maxEfficiencyClass = 0;
    bool foundCore          = false;

    for (DWORD offset = 0; offset < length;)
    {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);

        if (info->Relationship == RelationProcessorCore)
        {
            foundCore = true;

            maxEfficiencyClass = std::max<BYTE>(maxEfficiencyClass,
                                                info->Processor.EfficiencyClass);
        }

        if (info->Size == 0)
        {
            break;
        }

        offset += info->Size;
    }

    if (!foundCore)
    {
        return pCores;
    }

    for (DWORD offset = 0; offset < length;)
    {
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);

        if (info->Relationship == RelationProcessorCore &&
            info->Processor.EfficiencyClass == maxEfficiencyClass)
        {
            bool isPrimaryThread = true;

            for (WORD g = 0; g < info->Processor.GroupCount; ++g)
            {
                KAFFINITY coreMask = info->Processor.GroupMask[g].Mask;
                WORD      group    = info->Processor.GroupMask[g].Group;

                // Unpack each logical SMT/HT thread bit belonging to this physical P-core
                while (coreMask != 0)
                {
                    KAFFINITY singleThreadMask = coreMask & (~coreMask + 1);
                    coreMask &= ~singleThreadMask;

                    PCoreInfo core{};
                    core.group             = group;
                    core.primaryThreadMask = singleThreadMask;

                    if (isPrimaryThread)
                    {
                        pCores.push_back(core);
                        isPrimaryThread = false;
                    }
                    else if (includeSmtSiblings)
                    {
                        smtSiblings.push_back(core);
                    }
                }
            }
        }

        if (info->Size == 0)
        {
            break;
        }

        offset += info->Size;
    }

    if (includeSmtSiblings)
    {
        pCores.insert(pCores.end(), smtSiblings.begin(), smtSiblings.end());
    }

    return pCores;
}

#elif defined(__linux__)

// Dynamically extracts asymmetric topology via Linux sysfs, ordering primary physical
// P-core threads first followed by SMT/HT siblings.
inline std::vector<PCoreInfo> GetPhysicalPCores(bool includeSmtSiblings = true)
{
    std::vector<PCoreInfo>                 pCores;
    std::vector<PCoreInfo>                 smtSiblings;
    std::vector<int>                       onlineCpus;
    std::map<int, int>                     coreCapacities;
    std::map<int, std::pair<int, int>>     cpuTopology;
    std::map<std::pair<int, int>, bool>    seenPhysicalCores;
    int                                    maxCapacity = 0;

    for (int i = 0; i < 1024; ++i)
    {
        std::string   path = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        std::ifstream coreFile(path + "/topology/core_id");

        if (!coreFile.is_open())
        {
            continue;
        }

        int coreId = 0;

        if (!(coreFile >> coreId))
        {
            continue;
        }

        int           packageId = 0;
        std::ifstream pkgFile(path + "/topology/physical_package_id");

        if (pkgFile.is_open())
        {
            pkgFile >> packageId;
        }

        onlineCpus.push_back(i);
        cpuTopology[i] = { packageId, coreId };

        std::ifstream capFile(path + "/cpu_capacity");
        int           capacity = 0;

        if (capFile.is_open() && (capFile >> capacity))
        {
            coreCapacities[i] = capacity;

            if (capacity > maxCapacity)
            {
                maxCapacity = capacity;
            }
        }
    }

    for (int cpuId : onlineCpus)
    {
        if (maxCapacity == 0 || coreCapacities[cpuId] == maxCapacity)
        {
            const std::pair<int, int> key = cpuTopology[cpuId];

            if (!seenPhysicalCores[key])
            {
                seenPhysicalCores[key] = true;
                pCores.push_back({ cpuId });
            }
            else if (includeSmtSiblings)
            {
                smtSiblings.push_back({ cpuId });
            }
        }
    }

    if (includeSmtSiblings)
    {
        pCores.insert(pCores.end(), smtSiblings.begin(), smtSiblings.end());
    }

    return pCores;
}

#elif defined(__APPLE__)

// Queries Performance logical or physical core topology on macOS (Apple Silicon)
inline std::vector<PCoreInfo> GetPhysicalPCores(bool includeSmtSiblings = true)
{
    std::vector<PCoreInfo> pCores;
    uint32_t               performanceCoreCount = 0;
    size_t                 size                 = sizeof(performanceCoreCount);
    bool                   queried              = false;

    if (includeSmtSiblings)
    {
        queried = (sysctlbyname("hw.perflevel0.logicalcpu", &performanceCoreCount, &size, nullptr, 0) == 0) ||
                  (sysctlbyname("hw.perflevel0.physicalcpu", &performanceCoreCount, &size, nullptr, 0) == 0);
    }
    else
    {
        queried = (sysctlbyname("hw.perflevel0.physicalcpu", &performanceCoreCount, &size, nullptr, 0) == 0) ||
                  (sysctlbyname("hw.perflevel0.logicalcpu", &performanceCoreCount, &size, nullptr, 0) == 0);
    }

    if (queried && performanceCoreCount > 0)
    {
        pCores.reserve(performanceCoreCount);

        for (uint32_t i = 0; i < performanceCoreCount; ++i)
        {
            pCores.push_back({ static_cast<int>(i) });
        }
    }

    return pCores;
}

#else

// Fallback topology query returning an empty list on unsupported platforms.
inline std::vector<PCoreInfo> GetPhysicalPCores(bool includeSmtSiblings = true)
{
    (void)includeSmtSiblings;
    return {};
}

#endif

// Returns the count of distinct physical P-cores available for SMT-free scaling benchmarks.
inline uint32_t GetPhysicalPCoreCount()
{
    std::vector<PCoreInfo> physicalCores = GetPhysicalPCores(false);
    uint32_t               count         = static_cast<uint32_t>(physicalCores.size());

    if (count == 0)
    {
        count = std::thread::hardware_concurrency();
    }

    if (count > MaxTestThreads)
    {
        count = MaxTestThreads;
    }

    return count > 0 ? count : 1;
}

// -------------------------------------------------------------------------------------
// Initializes and starts a pool of worker threads synchronized on an event.
// Used to saturate the CPU and memory bus during high-throughput performance testing.
// Automatically pins threads to logical P-core threads to eliminate preemption and
// throttling.
// -------------------------------------------------------------------------------------
inline void StartThreads(TestThreadManager* manager,
                         uint32_t           threadCount,
                         TestWorkerFunc     workerFunction,
                         void*              userContext)
{
    std::vector<PCoreInfo> pCores = GetPhysicalPCores();

    if (!pCores.empty())
    {
        if (threadCount > pCores.size())
        {
            threadCount = static_cast<uint32_t>(pCores.size());
        }
    }
    else
    {
        uint32_t hardwareConcurrency = std::thread::hardware_concurrency();

        if (hardwareConcurrency > 0 && threadCount > hardwareConcurrency)
        {
            threadCount = hardwareConcurrency;
        }
    }

    if (threadCount > MaxTestThreads)
    {
        threadCount = MaxTestThreads;
    }

    manager->threadCount = threadCount;
    manager->stopFlag.store(false, std::memory_order_relaxed);
    manager->startEvent.store(false, std::memory_order_relaxed);

    manager->threads.clear();
    manager->threads.reserve(threadCount);

    for (uint32_t index = 0; index < threadCount; ++index)
    {
        manager->contexts[index].threadId    = index;
        manager->contexts[index].startEvent  = &manager->startEvent;
        manager->contexts[index].stopFlag    = &manager->stopFlag;
        manager->contexts[index].userContext = userContext;

        manager->threads.emplace_back(
            workerFunction,
            &manager->contexts[index]);

#if defined(_WIN32)
        if (!pCores.empty())
        {
            GROUP_AFFINITY groupAffinity{};
            groupAffinity.Group = pCores[index].group;
            groupAffinity.Mask  = pCores[index].primaryThreadMask;

            SetThreadGroupAffinity(manager->threads.back().native_handle(), &groupAffinity, nullptr);
            SetThreadPriority(manager->threads.back().native_handle(), THREAD_PRIORITY_TIME_CRITICAL);
        }
#elif defined(__linux__)
        if (!pCores.empty())
        {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(pCores[index].logicalCpuId, &cpuset);
            pthread_setaffinity_np(manager->threads.back().native_handle(), sizeof(cpu_set_t), &cpuset);
        }
#endif
    }

    manager->startEvent.store(true, std::memory_order_release);
    manager->startEvent.notify_all();
}

// -------------------------------------------------------------------------------------
// Signals threads to stop and waits for them to terminate safely.
// -------------------------------------------------------------------------------------
inline void StopAndWaitThreads(TestThreadManager* manager,
                               int                sleepSeconds)
{
    if (sleepSeconds > 0)
    {
        // Use a monotonic steady_clock deadline so OS timer tick granularity
        // (e.g., 15.625 ms on Windows) does not stretch the sleep window.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(sleepSeconds);
        const auto maxSlice = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::milliseconds(10));

        for (;;)
        {
            if (g_abortTests.load(std::memory_order_acquire) != 0)
            {
                break;
            }

            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline)
            {
                break;
            }

            const auto remaining = deadline - now;
            std::this_thread::sleep_for(remaining < maxSlice ? remaining : maxSlice);
        }
    }

    manager->stopFlag.store(true, std::memory_order_release);

    for (auto& thread : manager->threads)
    {
        if (thread.joinable())
        {
            thread.join();
        }
    }
}

// Executes a single performance tier unless an earlier failure already aborted the
// suite, and ALWAYS records the tier's pass/fail outcome (including when this tier
// itself sets g_abortTests = 1 on a critical worker thread logic failure).
template <typename TPerfFunc>
inline void RunPerfTest(TPerfFunc&& testFunc,
                        uint32_t&   passedCount,
                        uint32_t&   failedCount)
{
    // If the global abort flag was already set by an earlier catastrophic perf failure, skip launching.
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return;
    }

    RecordTestResult(testFunc(), passedCount, failedCount);
}

// -------------------------------------------------------------------------------------
// OS-Specific Path Separators & Corpus Fragments for Performance Benchmarks
// -------------------------------------------------------------------------------------
// Note: PATH_FMT_0..3 and PATH_TGT_* are passed to WIDEN_STRING(x) (L##x), so they
// remain single-token string literals inside #if/#else. UTF8_* macros are strictly
// narrow char and are derived once after #endif via standard string-literal concat.

#if defined(_WIN32)
#define PATH_SEP "\\"
#define PATH_FMT_0 "\\Device\\HarddiskVolume2\\Program Files\\App%u\\*\\crypt.exe"
#define PATH_FMT_1 "\\Device\\HarddiskVolume2\\Windows\\System32\\module_%u.dll"
#define PATH_FMT_2 "\\Device\\HarddiskVolume2\\Users\\*\\AppData\\Roaming\\payload_%u.exe"
#define PATH_FMT_3 "\\Device\\HarddiskVolume2\\Temp\\malware_%u.tmp"
#define PATH_TGT_MATCH "\\Device\\HarddiskVolume2\\Program Files\\App0\\bin\\crypt.exe"
#define PATH_TGT_MISMATCH "\\Device\\HarddiskVolume2\\Program Files\\SafeApp\\bin\\clean.exe"
#define PATH_DESC "File Paths (\\Device\\...)"
#define PATH_P0_PREFIX "\\Device\\HarddiskVolume2\\Program Files\\App"
#define PATH_P0_HIT_TAIL "\\crypt.exe"
#define PATH_P0_MISS_TAIL "\\crypt.dat"
#define PATH_P1_PREFIX "\\Device\\HarddiskVolume2\\Windows\\System32\\module_"
#define PATH_P1_HIT_EXT ".dll"
#define PATH_P1_MISS_EXT ".sys"
#define PATH_P2_PREFIX "\\Device\\HarddiskVolume2\\Users\\"
#define PATH_P2_MID "\\AppData\\Roaming\\payload_"
#define PATH_P2_HIT_EXT ".exe"
#define PATH_P2_MISS_EXT ".log"
#define PATH_P3_PREFIX "\\Device\\HarddiskVolume2\\Temp\\malware_"
#define PATH_P3_MISS_PREFIX "\\Device\\HarddiskVolume2\\Windows\\WinSxS\\amd64_pkg_"
#define PATH_P3_MISS_TAIL "\\clean_file.exe"
#define PATH_SUBDIR_1 "x64\\release"
#define PATH_SUBDIR_2 "svc\\v2\\run"
#define UTF8_PATH_DESC "UTF-8 File Paths (\\Device\\...)"
#define UTF8_P0_PREFIX "\\Device\\HarddiskVolume2\\Users\\"
#define UTF8_P1_PREFIX "\\Device\\HarddiskVolume2\\Data\\\xE4\xB8\xAD\xE6\x96\x87\\module_"
#define UTF8_P1_HIT_LO ".dll"
#define UTF8_P1_HIT_HI ".DLL"
#define UTF8_P1_MISS ".sys"
#define UTF8_P2_MID "\\AppData\\"
#define UTF8_P2_HIT_LO ".exe"
#define UTF8_P2_HIT_HI ".EXE"
#define UTF8_P3_PREFIX "\\Device\\HarddiskVolume2\\Temp\\payload_\xF0\x9F\x9A\x80_"
#else
#define PATH_SEP "/"
#define PATH_FMT_0 "/var/lib/docker/overlay2/applications/App%u/*/crypt.bin"
#define PATH_FMT_1 "/usr/lib/x86_64-linux-gnu/systemd/system/module_%u.so"
#define PATH_FMT_2 "/home/*/.local/share/applications/bin/payload_%u.bin"
#define PATH_FMT_3 "/var/tmp/systemd-private-execution/malware_%u.tmp"
#define PATH_TGT_MATCH "/var/lib/docker/overlay2/applications/App0/bin/crypt.bin"
#define PATH_TGT_MISMATCH "/var/lib/docker/overlay2/applications/SafeApp/bin/clean.bin"
#define PATH_DESC "File Paths (/var/lib/docker/...)"
#define PATH_P0_PREFIX "/var/lib/docker/overlay2/applications/App"
#define PATH_P0_HIT_TAIL "/crypt.bin"
#define PATH_P0_MISS_TAIL "/crypt.dat"
#define PATH_P1_PREFIX "/usr/lib/x86_64-linux-gnu/systemd/system/module_"
#define PATH_P1_HIT_EXT ".so"
#define PATH_P1_MISS_EXT ".ko"
#define PATH_P2_PREFIX "/home/"
#define PATH_P2_MID "/.local/share/applications/bin/payload_"
#define PATH_P2_HIT_EXT ".bin"
#define PATH_P2_MISS_EXT ".log"
#define PATH_P3_PREFIX "/var/tmp/systemd-private-execution/malware_"
#define PATH_P3_MISS_PREFIX "/usr/share/doc/package_"
#define PATH_P3_MISS_TAIL "/changelog_clean.txt"
#define PATH_SUBDIR_1 "x64/release"
#define PATH_SUBDIR_2 "svc/v2/run"
#define UTF8_PATH_DESC "UTF-8 File Paths (/home/...)"
#define UTF8_P0_PREFIX "/home/"
#define UTF8_P1_PREFIX "/usr/share/\xE4\xB8\xAD\xE6\x96\x87/module_"
#define UTF8_P1_HIT_LO ".so"
#define UTF8_P1_HIT_HI ".SO"
#define UTF8_P1_MISS ".ko"
#define UTF8_P2_MID "/.local/share/"
#define UTF8_P2_HIT_LO ".bin"
#define UTF8_P2_HIT_HI ".BIN"
#define UTF8_P3_PREFIX "/var/tmp/payload_\xF0\x9F\x9A\x80_"
#endif

// Derived narrow UTF-8 path formats, targets, and corpus fragments (never passed to WIDEN_STRING;
// standard phase-6 string-literal concatenation runs after phase-5 escape parsing).
#define UTF8_P0_HIT_LO         PATH_SEP "caf\xC3\xA9" UTF8_P2_HIT_LO
#define UTF8_P0_HIT_HI         PATH_SEP "CAF\xC3\x89" UTF8_P2_HIT_HI
#define UTF8_P0_MISS           PATH_SEP "caf\xC3\xA9.log"
#define UTF8_SUBDIR_2          "\xE4\xB8\xAD" PATH_SEP "v2"
#define UTF8_PATH_FMT_0        UTF8_P0_PREFIX "\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82_%u" PATH_SEP "*" UTF8_P0_HIT_LO
#define UTF8_PATH_FMT_1        UTF8_P1_PREFIX "%u" UTF8_P1_HIT_LO
#define UTF8_PATH_FMT_2        UTF8_P0_PREFIX "*" UTF8_P2_MID "m\xC3\xBCnchen_%u" UTF8_P2_HIT_LO
#define UTF8_PATH_FMT_3        UTF8_P3_PREFIX "%u.tmp"
#define UTF8_PATH_TGT_MATCH    UTF8_P0_PREFIX "\xD0\x9F\xD0\xA0\xD0\x9E\xD0\x95\xD0\x9A\xD0\xA2_0" PATH_SEP "bin" UTF8_P0_HIT_HI
#define UTF8_PATH_TGT_MATCH_CS UTF8_P0_PREFIX "\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82_0" PATH_SEP "bin" UTF8_P0_HIT_LO
#define UTF8_PATH_TGT_MISMATCH UTF8_P0_PREFIX "SafeUser" PATH_SEP "bin" PATH_SEP "clean" UTF8_P2_HIT_LO

// -------------------------------------------------------------------------------------
// Cold-Corpus & Shared Performance Benchmark Infrastructure
// -------------------------------------------------------------------------------------
constexpr size_t ColdCorpusTargetBytes = 64ULL * 1024ULL * 1024ULL; // 64 MB slab (> typical LLC)
constexpr size_t MaxColdCorpusEntries  = 1048576ULL;                // Power-of-2 cap (1,048,576 entries)

// Deterministic SplitMix64 PRNG for cross-platform reproducible corpus generation.
inline uint64_t NextPerfPrng(uint64_t& state)
{
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Computes a power-of-2 corpus entry count sized to exceed ColdCorpusTargetBytes.
inline size_t ComputeColdCorpusEntryCount(size_t approxBytesPerEntry)
{
    const size_t safeBytes = approxBytesPerEntry > 0 ? approxBytesPerEntry : 64;
    size_t       count     = 1024;

    while ((count * safeBytes) < ColdCorpusTargetBytes &&
           count < MaxColdCorpusEntries)
    {
        count <<= 1;
    }

    return count;
}

// Appends a NUL-terminated string into a contiguous corpus slab.
template <SupportedNfaChar CharT>
inline void AppendCorpusStr(std::vector<CharT>& dst,
                            const CharT*        src)
{
    while (*src != static_cast<CharT>('\0'))
    {
        dst.push_back(*src);
        ++src;
    }
}

// Appends a base-10 unsigned integer into a contiguous corpus slab.
template <SupportedNfaChar CharT>
inline void AppendCorpusUint(std::vector<CharT>& dst,
                             uint32_t            value)
{
    CharT    digits[16];
    uint32_t count = 0;

    do
    {
        digits[count++] = static_cast<CharT>('0' + (value % 10U));
        value /= 10U;
    }
    while (value != 0U);

    while (count > 0U)
    {
        dst.push_back(digits[--count]);
    }
}

// Descriptor referencing one finalized entry inside a contiguous cold corpus slab
// (or a single-target benchmark view when corpusCount == 1).
template <SupportedNfaChar CharT>
struct PerfCorpusEntry
{
    std::basic_string_view<CharT> text;        // View into the target string or contiguous cold corpus slab
    bool                          expectMatch; // Expected match verdict for runtime verification
};

// Temporary offset slice used while assembling the slab prior to finalizing string_views.
struct PerfCorpusSlice
{
    size_t offset;      // Starting character offset inside the slab
    size_t length;      // Entry length in CharT units (excluding trailing NUL)
    bool   expectMatch; // Expected match verdict for runtime verification
};

// Owning container holding the >LLC backing slab and shuffled power-of-2 view table.
template <SupportedNfaChar CharT>
struct PerfCorpusBuffer
{
    std::vector<CharT>                  slab;           // Contiguous arena sized > LLC to force cold fetches
    std::vector<PerfCorpusEntry<CharT>> entries;        // Shuffled power-of-2 table of views into slab
    uint64_t                            totalUnits = 0; // Sum of character units across all entries
    uint64_t                            matchCount = 0; // Total entries expected to match
};

// Materializes string_views after slab growth completes and Fisher-Yates shuffles the view table.
template <SupportedNfaChar CharT>
inline void FinalizeColdCorpus(PerfCorpusBuffer<CharT>&            corpus,
                               const std::vector<PerfCorpusSlice>& slices,
                               uint64_t&                           prngState)
{
    corpus.entries.clear();
    corpus.entries.reserve(slices.size());
    corpus.totalUnits = 0;
    corpus.matchCount = 0;

    const CharT* basePtr = corpus.slab.data();

    for (const PerfCorpusSlice& slice : slices)
    {
        PerfCorpusEntry<CharT> entry{};
        entry.text        = std::basic_string_view<CharT>(basePtr + slice.offset, slice.length);
        entry.expectMatch = slice.expectMatch;

        corpus.entries.push_back(entry);
        corpus.totalUnits += slice.length;

        if (slice.expectMatch)
        {
            corpus.matchCount++;
        }
    }

    // Shuffle view pointers so sequential iteration walks pseudo-randomly across the slab
    for (size_t i = corpus.entries.size(); i > 1; --i)
    {
        const size_t j = static_cast<size_t>(NextPerfPrng(prngState) % i);
        std::swap(corpus.entries[i - 1], corpus.entries[j]);
    }
}

// -------------------------------------------------------------------------------------
// Unified data packet fed into single-target and cold-corpus threaded performance workers.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
struct PerfWorkerContext
{
    const WildcardNfa<PatternContext, CharT, TPolicy>* engine             = nullptr; // Pointer to the active compiled NFA matcher instance
    const PerfCorpusEntry<CharT>*                      corpusEntries      = nullptr; // Single target entry or shuffled power-of-2 corpus table
    size_t                                             corpusCount        = 0;       // 1 for single-target tests or exact power-of-2 corpus count
    uint32_t                                           threadCount        = 1;       // Active worker count used to partition starting quadrants
    uint64_t                                           threadOps[MaxTestThreads]{};  // Completed operation count per worker thread
    uint64_t                                           threadUnits[MaxTestThreads]{};// Exact character units processed per worker thread
    uint64_t                                           threadNs[MaxTestThreads]{};   // Exact elapsed nanoseconds per worker thread
    uint64_t                                           threadSink[MaxTestThreads]{}; // Output accumulator preventing dead-store elimination
    std::atomic<uint32_t>                              readyCount{0};                // Count of worker threads waiting at the start gate
    std::atomic<int>                                   startFlag{0};                 // Flag indicating the worker has formally started
    bool                                               useMatchFirst      = false;   // Toggles between MatchFirst and MatchAll modes
    bool                                               useExternalScratch = false;   // Toggles caller-owned per-worker WildcardNfaScratch mode
    std::atomic<int>                                   testFailed{0};                // Flag set if a correctness logic violation occurs
    std::atomic<int>                                   expectedResult{0};            // Captures expected boolean result on failure
    std::atomic<int>                                   actualResult{0};              // Captures erroneous boolean result on failure
};

// -------------------------------------------------------------------------------------
// Unified measurement loop specialized on MatchFirst vs MatchAll, single-target vs
// multi-entry cold corpus, and ScratchPool vs caller-owned WildcardNfaScratch so hot
// loops stay branch-free and register-resident.
// -------------------------------------------------------------------------------------
template <bool UseMatchFirst, bool SingleEntry, bool UseExternalScratch, SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline void RunPerfHotLoop(TestWorkerContext*                 context,
                           PerfWorkerContext<CharT, TPolicy>* workerContext,
                           size_t                             startIndex,
                           WildcardNfaScratch&                workerScratch,
                           uint64_t&                          localOps,
                           uint64_t&                          localUnits,
                           uint64_t&                          localSink)
{
    (void)workerScratch;

    const auto*                   engine       = workerContext->engine;
    const PerfCorpusEntry<CharT>* entries      = workerContext->corpusEntries;
    const size_t                  corpusMask   = workerContext->corpusCount - 1;
    size_t                        entryIndex   = startIndex;
    std::basic_string_view<CharT> singleView   = entries[0].text;
    bool                          singleExpect = entries[0].expectMatch;

    PatternContext resultData  = { 0 };
    PatternContext results[16] = {};
    uint32_t       matchCount  = 0;

    // Use relaxed loads inside the hot loop to avoid seq_cst/LDAR pipeline stalls on ARM64
    while (!context->stopFlag->load(std::memory_order_relaxed) &&
           g_abortTests.load(std::memory_order_relaxed) == 0)
    {
        std::basic_string_view<CharT> queryView;
        bool                          expected = false;

        if constexpr (SingleEntry)
        {
            queryView = singleView;
            expected  = singleExpect;
        }
        else
        {
            const PerfCorpusEntry<CharT>& entry = entries[entryIndex & corpusMask];
            queryView = entry.text;
            expected  = entry.expectMatch;
            entryIndex++;
        }

        bool result = false;

        if constexpr (UseMatchFirst)
        {
            if constexpr (UseExternalScratch)
            {
                result = engine->MatchFirst(queryView, &resultData, workerScratch);
            }
            else
            {
                result = engine->MatchFirst(queryView, &resultData);
            }
        }
        else
        {
            if constexpr (UseExternalScratch)
            {
                result = engine->MatchAll(queryView, results, 16, &matchCount, workerScratch);
            }
            else
            {
                result = engine->MatchAll(queryView, results, 16, &matchCount);
            }
        }

        // Assert throughput correctness - instantly abort thread and flag for shutdown on logic failure
        if (result != expected)
        {
            workerContext->expectedResult.store(expected ? 1 : 0, std::memory_order_relaxed);
            workerContext->actualResult.store(result ? 1 : 0, std::memory_order_relaxed);
            workerContext->testFailed.store(1, std::memory_order_release);
            g_abortTests.store(1, std::memory_order_release);
            break;
        }

        if constexpr (UseMatchFirst)
        {
            localSink += resultData.patternId;
        }
        else
        {
            localSink += matchCount;

            if (matchCount > 0)
            {
                localSink += results[0].patternId;
            }
        }

        if constexpr (!SingleEntry)
        {
            localUnits += queryView.length();
        }

        localOps++;
        COMPILER_BARRIER();
    }

    if constexpr (SingleEntry)
    {
        localUnits = localOps * singleView.length();
    }
}

// -------------------------------------------------------------------------------------
// Iteratively runs search operations in a tight loop to calculate throughput.
// Handles both single-target hot benchmarks and shuffled >LLC cold-corpus benchmarks,
// branching mode selection outside the hot loop to eliminate measurement overhead.
// Terminates loop and safely notifies orchestrator if an unexpected match logic
// failure occurs. Sets interactive QoS on macOS to steer workers onto P-cores.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline void PerfWorkerT(TestWorkerContext* context)
{
#if defined(__APPLE__)
    // Direct worker threads to physical Performance cores on macOS
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    auto* workerContext = static_cast<PerfWorkerContext<CharT, TPolicy>*>(context->userContext);
    context->startEvent->wait(false, std::memory_order_acquire);

    // Signal orchestrator that this worker is active and pinned/configured
    workerContext->readyCount.fetch_add(1, std::memory_order_release);

    uint64_t localOps   = 0;
    uint64_t localUnits = 0;
    uint64_t localSink  = 0;
    bool     isAborted  = false;

    // Spin with Acquire semantics so ARM64 observes all prior context writes before starting
    while (workerContext->startFlag.load(std::memory_order_acquire) == 0)
    {
        if (g_abortTests.load(std::memory_order_relaxed) != 0)
        {
            isAborted = true;
            break;
        }

        std::this_thread::yield(); // mitigates thread start skew during metrics capture
    }

    if (!isAborted && workerContext->corpusCount > 0)
    {
        const PerfCorpusEntry<CharT>* entries     = workerContext->corpusEntries;
        const size_t                  corpusCount = workerContext->corpusCount;
        const size_t                  corpusMask  = corpusCount - 1;
        const uint32_t                activeCount = workerContext->threadCount > 0 ? workerContext->threadCount : 1;

        // Partition starting indices into disjoint quadrants to minimize cross-thread L3 prefetch overlap
        size_t entryIndex = (corpusCount > 1)
            ? ((static_cast<size_t>(context->threadId) * (corpusCount / activeCount)) & corpusMask)
            : 0;

        WildcardNfaScratch workerScratch;
        if (workerContext->useExternalScratch)
        {
            (void)workerScratch.Reserve(workerContext->engine->GetScratchWordsRequired());
        }

        // Short active warmup to stabilize CPU P-states and SIMD frequency licensing
        const auto warmupEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);

        while (std::chrono::steady_clock::now() < warmupEnd &&
               !context->stopFlag->load(std::memory_order_relaxed) &&
               g_abortTests.load(std::memory_order_relaxed) == 0)
        {
            const PerfCorpusEntry<CharT>& entry      = entries[entryIndex & corpusMask];
            PatternContext                warmResult = { 0 };
            bool                          warmHit    = workerContext->useExternalScratch
                ? workerContext->engine->MatchFirst(entry.text, &warmResult, workerScratch)
                : workerContext->engine->MatchFirst(entry.text, &warmResult);

            if (warmHit)
            {
                localSink += warmResult.patternId;
            }

            if (corpusCount > 1)
            {
                entryIndex++;
            }
        }

        // 1. Capture exact monotonic start time immediately before the work loop
        const auto start = std::chrono::steady_clock::now();

        auto DispatchHotLoop = [&]<bool UseFirst, bool Single>()
        {
            if (workerContext->useExternalScratch)
            {
                RunPerfHotLoop<UseFirst, Single, true>(context, workerContext, Single ? 0 : entryIndex, workerScratch, localOps, localUnits, localSink);
            }
            else
            {
                RunPerfHotLoop<UseFirst, Single, false>(context, workerContext, Single ? 0 : entryIndex, workerScratch, localOps, localUnits, localSink);
            }
        };

        if (corpusCount == 1)
        {
            workerContext->useMatchFirst ? DispatchHotLoop.template operator()<true, true>()
                                         : DispatchHotLoop.template operator()<false, true>();
        }
        else
        {
            workerContext->useMatchFirst ? DispatchHotLoop.template operator()<true, false>()
                                         : DispatchHotLoop.template operator()<false, false>();
        }

        // 2. Capture exact monotonic end time immediately after the stop flag is detected
        const auto end = std::chrono::steady_clock::now();

        // 3. Record raw operation count, exact character units, and elapsed nanoseconds per thread,
        //    completely excluding OS teardown overhead and avoiding integer truncation or overflow
        const int64_t localNs = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

        if (localNs > 0 && localOps > 0 && context->threadId < MaxTestThreads)
        {
            workerContext->threadOps[context->threadId]   = localOps;
            workerContext->threadUnits[context->threadId] = localUnits;
            workerContext->threadNs[context->threadId]    = static_cast<uint64_t>(localNs);
            workerContext->threadSink[context->threadId]  = localSink;
        }
    }
}

// -------------------------------------------------------------------------------------
// Shared threaded execution and metrics formatter used by both single-target and
// cold-corpus benchmark harnesses.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunBenchmarkMode(const WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                             const PerfCorpusEntry<CharT>*                      entries,
                             size_t                                             entryCount,
                             uint32_t                                           threadCount,
                             bool                                               useMatchFirst,
                             const char*                                        label,
                             bool                                               matchFirstEarlyExits,
                             bool                                               useExternalScratch = false)
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    PerfWorkerContext<CharT, TPolicy> workerContext;
    workerContext.engine             = &engine;
    workerContext.corpusEntries      = entries;
    workerContext.corpusCount        = entryCount;
    workerContext.threadCount        = threadCount;
    workerContext.useMatchFirst      = useMatchFirst;
    workerContext.useExternalScratch = useExternalScratch;

    TestThreadManager manager;

    StartThreads(&manager, threadCount, PerfWorkerT<CharT, TPolicy>, &workerContext);
    workerContext.threadCount = manager.threadCount;

    // Wait until all workers reach the start gate before opening measurement
    while (workerContext.readyCount.load(std::memory_order_acquire) < manager.threadCount &&
           g_abortTests.load(std::memory_order_acquire) == 0)
    {
        std::this_thread::yield();
    }

    // Brief settle so OS scheduler finishes migrating pinned threads without burning turbo budget
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    workerContext.startFlag.store(1, std::memory_order_release);

    // Wait for threads to clean up (time taken here no longer corrupts the math)
    StopAndWaitThreads(&manager, 2);

    if (workerContext.testFailed.load(std::memory_order_acquire) != 0)
    {
        LOG_ERR("     %-18s | [!] FAILED: Unexpected Result (Expected %d, Actual %d)\n",
                label,
                workerContext.expectedResult.load(std::memory_order_relaxed),
                workerContext.actualResult.load(std::memory_order_relaxed));
        // Flag global suite termination
        g_abortTests.store(1, std::memory_order_release);
        return false;
    }

    // Retrieve exact per-thread ops/sec, character bandwidth, and elapsed time in full double precision
    double   opsPerSec   = 0.0;
    double   bytesPerSec = 0.0;
    double   totalSec    = 0.0;
    uint64_t totalOps    = 0;

    for (uint32_t i = 0; i < manager.threadCount; ++i)
    {
        const uint64_t tOps   = workerContext.threadOps[i];
        const uint64_t tUnits = workerContext.threadUnits[i];
        const uint64_t tNs    = workerContext.threadNs[i];

        if (tOps > 0 && tNs > 0)
        {
            const double sec = static_cast<double>(tNs) * 1e-9;
            opsPerSec   += static_cast<double>(tOps) / sec;
            bytesPerSec += (static_cast<double>(tUnits) * sizeof(CharT)) / sec;
            totalOps    += tOps;
            totalSec    += sec;
        }
    }

    // High precision latency calculation factoring in true thread parallelism
    const double             latencyUs        = totalOps > 0 ? (totalSec * 1000000.0) / static_cast<double>(totalOps) : 0.0;
    const unsigned long long opsPerSecRounded = static_cast<unsigned long long>(opsPerSec + 0.5);

    // Only calculate and display MB/s if the engine was forced to process the entire buffer.
    // In prose tests, *allocation* matches within the first ~120 characters of the 100KB
    // buffer, meaning MatchFirst legitimately exits early. Calculating MB/s using the full
    // buffer length would artificially inflate throughput.
    if (useMatchFirst && matchFirstEarlyExits)
    {
        LOG_INFO("     %-18s | %15s | %15llu | %9.4f us\n", label, "N/A (EarlyExit)", opsPerSecRounded, latencyUs);
    }
    else
    {
        // Calculate Physical Stream Ingestion Bandwidth
        const double mbPerSec = bytesPerSec / (1024.0 * 1024.0);

        // Format with four decimal fraction places if throughput is below 1 MB/s
        if (mbPerSec < 1.0)
        {
            LOG_INFO("     %-18s | %10.4f MB/s | %15llu | %9.4f us\n", label, mbPerSec, opsPerSecRounded, latencyUs);
        }
        else
        {
            LOG_INFO("     %-18s | %10.2f MB/s | %15llu | %9.4f us\n", label, mbPerSec, opsPerSecRounded, latencyUs);
        }
    }

    return true;
}

// Executes MatchAll / MatchFirst plus Path B/C caller-owned WildcardNfaScratch modes
// when runExternalScratch is enabled (skipped on long single-threaded buffers where
// per-call ScratchPool atomic overhead is < 0.1% noise).
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RunAllBenchmarkModes(const WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                 const PerfCorpusEntry<CharT>*                      entries,
                                 size_t                                             entryCount,
                                 uint32_t                                           threadCount,
                                 bool                                               matchFirstEarlyExits,
                                 bool                                               runExternalScratch = true)
{
    bool ok = RunBenchmarkMode(engine, entries, entryCount, threadCount, false, "MatchAll",   matchFirstEarlyExits, false) &&
              RunBenchmarkMode(engine, entries, entryCount, threadCount, true,  "MatchFirst", matchFirstEarlyExits, false);

    if (ok && runExternalScratch && engine.GetScratchWordsRequired() > 0)
    {
        ok = RunBenchmarkMode(engine, entries, entryCount, threadCount, false, "MatchAll+Scratch",   matchFirstEarlyExits, true) &&
             RunBenchmarkMode(engine, entries, entryCount, threadCount, true,  "MatchFirst+Scratch", matchFirstEarlyExits, true);
    }

    return ok;
}

// -------------------------------------------------------------------------------------
// Unified harness configuring metrics and orchestrating single-target benchmark execution.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool ExecutePerformanceBenchmark(const WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                        std::basic_string_view<CharT>                      targetText,
                                        uint32_t                                           patternCount,
                                        bool                                               expectMatch,
                                        const char*                                        testName,
                                        const char*                                        description,
                                        const char*                                        patternType,
                                        bool                                               matchFirstEarlyExits = false)
{
    const char*    typeName           = TPolicy::isUtf8 ? "utf8" : (std::is_same_v<CharT, char> ? "char" : "wchar_t");
    const uint32_t textLengthChars    = static_cast<uint32_t>(targetText.length());
    const uint32_t liveStates         = engine.GetStateCount();
    const uint32_t stateWords64       = engine.GetStateWordCount();
    // Skip +Scratch on long single-target streaming buffers (>= 4,096 units) where per-call
    // runtime is multi-microsecond and ScratchPool atomic overhead is negligible noise.
    const bool     runExternalScratch = (textLengthChars < 4096U);

    LOG_INFO("\n--- Perf Test: %s (%s | %s) [%u Patterns | Text: %u Units] ---\n",
             testName,
             typeName,
             SimdModeToString(engine.GetActiveSimdMode()),
             patternCount,
             textLengthChars);
    LOG_INFO("     %s\n", description);
    LOG_INFO("     Pattern Type: %s\n", patternType);
    LOG_INFO("     Compiled NFA: %u States (%u Words | %s)\n",
             liveStates,
             stateWords64,
             NfaExecutionTierToString(stateWords64));
    LOG_INFO("     ------------------------------------------------------------------------------------\n");
    LOG_INFO("     %-18s | %-15s | %-15s | %-15s\n", "Engine Mode", "Throughput", "Ops/sec", "Latency/Op");
    LOG_INFO("     ------------------------------------------------------------------------------------\n");

    PerfCorpusEntry<CharT> singleEntry = { targetText, expectMatch };
    return RunAllBenchmarkModes(engine, &singleEntry, 1, 1, matchFirstEarlyExits, runExternalScratch);
}

// -------------------------------------------------------------------------------------
// Unified harness orchestrating single- and multi-threaded cold-corpus benchmarks.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool ExecuteCorpusPerformanceBenchmark(const WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                              const PerfCorpusBuffer<CharT>&                     corpus,
                                              uint32_t                                           patternCount,
                                              uint32_t                                           threadCount,
                                              const char*                                        testName,
                                              const char*                                        description,
                                              const char*                                        patternType,
                                              bool                                               matchFirstEarlyExits = false)
{
    if (corpus.entries.empty() || !std::has_single_bit(corpus.entries.size()))
    {
        return false;
    }

    const char*    typeName           = TPolicy::isUtf8 ? "utf8" : (std::is_same_v<CharT, char> ? "char" : "wchar_t");
    const uint32_t liveStates         = engine.GetStateCount();
    const uint32_t stateWords64       = engine.GetStateWordCount();
    const size_t   slabMb             = (corpus.slab.size() * sizeof(CharT)) / (1024ULL * 1024ULL);
    const double   avgUnits           = static_cast<double>(corpus.totalUnits) / static_cast<double>(corpus.entries.size());
    const double   hitPct             = (static_cast<double>(corpus.matchCount) * 100.0) / static_cast<double>(corpus.entries.size());
    // Run +Scratch on short/high-ops/sec corpora and all multi-threaded scaling runs; skip
    // on long-entry single-threaded corpora where ScratchPool atomic overhead is negligible.
    const bool     runExternalScratch = (threadCount > 1U) || (avgUnits < 1024.0);

    LOG_INFO("\n--- Perf Test: %s (%s | %s) [%u Patterns] ---\n",
             testName,
             typeName,
             SimdModeToString(engine.GetActiveSimdMode()),
             patternCount);
    LOG_INFO("     %s\n", description);
    LOG_INFO("     %-12s : %s\n", "Pattern Type", patternType);
    LOG_INFO("     %-12s : %u States (%u Words | %s)\n",
             "Compiled NFA",
             liveStates,
             stateWords64,
             NfaExecutionTierToString(stateWords64));
    LOG_INFO("     %-12s : %zu Entries (%zu MB) | Avg Entry: %.1f Units\n",
             "Corpus",
             corpus.entries.size(),
             slabMb,
             avgUnits);
    LOG_INFO("     %-12s : %u %s | Hit Ratio: %.1f%%\n",
             "Execution",
             threadCount,
             threadCount == 1 ? "Thread" : "Threads",
             hitPct);
    LOG_INFO("     ------------------------------------------------------------------------------------\n");
    LOG_INFO("     %-18s | %-15s | %-15s | %-15s\n", "Engine Mode", "Throughput", "Agg Ops/sec", "Avg Call Latency");
    LOG_INFO("     ------------------------------------------------------------------------------------\n");

    return RunAllBenchmarkModes(engine, corpus.entries.data(), corpus.entries.size(), threadCount, matchFirstEarlyExits, runExternalScratch);
}

// -------------------------------------------------------------------------------------
// Shared Benchmark Pattern Registration Helpers (Eliminates Single vs Corpus Duplication)
// -------------------------------------------------------------------------------------
// Registers patternCount single-%u patterns cycling through formats[i % formatCount]
// (IDs baseId .. baseId + patternCount - 1). Two-%u patterns remain in
// RegisterNumberedWildcardPatterns() to avoid -Wformat-extra-args warnings.
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RegisterFormattedPatterns(WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                      uint32_t                                     patternCount,
                                      const std::type_identity_t<CharT>* const*    formats,
                                      size_t                                       formatCount,
                                      uint32_t                                     baseId = 0U)
{
    if (formats == nullptr || formatCount == 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    constexpr size_t maxPatternLength = 192;
    CharT            currentPattern[maxPatternLength];

    for (uint32_t i = 0; i < patternCount; i++)
    {
        const CharT* fmt = formats[i % formatCount];

        if constexpr (std::is_same_v<CharT, char>)
        {
            std::snprintf(currentPattern, maxPatternLength, fmt, i);
        }
        else
        {
            std::swprintf(currentPattern, maxPatternLength, fmt, i);
        }

        PatternContext ctx = { baseId + i };

        if (engine.AddPattern(currentPattern, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    return true;
}

// Registers pathological multi-wildcard patterns (*A%uB*).
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RegisterPathologicalPatterns(WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                         uint32_t                                     patternCount)
{
    const CharT* formats[1] = { StrLiteral<CharT>::get("*A%uB*", L"*A%uB*") };
    return RegisterFormattedPatterns(engine, patternCount, formats, 1U);
}

// Registers OS-specific realistic file path patterns cycling across 4 templates.
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy>
inline bool RegisterRealisticPathPatterns(WildcardNfa<PatternContext, CharT, TPolicy>& engine,
                                          uint32_t                                     patternCount)
{
    const CharT* formats[4] =
    {
        StrLiteral<CharT>::get(PATH_FMT_0, WIDEN_STRING(PATH_FMT_0)),
        StrLiteral<CharT>::get(PATH_FMT_1, WIDEN_STRING(PATH_FMT_1)),
        StrLiteral<CharT>::get(PATH_FMT_2, WIDEN_STRING(PATH_FMT_2)),
        StrLiteral<CharT>::get(PATH_FMT_3, WIDEN_STRING(PATH_FMT_3))
    };
    return RegisterFormattedPatterns(engine, patternCount, formats, 4U);
}

// Registers multi-byte UTF-8 file path patterns cycling across 4 templates.
template <NfaCasePolicy<char> TPolicy>
inline bool RegisterUtf8PathPatterns(WildcardNfa<PatternContext, char, TPolicy>& engine,
                                     uint32_t                                    patternCount)
{
    const char* formats[4] =
    {
        UTF8_PATH_FMT_0,
        UTF8_PATH_FMT_1,
        UTF8_PATH_FMT_2,
        UTF8_PATH_FMT_3
    };
    return RegisterFormattedPatterns(engine, patternCount, formats, 4U);
}

// -------------------------------------------------------------------------------------
// Benchmarks single-target pathological wildcard (*A%uB*) matching and negative scans.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunPerformanceTier(uint32_t    patternCount,
                               uint32_t    textLengthChars,
                               bool        expectMatch,
                               const char* testName,
                               const char* description,
                               const char* patternType,
                               TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    auto textData = std::make_unique<CharT[]>(static_cast<size_t>(textLengthChars) + 1);

    for (uint32_t i = 0; i < textLengthChars; i++)
    {
        if (expectMatch)
        {
            textData[i] = static_cast<CharT>('A' + (i % 26));
        }
        else
        {
            textData[i] = static_cast<CharT>('X'); // Forces negative matches
        }
    }

    // Inject a guaranteed match for Pattern 0 near the end of the text
    if (expectMatch && textLengthChars >= 16)
    {
        textData[textLengthChars - 4] = static_cast<CharT>('A');
        textData[textLengthChars - 3] = static_cast<CharT>('0');
        textData[textLengthChars - 2] = static_cast<CharT>('B');
    }

    textData[textLengthChars] = static_cast<CharT>('\0');

    if (!RegisterPathologicalPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    return ExecutePerformanceBenchmark(engine,
                                       std::basic_string_view<CharT>(textData.get(), textLengthChars),
                                       patternCount,
                                       expectMatch,
                                       testName,
                                       description,
                                       patternType);
}

// -------------------------------------------------------------------------------------
// Benchmarks realistic file path matching scenarios.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunRealisticPathPerformanceTier(uint32_t    patternCount,
                                            bool        expectMatch,
                                            const char* testName,
                                            const char* description,
                                            const char* patternType,
                                            TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!RegisterRealisticPathPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    // Use App0 to ensure (0 % 4 == 0) guarantees generation of a matching pattern
    const CharT* targetPath = expectMatch
                                  ? StrLiteral<CharT>::get(PATH_TGT_MATCH, WIDEN_STRING(PATH_TGT_MATCH))
                                  : StrLiteral<CharT>::get(PATH_TGT_MISMATCH, WIDEN_STRING(PATH_TGT_MISMATCH));

    return ExecutePerformanceBenchmark(engine,
                                       std::basic_string_view<CharT>(targetPath),
                                       patternCount,
                                       expectMatch,
                                       testName,
                                       description,
                                       patternType);
}

// -------------------------------------------------------------------------------------
// Benchmarks realistic multi-byte UTF-8 file paths (Latin-1, Cyrillic, CJK, and emoji)
// tailored to Windows and macOS/Linux directory conventions.
// -------------------------------------------------------------------------------------
template <NfaCasePolicy<char> TPolicy = NfaUtf8CaseFoldPolicy<char>>
inline bool RunUtf8RealisticPathPerformanceTier(uint32_t    patternCount,
                                                bool        expectMatch,
                                                const char* testName,
                                                const char* description,
                                                const char* patternType,
                                                TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    // Probe platform locale folding support before moving policy into the engine so minimal
    // POSIX containers without a UTF-8 CTYPE locale never false-fail on Cyrillic folding.
    const bool foldsCyrillic = TPolicy::isCaseInsensitive && (policy(0x043FU) == 0x041FU);
    const bool foldsLatin1   = TPolicy::isCaseInsensitive && (policy(0x00E9U) == 0x00C9U);

    using Engine = WildcardNfa<PatternContext, char, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!RegisterUtf8PathPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    const char* targetPath = expectMatch
                                 ? ((foldsCyrillic && foldsLatin1) ? UTF8_PATH_TGT_MATCH : UTF8_PATH_TGT_MATCH_CS)
                                 : UTF8_PATH_TGT_MISMATCH;

    return ExecutePerformanceBenchmark(engine,
                                       std::string_view(targetPath),
                                       patternCount,
                                       expectMatch,
                                       testName,
                                       description,
                                       patternType);
}

// -------------------------------------------------------------------------------------
// Benchmarks UTF-8 wildcard steady-state skipping over multi-byte non-ASCII prose
// (Cyrillic, CJK, Latin-1 accents, Greek, and em-dashes), placing the target match
// at the end of the buffer so both MatchAll and MatchFirst measure full SIMD bandwidth.
// -------------------------------------------------------------------------------------
template <NfaCasePolicy<char> TPolicy>
inline bool RunUtf8NonAsciiWildcardPerformanceTier(std::initializer_list<std::string_view> patterns,
                                                   std::string_view                        matchTail,
                                                   uint32_t                                targetBytes,
                                                   const char*                             testName,
                                                   const char*                             description,
                                                   const char*                             patternType,
                                                   TPolicy                                 policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 ||
        patterns.size() == 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, char, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!AddDefaultPatternsAndCompile(engine, patterns, 1U))
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    // Multi-byte UTF-8 background prose containing Cyrillic, em-dashes, Latin-1 accents,
    // 3-byte CJK (including frequent 0xE6 lead-byte decoys), and Greek without matching
    // any benchmark target keyword or the CJK target sequence.
    const std::string_view snippet =
        "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xD0\xBC\xD0\xB8\xD1\x80 "
        "\xE2\x80\x94 caf\xC3\xA9 r\xC3\xA9sum\xC3\xA9 na\xC3\xAFve "
        "\xE2\x80\x94 \xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95\xE6\x95\xB0\xE6\x8D\xAE "
        "\xE2\x80\x94 \xCE\xB1\xCE\xB2\xCE\xB3\xCE\xB4\xCE\xB5 \xE2\x80\x94 ";

    std::string textData;
    textData.reserve(static_cast<size_t>(targetBytes) + snippet.size() + matchTail.size());

    while (textData.size() + snippet.size() + matchTail.size() <= targetBytes)
    {
        textData.append(snippet.data(), snippet.size());
    }

    textData.append(matchTail.data(), matchTail.size());

    return ExecutePerformanceBenchmark(engine,
                                       std::string_view(textData),
                                       static_cast<uint32_t>(patterns.size()),
                                       true,
                                       testName,
                                       description,
                                       patternType,
                                       false);
}

// -------------------------------------------------------------------------------------
// Benchmarks multi-wildcard matching over repeated realistic English prose buffers.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunMeaningfulTextPerformanceTier(uint32_t    patternCount,
                                             uint32_t    textLengthChars,
                                             bool        expectMatch,
                                             const char* testName,
                                             const char* description,
                                             const char* patternType,
                                             TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    // Meaningful prose context to exercise realistic string density dynamically selected by char size
    const CharT* meaningfulText = StrLiteral<CharT>::get(
        "The Windows Kernel memory manager employs aggressive demand paging and lookaside lists to satisfy pool allocations efficiently. ",
        L"The Windows Kernel memory manager employs aggressive demand paging and lookaside lists to satisfy pool allocations efficiently. ");

    size_t snippetLength = std::char_traits<CharT>::length(meaningfulText);

    auto textData = std::make_unique<CharT[]>(static_cast<size_t>(textLengthChars) + 1);

    for (uint32_t i = 0; i < textLengthChars; i++)
    {
        textData[i] = meaningfulText[i % snippetLength];
    }

    textData[textLengthChars] = static_cast<CharT>('\0');

    const uint32_t formattedCount = (expectMatch && patternCount > 0U) ? (patternCount - 1U) : patternCount;
    const CharT*   fmt            = expectMatch
                                        ? StrLiteral<CharT>::get("*allocation*%u*", L"*allocation*%u*")
                                        : StrLiteral<CharT>::get("*random*notfound*%u*", L"*random*notfound*%u*");

    if (!RegisterFormattedPatterns(engine, formattedCount, &fmt, 1U))
    {
        return false;
    }

    // Ensure at least one known good pattern matches if we expect a match
    if (expectMatch && patternCount > 0U)
    {
        const CharT*   matchPattern = StrLiteral<CharT>::get("*allocation*", L"*allocation*");
        PatternContext ctx          = { patternCount - 1U };

        if (engine.AddPattern(matchPattern, Engine::WildcardScope::Default, ctx) != Engine::Status::Success)
        {
            return false;
        }
    }

    if (engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    return ExecutePerformanceBenchmark(engine,
                                       std::basic_string_view<CharT>(textData.get(), textLengthChars),
                                       patternCount,
                                       expectMatch,
                                       testName,
                                       description,
                                       patternType,
                                       expectMatch);
}

// -------------------------------------------------------------------------------------
// Benchmarks exact string matching across genuinely distinct patterns, optionally
// forcing uncompressed Path C via depth-1 Op::Any guards when forcePathC is true.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunExactStringPerformanceTier(uint32_t    patternCount,
                                          uint32_t    textLengthChars,
                                          bool        expectMatch,
                                          const char* testName,
                                          const char* description,
                                          const char* patternType,
                                          bool        forcePathC = false,
                                          TPolicy     policy     = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 || patternCount == 0 || textLengthChars == 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine   engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));
    uint32_t addedGuards = 0U;

    if (!RegisterDistinctExactPatterns(engine, patternCount, textLengthChars, forcePathC, addedGuards) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    if (forcePathC && engine.GetStateWordCount() <= 4096U)
    {
        LOG_ERR("[!] %s - Expected Path C (> 4,096 Words), Got %u Words\n",
                testName,
                engine.GetStateWordCount());
        return false;
    }

    auto textData = std::make_unique<CharT[]>(static_cast<size_t>(textLengthChars) + 1);
    FillDistinctExactPattern(textData.get(), textLengthChars, patternCount - 1U);

    if (!expectMatch)
    {
        // Mutate the final character to reserved 'Z' for a deepest-path near-miss rejection
        textData[textLengthChars - 1U] = static_cast<CharT>('Z');
    }

    textData[textLengthChars] = static_cast<CharT>('\0');

    return ExecutePerformanceBenchmark(engine,
                                       std::basic_string_view<CharT>(textData.get(), textLengthChars),
                                       patternCount + addedGuards,
                                       expectMatch,
                                       testName,
                                       description,
                                       patternType);
}

// -------------------------------------------------------------------------------------
// Cold-Corpus Tier 1: Realistic file paths across ALL patternCount rules with mixed
// hits (~12.5%) and deep near-miss rejections (~87.5%) backed by a >LLC slab.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunColdPathCorpusPerformanceTier(uint32_t    patternCount,
                                             uint32_t    threadCount,
                                             const char* testName,
                                             const char* description,
                                             const char* patternType,
                                             TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 || patternCount == 0)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!RegisterRealisticPathPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    const CharT* subDirs[4] =
    {
        StrLiteral<CharT>::get("bin",         L"bin"),
        StrLiteral<CharT>::get(PATH_SUBDIR_1, WIDEN_STRING(PATH_SUBDIR_1)),
        StrLiteral<CharT>::get(PATH_SUBDIR_2, WIDEN_STRING(PATH_SUBDIR_2)),
        StrLiteral<CharT>::get("runtime",     L"runtime")
    };

    const CharT* users[4] =
    {
        StrLiteral<CharT>::get("alice",         L"alice"),
        StrLiteral<CharT>::get("svc_backup",    L"svc_backup"),
        StrLiteral<CharT>::get("administrator", L"administrator"),
        StrLiteral<CharT>::get("dev01",         L"dev01")
    };

    const CharT* pathSep      = StrLiteral<CharT>::get(PATH_SEP,            WIDEN_STRING(PATH_SEP));
    const CharT* p0Prefix     = StrLiteral<CharT>::get(PATH_P0_PREFIX,      WIDEN_STRING(PATH_P0_PREFIX));
    const CharT* p0HitTail    = StrLiteral<CharT>::get(PATH_P0_HIT_TAIL,    WIDEN_STRING(PATH_P0_HIT_TAIL));
    const CharT* p0MissTail   = StrLiteral<CharT>::get(PATH_P0_MISS_TAIL,   WIDEN_STRING(PATH_P0_MISS_TAIL));
    const CharT* p1Prefix     = StrLiteral<CharT>::get(PATH_P1_PREFIX,      WIDEN_STRING(PATH_P1_PREFIX));
    const CharT* p1HitExt     = StrLiteral<CharT>::get(PATH_P1_HIT_EXT,     WIDEN_STRING(PATH_P1_HIT_EXT));
    const CharT* p1MissExt    = StrLiteral<CharT>::get(PATH_P1_MISS_EXT,    WIDEN_STRING(PATH_P1_MISS_EXT));
    const CharT* p2Prefix     = StrLiteral<CharT>::get(PATH_P2_PREFIX,      WIDEN_STRING(PATH_P2_PREFIX));
    const CharT* p2Mid        = StrLiteral<CharT>::get(PATH_P2_MID,         WIDEN_STRING(PATH_P2_MID));
    const CharT* p2HitExt     = StrLiteral<CharT>::get(PATH_P2_HIT_EXT,     WIDEN_STRING(PATH_P2_HIT_EXT));
    const CharT* p2MissExt    = StrLiteral<CharT>::get(PATH_P2_MISS_EXT,    WIDEN_STRING(PATH_P2_MISS_EXT));
    const CharT* p3Prefix     = StrLiteral<CharT>::get(PATH_P3_PREFIX,      WIDEN_STRING(PATH_P3_PREFIX));
    const CharT* p3HitExt     = StrLiteral<CharT>::get(".tmp",              L".tmp");
    const CharT* p3MissPrefix = StrLiteral<CharT>::get(PATH_P3_MISS_PREFIX, WIDEN_STRING(PATH_P3_MISS_PREFIX));
    const CharT* p3MissTail   = StrLiteral<CharT>::get(PATH_P3_MISS_TAIL,   WIDEN_STRING(PATH_P3_MISS_TAIL));

    const size_t                 entryCount = ComputeColdCorpusEntryCount(72ULL * sizeof(CharT));
    PerfCorpusBuffer<CharT>      corpus;
    std::vector<PerfCorpusSlice> slices;
    uint64_t                     prngState  = 0xC01DCAFE12345678ULL ^ patternCount;

    corpus.slab.reserve(entryCount * 76ULL);
    slices.reserve(entryCount);

    for (size_t e = 0; e < entryCount; ++e)
    {
        const uint64_t roll      = NextPerfPrng(prngState);
        const bool     isHit     = ((roll & 7ULL) == 0ULL); // ~12.5% hit rate
        const uint32_t targetIdx = static_cast<uint32_t>((roll >> 8) % patternCount);
        const size_t   variant   = static_cast<size_t>((roll >> 32) & 3ULL);
        const size_t   startOff  = corpus.slab.size();
        const uint32_t bucket    = isHit ? (targetIdx & 3U) : static_cast<uint32_t>((roll >> 36) & 3ULL);

        if (bucket == 0U)
        {
            AppendCorpusStr(corpus.slab, p0Prefix);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, pathSep);
            AppendCorpusStr(corpus.slab, subDirs[variant]);
            AppendCorpusStr(corpus.slab, isHit ? p0HitTail : p0MissTail);
        }
        else if (bucket == 1U)
        {
            AppendCorpusStr(corpus.slab, p1Prefix);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? p1HitExt : p1MissExt);
        }
        else if (bucket == 2U)
        {
            AppendCorpusStr(corpus.slab, p2Prefix);
            AppendCorpusStr(corpus.slab, users[variant]);
            AppendCorpusStr(corpus.slab, p2Mid);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? p2HitExt : p2MissExt);
        }
        else
        {
            // Varied near-miss rejections (deep tail, mid-path, and early directory mismatch)
            AppendCorpusStr(corpus.slab, isHit ? p3Prefix : p3MissPrefix);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? p3HitExt : p3MissTail);
        }

        const size_t entryLen = corpus.slab.size() - startOff;
        corpus.slab.push_back(static_cast<CharT>('\0'));
        slices.push_back({ startOff, entryLen, isHit });
    }

    FinalizeColdCorpus(corpus, slices, prngState);

    return ExecuteCorpusPerformanceBenchmark(engine,
                                             corpus,
                                             patternCount,
                                             threadCount,
                                             testName,
                                             description,
                                             patternType);
}

// -------------------------------------------------------------------------------------
// Cold-Corpus Tier 2: Pathological multi-wildcard (*A%uB*) corpus with dense near-miss
// decoys (A<digits>C) forcing deep NFA state propagation across a >LLC slab.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunColdPathologicalCorpusPerformanceTier(uint32_t    patternCount,
                                                     uint32_t    avgTextLengthChars,
                                                     uint32_t    threadCount,
                                                     const char* testName,
                                                     const char* description,
                                                     const char* patternType,
                                                     TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 || patternCount == 0 || avgTextLengthChars < 32)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!RegisterPathologicalPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    const size_t                 entryCount = ComputeColdCorpusEntryCount(static_cast<size_t>(avgTextLengthChars) * sizeof(CharT));
    PerfCorpusBuffer<CharT>      corpus;
    std::vector<PerfCorpusSlice> slices;
    uint64_t                     prngState  = 0xBADF00D55AA1122ULL ^ (static_cast<uint64_t>(patternCount) << 16) ^ avgTextLengthChars;

    corpus.slab.reserve(entryCount * (static_cast<size_t>(avgTextLengthChars) + 16ULL));
    slices.reserve(entryCount);

    for (size_t e = 0; e < entryCount; ++e)
    {
        const uint64_t roll      = NextPerfPrng(prngState);
        const bool     isHit     = ((roll & 7ULL) == 0ULL); // ~12.5% hit rate
        const uint32_t minLen    = avgTextLengthChars / 2U;
        const uint32_t spanLen   = avgTextLengthChars;
        const uint32_t entryLen  = minLen + static_cast<uint32_t>((roll >> 16) % (spanLen > 0U ? spanLen : 1U));
        const size_t   startOff  = corpus.slab.size();
        uint32_t       nextDecoy = 24U + static_cast<uint32_t>((roll >> 32) & 31U);

        // Background uses 'C'..'Z' exclusively so accidental 'A<digits>B' sequences cannot occur
        for (uint32_t pos = 0; pos < entryLen;)
        {
            if (pos >= nextDecoy && (pos + 12U) < entryLen)
            {
                const uint64_t decoyRoll = NextPerfPrng(prngState);
                const uint32_t decoyIdx  = static_cast<uint32_t>(decoyRoll % patternCount);
                const size_t   before    = corpus.slab.size();

                // Inject near-miss A<validIndex>C to force full digit-chain NFA traversal before rejecting
                corpus.slab.push_back(static_cast<CharT>('A'));
                AppendCorpusUint(corpus.slab, decoyIdx);
                corpus.slab.push_back(static_cast<CharT>('C'));

                const uint32_t written = static_cast<uint32_t>(corpus.slab.size() - before);
                pos += written;
                nextDecoy = pos + 24U + static_cast<uint32_t>((decoyRoll >> 24) & 31U);
            }
            else
            {
                const uint32_t letter = static_cast<uint32_t>((pos * 7U + static_cast<uint32_t>(e)) % 24U);
                corpus.slab.push_back(static_cast<CharT>('C' + letter));
                pos++;
            }
        }

        // For hit entries, append a guaranteed match for a uniformly chosen pattern near the tail
        if (isHit)
        {
            const uint32_t hitIdx = static_cast<uint32_t>((roll >> 8) % patternCount);
            corpus.slab.push_back(static_cast<CharT>('C'));
            corpus.slab.push_back(static_cast<CharT>('A'));
            AppendCorpusUint(corpus.slab, hitIdx);
            corpus.slab.push_back(static_cast<CharT>('B'));
            corpus.slab.push_back(static_cast<CharT>('C'));
        }

        const size_t actualLen = corpus.slab.size() - startOff;
        corpus.slab.push_back(static_cast<CharT>('\0'));
        slices.push_back({ startOff, actualLen, isHit });
    }

    FinalizeColdCorpus(corpus, slices, prngState);

    return ExecuteCorpusPerformanceBenchmark(engine,
                                             corpus,
                                             patternCount,
                                             threadCount,
                                             testName,
                                             description,
                                             patternType,
                                             true);
}

// -------------------------------------------------------------------------------------
// Cold-Corpus Tier 3: Genuinely distinct exact-literal patterns across a >LLC slab with
// uniform pattern hits (~12.5%) and varied-depth single-character near-misses (~87.5%),
// optionally forcing uncompressed Path C via depth-1 Op::Any guards when forcePathC is true.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy = NfaCaseSensitivePolicy<CharT>>
inline bool RunColdExactStringCorpusPerformanceTier(uint32_t    patternCount,
                                                    uint32_t    textLengthChars,
                                                    uint32_t    threadCount,
                                                    const char* testName,
                                                    const char* description,
                                                    const char* patternType,
                                                    bool        forcePathC = false,
                                                    TPolicy     policy     = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 || patternCount == 0 || textLengthChars < 32)
    {
        return false;
    }

    using Engine = WildcardNfa<PatternContext, CharT, TPolicy>;

    Engine   engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));
    uint32_t addedGuards = 0U;

    if (!RegisterDistinctExactPatterns(engine, patternCount, textLengthChars, forcePathC, addedGuards) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    if (forcePathC && engine.GetStateWordCount() <= 4096U)
    {
        LOG_ERR("[!] %s - Expected Path C (> 4,096 Words), Got %u Words\n",
                testName,
                engine.GetStateWordCount());
        return false;
    }

    const size_t                 entryCount = ComputeColdCorpusEntryCount(static_cast<size_t>(textLengthChars + 1U) * sizeof(CharT));
    PerfCorpusBuffer<CharT>      corpus;
    std::vector<PerfCorpusSlice> slices;
    uint64_t                     prngState  = 0xE5AC7123456789ABULL ^ (static_cast<uint64_t>(patternCount) << 8) ^ textLengthChars;

    corpus.slab.reserve(entryCount * static_cast<size_t>(textLengthChars + 1U));
    slices.reserve(entryCount);

    for (size_t e = 0; e < entryCount; ++e)
    {
        const uint64_t roll      = NextPerfPrng(prngState);
        const bool     isHit     = ((roll & 7ULL) == 0ULL); // ~12.5% hit rate
        const uint32_t targetIdx = static_cast<uint32_t>((roll >> 8) % patternCount);
        const size_t   startOff  = corpus.slab.size();

        corpus.slab.resize(startOff + textLengthChars);
        CharT* entryPtr = corpus.slab.data() + startOff;
        FillDistinctExactPattern(entryPtr, textLengthChars, targetIdx);

        if (!isHit)
        {
            const uint32_t missMode = static_cast<uint32_t>((roll >> 32) % 3U);

            if (missMode == 0U)
            {
                entryPtr[8] = static_cast<CharT>('Z');
            }
            else if (missMode == 1U)
            {
                entryPtr[textLengthChars / 2U] = static_cast<CharT>('Z');
            }
            else
            {
                entryPtr[textLengthChars - 1U] = static_cast<CharT>('Z');
            }
        }

        corpus.slab.push_back(static_cast<CharT>('\0'));
        slices.push_back({ startOff, textLengthChars, isHit });
    }

    FinalizeColdCorpus(corpus, slices, prngState);

    return ExecuteCorpusPerformanceBenchmark(engine,
                                             corpus,
                                             patternCount + addedGuards,
                                             threadCount,
                                             testName,
                                             description,
                                             patternType);
}

// -------------------------------------------------------------------------------------
// Cold-Corpus Tier 4: Multi-byte UTF-8 file paths (Latin-1, Cyrillic, CJK, and emoji)
// distributed across ALL patternCount rules over a >LLC slab.
// -------------------------------------------------------------------------------------
template <NfaCasePolicy<char> TPolicy = NfaUtf8CaseFoldPolicy<char>>
inline bool RunColdUtf8PathCorpusPerformanceTier(uint32_t    patternCount,
                                                 uint32_t    threadCount,
                                                 const char* testName,
                                                 const char* description,
                                                 const char* patternType,
                                                 TPolicy     policy = TPolicy{})
{
    if (g_abortTests.load(std::memory_order_acquire) != 0 || patternCount == 0)
    {
        return false;
    }

    // Probe platform locale folding support before moving policy into the engine
    const bool foldsCyrillic = TPolicy::isCaseInsensitive && (policy(0x043FU) == 0x041FU);
    const bool foldsLatin1   = TPolicy::isCaseInsensitive && (policy(0x00E9U) == 0x00C9U) && (policy(0x00FCU) == 0x00DCU);

    using Engine = WildcardNfa<PatternContext, char, TPolicy>;

    Engine engine(Engine::PathSeparatorMode::Native, g_testConfig.simdMode, std::move(policy));

    if (!RegisterUtf8PathPatterns(engine, patternCount) ||
        engine.Compile() != Engine::Status::Success)
    {
        LOG_ERR("[!] %s - Compile Failed\n", testName);
        return false;
    }

    const char* subDirs[4] =
    {
        "bin",
        PATH_SUBDIR_1,
        UTF8_SUBDIR_2,
        "run_\xF0\x9F\x9A\x80"
    };

    const char* users[4] =
    {
        "alice",
        "\xD0\xB8\xD0\xB2\xD0\xB0\xD0\xBD",
        "\xE7\x94\xA8\xE6\x88\xB7",
        "dev_\xF0\x9F\x9A\x80"
    };

    const size_t                 entryCount = ComputeColdCorpusEntryCount(80ULL);
    PerfCorpusBuffer<char>       corpus;
    std::vector<PerfCorpusSlice> slices;
    uint64_t                     prngState  = 0x07F8C01D87654321ULL ^ patternCount;

    corpus.slab.reserve(entryCount * 88ULL);
    slices.reserve(entryCount);

    for (size_t e = 0; e < entryCount; ++e)
    {
        const uint64_t roll      = NextPerfPrng(prngState);
        const bool     isHit     = ((roll & 7ULL) == 0ULL); // ~12.5% hit rate
        const uint32_t targetIdx = static_cast<uint32_t>((roll >> 8) % patternCount);
        const size_t   variant   = static_cast<size_t>((roll >> 32) & 3ULL);
        const bool     altCase   = ((roll & 16ULL) != 0ULL);
        const size_t   startOff  = corpus.slab.size();
        const uint32_t bucket    = isHit ? (targetIdx & 3U) : static_cast<uint32_t>((roll >> 36) & 3ULL);

        if (bucket == 0U)
        {
            AppendCorpusStr(corpus.slab, UTF8_P0_PREFIX);
            AppendCorpusStr(corpus.slab, (isHit && altCase && foldsCyrillic) ? "\xD0\x9F\xD0\xA0\xD0\x9E\xD0\x95\xD0\x9A\xD0\xA2_"
                                                                             : "\xD0\x9F\xD1\x80\xD0\xBE\xD0\xB5\xD0\xBA\xD1\x82_");
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, PATH_SEP);
            AppendCorpusStr(corpus.slab, subDirs[variant]);
            AppendCorpusStr(corpus.slab, isHit ? ((altCase && foldsLatin1) ? UTF8_P0_HIT_HI : UTF8_P0_HIT_LO) : UTF8_P0_MISS);
        }
        else if (bucket == 1U)
        {
            AppendCorpusStr(corpus.slab, UTF8_P1_PREFIX);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? ((altCase && TPolicy::isCaseInsensitive) ? UTF8_P1_HIT_HI : UTF8_P1_HIT_LO) : UTF8_P1_MISS);
        }
        else if (bucket == 2U)
        {
            AppendCorpusStr(corpus.slab, UTF8_P0_PREFIX);
            AppendCorpusStr(corpus.slab, users[variant]);
            AppendCorpusStr(corpus.slab, UTF8_P2_MID);
            AppendCorpusStr(corpus.slab, (isHit && altCase && foldsLatin1) ? "M\xC3\x9CNCHEN_" : "m\xC3\xBCnchen_");
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? ((altCase && TPolicy::isCaseInsensitive) ? UTF8_P2_HIT_HI : UTF8_P2_HIT_LO) : ".log");
        }
        else
        {
            AppendCorpusStr(corpus.slab, UTF8_P3_PREFIX);
            AppendCorpusUint(corpus.slab, targetIdx);
            AppendCorpusStr(corpus.slab, isHit ? ((altCase && TPolicy::isCaseInsensitive) ? ".TMP" : ".tmp") : ".dat");
        }

        const size_t entryLen = corpus.slab.size() - startOff;
        corpus.slab.push_back('\0');
        slices.push_back({ startOff, entryLen, isHit });
    }

    FinalizeColdCorpus(corpus, slices, prngState);

    return ExecuteCorpusPerformanceBenchmark(engine,
                                             corpus,
                                             patternCount,
                                             threadCount,
                                             testName,
                                             description,
                                             patternType);
}

// -------------------------------------------------------------------------------------
// Unified helper wrapping boilerplate execution of performance tiers for any text base.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT, NfaCasePolicy<CharT> TPolicy, NfaCasePolicy<CharT> TCSPolicy>
inline void ExecutePerformanceTiers(uint32_t& passedCount,
                                    uint32_t& failedCount)
{
    RunPerfTest([&]() { return RunPerformanceTier<CharT, TPolicy>(10, 512, true, "Small Pathological", "Evaluates throughput against 10 pathological wildcard rules over a 512-unit buffer.", "Pathological (*A%dB*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunPerformanceTier<CharT, TPolicy>(100, 10240, true, "Medium Pathological", "Evaluates throughput against 100 pathological wildcard rules over a 10KB buffer.", "Pathological (*A%dB*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunPerformanceTier<CharT, TPolicy>(1000, 102400, true, "Large Pathological", "Evaluates throughput against 1,000 pathological wildcard rules over a 100KB buffer.", "Pathological (*A%dB*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunPerformanceTier<CharT, TPolicy>(100, 10240, false, "Negative Mismatch", "Tests negative mismatch throughput across 100 pathological wildcard rules over a 10KB buffer.", "Pathological (*A%dB*)"); }, passedCount, failedCount);

    RunPerfTest([&]() { return RunRealisticPathPerformanceTier<CharT, TPolicy>(10, true, "Realistic Paths", "Benchmarks against a small set of 10 typical OS file paths.", PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunRealisticPathPerformanceTier<CharT, TPolicy>(100, true, "Realistic Paths", "Benchmarks against a medium set of 100 typical OS file paths.", PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunRealisticPathPerformanceTier<CharT, TPolicy>(1000, true, "Realistic Paths", "Benchmarks against a large set of 1,000 typical OS file paths.", PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunRealisticPathPerformanceTier<CharT, TPolicy>(10000, true, "Realistic Paths", "Benchmarks against a massive set of 10,000 typical OS file paths.", PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunRealisticPathPerformanceTier<CharT, TPolicy>(1000, false, "Negative Paths", "Tests mismatch throughput when no paths match across 1,000 OS file path rules.", PATH_DESC); }, passedCount, failedCount);

    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<CharT, TPolicy>(100, 1024, true, "Meaningful Text", "Simulates 1KB real-world prose with multi-wildcard boundaries.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<CharT, TPolicy>(100, 10240, true, "Meaningful Text", "Simulates 10KB real-world prose with multi-wildcard boundaries.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<CharT, TPolicy>(100, 102400, true, "Meaningful Text", "Simulates 100KB real-world prose with multi-wildcard boundaries.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<CharT, TPolicy>(100, 102400, false, "Meaningful Negative", "Tests mismatch behavior on 100KB real-world prose context.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);

    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<CharT, TCSPolicy>(100, 102400, true, "Case-Sensitive Prose", "Simulates 100KB case-sensitive prose utilizing raw character evaluations.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);

    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(10, 128, true, "Exact String", "Simulates 128-unit exact matching across 10 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(100, 128, true, "Exact String", "Simulates 128-unit exact matching across 100 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(1000, 128, true, "Exact String", "Simulates 128-unit exact matching across 1,000 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(10000, 128, true, "Exact String", "Simulates 128-unit exact matching across 10,000 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(10000, 128, true, "Exact String [Path C]", "Simulates 128-unit exact matching with depth-1 '?' guards forcing uncompressed Path C.", "Exact Literal + Depth-1 '?' (Path C)", true); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(100, 128, false, "Exact String Negative", "Tests deepest-path mismatch rejection on 128-unit exact literals across 100 rules.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);

    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(10, 256, true, "Exact String", "Simulates 256-unit exact matching across 10 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(100, 256, true, "Exact String", "Simulates 256-unit exact matching across 100 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(1000, 256, true, "Exact String", "Simulates 256-unit exact matching across 1,000 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(10000, 256, true, "Exact String", "Simulates 256-unit exact matching across 10,000 distinct Radix-compressed literals.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<CharT, TPolicy>(100, 256, false, "Exact String Negative", "Tests deepest-path mismatch rejection on 256-unit exact literals across 100 rules.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);

    // Cold-Corpus (>LLC slab) & Multi-Thread Scaling Benchmarks
    const uint32_t scalingThreads = GetPhysicalPCoreCount();

    RunPerfTest([&]() { return RunColdPathCorpusPerformanceTier<CharT, TPolicy>(1000, 1, "Cold Corpus Paths [1T]", "Shuffled >LLC corpus across all 1,000 path rules with mixed hits and near-misses.", PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunColdPathCorpusPerformanceTier<CharT, TPolicy>(10000, 1, "Cold Corpus Paths [1T]", "Shuffled >LLC corpus across all 10,000 path rules stressing NFA table residency.", PATH_DESC); }, passedCount, failedCount);

    if (scalingThreads > 1)
    {
        RunPerfTest([&]() { return RunColdPathCorpusPerformanceTier<CharT, TPolicy>(10000, scalingThreads, "Cold Corpus Paths [MT]", "Multi-threaded >LLC corpus scaling across physical P-cores (10,000 path rules).", PATH_DESC); }, passedCount, failedCount);
    }

    RunPerfTest([&]() { return RunColdPathologicalCorpusPerformanceTier<CharT, TPolicy>(100, 512, 1, "Cold Corpus Pathological [1T]", "Shuffled >LLC corpus with dense A<digits>C decoys forcing deep NFA state traversal.", "Pathological (*A%dB*) + Near-Miss Decoys"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunColdPathologicalCorpusPerformanceTier<CharT, TPolicy>(1000, 2048, 1, "Cold Corpus Pathological [1T]", "Shuffled >LLC corpus stressing 1,000 wildcard rules and multi-word active bitmasks.", "Pathological (*A%dB*) + Near-Miss Decoys"); }, passedCount, failedCount);

    if (scalingThreads > 1)
    {
        RunPerfTest([&]() { return RunColdPathologicalCorpusPerformanceTier<CharT, TPolicy>(1000, 2048, scalingThreads, "Cold Corpus Pathological [MT]", "Multi-threaded >LLC pathological scaling across physical P-cores (1,000 rules).", "Pathological (*A%dB*) + Near-Miss Decoys"); }, passedCount, failedCount);
    }

    RunPerfTest([&]() { return RunColdExactStringCorpusPerformanceTier<CharT, TPolicy>(1000, 128, 1, "Cold Corpus Exact [1T]", "Shuffled >LLC corpus over 1,000 distinct 128-unit literals with varied misses.", "Exact Literal (Distinct, Cold, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunColdExactStringCorpusPerformanceTier<CharT, TPolicy>(10000, 128, 1, "Cold Corpus Exact [1T]", "Shuffled >LLC corpus over 10,000 distinct 128-unit literals with varied misses.", "Exact Literal (Distinct, Cold, Radix)"); }, passedCount, failedCount);

    if (scalingThreads > 1)
    {
        RunPerfTest([&]() { return RunColdExactStringCorpusPerformanceTier<CharT, TPolicy>(10000, 128, scalingThreads, "Cold Corpus Exact [MT]", "Multi-threaded >LLC Radix scaling across physical P-cores (10,000 distinct literals).", "Exact Literal (Distinct, Cold, Radix)"); }, passedCount, failedCount);
    }

    // True uncompressed Path C cold-corpus benchmarks (10,000 distinct literals + depth-1 '?' guards)
    RunPerfTest([&]() { return RunColdExactStringCorpusPerformanceTier<CharT, TPolicy>(10000, 128, 1, "Cold Corpus Path C [1T]", "Shuffled >LLC corpus over 10,000 literals + depth-1 '?' guards stressing Path C.", "Exact Literal + Depth-1 '?' (Cold, Path C)", true); }, passedCount, failedCount);

    if (scalingThreads > 1)
    {
        RunPerfTest([&]() { return RunColdExactStringCorpusPerformanceTier<CharT, TPolicy>(10000, 128, scalingThreads, "Cold Corpus Path C [MT]", "Multi-threaded >LLC Path C scaling across physical P-cores (uncompressed).", "Exact Literal + Depth-1 '?' (Cold, Path C)", true); }, passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Executes all parameterized performance benchmark variations.
// -------------------------------------------------------------------------------------
template <SupportedNfaChar CharT>
inline void RunPerformanceForType(uint32_t& passedCount,
                                  uint32_t& failedCount)
{
    if constexpr (std::is_same_v<CharT, wchar_t>)
    {
        ExecutePerformanceTiers<wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t>, NfaCaseSensitivePolicy<wchar_t>>(passedCount, failedCount);
    }
    else
    {
        ExecutePerformanceTiers<char, NfaAsciiCaseFoldPolicy<char>, NfaCaseSensitivePolicy<char>>(passedCount, failedCount);
    }
}

// -------------------------------------------------------------------------------------
// Executes UTF-8 performance benchmarks: a focused pure-ASCII parity subset (proving
// zero UTF-8 overhead on ASCII inputs), non-ASCII multi-byte wildcard skipping tests,
// and realistic multi-byte UTF-8 file path benchmarks (hot & cold >LLC).
// -------------------------------------------------------------------------------------
inline void RunPerformanceForUtf8(uint32_t& passedCount,
                                  uint32_t& failedCount)
{
    using Utf8CI = NfaUtf8CaseFoldPolicy<char>;
    using Utf8CS = NfaUtf8CaseSensitivePolicy<char>;

    // Compact pure-ASCII parity subset covering SIMD skippers, prose, Radix, and cold Path B
    RunPerfTest([&]() { return RunPerformanceTier<char, Utf8CI>(10, 512, true, "Small Pathological", "Evaluates UTF-8 pure-ASCII parity against 10 pathological wildcard rules (512-byte text).", "Pathological (*A%dB*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunPerformanceTier<char, Utf8CI>(1000, 102400, true, "Large Pathological", "Evaluates UTF-8 pure-ASCII streaming parity on 1,000 pathological wildcard rules (100KB text).", "Pathological (*A%dB*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<char, Utf8CI>(100, 1024, true, "Meaningful Text", "Simulates 1KB real-world ASCII prose under UTF-8 case-folding.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<char, Utf8CI>(100, 102400, true, "Meaningful Text", "Simulates 100KB real-world ASCII prose under UTF-8 case-folding.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<char, Utf8CI>(100, 102400, false, "Meaningful Negative", "Tests mismatch behavior on 100KB ASCII prose under UTF-8 case-folding.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunMeaningfulTextPerformanceTier<char, Utf8CS>(100, 102400, true, "Case-Sensitive Prose", "Simulates 100KB ASCII prose under case-sensitive UTF-8.", "Prose Boundaries (*xxx*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunExactStringPerformanceTier<char, Utf8CI>(10, 256, true, "Exact String", "Simulates 256-byte ASCII Radix literal verification under UTF-8 case-folding.", "Exact Literal (Distinct, Radix)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunColdPathCorpusPerformanceTier<char, Utf8CI>(1000, 1, "Cold Corpus Paths [1T]", "Shuffled >LLC ASCII path parity check across 1,000 rules under UTF-8.", PATH_DESC); }, passedCount, failedCount);

    // Non-ASCII multi-byte UTF-8 wildcard skipping benchmarks
    RunPerfTest([&]() { return RunUtf8NonAsciiWildcardPerformanceTier<Utf8CI>({ "*allocation*" }, "ALLOCATION", 102400, "UTF-8 Non-ASCII Digraph [CI]", "Scans 100KB multi-byte Cyrillic/CJK/accented UTF-8 prose for '*allocation*' without stopping on non-ASCII bytes.", "UTF-8 Non-ASCII Prose (*allocation*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunUtf8NonAsciiWildcardPerformanceTier<Utf8CS>({ "*alpha*", "*beta*", "*gamma*", "*delta*", "*omega*" }, "omega", 102400, "UTF-8 Non-ASCII Multi-Exit [CS]", "Scans 100KB multi-byte UTF-8 prose via 5-exit AsciiSetLut SIMD without stalling on non-ASCII bytes.", "UTF-8 Non-ASCII Multi-Exit (*alpha*..*omega*)"); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunUtf8NonAsciiWildcardPerformanceTier<Utf8CS>({ "*\xE6\x9D\xB1\xE4\xBA\xAC*" }, "\xE6\x9D\xB1\xE4\xBA\xAC", 102400, "UTF-8 Non-ASCII Exact Target [CS]", "Scans 100KB multi-byte UTF-8 prose with dense 0xE6 CJK decoys via 2-byte UTF-8 digraph SIMD.", "UTF-8 Non-ASCII CJK Digraph (*\xE6\x9D\xB1\xE4\xBA\xAC*)"); }, passedCount, failedCount);

    // Multi-byte UTF-8 File Path Benchmarks (Hot & Cold >LLC)
    RunPerfTest([&]() { return RunUtf8RealisticPathPerformanceTier<Utf8CI>(1000, true, "UTF-8 Realistic Paths [CI]", "Benchmarks 1,000 case-insensitive UTF-8 multi-byte file paths (Cyrillic/CJK/Latin-1/Emoji).", UTF8_PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunUtf8RealisticPathPerformanceTier<Utf8CI>(1000, false, "UTF-8 Negative Paths [CI]", "Tests mismatch behavior on 1,000 case-insensitive UTF-8 file paths.", UTF8_PATH_DESC); }, passedCount, failedCount);
    RunPerfTest([&]() { return RunUtf8RealisticPathPerformanceTier<Utf8CS>(1000, true, "UTF-8 Realistic Paths [CS]", "Benchmarks 1,000 case-sensitive UTF-8 multi-byte file paths.", UTF8_PATH_DESC); }, passedCount, failedCount);

    // Cold-Corpus (>LLC slab) & Multi-Thread Scaling UTF-8 Path Benchmarks
    const uint32_t scalingThreads = GetPhysicalPCoreCount();

    RunPerfTest([&]() { return RunColdUtf8PathCorpusPerformanceTier<Utf8CI>(1000, 1, "Cold Corpus UTF-8 Paths [CI | 1T]", "Shuffled >LLC corpus across 1,000 multi-byte UTF-8 paths with mixed hits/misses.", UTF8_PATH_DESC); }, passedCount, failedCount);

    if (scalingThreads > 1)
    {
        RunPerfTest([&]() { return RunColdUtf8PathCorpusPerformanceTier<Utf8CI>(1000, scalingThreads, "Cold Corpus UTF-8 Paths [CI | MT]", "Multi-threaded >LLC UTF-8 path scaling across physical P-cores.", UTF8_PATH_DESC); }, passedCount, failedCount);
    }

    RunPerfTest([&]() { return RunColdUtf8PathCorpusPerformanceTier<Utf8CS>(1000, 1, "Cold Corpus UTF-8 Paths [CS | 1T]", "Shuffled >LLC corpus exercising 1,000 case-sensitive multi-byte UTF-8 path rules.", UTF8_PATH_DESC); }, passedCount, failedCount);
}

// -------------------------------------------------------------------------------------
// Dispatches performance suites for all configured character/encoding types and reports
// aggregate pass/fail totals.
// -------------------------------------------------------------------------------------
inline void RunAllPerformanceTests(TestSuiteConfig* config,
                                   uint32_t&        outTotalPassed,
                                   uint32_t&        outTotalFailed)
{
    LOG_INFO("\n=========================================================================================\n");
    LOG_INFO("--- Performance Tests (Throughput) ---\n");
    LOG_INFO("=========================================================================================\n");

    uint32_t passedCount = 0;
    uint32_t failedCount = 0;

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Both ||
        config->stringType == StringTestType::WChar)
    {
        RunPerformanceForType<wchar_t>(passedCount, failedCount);
    }

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Both ||
        config->stringType == StringTestType::Char)
    {
        RunPerformanceForType<char>(passedCount, failedCount);
    }

    if (config->stringType == StringTestType::All ||
        config->stringType == StringTestType::Utf8)
    {
        RunPerformanceForUtf8(passedCount, failedCount);
    }

    if (g_abortTests.load(std::memory_order_acquire) != 0)
    {
        LOG_ERR("\n[!] PERFORMANCE SUITE ABORTED DUE TO CRITICAL THREAD LOGIC FAILURE (%u passed, %u failed)\n",
                passedCount,
                failedCount);
    }
    else if (failedCount == 0)
    {
        LOG_INFO("\n[+] ALL PERFORMANCE TESTS SUCCEEDED (%u passed)\n", passedCount);
    }
    else
    {
        LOG_ERR("\n[!] SOME PERFORMANCE TESTS FAILED (%u passed, %u failed)\n", passedCount, failedCount);
    }

    outTotalPassed += passedCount;
    outTotalFailed += failedCount;
}

// Convenience overload running performance suites without returning aggregate totals.
inline void RunAllPerformanceTests(TestSuiteConfig* config)
{
    uint32_t totalPassed = 0;
    uint32_t totalFailed = 0;
    RunAllPerformanceTests(config, totalPassed, totalFailed);
}

// Raises process scheduling priority to reduce benchmark jitter.
static void set_high_priority()
{
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#else
    (void)setpriority(PRIO_PROCESS, 0, -10);
#endif
}

// -------------------------------------------------------------------------------------
// Main routine that bootstraps all correctness checks and triggers performance evaluation.
// -------------------------------------------------------------------------------------
inline void RunTests(void* context)
{
    TestSuiteConfig* config = static_cast<TestSuiteConfig*>(context);

    SimdMode requestedMode = config ? config->simdMode : SimdMode::Auto;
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

    set_high_priority();

    uint32_t totalPassed = 0;
    uint32_t totalFailed = 0;

    // Correctness checks are always prioritized before executing expensive bandwidth operations
    if (config && config->runCorrectness)
    {
        RunAllCorrectnessTests(config, totalPassed, totalFailed);
    }

    if (config && config->runPerformance)
    {
        RunAllPerformanceTests(config, totalPassed, totalFailed);
    }

    LOG_INFO("\n--- All Tests Finished (Total Passed: %u, Total Failed: %u) ---\n\n",
             totalPassed,
             totalFailed);

    FlushLogs();
}