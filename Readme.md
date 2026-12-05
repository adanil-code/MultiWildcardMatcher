# WildcardNfa

**Cross-Platform Bit-Parallel Thompson NFA Multi-Wildcard Matching Engine**

![Platform: Windows | Linux | macOS (x64 | ARM64)](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS%20%28x64%20%7C%20ARM64%29-blue)
![Language: C++20](https://img.shields.io/badge/Language-C%2B%2B20-orange)
![Environment: User Mode](https://img.shields.io/badge/Environment-User%20Mode-success)
![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)

* **Single-include C++20 header:** Drop-in `#include "wild_card_nfa.h"` with zero external dependencies, `noexcept` API, no recursion, no JIT, and built-in path-segment scoping.
* **Shared-state, multi-pattern evaluation without per-rule matching loops:** Evaluates thousands of `*`/`?` rules together in $O(N \cdot W_{\text{active}})$ time (up to **4.19M states**) with no backtracking blowups.
* **Multi-ISA SIMD speed ([benchmarks](#benchmarks--scaling-performance)):** Auto-dispatches **AVX-512**, **AVX2**, **SSE4.1**, and **NEON**—reaching **27.1–59.4 GiB/s** on 100 KB scans (up to **14.0x** over scalar) and **172–283 ns** mean latency on 10,000 file paths.
* **Zero-transcoding Unicode:** Matches raw `char`, UTF-8, UTF-16, and UTF-32 natively without `setlocale()`—sustaining **34.6–43.8 GiB/s** directly over multi-byte UTF-8 prose.
* **Scalable concurrent reads ([benchmarks](#benchmarks--scaling-performance)):** Wait-free stack fast-path ($\le 4{,}096$ states) and mutex-free/per-thread scratch for larger sets—scaling up to **6.2x** on 6 P-cores and **7.6x** on 8 vCPUs over 64 MiB cold corpora (up to **33.04M ops/s**).
* **Verified on x64:** **630+ correctness tests** (including differential fuzzing & x64 SIMD backend parity) and **89 benchmark tiers** passing with zero mismatches on Windows (MSVC 2026) and Linux (GCC 16).

## Table of Contents
1. [Overview](#overview)
2. [Quick Start & API Overview](#quick-start--api-overview)
3. [Architecture & Algorithms](#architecture--algorithms)
   * [High-Level Lifecycle](#high-level-lifecycle)
   * [1. Compile-Time Graph Optimization & Layout](#1-compile-time-graph-optimization--layout)
   * [2. Bit-Parallel Simulation, Hierarchical Bitset Tiers & Scratch Architecture](#2-bit-parallel-simulation-hierarchical-bitset-tiers--scratch-architecture)
   * [3. Multi-ISA SIMD & 64-Bit SWAR Acceleration Architecture](#3-multi-isa-simd--64-bit-swar-acceleration-architecture)
   * [4. Zero-Transcoding Unicode & Compile-Time Policy Architecture](#4-zero-transcoding-unicode--compile-time-policy-architecture)
   * [5. Cache-Line-Engineered Memory Layout](#5-cache-line-engineered-memory-layout)
4. [Benchmarks & Scaling Performance](#benchmarks--scaling-performance)
5. [Project Layout](#project-layout)
6. [Building Instructions](#building-instructions)
7. [Choosing `WildcardNfa` vs. Alternatives](#choosing-wildcardnfa-vs-alternatives)
8. [Conclusion](#conclusion)
9. [License](#license)

---

## Overview

`WildcardNfa` is a header-only, zero-dependency C++20 multi-pattern wildcard matching engine targeting little-endian **Windows, Linux, and macOS (x64, ARM64, and ARM64EC)**. Client code includes only **`wild_card_nfa.h`** (all supporting platform, SIMD, and VM backend headers are internal). It compiles hundreds to hundreds of thousands of `*` and `?` rules offline into a read-only finite automaton and evaluates them together via shared-state, non-backtracking bit-parallel execution—replacing $O(K)$ per-rule loops (`fnmatch`, `PathMatchSpec`) and avoiding backtracking regex engines.

### Engineering Model

#### 1. Matching Model
* **Offline-compiled, full-string, block-mode NFA:** Patterns are registered via `AddPattern()` (each paired with a trivially copyable caller `TContext` payload), compiled once via `Compile()`, and queried against contiguous in-memory strings (`std::basic_string_view` or pointer + length). Patterns match the **entire** input string (use `*pattern*` for substring matching); cross-chunk network streaming is not supported.
* **Two query modes:**
  * `MatchFirst()` returns as soon as any match is confirmed (fastest for existence checks or uniform-action rule sets).
  * `MatchAll()` evaluates to end-of-input, copies up to `maxMatches` matched contexts into caller storage, and reports the total match count in `*outMatchCount` (supporting overflow detection and count-only queries).
* **Deterministic runtime contract & requirements:** All public APIs are strictly `noexcept` (reporting errors via `Status` or `bool`), iterative (bounded stack depth, no recursion), and JIT-free (no executable/RWX memory allocations). Requires little-endian hardware (`x64` / `ARM64` / `ARM64EC`), lock-free 32-bit/pointer atomics, and trivially copyable, copy-assignable `TContext` (over-aligned `TContext` types are supported automatically via C++20 `std::align_val_t`). `WildcardNfa` is non-copyable.

#### 2. Matching Semantics
* **Wildcard syntax & escaping:** `*` matches zero or more units/code points; `?` matches one unit/code point; `|` escapes wildcard tokens (`|*`, `|?`, `||`), while an unrecognized escape or trailing `|` is matched verbatim as literal `|`. Empty patterns (`""`) are valid and match only empty inputs.
* **Path-segment scoping:** Each pattern chooses `WildcardScope::Default` (wildcards cross directory separators) or `WildcardScope::PathSegment` (wildcards halt at separators). Separator characters are configured per engine via `PathSeparatorMode`—defaulting to `Native` (`\` on Windows, `/` on Linux/macOS), with explicit `Backslash`, `Slash`, or `Both` overrides—with zero runtime branching cost.
* **Encoding & Unicode semantics:** Selected at compile time via policy/typedef with zero heap transcoding:
  * Raw 8-bit `char`: byte-level matching (`?` = 1 byte).
  * Code-point-aware UTF-8 (`char`, `char8_t`) and surrogate-pair-aware UTF-16 (`char16_t`, Windows `wchar_t`): `?` matches one complete Unicode scalar value (1–4 UTF-8 bytes or 1–2 UTF-16 units), `*` never splits multi-unit characters, and malformed bytes / unpaired surrogates are preserved losslessly without colliding with valid scalars or `U+FFFD` (and automatically bypass custom user functors).
  * UTF-32 (`char32_t`, macOS/Linux `wchar_t`): native 32-bit scalar matching with identical wildcard boundaries.
* **Case Mapping & Normalization Behavior:** Built-in policies support exact matching, 7-bit ASCII folding (`a-z` $\rightarrow$ `A-Z`), process-locale-independent 1:1 OS-backed Unicode uppercase (plus optional Turkish `i`/`İ`/`ı`/`I`), or inline custom `const noexcept` functors. Matching performs **no Unicode normalization** (NFC `U+00E9` does not match NFD `e` + `U+0301`) and applies **1:1 single-code-point mappings only** (no `ß` $\rightarrow$ `SS`). Since built-in non-ASCII tables are populated from host OS casing APIs without touching global `setlocale()`, edge-case non-ASCII coverage reflects the host OS and installed locales (falling back to Latin-1 on stripped Linux containers without a UTF-8 locale).
* **Match ordering & rule priority:** Neither `MatchFirst()` nor `MatchAll()` guarantees global `AddPattern()` order or rule-specificity priority across distinct patterns. Unrestricted terminal `*` rules may trigger early exit in `MatchFirst()` and preempt more specific rules. Duplicate registrations of the exact same pattern and scope preserve FIFO order. Use `MatchAll()` whenever overlapping rules carry conflicting policy actions.

#### 3. Complexity & Capacity Guarantees
* **Query time:** Non-backtracking evaluation over input length $N$ with $O(N \cdot W_{\text{active}})$ work (a single pass on homogeneous rule sets, or a bounded number of prefiltered sub-passes when anchored/leading-`*` partitioning or leading-`?` stripping is active), where $W_{\text{active}} \le W = \lceil S / 64 \rceil$ is the number of non-zero 64-bit state words active per step. For a fixed compiled automaton, runtime is strictly linear in $N$ (immune to catastrophic backtracking / ReDoS); steady-state `*` scans and deterministic literal runs additionally accelerate via multi-unit SIMD/SWAR skipping.
* **Capacity ceiling & automatic tiers:** Bounded by post-deduplication compiled states $S$ (up to **4,194,304 states** / `65,536` state words per automaton), automatically dispatched across three tiers:
  * **Path A ($\le 4{,}096$ states / $\le 64$ words):** Typically ~50–150 disjoint wildcard patterns ($\approx \lfloor 4{,}096 / L_{\text{avg}} \rfloor$ at 32–64 chars), or hundreds to ~1,000+ shared-prefix / deterministic literal rules (e.g., 1,000 distinct 128-unit exact literals collapse from ~127,000 uncompressed states to **3,400 states** / `54` state words in `Path A-64`).
  * **Path B ($4{,}097\text{..}262{,}144$ states / $65\text{..}4{,}096$ words):** Typically ~4,000–8,000 disjoint patterns ($\approx \lfloor 262{,}144 / L_{\text{avg}} \rfloor$), or tens of thousands (~10,000–80,000+) of shared-prefix path/URL/literal rules.
  * **Path C ($262{,}145\text{..}4{,}194{,}304$ states / $4{,}097\text{..}65{,}536$ words):** Typically ~65,000–130,000+ disjoint patterns ($\approx \lfloor 4{,}194{,}304 / L_{\text{avg}} \rfloor$), or hundreds of thousands to ~1,000,000+ shared-prefix rules (subject to system RAM).
* **Compilation:** Offline pass (`Compile()`) builds deduplicated state and accelerator tables; any subsequent `AddPattern()` invalidates compiled state until `Compile()` runs again.

#### 4. Concurrency Model
* **Immutable read path, external write synchronization:** After `Compile()` publishes the automaton (Acquire/Release atomic barrier), `MatchFirst()`, `MatchAll()`, and `TrimScratchBuffers()` use no engine mutexes and are safe concurrently across arbitrary threads on x64 and ARM64. Mutating methods (`AddPattern()`, `Compile()`, `Clear()`) and `~WildcardNfa()` are **not** thread-safe and must not run concurrently with readers or other mutations.
* **Live rule reloads:** Do not guard queries with a mutex. Build and `Compile()` a new `WildcardNfa` instance offline and publish it atomically via RCU / epoch-based shared pointers (such as [`LockFreeSharedPtr`](https://github.com/adanil-code/LockFreeSharedPtr)) or `std::atomic<std::shared_ptr<T>>`.
* **Progress guarantees by tier:**
  * **Path A:** Unconditionally **wait-free** (stack-only, zero heap allocations, zero atomics beyond the acquire load of `m_compiled`).
  * **Path B / C with pre-reserved `WildcardNfaScratch`:** **Wait-free** on the read path once `Reserve(GetScratchWordsRequired())` succeeds (zero atomics, zero TLS, zero allocator calls; workspace is thread-confined and must not be shared across threads).
  * **Path B / C with automatic internal `ScratchPool`:** Slot coordination uses lock-free atomics (up to 512 slots) with zero allocations on steady-state warm hits; lazy pool creation, segment growth, first-use buffer allocation, 512-slot overflow fallback, and `TrimScratchBuffers()` deallocation call the OS/CRT allocator and may block.

#### 5. Memory Requirements
* **Compiled automaton (heap, read-only during queries):** Roughly **40–45 bytes per live compiled state** for core instruction, metadata, ASCII filter, and bitvector tables—plus exact-sized literal runs, overflow transitions, inlined `TContext` match links, and retained staged pattern buffers (freed on `Clear()` or destruction). Core state-table footprint at tier ceilings:
  * **Path A max** (`4,096` states): **~165–185 KiB**
  * **Path B max** (`262,144` states): **~10.5–11.5 MiB**
  * **Path C max** (`4,194,304` states): **~170–185 MiB** *(plus transient Trie memory during `Compile()`, up to ~100–117 MiB at the 4.19M-state ceiling)*
* **Per-query runtime scratch:**
  * **Path A:** **256 B** (`Path A-16`) or **1,024 B** (`Path A-64`) on the thread stack; **0 B** heap.
  * **Path B:** **~1.1 KiB – 65 KiB** per active concurrent reader slot (`WildcardNfaScratch` or `ScratchPool`).
  * **Path C:** **~65 KiB – 1.02 MiB** per active concurrent reader slot (buffers $\ge 128\text{ KiB}$ allocate via demand-zero `std::calloc` so untouched high-word pages do not fault into physical RAM).
  * The internal `ScratchPool` allocates slots lazily (up to 512) and sheds idle buffers on demand via `TrimScratchBuffers()`. One `WildcardNfaScratch` per worker thread is type-erased and reusable across any number of `WildcardNfa` instances.
* **Process-wide Unicode tables (lazy):** **0 B** faulted for case-sensitive, ASCII-only, or pure-ASCII workloads; **~12 KiB** (BMP) and **~10 KiB** (SMP) active RAM on first non-ASCII lookup.

### Built-In Case & Encoding Policies Summary

| Policy Template | Character Types | Wildcard Unit (`?` / `*`) | Case Mapping | Primary Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **`NfaCaseSensitivePolicy<CharT>`** | `char`, `char8_t`, `char16_t`, `char32_t`, `wchar_t` | Raw units (`8/32-bit`); **UTF-16 scalar values** (`16-bit`) | None (exact binary equality) | Peak-throughput exact byte streams, POSIX paths, UTF-16/UTF-32 identifiers |
| **`NfaAsciiCaseFoldPolicy<CharT>`** | `char`, `char8_t`, `char16_t`, `char32_t`, `wchar_t` | Raw units (`8/32-bit`); **UTF-16 scalar values** (`16-bit`) | 7-bit ASCII (`a-z` $\rightarrow$ `A-Z`); rejects non-ASCII patterns (`> 0x7F`) | HTTP/MIME/SIP headers, DNS names, ASCII extensions (`*.exe`, `*.log`) |
| **`NfaUnicodeCaseFoldPolicy<CharT, IsTurkish>`** | `char16_t`, `char32_t`, `wchar_t` (`sizeof >= 2`) | **UTF-16 / UTF-32 scalar values** (surrogate-pair safe) | Process-locale-independent 1:1 Unicode uppercase via lazy OS-backed BMP/SMP delta tries (+ optional Turkish `i`/`İ`/`ı`/`I`); no normalization | Windows NTFS/registry `wchar_t` paths, internationalized UTF-16/UTF-32 text |
| **`NfaUtf8CaseSensitivePolicy<CharT>`** | `char`, `char8_t` (`sizeof == 1`) | **RFC 3629 UTF-8 code points** (1..4 bytes) | None (exact Unicode scalar equality; lossless malformed-byte sentinels) | Linux/macOS UTF-8 paths, URLs, JSON keys, and logs with true code-point `?` |
| **`NfaUtf8CaseFoldPolicy<CharT, IsTurkish>`** | `char`, `char8_t` (`sizeof == 1`) | **RFC 3629 UTF-8 code points** (1..4 bytes) | Process-locale-independent 1:1 Unicode uppercase including cross-byte-length folds (`ſ` $\leftrightarrow$ `S`, Turkish `i` $\leftrightarrow$ `İ`); no normalization | Case-insensitive UTF-8 matching with zero heap transcoding |
| **`NfaCustomCasePolicy<CharT, TFunctor, ...>`** | Any `SupportedNfaChar` | Fixed-width, UTF-8, or UTF-16 (selectable) | Inline caller `const noexcept` idempotent functor (`0 B` storage if stateless) | Custom NTFS `$UpCase` tables, ICU `u_toupper`, legacy codepages (Win-1252) |

### Platform Support & Verification Matrix

| Target (`OS / Arch`) | Toolchain | SIMD Support | Build | Correctness Suite (630+ Tests) | Benchmarked (`perf_data/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Windows 10/11 (`x64`)** | MSVC 2026 | `Scalar`, `SSE4.1`, `AVX2`, `AVX-512` | Verified | Verified (3 CPUs) | **Yes** (`i7-8086K`, `i7-1165G7`, `i7-12700H`) |
| **Linux — Ubuntu 26.04.1 LTS VM (`x64`)** | GCC 16 (`g++`) | `Scalar`, `SSE4.1`, `AVX2` | Verified | Verified | **Yes** (`i7-8086K` 8-vCPU VM) |
| **Windows (`ARM64` / `ARM64EC`), Linux (`ARM64`), macOS (`ARM64` / `x64`)** | MSVC / GCC / Clang / Apple Clang | `NEON` (ARM64) / x64 SIMD | Supported in source & build scripts | Designed & supported *(not benchmarked due to lack of native ARM64/macOS test hardware)* | No |

---

## Quick Start & API Overview

### Detailed Usage Guide & API Reference

Client code only needs to `#include "wild_card_nfa.h"` (all other `.h` and `.inl` files are internal). Full API specifications, all 17 convenience semantic typedefs, wildcard syntax and escape rules (`*`, `?`, `|`), Unicode behavior, match ordering semantics, and production patterns (RCU hot-reloading, EDR/firewall `MatchAll()` priority resolution, `WildcardNfaScratch` worker pools, `TrimScratchBuffers()`, and custom policies) are documented in separate files:

| Component | Public Header | Usage Guide & Samples | API Reference |
| :--- | :--- | :--- | :--- |
| **Multi-Wildcard NFA Engine & Policies** | `wild_card_nfa.h` | [WildcardNfa Usage Guide](docs/wild_card_nfa_usage.md) | [WildcardNfa API Reference](docs/wild_card_nfa_api.md) |

---

### Core API Summary

| Component / Operation | Primitive / Method | Concurrency Guarantee | Description |
| :--- | :--- | :--- | :--- |
| **Engine Class** | `WildcardNfa<TContext, TChar, TPolicy>` | Non-copyable; `noexcept` | Configured via `PathSeparatorMode`, `SimdMode` (default `Auto`), and optional `TPolicy`; see semantic typedefs (`WildcardNfaA`, `Utf8CaseInsensitiveWildcardNfa`, `CaseInsensitiveWildcardNfaW`, etc.) in the API reference. |
| **External Scratch** | `WildcardNfaScratch` | Thread-confined; move-only | Type-erased reusable Path B/C workspace (`Reserve()`, `Release()`, `CapacityWords()`); wait-free (zero atomics, zero TLS, zero allocs) once pre-reserved. |
| **Pattern Staging** | `AddPattern(view\|ptr+len, scope, ctx)` | **Not thread-safe** | Validates via `TPolicy::IsValid()`, decodes & pre-folds pattern, returns `Status` (`*`, `?`, `|` escapes; `WildcardScope::Default` or `PathSegment`). |
| **Offline Compiler** | `Compile()` | **Not thread-safe** | Builds prefix-merged, Radix-compressed NFA & SIMD tables and publishes with Release ordering. |
| **Single-Match Query** | `MatchFirst(text, &outCtx [, scratch])` | **Wait-free** in Path A or w/ reserved `scratch`; **mutex-free** w/ `ScratchPool` *(may allocate on cold slots)* | Shared-state evaluation with Word-0 permanent-accept early exit. Use **`MatchAll()`** when overlapping rules carry conflicting policy actions. |
| **Multi-Match Query** | `MatchAll(text, outArr, max, &count [, scratch])` | **Wait-free** in Path A or w/ reserved `scratch`; **mutex-free** w/ `ScratchPool` *(may allocate on cold slots)* | Evaluates to EOF, writes up to `max` contexts, and reports total match count in `*count` (enabling overflow detection and count-only queries). |
| **Pool Trimming** | `TrimScratchBuffers(maxRetainedIdle = 0)` | **Mutex-free** slot coordination *(calls allocator to free detached buffers)* | Releases idle internal `ScratchPool` buffers outside slot latches and shrinks the active probe window concurrently with readers. |
| **Reset / Teardown** | `Clear()` | **Not thread-safe** | Releases all staged patterns, compiled tables, partitioned sub-NFAs, and internal scratch pools for offline reuse. |
| **Diagnostics & SIMD** | `GetStateCount()` / `GetStateWordCount()`<br>`GetScratchWordsRequired()`<br>`DetectBestSimdMode()` / `IsSimdModeSupported()`<br>`GetActiveSimdMode()` | **Concurrent read-safe** *(no mutexes)* | Inspects compiled state/tier counts, required `WildcardNfaScratch` words, and host or bound SIMD backend. |

---

### Quick Start: Cross-Platform Path Matching (`MatchFirst` & `MatchAll`)

```cpp
#include <array>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include "wild_card_nfa.h"

enum class RuleAction : uint32_t
{
    Allow = 0,
    Block = 1,
    Audit = 2
};

struct RuleContext
{
    uint32_t   ruleId;
    RuleAction action;
};

int RunQuickStartExample() noexcept
{
    using Engine = Utf8CaseInsensitiveWildcardNfa<RuleContext>;
    using Status = Engine::Status;
    using Scope  = Engine::WildcardScope;

#if defined(_WIN32)
    constexpr std::string_view kTmpRule   = "C:\\srv\\uploads\\tmp\\*.tmp";
    constexpr std::string_view kConfRule  = "*\\confidential\\*.dat";
    constexpr std::string_view kAuditRule = "C:\\srv\\uploads\\*";
    constexpr std::string_view kInput     = "C:\\SRV\\Uploads\\tmp\\cache.TMP";
#else
    constexpr std::string_view kTmpRule   = "/srv/uploads/tmp/*.tmp";
    constexpr std::string_view kConfRule  = "*/confidential/*.dat";
    constexpr std::string_view kAuditRule = "/srv/uploads/*";
    constexpr std::string_view kInput     = "/SRV/Uploads/tmp/cache.TMP";
#endif

    // 1. Default constructor uses PathSeparatorMode::Native ('\\' on Windows, '/' on macOS/Linux)
    //    and SimdMode::Auto. Pass Slash, Backslash, or Both for OS-independent formats (e.g., URLs).
    Engine nfa;

    // 2. Register patterns (pre-decoded and case-folded during AddPattern)
    if (nfa.AddPattern(kTmpRule,   Scope::PathSegment, RuleContext{ 1001U, RuleAction::Block }) != Status::Success ||
        nfa.AddPattern(kConfRule,  Scope::Default,     RuleContext{ 1002U, RuleAction::Block }) != Status::Success ||
        nfa.AddPattern(kAuditRule, Scope::Default,     RuleContext{ 1003U, RuleAction::Audit }) != Status::Success)
    {
        return -1;
    }

    // 3. Compile once offline before querying concurrently from reader threads
    if (nfa.Compile() != Status::Success)
    {
        return -1;
    }

    // 4. MatchFirst: fastest existence/single-hit check (broad Default '*' rules may early-exit)
    RuleContext firstMatch{};
    if (nfa.MatchFirst(kInput, &firstMatch))
    {
        std::printf("MatchFirst -> Rule %u (Action %u)\n",
                    static_cast<unsigned>(firstMatch.ruleId),
                    static_cast<unsigned>(firstMatch.action));
    }

    // 5. MatchAll: collects all matching rules so caller can apply explicit policy priority
    std::array<RuleContext, 8> matches{};
    uint32_t                   matchCount = 0;

    if (nfa.MatchAll(kInput,
                     matches.data(),
                     static_cast<uint32_t>(matches.size()),
                     &matchCount))
    {
        const uint32_t collected = (matchCount < static_cast<uint32_t>(matches.size()))
            ? matchCount
            : static_cast<uint32_t>(matches.size());

        for (uint32_t i = 0; i < collected; i++)
        {
            std::printf("MatchAll[%u] -> Rule %u (Action %u)\n",
                        static_cast<unsigned>(i),
                        static_cast<unsigned>(matches[i].ruleId),
                        static_cast<unsigned>(matches[i].action));
        }
    }

    nfa.Clear();
    return 0;
}
```

### Quick Start: Zero-Atomic Path B / Path C Worker Scratch (`WildcardNfaScratch`)

For large compiled rule sets (`GetScratchWordsRequired() > 0`), each worker thread can own a reusable `WildcardNfaScratch` workspace to bypass internal `ScratchPool` atomics, TLS lookups, and query-time allocations while sharing a single compiled `WildcardNfa` read-only across all cores (see [WildcardNfa Usage Guide](docs/wild_card_nfa_usage.md) for RCU hot-reload and `TrimScratchBuffers()` patterns):

```cpp
#include <cstddef>
#include <cstdint>
#include <string_view>
#include "wild_card_nfa.h"

void WorkerThreadLoop(const CaseInsensitiveWildcardNfaW<uint32_t>& activeNfa,
                      const std::wstring_view*                     inputs,
                      size_t                                       inputCount) noexcept
{
    if (inputs == nullptr || inputCount == 0)
    {
        return;
    }

    // Allocate once per worker thread; type-erased and reusable across any WildcardNfa instances
    WildcardNfaScratch scratch;
    if (!scratch.Reserve(activeNfa.GetScratchWordsRequired()))
    {
        return;
    }

    for (size_t i = 0; i < inputCount; i++)
    {
        uint32_t matchedRuleId = 0;

        // Wait-free, zero-atomic, zero-TLS hot path on Path B and Path C (Path A ignores scratch)
        if (activeNfa.MatchFirst(inputs[i],
                                 &matchedRuleId,
                                 scratch))
        {
            // Dispatch matchedRuleId...
            (void)matchedRuleId;
        }
    }
}
```

---

## Architecture & Algorithms

### High-Level Lifecycle

`WildcardNfa` decouples offline automaton synthesis from concurrent runtime evaluation across three stages:

1. **Staging & Normalization (`AddPattern`):** Validates inputs against the compile-time policy, decodes multi-unit UTF-8/UTF-16 streams into normalized scalar sequences (preserving malformed units via lossless sentinels), pre-folds pattern casing, and appends entries to a staging table. Any mutation after compilation invalidates the active read-only runtime tables.
2. **Offline Automaton Compilation (`Compile`):** Transforms staged rules into a compact, read-only execution representation through five sequential compiler passes:
   * **Rule-Set Partitioning & Prefix Stripping:** Separates mixed anchored and leading-`*` sets into independent sub-automata, and strips eligible leading-`?` prefixes behind fast start-offset prefilters.
   * **Prefix Trie Deduplication & Epsilon Closure:** Merges shared literal and wildcard prefixes into a prefix Trie, collapses consecutive `*` operators, resolves `|` escapes, attaches inlined context chains in FIFO order per accepting node, and precomputes epsilon-closed transition bitmasks.
   * **Root Prefix Hoisting, Radix Compression & Hot/Cold State Numbering:** Extracts any shared anchored root literal prefix, collapses strictly deterministic literal chains into single states, and assigns state indices for cache and bit-word locality.
   * **Accelerator Synthesis:** Precomputes per-word 64-way ASCII compatibility masks, literal-run descriptors with sparse mid-chain restart checkpoints, post-dominating `*` pruning metadata, and root-`*` SIMD/SWAR skipping tables.
   * **Atomic Publication:** Binds the single-entry ISA-specialized VM dispatcher and publishes the compiled state with Release memory ordering so all tables are visible across x64 and ARM64 before readers observe compilation complete.
3. **Concurrent Execution (`MatchFirst` / `MatchAll`):** Dispatches once into the ISA-specialized VM (routing `< 64 B` inputs directly to pure scalar execution), checks any shared root literal prefix in SIMD/SWAR, and simulates all active states simultaneously across the minimal hierarchical bitset tier.

---

### 1. Compile-Time Graph Optimization & Layout

Evaluating thousands of heterogeneous rules inside a single naive Thompson NFA degrades performance for two reasons: unanchored leading `*` / `?` wildcards keep multiple subtrees permanently active (breaking single-state determinism), and long literal segments bloat the state space out of L1/L2 cache and stack-resident tiers. `WildcardNfa` solves both at compile time:

* **Anchored vs. Leading-`*` Partitioning:** When a ruleset mixes anchored paths (e.g., `C:\Windows\...` or `/etc/...`) with unanchored leading-`*` rules (e.g., `*ransom*`), the compiler automatically splits them into an anchored primary automaton and a compact leading-`*` sub-automaton (when `TPolicy` is nothrow copy-constructible). Anchored rules preserve shared root prefixes, deterministic Radix compression, and mid-Trie literal runs, while leading-`*` rules preserve full root-`*` SIMD skipping. Homogeneous sets incur zero partitioning branches at runtime.
* **Leading-`?` Prefix Stripping & $O(1)$ Prefiltering:** Uniform leading-`?` prefixes (`1..63` leading `?`, e.g., `?:\Windows\...` or `?*keyword*`) and mixed deterministic sets ($\le 8$ distinct leading-`?` depths with no root or stripped `*`) are stripped so their suffixes merge into a single Radix-compressed Trie. At query time, passes execute in deterministic order (start-0 anchored $\rightarrow$ ascending stripped leading-`?` offsets $\rightarrow$ partitioned leading-`*`), advancing code-point boundaries incrementally while tracking path separators. Each stripped start offset is guarded by a precomputed 128-bit ASCII first-character reject mask so non-matching offsets fail in ~1 cycle without entering the VM or touching scratch memory; accepting leaves enforce exact offset and `PathSegment` compatibility.
* **Deterministic Radix Compression:** Across strictly deterministic subtrees—nodes with no `Op::Star` or co-active `Op::Any` sibling, including chains beneath a sole `Op::Any` wildcard (such as `\Device\HarddiskVolume?\...`)—at most one branch can ever be active at a time. The compiler collapses every unbranched eligible literal chain ($\ge$ one 64-bit quad; ASCII in UTF-8, BMP in UTF-16) into a **single NFA state** backed by a literal-run descriptor. Reducing $L$-character suffixes to 1 state bit shrinks memory footprint dramatically and keeps large deterministic rule sets inside Path A or Path B.
* **Chain-Contiguous Sibling BFS & Hot/Cold Placement:** State indices are assigned so single-child chains pack into the same 64-bit state word and sibling forks remain contiguous (allowing one 64-way word filter to evaluate entire branches together). On large non-deterministic automata (`> 4,096` Trie nodes), interior states of long non-compressed literal chains ($\ge \max(\text{quad width}, 8)$) are deferred to the cold tail of the state index space so branching nodes, chain heads, chain ends, and accepting leaves remain tightly packed in L3/STLB. On very large automata (`> 16,384` live states), runtime tables are populated in ascending state-index order so each per-word filter table stays L1-resident across all 64 consecutive states in its word.

---

### 2. Bit-Parallel Simulation, Hierarchical Bitset Tiers & Scratch Architecture

A classic bit-parallel NFA simulates all active states in parallel using 64-bit bitmasks, achieving $O(N \cdot W_{\text{active}})$ work per input rather than $O(K \cdot N)$—where $W_{\text{active}}$ is the number of currently non-zero 64-bit state words rather than total compiled words $W$. Since typical queries only activate a tiny fraction of a large automaton at any character step, linear scanning over all $W$ words would dominate runtime.

#### Multi-Level Sparse Bitset Hierarchy
`WildcardNfa` selects one of three hierarchical bitmask tiers automatically based on compiled state-word count, scanning only active branches via hardware trailing-zero bit-scans (`tzcnt`/`bsf` on x64, `rbit+clz` on ARM64) and Kernighan bit-clearing (`x &= x - 1`):

| Execution Tier | State Words | Compiled States | Sparse Hierarchy Structure | Scratch Backing & Progress |
| :--- | :--- | :--- | :--- | :--- |
| **Path A (Small)** | `1 .. 16` | `1 .. 1,024` | 1-level: 64-bit `wordsMask` $\rightarrow$ L1 `states` | 2 × 128 B (256 B) stack ping-pong buffers; **wait-free, 0 allocs, 0 atomics** |
| **Path A (Full)** | `17 .. 64` | `1,025 .. 4,096` | 1-level: 64-bit `wordsMask` $\rightarrow$ L1 `states` | 2 × 512 B (1,024 B) stack ping-pong buffers; **wait-free, 0 allocs, 0 atomics** |
| **Path B** | `65 .. 4,096` | `4,097 .. 262,144` | 3-level: 64-bit `superMask` $\rightarrow$ L2 `wordsMask[64]` $\rightarrow$ L1 `states` | `WildcardNfaScratch` (wait-free once reserved) or internal `ScratchPool` |
| **Path C** | `4,097 .. 65,536` | `262,145 .. 4,194,304` | 4-level: 16-bit `hyperMask` $\rightarrow$ L3 `superMask[16]` $\rightarrow$ L2 `wordsMask[1024]` $\rightarrow$ L1 `states` | `WildcardNfaScratch` (wait-free once reserved) or internal `ScratchPool` |

* **Zero-`memset` Sparse Lifecycle:** Path B and Path C buffers maintain an all-zero invariant across calls. Upper-level mask double-buffers sit at the front of the allocation so sparse queries keep L3, L2, and low L1 words on the same initial 4 KB page. Active words are initialized sparsely from the compiled initial-state hierarchy, consumed words are zeroed inline before ping-pong swaps (allowing mid-string dead-end exits to skip cleanup entirely), and surviving active words are sparsely zeroed on exit.
* **Compact 16-Bit Addressing:** Capping Path C at `65,536` state words (`4,194,304` states) keeps destination word indices natively inside `uint16_t` with zero bit-packing overhead.

#### Segmented Scratch Pooling vs. Thread-Confined Workspaces
Path B and Path C queries obtain pre-zeroed scratch workspaces through two complementary concurrency designs:
* **Caller-Owned `WildcardNfaScratch` (Zero-Atomic / Zero-TLS):** A type-erased, thread-confined workspace reusable across any number of `WildcardNfa` instances of different types and sizes. Once pre-reserved via `Reserve(GetScratchWordsRequired())`, queries are wait-free and perform zero allocator calls. Guarded by a non-atomic re-entrancy flag so accidental same-thread recursion safely falls back to the internal pool without corrupting outer state.
* **Lazily Materialized Segmented `ScratchPool`:** Created on demand only when a Path B/C query runs without an external workspace (zero overhead for Path A or external-scratch-only deployments). Slot coordination uses lock-free atomics across 7 doubling segments (`[8, 8, 16, 32, 64, 128, 256]` up to **512 cache-line-isolated slots**) with $O(1)$ `std::bit_width` indexing, while cold-slot allocation, 512-slot overflow fallback, and `TrimScratchBuffers()` deallocation invoke the OS/CRT allocator outside slot latches:
  * **Home-Slot Affinity & Odd-Stride Probing:** Each thread receives a sticky 0-based affinity seed in a constant-initialized 4-byte POD TLS slot (zero dynamic init guards, zero TLS destructors) and tries a 1-shot home-slot acquire first. On contention, threads probe with a seed-derived odd stride coprime to the power-of-two active window and monotonically expand the window (`4 -> 8 -> ... -> 512`) without skipping segments.
  * **Out-of-Window Stealing & Concurrent Trimming:** Empty slots steal idle buffers top-down strictly outside the active window so post-spike allocations migrate inward without thrashing active workers. `TrimScratchBuffers()` detaches idle buffers and releases slot latches *before* invoking the allocator, then shrinks the active probe window monotonically without freeing segment arrays (eliminating ABA hazards and hazard pointers).
  * **Hybrid Memory Backing:** Buffers `< 128 KiB` use cache-line-aligned `operator new` to prevent cross-thread false sharing on hot Word 0; buffers `>= 128 KiB` (large Path C) use demand-zero `std::calloc` (+1 trailing cache line) so untouched high-word pages never fault into physical RAM while staying visible to ASan/LSan and custom allocators.

---

### 3. Multi-ISA SIMD & 64-Bit SWAR Acceleration Architecture

Wildcard matching spends most of its time in two predictable regimes: scanning past non-matching text while sitting in a self-sustaining `*` steady state, or verifying contiguous literal runs. `WildcardNfa` accelerates both regimes across x64 and ARM64 while keeping the core NFA transition loop compact and scalar-clean.

#### Single-Entry ISA Dispatch & Microarchitecture Isolation
* **Runtime Multi-Versioning:** Host capabilities are probed once per process via CPUID + `OSXSAVE`/`XCR0` on x64 (verifying both hardware and OS register-save support for `SSSE3`/`SSE4.1`, `AVX2`, and `AVX-512F/BW/VL`) and resolved to `NEON` on ARM64. GCC and Clang compile all x64 ISA variants into a single portable binary via per-function target attributes without requiring global `-mavx2`/`-mavx512f` flags.
* **Scalar-Clean VM Frames:** Queries dispatch **once** into an ISA-specialized VM instantiation. Inputs `< 64` bytes immediately tail-jump to the pure-scalar VM so short strings never pay SIMD setup or `vzeroupper` penalties. Vector kernels execute out-of-line so the VM's stack frames remain 100% free of vector spills, stack realignment, and Windows x64 `xmm6..xmm15` callee saves.
* **ISA Hygiene:** The AVX2 backend is strictly pure-VEX (preventing AVX-SSE transition stalls on MSVC builds without `/arch:AVX2`); the AVX-512 backend gates 512-bit ZMM kernels behind pure-scalar `>= 64 B` checks with automatic 32-byte AVX2 tails so short spans never touch ZMM registers; the NEON backend uses strict-aliasing-safe unaligned loads and 4-bit-per-byte nibble-mask lane extraction (`vshrn_n_u16`). Unlikely non-ASCII 16/32-bit blocks delegate to shared cold scalar helpers to keep hot vector loops inside the L1 instruction / uop cache.

#### Steady-State `*` Skipping Taxonomy
When Word 0 is the sole active state word and is self-sustained by unrestricted `Op::Star` states, the engine bypasses per-character NFA stepping using the strongest filter matching the active exit topology:

| Exit Topology | Skipping Algorithm | Throughput & Filtering Mechanism |
| :--- | :--- | :--- |
| **1 literal exit + 1 literal child**<br>*(or 1 exact multi-byte UTF-8 exit)* | **2-Char / 2-Byte Digraph** | Overlapping vector/SWAR loads with single-op bit-5 ASCII case masking (`(x \| 0x20) == (c \| 0x20)`); rejects single-character false hits in-register |
| **1 literal exit + multiple literal children**<br>*(e.g., `*A%dB*`, `*.exe`/`*.dll`)* | **Broadcast + 16-Byte Next-Char LUT** | Vector scan on 1st character + inline 128-bit nibble-LUT verification of 2nd character without waking the scalar VM |
| **1–2 literal exits**<br>*(or 1–2 exact UTF-8 lead bytes)* | **Dual-Broadcast** | Simultaneous 16 / 32 / 64 B/iter equality scan across 1 or 2 target characters |
| **3+ literal exits, all non-accepting with literal-only children** *(SIMD)* | **2-Char 8-Bucket Teddy** | 4×16-byte `pshufb`/`vqtbl1q_u8` nibble LUTs partitioning exits into 8 bit-buckets; cancels false 1st-char hits and cross-pattern pairs in SIMD (packing 16/32-bit ASCII chunks into byte lanes for full vector character density) |
| **3+ literal exits (mixed / custom policy)** *(SIMD)* | **64-Byte Nibble LUT + Adaptive SWAR Pre-Probe** | Pre-replicated 64-byte 1-char nibble LUT (zero store-to-load stalls); adaptively probes short gaps inline in 64-bit SWAR before paying out-of-line SIMD entry overhead |
| **All UTF-8 exits non-ASCII (`>= 0x80`)** | **Pure-ASCII Fast Skip** | Scans 16 / 32 / 64 B/iter until the first UTF-8 lead byte (`>= 0x80`) |
| **Zero exits escaping steady state** *(dynamic)* | **Absorbing Fast-Forward** | Jumps directly to end-of-input in $O(1)$ |

* **UTF-8 `{'I', 'S', 'K'}` Non-ASCII Flyover:** Under built-in 1:1 Unicode uppercase folding, only three non-ASCII scalars fold into ASCII (`U+0131 'ı' -> 'I'`, `U+017F 'ſ' -> 'S'`, and `U+212A 'K' -> 'K'`). Whenever active ASCII exits exclude `{'I', 'S', 'K'}`, SIMD and SWAR skippers fly straight across non-ASCII UTF-8 prose without halting on multi-byte sequences.
* **Dynamic Steady-State Caching & Post-Dominating `*` Subsumption:** Interior `WildcardScope::Default` `*` states entered mid-string are classified lazily into a stack-resident cache (gated on `>= 64` remaining units so classification amortizes, and isolating transient non-steady masks so they never evict the pinned steady LUT). Using reverse-topological post-dominator metadata computed at compile time, upstream exits whose entire unbranched non-accepting subtrees lead exclusively into an already-active Word-0 `Default` `*` state are pruned—eliminating redundant NFA wakeups on repeated keywords.

#### Early Exit, Literal-Run Fast-Forwarding & 64-Way State Filtering
* **Permanent Accepting State Early-Exit (`MatchFirst`):** Terminal Word-0 `WildcardScope::Default` `Op::Star` accepting states can never be killed by subsequent input; activating any such state terminates `MatchFirst()` immediately.
* **Single-State Literal-Run & Root Prefix Fast-Forwarding:** Cascaded power-of-two checks (`(x & (x - 1)) == 0`) detect a sole active NFA state in $O(1)$. If that state heads an unbranched or Radix-compressed literal run, the VM verifies the entire run in SIMD (`>= 32 B` SSE4.1/NEON, `>= 64 B` AVX2/AVX-512 with overlapping unaligned tails) or inline 64-bit SWAR and jumps directly to the chain end's pre-inlined transition. Sparse mid-chain restart checkpoints (post-separator or every 64 chars) let non-deterministic runs re-enter SIMD quickly if parallel wildcards die out mid-chain. Under UTF-8/UTF-16 case-folding, multi-unit folds that alter code-unit length (such as 2-byte `ſ` $\rightarrow$ 1-byte `S`) seamlessly resume exact code-point verification from the verified prefix.
* **64-Way Bit-Parallel ASCII Filtering:** Each 64-state word carries a 128-entry ASCII compatibility bitmask pre-baked at compile time with case-folding, `PathSeparatorMode`, and custom-policy rules—evaluating all 64 states in a word for any ASCII character in a single bitwise `AND` with zero per-character policy calls.

---

### 4. Zero-Transcoding Unicode & Compile-Time Policy Architecture

All encoding and casing semantics are parameterized through the C++20 `NfaCasePolicy` concept and resolved via `if constexpr`, eliminating virtual dispatch and runtime encoding branches:

* **Streaming RFC 3629 UTF-8 & UTF-16 Decoding:** Input streams are never transcoded onto the heap. Non-ASCII UTF-8 sequences (validating strict RFC 3629 rules against overlong encodings, surrogates, and scalars `> U+10FFFF`) and UTF-16 surrogate pairs decode inline via out-of-line register-returned `(codePoint, unitCount)` helpers, with a fused decode-and-fold path for built-in UTF-8 Unicode folding. Malformed UTF-8 bytes and unpaired UTF-16 surrogates map to bit-31 lossless private sentinels (`> 0x10FFFF`) that never collide with valid scalars or `U+FFFD` and automatically bypass custom user functors.
* **Normalization & 1:1 Uppercase Semantics:** Matching performs **no Unicode normalization** (NFC and NFD sequences are compared strictly by code point; callers requiring canonical equivalence should normalize inputs beforehand) and applies **1:1 single-code-point uppercase mappings** rather than 1-to-many full `CaseFolding.txt` expansions (such as `ß` $\rightarrow$ `SS`).
* **Lazy Two-Stage Unicode Delta Tries:** Rather than embedding a 128 KB static BMP table or calling OS APIs per character, case-insensitive Unicode policies share two lazily initialized, trivially destructible two-stage unsigned-delta tries (zero physical memory faulted on pure-ASCII workloads):
  * **Plane 0 (BMP):** 256-byte L1 index + up to 64 active 256-entry `uint16_t` L2 delta blocks (**~12 KiB active RAM**); identity blocks and surrogates share an all-zero Block 0 for branchless $O(1)$ lookup while reserve blocks remain demand-zero BSS pages.
  * **Plane 1 (SMP, `U+10000..U+1FFFF`):** 256-byte L1 index + up to 32 active 256-entry `uint32_t` L2 delta blocks (**~10 KiB active RAM**); Planes 2..16 and overflow sentinels delegate to single-scalar OS lookup.
  * **Process-Locale-Independent OS Population:** Populated in 256-code-point batches via Windows `LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE)` (retaining strictly 1:1 mappings) or an immortal process-lifetime POSIX UTF-8 `locale_t` + `towupper_l` (`"UTF-8"` on macOS; `"C.UTF-8"` $\rightarrow$ `"en_US.UTF-8"` $\rightarrow$ `""` verified for invariant `'é'->'É'` and `'i'->'I'` on Linux, falling back to Latin-1 on stripped containers). This avoids process-global CRT `setlocale()` dependencies, though exact non-ASCII coverage reflects the host OS casing tables and installed locales.
* **Turkish / Azerbaijani Locale Folding (`IsTurkish = true`):** Applies branchless `'i'` $\rightarrow$ `U+0130 ('İ')` and `U+0131 ('ı')` $\rightarrow$ `'I'` consistently across Windows and POSIX for precomposed (NFC) UTF-8, UTF-16, and UTF-32 text while preserving 64-way ASCII filtering and SIMD `AsciiSetLut` / `AsciiSetTeddy2` skipping.

---

### 5. Cache-Line-Engineered Memory Layout

Hot read-only VM fields pack into the first two cache lines of `WildcardNfa` with cold pattern-staging metadata isolated at the tail, while concurrent `ScratchPool` headers and every `ScratchSlot` are isolated on `CACHE_LINE_SIZE` boundaries (`64 B` on x64, `128 B` on ARM64 / Apple Silicon):

```text
WildcardNfa Object Layout (64-Bit x64 / ARM64)
+---------------------------------------------------------------------------------------------------+
| Cache Line 0 (Bytes 0..63): Hottest Read-Only VM Scalars & Core Table Pointers                    |
+-----------------------------------+-------------------------------+-------------------------------+
| Bytes 0..15 (16B)                 | Bytes 16..39 (24B)            | Bytes 40..63 (24B)            |
| m_compiled (atomic<bool>, 1B)     | m_instructions* (8B)          | m_extraTargets* (8B)          |
| m_separatorMode (1B)              | m_stateMetadata* (8B)         | m_matchLinks* (8B)            |
| m_activeSimdMode (1B)             | m_wordFilters* (8B)           | m_initialStates* (8B)         |
| m_strippedStartCount (1B)         |                               |   (Initial + Accept + Masks)  |
| m_stateWords64 (4B)               |                               |                               |
| m_prefixLength (4B)               |                               |                               |
| m_stateCount (4B)                 |                               |                               |
+-----------------------------------+-------------------------------+-------------------------------+
| Cache Line 1 (Bytes 64..127): Literal Runs, Word-0 Masks, Lazy Scratch Pool & VM Entry Pointer    |
+-----------------------------------+-------------------------------+-------------------------------+
| Bytes 64..87 (24B)                | Bytes 88..111 (24B)           | Bytes 112..127 (16B)          |
| m_literalRuns* (8B)               | m_steadyStateWord0 (8B)       | m_scratchPool (atomic*, 8B)   |
| m_literalRunDescs* (8B)           | m_word0DefaultStarMask (8B)   | m_executeVmFn (8B)            |
| m_initialTopMask (8B)             | m_word0PermanentAcceptMask(8B)|                               |
+-----------------------------------+-------------------------------+-------------------------------+
| Cache Line 2+ (Bytes 128..247): Root '*' Constants, Pre-Replicated 64B LUT & Extended Dispatch    |
|   m_starExitBroadcast1 (8B) | m_starExitBroadcast2 (8B) | m_rootSteadyStateKind (1B)              |
|   m_rootStarStopOnNonAscii (1B) | m_rootStarNextStopOnNonAscii (1B) | m_hasStart0Patterns (1B)    |
|   [12B Pad] | alignas(16) m_rootStarAsciiLut[64] (64B: 4x16B Nibble LUT or 4x16B Teddy2)          |
|   m_starSubNfa* (8B) | m_strippedStarts* (8B) | m_matchStartReqs* (8B)                            |
+---------------------------------------------------------------------------------------------------+
| Cold Pattern-Staging Tail & Policy (Bytes 248+, Never Read During MatchFirst / MatchAll)          |
|   m_patterns* (8B) | m_patternCount (4B) | m_patternCapacity (4B) | [[no_unique_address]] m_policy|
+---------------------------------------------------------------------------------------------------+

Hot Compiled State Descriptor: NfaInstruction (16 Bytes -> 4 Instructions per 64-Byte Cache Line)
+-----------------------------------+-----------------------+-------------------+-------------------+
| Bytes 0..7 (8B)                   | Bytes 8..11 (4B)      | Bytes 12..13 (2B) | Bytes 14..15 (2B) |
| targetBits (Primary 64b mask)     | extraOffset           | targetWord        | extraCount        |
|                                   | [Bit 31: LitRunFlag]  | (0..65,535)       | (Overflow count)  |
+-----------------------------------+-----------------------+-------------------+-------------------+

Literal-Run Descriptor: LiteralRunDesc (24 Bytes, Front-Loaded Chain Heads + Sparse Checkpoints)
+---------------------------------------------------+-----------------------+-----------------------+
| Bytes 0..15 (16B)                                 | Bytes 16..19 (4B)     | Bytes 20..23 (4B)     |
| endInst (Inlined NfaInstruction of chain end)     | runOffset             | runLength             |
+---------------------------------------------------+-----------------------+-----------------------+

Lock-Free Segmented Scratch Header: ScratchPool (alignas(CACHE_LINE_SIZE): 64B x64 / 128B ARM64)
+---------------------------------------------------+-----------------------+-----------------------+
| Bytes 0..55 (56B)                                 | Bytes 56..59 (4B)     | Bytes 60..63 (4B)     |
| segments[7] (7x atomic<ScratchSlot*>: 8..512 cap) | state (segCnt|winLog2)| scratchWords (const)  |
| [64B Tail Padding on ARM64 to match 128-byte CACHE_LINE_SIZE]                                     |
+---------------------------------------------------+-----------------------+-----------------------+
```

* **Hot/Cold Table Split:** Transition execution reads only 16-byte `NfaInstruction` entries (4 per 64-byte cache line) and 16-byte `ExtraTargetWord` overflow records; per-state metadata (`firstMatchIdx`, `literal`, `op`, `domWord0StarBit` — 8 B for 1/2-byte `CodePointT`, 12 B for 4-byte `CodePointT`) is isolated into a cold parallel array touched only on non-ASCII literals, dynamic `*` classification, or match harvesting.
* **Single-Line Literal-Run Dispatch:** Front-loaded 24-byte `LiteralRunDesc` entries inline the chain end state's outgoing `NfaInstruction` alongside slice offsets, packing chain heads contiguously at the front for L2 residency and sparse restart checkpoints at the tail.
* **Inlined Match Contexts & Consolidated Bitvectors:** `MatchLinkNode` inlines `TContext` directly in accepting state chains to avoid secondary pointer chases on match harvest, while `InitialStates`, `AcceptStates`, `InitialWordsMask`, and Path C `InitialSuperMask` share a single contiguous allocation.

---

## Benchmarks & Scaling Performance

All functional verification and throughput measurements were produced using the cross-platform C++20 test and benchmark suite included in this repository (`wild_card_matcher_test.cpp`, `wild_card_matcher_test.h`, and `wild_card_matcher_correctness_test.h`), built in **`Release`** mode (`C++20`). Archived logs capture single 2-second steady-state runs per tier (no multi-run variance or confidence intervals were recorded); full unmodified outputs across all supported ISAs are stored in [`perf_data/`](perf_data/).

### Tested Environments

| Host Label | CPU | MT Worker Threads | Operating System | Compiler & Build | `SimdMode::Auto` Backend |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`win-8086K`** | Intel Core i7-8086K @ 4.00 GHz | 6 physical P-cores | Windows 10/11 (x64) | MSVC 2026 (`Release`, C++20) | **AVX2** |
| **`win-12700H`** | 12th Gen Intel Core i7-12700H | 6 physical P-cores | Windows 10/11 (x64) | MSVC 2026 (`Release`, C++20) | **AVX2** |
| **`win-1165G7`** | 11th Gen Intel Core i7-1165G7 @ 2.80 GHz | 4 physical P-cores | Windows 10/11 (x64) | MSVC 2026 (`Release`, C++20) | **AVX-512** |
| **`linux-vm-8086K`** | Intel Core i7-8086K @ 4.00 GHz (VM) | 8 vCPUs | Ubuntu 26.04.1 LTS (x64) | GCC 16 (`g++`, `Release`, C++20) | **AVX2** |

### Test Methodology & Benchmark Architecture

The repository test harness isolates algorithmic and memory-hierarchy behavior—covering both L1/L2 hot-cache ingestion and 64 MiB cold-corpus scaling—using the following controls:

* **Correctness-First Gating (630+ Tests) & In-Loop Verification:** Prior to running throughput benchmarks, the repository test suite executes **over 630 functional correctness tests** (exact per-platform counts vary slightly with `wchar_t` width and OS Unicode casing probes and are recorded in each platform's `NFA_Correctness.txt`). Coverage spans core wildcard syntax (`*`, `?`, `|` escapes, empty patterns) across 6 policy suites (480 tests), `WildcardScope::PathSegment` across all four `PathSeparatorMode` values, Unicode BMP/SMP folding, UTF-16 surrogate pairs, RFC 3629 malformed UTF-8 sentinels, Turkish and custom case policies, Radix compression, anchored/leading-`*` partitioning, leading-`?` stripping, exact tier boundaries (`1,024`/`1,025`, `4,096`/`4,097`, `262,144`/`262,145`, and the `4,194,304`-state Path C ceiling with deterministic rejection at `4,194,305`), ReDoS backtracking-killer immunity, multi-threaded Path B/C stress, `ScratchPool` cold-burst/concurrent-`TrimScratchBuffers()`/churn, `WildcardNfaScratch` cross-tier reuse and same-thread re-entrancy, a deterministic $O(P \cdot T)$ DP differential fuzz oracle (150 random ASCII CS/CI + 80 random multi-byte UTF-8 CI multi-pattern engines), and x64 SIMD backend parity. Inside every benchmark iteration, worker threads assert `result == expected`, immediately setting `g_abortTests` and aborting the run on any discrepancy.
* **Hot-Cache Single-Target vs. 64 MiB Cold-Corpus Tiers (89 Tiers on Multi-Core Hosts):**
  * **Single-Target Hot Tiers (1T):** Measure peak ingestion bandwidth across pathological wildcards (`*A%uB*`: 10–1,000 rules over 512 B–100 KB), OS-native file paths (10–10,000 rules; `\Device\HarddiskVolume2\...` on Windows, `/var/lib/docker/...` & `/home/...` on POSIX), meaningful English prose (`*allocation*%u*` and negative `*random*notfound*%u*` across 1 KB–100 KB, CI & CS), distinct Radix-compressed exact literals (10–10,000 rules at 128 and 256 units, plus uncompressed Path C via 25 depth-1 `?` guards), and multi-byte UTF-8 prose/path workloads (Cyrillic, CJK, Latin-1, Greek, and 4-byte emoji).
  * **Cold-Corpus Tiers (1T & Multi-Threaded P-Core Scaling):** Allocate a contiguous **64 MiB** arena (exceeding the 12–24 MiB L3/LLC of the tested x64 hosts to force cold memory fetches; systems with larger LLCs will observe warmer cache residency), with a power-of-2 entry count up to `1,048,576` entries generated via deterministic SplitMix64 PRNG and Fisher-Yates shuffled across all registered rules (~12.5% hits, ~87.5% varied-depth near-misses, including `A<digits>C` decoys on pathological workloads). Multi-threaded runs divide worker starting indices into **disjoint partitions** (`threadId * (corpusCount / threadCount)`) to minimize cross-thread L3 prefetch overlap.
* **Engine Modes & Scratch Comparison:** Every tier evaluates both **`MatchAll`** (16-slot stack output buffer) and **`MatchFirst`**. On Path B and Path C automata (`GetScratchWordsRequired() > 0`), the harness additionally runs **`MatchAll+Scratch`** and **`MatchFirst+Scratch`** (pre-reserved per-worker `WildcardNfaScratch`) on short single-target inputs (`< 4,096` units), short single-threaded corpora (`avgUnits < 1,024`), and all multi-threaded runs—omitting `+Scratch` only on long single-threaded streaming buffers where per-call `ScratchPool` atomic overhead is negligible noise.
* **P-Core Topology Pinning & Priority Isolation:** Process priority is elevated (`HIGH_PRIORITY_CLASS` on Windows; `setpriority(PRIO_PROCESS, 0, -10)` on POSIX). `GetPhysicalPCores()` filters out E-cores and LP-cores via `GetLogicalProcessorInformationEx(RelationProcessorCore)` highest `EfficiencyClass` on Windows, `/sys/devices/system/cpu/cpu*/cpu_capacity` + `topology/core_id` on Linux, and `hw.perflevel0.*` + `QOS_CLASS_USER_INTERACTIVE` on macOS. Multi-threaded scaling tiers run across `GetPhysicalPCoreCount()` distinct physical P-cores (SMT-free), pinning each worker thread (`SetThreadGroupAffinity` + `THREAD_PRIORITY_TIME_CRITICAL` on Windows; `pthread_setaffinity_np` on Linux).
* **Synchronized Warmup, Timing & Compiler-Barrier Rigor:** Workers synchronize at a ready barrier, settle for 10 ms after thread pinning, execute a **50 ms active warmup** to stabilize CPU P-states and SIMD frequency licensing, and then run a **2-second** measurement window polled in 10 ms slices. Per-thread elapsed time is captured via `std::chrono::steady_clock` strictly around the template-specialized hot loop (`RunPerfHotLoop<UseMatchFirst, SingleEntry, UseExternalScratch>`), excluding thread creation, warmup, and teardown. Inside the loop, stop flags use relaxed loads (avoiding ARM64 `LDAR` stalls), matched IDs/counts accumulate into `localSink` to prevent dead-store elimination, and `std::atomic_signal_fence(std::memory_order_seq_cst)` prevents call hoisting without emitting hardware fence instructions.
* **Reported Metrics:**
  * **Aggregate Operations per Second:**
    $$\text{Aggregate Ops/sec} = \sum_{i=1}^{T} \frac{\text{ops}_i}{\text{sec}_i}$$
  * **Physical Stream Ingestion Bandwidth** *(reported as `N/A (EarlyExit)` for `MatchFirst` on positive prose and cold pathological tiers where early-exit terminates before scanning the full buffer, preventing artificially inflated throughput)*:
    $$\text{Throughput (MiB/s)} = \frac{1}{1{,}048{,}576} \sum_{i=1}^{T} \frac{\text{units}_i \times \text{sizeof(CharT)}}{\text{sec}_i}$$
  * **Mean Call Latency** *(throughput-derived mean across concurrent workers, not a percentile or tail-latency P99/P99.9 measurement)*:
    $$\text{Mean Call Latency (µs)} = \frac{\sum_{i=1}^{T} \text{sec}_i}{\sum_{i=1}^{T} \text{ops}_i} \times 10^6$$
  * **Variable Definitions:**
    * $T$ — Number of active worker threads (`1` for single-threaded tiers; `GetPhysicalPCoreCount()` physical P-cores for multi-threaded scaling tiers).
    * $\text{ops}_i$ — Total completed `MatchFirst()` or `MatchAll()` calls executed by worker thread $i$ inside the timed measurement window.
    * $\text{units}_i$ — Total input code units (`CharT` elements) processed by worker thread $i$ inside the timed window.
    * $\text{sec}_i$ — Exact elapsed monotonic duration (in seconds) measured around the hot loop of worker thread $i$, excluding warmup and teardown.
    * $\text{sizeof(CharT)}$ — Byte width of one input code unit (`1` byte for `char` and UTF-8, `2` bytes for Windows `wchar_t`, `4` bytes for Linux/macOS `wchar_t`).
    * $1{,}048{,}576$ — Binary conversion factor ($1024^2$ bytes per MiB; printed as `MB/s` in raw `.txt` harness logs, reported consistently as **MiB/s** and **GiB/s** $= \text{MiB/s} / 1{,}024$ below).

---

### Streaming & Hot-Cache Peak Throughput (1T, Auto-SIMD)

Single-threaded peak throughput and mean call latency observed in **`MatchAll`** mode (`MatchAll+Scratch` for Path B lookups) under each host's `SimdMode::Auto` backend:

| Workload Profile | Type / Tier | i7-8086K<br>*(Win, MSVC 2026, AVX2)* | i7-12700H<br>*(Win, MSVC 2026, AVX2)* | i7-1165G7<br>*(Win, MSVC 2026, AVX-512)* | i7-8086K<br>*(Linux VM, GCC 16, AVX2)* |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Large Pathological (`*A%uB*`)**<br>*(1,000 rules, 100 KB)* | `char` (`Path A-64`)<br>`wchar_t` (`Path A-64`) | **13,620 MiB/s**<br>**16,433 MiB/s** | **19,211 MiB/s**<br>**22,539 MiB/s** | **12,643 MiB/s**<br>**21,159 MiB/s** | **16,081 MiB/s**<br>**19,049 MiB/s** |
| **Meaningful Prose (`*allocation*%u*`)**<br>*(100 rules, 100 KB, full-buffer)* | `char` (`Path A-16`)<br>`wchar_t` (`Path A-16`) | **28,218 MiB/s**<br>**36,088 MiB/s** | **39,374 MiB/s**<br>**40,576 MiB/s** | **42,188 MiB/s**<br>**43,505 MiB/s** | **27,764 MiB/s**<br>**27,882 MiB/s** |
| **Meaningful Negative Prose**<br>*(100 rules, 100 KB)* | `char` (`Path A-16`)<br>`wchar_t` (`Path A-16`) | **37,031 MiB/s**<br>**25,316 MiB/s** | **44,000 MiB/s**<br>**33,694 MiB/s** | **60,802 MiB/s**<br>**38,399 MiB/s** | **36,378 MiB/s**<br>**22,347 MiB/s** |
| **UTF-8 Non-ASCII Digraph `[CI]`**<br>*(`*allocation*`, 100 KB multi-byte)* | `utf8` (`Path A-16`) | **36,612 MiB/s** | **42,499 MiB/s** | **42,369 MiB/s** | **35,416 MiB/s** |
| **UTF-8 Non-ASCII Multi-Exit `[CS]`**<br>*(5 rules `*alpha*..*omega*`, 100 KB)* | `utf8` (`Path A-16`) | **17,548 MiB/s** | **20,320 MiB/s** | **19,029 MiB/s** | **24,389 MiB/s** |
| **UTF-8 Non-ASCII CJK Digraph `[CS]`**<br>*(`*東京*`, 100 KB w/ `0xE6` decoys)* | `utf8` (`Path A-16`) | **44,807 MiB/s** | **40,007 MiB/s** | **44,380 MiB/s** | **43,484 MiB/s** |
| **Exact Radix Literals**<br>*(10,000 distinct 128U rules)* | `char` (`Path B`)<br>`wchar_t` (`Path B`) | **16.91M ops/s** *(59 ns)*<br>**14.73M ops/s** *(68 ns)* | **22.09M ops/s** *(45 ns)*<br>**19.21M ops/s** *(52 ns)* | **15.13M ops/s** *(66 ns)*<br>**14.95M ops/s** *(67 ns)* | **15.45M ops/s** *(65 ns)*<br>**10.95M ops/s** *(91 ns)* |
| **Realistic OS File Paths**<br>*(10,000 rules, 56U)* | `char` (`Path B`)<br>`wchar_t` (`Path B`) | **5.32M ops/s** *(188 ns)*<br>**5.26M ops/s** *(190 ns)* | **5.82M ops/s** *(172 ns)*<br>**5.76M ops/s** *(174 ns)* | **4.45M ops/s** *(225 ns)*<br>**4.82M ops/s** *(207 ns)* | **3.54M ops/s** *(283 ns)*<br>**3.79M ops/s** *(264 ns)* |

*(Note: On positive `Meaningful Prose`, `MatchFirst()` triggers Word-0 permanent-accept early exit within the first ~120 characters and stays flat from 1 KB to 100 KB at **9.70M–12.55M ops/s** (`80–103 ns` mean) for `char` and **8.34M–11.36M ops/s** (`88–120 ns` mean) for `wchar_t`. Pure-ASCII UTF-8 throughput tracks raw `char` within ~1–4% on 100 KB streaming scans—reaching **58.9 GiB/s** on negative 100 KB prose under AVX-512—and within ~4–11% on 256-byte Radix exact literals.)*

---

### Cold-Corpus (64 MiB) Single-Thread & Multi-Core P-Core Scaling (Auto-SIMD)

Shuffled **64 MiB** cold-corpus throughput (`1T → MT` across distinct physical P-cores, **`MatchAll`** with automatic internal `ScratchPool`):

| Cold-Corpus Workload (64 MiB, 12.5% Hits) | Type / Tier | i7-8086K (Win, AVX2)<br>*1T → 6T* | i7-12700H (Win, AVX2)<br>*1T → 6T* | i7-1165G7 (Win, AVX-512)<br>*1T → 4T* | i7-8086K (Linux VM, AVX2)<br>*1T → 8T* |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Cold File Paths**<br>*(10,000 rules, ~57–64U)* | `char` (`Path B`)<br>`wchar_t` (`Path B`) | **3.30M → 19.77M ops/s** *(5.99x)*<br>**3.34M → 19.76M ops/s** *(5.91x)* | **3.33M → 19.10M ops/s** *(5.74x)*<br>**3.35M → 19.50M ops/s** *(5.82x)* | **2.92M → 10.08M ops/s** *(3.45x)*<br>**2.97M → 10.46M ops/s** *(3.52x)* | **2.28M → 13.99M ops/s** *(6.15x)*<br>**2.23M → 13.78M ops/s** *(6.17x)* |
| **Cold Pathological + Decoys**<br>*(1,000 rules, ~2,040U)* | `char` (`Path A-64`)<br>`wchar_t` (`Path A-64`) | **809 → 4,902 MiB/s** *(6.06x)*<br>**1,450 → 8,687 MiB/s** *(5.99x)* | **864 → 4,676 MiB/s** *(5.41x)*<br>**1,615 → 8,535 MiB/s** *(5.29x)* | **701 → 2,190 MiB/s** *(3.12x)*<br>**1,231 → 4,169 MiB/s** *(3.39x)* | **690 → 4,196 MiB/s** *(6.08x)*<br>**2,309 → 14,311 MiB/s** *(6.20x)* |
| **Cold Exact Radix Literals**<br>*(10,000 rules, 128U)* | `char` (`Path B`)<br>`wchar_t` (`Path B`) | **5.04M → 28.71M ops/s** *(5.70x)*<br>**4.57M → 27.94M ops/s** *(6.11x)* | **4.85M → 27.84M ops/s** *(5.74x)*<br>**4.20M → 25.85M ops/s** *(6.16x)* | **4.50M → 14.20M ops/s** *(3.15x)*<br>**4.06M → 13.04M ops/s** *(3.21x)* | **4.40M → 30.16M ops/s** *(6.86x)*<br>**3.21M → 24.47M ops/s** *(7.61x)* |
| **Cold Uncompressed `Path C`**<br>*(10,025 rules / 1.27M states, 128U)* | `char` (`Path C`)<br>`wchar_t` (`Path C`) | **1.17M → 6.33M ops/s** *(5.41x)*<br>**1.09M → 6.27M ops/s** *(5.75x)* | **1.04M → 5.63M ops/s** *(5.41x)*<br>**1.02M → 5.65M ops/s** *(5.54x)* | **0.84M → 2.62M ops/s** *(3.12x)*<br>**0.82M → 2.79M ops/s** *(3.41x)* | **0.83M → 5.12M ops/s** *(6.14x)*<br>**0.78M → 4.99M ops/s** *(6.38x)* |
| **Cold UTF-8 Multi-Byte Paths `[CI]`**<br>*(1,000 rules, ~36–56U)* | `utf8` (`Path B`) | **2.92M → 17.12M ops/s** *(5.86x)* | **3.04M → 17.09M ops/s** *(5.63x)* | **2.67M → 9.10M ops/s** *(3.41x)* | **2.42M → 14.64M ops/s** *(6.06x)* |

*(Notes: Linux uses 4-byte `wchar_t` and POSIX `/var/lib/docker/...` & `/home/...` fixtures whereas Windows uses 2-byte `wchar_t` and `\Device\HarddiskVolume2\...` fixtures—so `Ops/sec` and per-system `1T → MT` speedup ratios are the primary cross-OS metrics, while `MiB/s` reflects physical memory bandwidth. Passing a pre-reserved per-thread `WildcardNfaScratch` (`+Scratch`) yields an additional ~2–10% gain on high-ops/sec Path B multi-threaded runs—reaching **30.89M ops/s** / **3,770 MiB/s** (`6.03x`) on Win i7-8086K `char` Cold Exact Radix, **27.86M ops/s** / **6,802 MiB/s** on Win i7-12700H `wchar_t`, and **32.78M ops/s** (`MatchAll+Scratch`) / **33.04M ops/s** (`MatchFirst+Scratch`, **4,034 MiB/s**) on the Linux VM.)*

---

### Scaling Trends & x64 SIMD Performance Analysis

<p>
  <img src="assets/nfa_cold_corpus_mt_scaling.png" width="100%" alt="Multi-Core 64 MiB Cold-Corpus Scaling Across Tested Systems">
  <br><em>Figure 1: Multi-Core 64 MiB Cold-Corpus Scaling (<code>1T</code> vs. <code>MT</code> Aggregate Ops/sec &amp; Speedup across 10K File Paths, 10K Exact Radix, 10K Uncompressed Path C, and 1K Multi-Byte UTF-8 Paths)</em>
</p>

* **Near-Linear Multi-Core Scaling Under Cold Memory Pressure:** Across 6 physical P-cores on the desktop i7-8086K and hybrid i7-12700H, `WildcardNfa` scaled **5.3x–6.2x** across Path A-64, Path B, and Path C—including **1.27 million compiled states** in uncompressed Path C (`5.63M–6.33M ops/s`)—with no reader mutexes and cache-line-isolated `ScratchPool` slots. On the 8-vCPU Linux VM, scaling reached **6.1x–7.6x** (**30.16M ops/s** / **32.78M ops/s** `+Scratch` on 10K Cold Exact Radix `char` and **14.0 GiB/s** on 1K Cold Pathological `wchar_t`). On the TDP-constrained 4-core ultrabook i7-1165G7, scaling reached **3.1x–3.5x** due to all-core sustained turbo throttling.

---

<p>
  <img src="assets/nfa_rule_count_radix_scaling.png" width="100%" alt="Rule-Count Scaling and Radix Compression vs Uncompressed Path C">
  <br><em>Figure 2: Rule-Count Scaling (10 → 10,000 Rules) on Realistic File Paths (left) and Distinct 128-Unit Exact Literals — Radix-Compressed Path A/B vs. Uncompressed Path C (right, <code>char</code>, <code>MatchAll</code>)</em>
</p>

* **Flat Rule-Count Scaling on File Paths (Left):** Throughput steps down once when the compiled automaton outgrows stack-only `Path A-16` (`10`–`100` rules) and enters scratch-backed `Path B` (`1,000` rules). Inside `Path B`, scaling 10x from **`1,000` to `10,000` rules** leaves throughput virtually flat (**5.26M → 5.26M ops/s** on Win i7-8086K, **5.84M → 5.83M ops/s** on Win i7-12700H, **4.44M → 4.44M ops/s** on Win i7-1165G7, and **3.36M → 3.33M ops/s** on the Linux VM).
* **Radix Compression vs. Uncompressed `Path C` (Right):**
  * **10 → 10,000 Distinct Exact Literals (Radix-Compressed):** Since deterministic literal subtrees have no co-active wildcards, Radix compression collapses each unbranched 128-character tail into a **single NFA state** verified in SIMD/SWAR runs. Even at **10,000 distinct rules**, the entire automaton fits into **30,650 states** (`479` state words, `Path B`) and sustains **14.47M–20.52M ops/s**.
  * **10,025 Rules (Forced Uncompressed `Path C`):** To measure true `Path C` (`> 262,144` states) on the exact same literal workload, the test harness (`RegisterDistinctExactPatterns`) appends **25 synthetic depth-1 `?` guard patterns**—one under each `'A'..'Y'` root branch (`A?ZZ_PATHC_GUARD` … `Y?ZZ_PATHC_GUARD`). Placing `?` at index 1 introduces a co-active wildcard sibling that intentionally disables Radix compression on all descendant chains while avoiding leading-`?` stripping (index 0) and leading-`*` partitioning. This expands the automaton from **30,650** to **1,271,050 states** (`19,861` state words, `Path C`), forcing character-by-character stepping through the 4-level `hyperMask` hierarchy (**0.96M–1.35M ops/s**)—directly isolating Radix compression's **12.0x–15.6x** hot-cache speedup (**4.3x–5.4x** on the 64 MiB cold corpus).

---

<p>
  <img src="assets/nfa_streaming_utf8_bandwidth.png" width="100%" alt="Streaming Wildcard and Zero-Transcoding UTF-8 Non-ASCII SIMD Bandwidth">
  <br><em>Figure 3: Streaming Wildcard Bandwidth Scaling (1 KB → 100 KB Prose &amp; 1,000-Rule Pathological) and Zero-Transcoding UTF-8 Non-ASCII Flyover Bandwidth (GiB/s, Auto-SIMD)</em>
</p>

* **Multi-Tens-of-GiB/s Streaming & Zero-Transcoding UTF-8 Non-ASCII Flyover:** Longer streaming buffers amortize entry overhead across 32/64-byte SIMD loops, lifting `MatchAll` bandwidth on 100-rule prose (`*allocation*%u*`) from ~3.9–5.2 GiB/s at 1 KB to **27.1–41.2 GiB/s** (`char`) and **27.2–42.5 GiB/s** (`wchar_t`) at 100 KB, while negative 100 KB prose reaches **35.5–59.4 GiB/s** (`char`). Under code-point-aware UTF-8, `{'I', 'S', 'K'}` non-ASCII flyover and 2-byte UTF-8 digraph skipping sustain **34.6–41.5 GiB/s** (`*allocation*` `[CI]`), **17.1–23.8 GiB/s** (5-exit `[CS]`), and **39.1–43.8 GiB/s** (`*東京*` `[CS]` with dense `0xE6` CJK decoys) directly over multi-byte Cyrillic/CJK/accented UTF-8 prose with zero heap transcoding.

---

<p>
  <img src="assets/nfa_isa_progression_1165G7.png" width="100%" alt="x64 SIMD Backend Throughput Progression on Intel Core i7-1165G7">
  <br><em>Figure 4: x64 SIMD Backend Throughput Progression (<code>Scalar</code> → <code>SSE4.1</code> → <code>AVX2</code> → <code>AVX-512</code>) on Intel Core i7-1165G7 (Windows, MSVC 2026, <code>MatchAll</code>)</em>
</p>

To quantify the direct impact of runtime multi-ISA dispatch on a single CPU supporting all four x64 backends (**Intel Core i7-1165G7**, `MatchAll`):

| Streaming / Literal Benchmark (i7-1165G7, 1T) | `Scalar` (SWAR) | `SSE4.1` (128-bit) | `AVX2` (256-bit) | `AVX-512` (512-bit) | Peak Gain vs. Scalar |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Meaningful Prose Positive** *(100 rules, 100 KB, `char`)* | 3,082 MiB/s | 14,018 MiB/s | 25,417 MiB/s | **42,188 MiB/s** | **13.7x** |
| **UTF-8 Non-ASCII Multi-Exit `[CS]`** *(5 rules, 100 KB, `utf8`)* | 1,363 MiB/s | 10,982 MiB/s | 16,820 MiB/s | **19,029 MiB/s** | **14.0x** |
| **Meaningful Prose Negative** *(100 rules, 100 KB, `char`)* | 8,371 MiB/s | 17,012 MiB/s | 34,800 MiB/s | **60,802 MiB/s** | **7.3x** |
| **UTF-8 Non-ASCII Digraph `[CI]`** *(100 KB multi-byte, `utf8`)* | 8,110 MiB/s | 16,603 MiB/s | 34,556 MiB/s | **42,369 MiB/s** | **5.2x** |
| **Large Pathological (`*A%uB*`)** *(1,000 rules, 100 KB, `wchar_t`)* | 5,995 MiB/s | 11,485 MiB/s | 16,510 MiB/s | **21,159 MiB/s** | **3.5x** |
| **Exact Radix Literals** *(10 rules, 256U, `wchar_t`)* | 4,741 MiB/s | 6,412 MiB/s | 8,599 MiB/s | **11,856 MiB/s** | **2.5x** |

* **Zero Short-Input SIMD Regression:** On short file paths (`56U`) and memory-latency-bound cold-corpus path lookups, `< 64 B` scalar tail-jumping keeps `Scalar`, `SSE4.1`, `AVX2`, and `AVX-512` within a few percent of one another while wider vector ISAs deliver **2.5x–14.0x** speedups across streaming wildcard and long literal-run workloads.

---

### Raw Benchmark & Verification Logs

Complete per-tier throughput, mean call latency, compiled state counts, execution tiers (`Path A-16` / `Path A-64` / `Path B` / `Path C`), and correctness verification transcripts are stored in `perf_data/`:

| Test Environment & Toolchain | Correctness Verification | Scalar (SWAR) | SSE4.1 | AVX2 | AVX-512 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Windows 10/11 (MSVC 2026) — Intel Core i7-8086K** | [`NFA_Correctness.txt`](perf_data/win-8086K/NFA_Correctness.txt) | [`NFA_Perf_scalar.txt`](perf_data/win-8086K/NFA_Perf_scalar.txt) | [`NFA_Perf_sse41.txt`](perf_data/win-8086K/NFA_Perf_sse41.txt) | [`NFA_Perf_avx2.txt`](perf_data/win-8086K/NFA_Perf_avx2.txt) | — |
| **Windows 10/11 (MSVC 2026) — Intel Core i7-1165G7** | [`NFA_Correctness.txt`](perf_data/win-1165G7/NFA_Correctness.txt) | [`NFA_Perf_scalar.txt`](perf_data/win-1165G7/NFA_Perf_scalar.txt) | [`NFA_Perf_sse41.txt`](perf_data/win-1165G7/NFA_Perf_sse41.txt) | [`NFA_Perf_avx2.txt`](perf_data/win-1165G7/NFA_Perf_avx2.txt) | [`NFA_Perf_avx512.txt`](perf_data/win-1165G7/NFA_Perf_avx512.txt) |
| **Windows 10/11 (MSVC 2026) — Intel Core i7-12700H** | [`NFA_Correctness.txt`](perf_data/win-12700H/NFA_Correctness.txt) | [`NFA_Perf_scalar.txt`](perf_data/win-12700H/NFA_Perf_scalar.txt) | [`NFA_Perf_sse41.txt`](perf_data/win-12700H/NFA_Perf_sse41.txt) | [`NFA_Perf_avx2.txt`](perf_data/win-12700H/NFA_Perf_avx2.txt) | — |
| **Ubuntu 26.04.1 LTS VM (GCC 16 `g++`) — Intel Core i7-8086K** | [`NFA_Correctness.txt`](perf_data/linux-vm-8086K/NFA_Correctness.txt) | [`NFA_Perf_scalar.txt`](perf_data/linux-vm-8086K/NFA_Perf_scalar.txt) | [`NFA_Perf_sse41.txt`](perf_data/linux-vm-8086K/NFA_Perf_sse41.txt) | [`NFA_Perf_avx2.txt`](perf_data/linux-vm-8086K/NFA_Perf_avx2.txt) | — |

---

## Project Layout

```text
MultiWildcardMatcher/
├── assets/                                    # Benchmark throughput & scaling charts (PNG)
│   ├── nfa_cold_corpus_mt_scaling.png         # Multi-core 64 MiB cold-corpus scaling chart
│   ├── nfa_isa_progression_1165G7.png         # x64 SIMD backend progression (Scalar..AVX-512) chart
│   ├── nfa_rule_count_radix_scaling.png       # Rule-count scaling & Radix vs. Path C chart
│   └── nfa_streaming_utf8_bandwidth.png       # Streaming wildcard & UTF-8 non-ASCII chart
├── docs/                                      # Detailed API specification & usage samples
│   ├── wild_card_nfa_api.md                   # Complete client API reference for wild_card_nfa.h
│   └── wild_card_nfa_usage.md                 # Integration patterns, RCU hot-reload & scratch samples
├── perf_data/                                 # Raw correctness & per-ISA benchmark telemetry logs
├── test/                                      # Cross-platform verification & benchmark suite
│   ├── wild_card_matcher_correctness_test.h   # Functional correctness, fuzz oracle & SIMD parity tests
│   ├── wild_card_matcher_test.h               # Hot-cache & 64 MiB cold-corpus benchmark harness
│   ├── wild_card_matcher_test.cpp             # CLI host runner (--type, --simd, --mode, --list-simd)
│   ├── WildCardMatcherTest.slnx               # Visual Studio 2026 solution (Windows x64 / ARM64)
│   └── WildCardMatcherTest.vcxproj            # Visual Studio 2026 project definition
├── wild_card_nfa/                             # Header-only NFA matching library
│   ├── wild_card_nfa.h                        # Public single-include entry point, policies & typedefs
│   ├── wild_card_nfa_platform.h               # Internal: concepts, CPUID, ScratchPool, Unicode tries
│   ├── wild_card_nfa_simd.h                   # Internal: SSE4.1, AVX2, AVX-512 & ARM64 NEON kernels
│   └── wild_card_nfa_vm_backend.inl           # Internal: templated Path A / B / C VM execution engine
├── build.sh                                   # Convenience build script for Linux & macOS
├── CMakeLists.txt                             # CMake build definition for Linux & macOS (C++20)
└── Readme.md                                  # Project overview, architecture & benchmark summary
```

---

## Building Instructions

### Prerequisites
* **C++20 Compiler:** Verified with **Visual Studio 2026** (MSVC 2026) on **Windows 10/11** and **GCC 16 (`g++`)** on **Ubuntu 26.04.1 LTS** (also supports standard C++20 toolchains: MSVC 2022+, GCC 11+, Clang 14+, and Apple Clang on macOS) targeting little-endian **x64** (`_M_X64` / `__x86_64__`) or **ARM64 / ARM64EC** (`_M_ARM64` / `_M_ARM64EC` / `__aarch64__`).
* **Linux & macOS Build Tools:** CMake (`>= 3.16`) and standard POSIX threads (`pthread`).
* **Zero External Library Dependencies:** `WildcardNfa` requires no third-party libraries (no ICU, Boost, or `libnuma`). On Linux, ensure a standard UTF-8 locale (such as `C.UTF-8` or `en_US.UTF-8`) is available if full non-Latin-1 Unicode case-folding is required; minimal containers without a UTF-8 locale gracefully fall back to Latin-1 case-folding.
* **Linux Cross-Compilation (Optional):** To cross-compile `arm64` binaries from an `x64` Linux host via `build.sh --arch arm64`, install the matching GNU cross-toolchain (e.g., `sudo apt-get install g++-aarch64-linux-gnu qemu-user`) or use multi-target `clang++`.

---

### Header-Only Integration
`WildcardNfa` is **header-only** and requires no static or dynamic library of its own:
1. Copy the `wild_card_nfa/` directory into your project or add it to your include search path (`-I./wild_card_nfa` or **Additional Include Directories**).
2. Include only **`wild_card_nfa.h`** in your source files (the internal platform, SIMD, and VM backend files in `wild_card_nfa/` are pulled in automatically) and compile with C++20 enabled (`/std:c++20` on MSVC; `-std=c++20` on GCC/Clang).
3. On GCC and Clang x64, **no global `-mavx2` or `-mavx512f` flags are needed**: per-function `__attribute__((target(...)))` multi-versioning compiles `SSE4.1`, `AVX2`, and `AVX-512BW/VL` kernels into a single portable binary dispatched at runtime via CPUID/XCR0. On Linux and macOS, link `-pthread` for multi-threaded workloads.

---

### Building the Test & Benchmark Suite

#### Windows (Visual Studio Solution / Project)
Native MSVC solution and project files are provided in `test/` to build the verification and benchmark harness:
1. Open `test/WildCardMatcherTest.slnx` in Visual Studio 2026.
2. Select the **`Release`** configuration and **`x64`** or **`ARM64`** platform (recommended for accurate benchmarking).
3. Build the solution to produce `WildCardMatcherTest.exe`.

#### Linux & macOS — Using `build.sh` (Recommended)
The included `build.sh` script performs out-of-source CMake builds into `build/`, cleans stale in-source caches, automatically wipes `build/` when switching target architecture or compiler, scales parallel compile jobs (`nproc` on Linux, `sysctl -n hw.ncpu` on macOS), supports native and cross-architecture builds (`x64` / `arm64`), and outputs `./build/bin/wild_card_matcher_test`:

```text
Usage: ./build.sh [OPTIONS]
Options:
  -a, --arch      Target CPU architecture (x64, arm64) [Default: host CPU]
  -c, --clean     Wipe build directory before starting
  -t, --type      Build type (Release/Debug/RelWithDebInfo) [Default: Release]
  --compiler      Compiler choice (g++, clang++, or cross-compiler)
                  [Default: clang++ on macOS, g++ on Linux]
  -h, --help      Display this help message
```

```bash
# Set execute permissions (once)
chmod +x ./build.sh

# Standard Release build for the host CPU (g++ on Linux, clang++ on macOS)
./build.sh

# Clean Release build using clang++
./build.sh --clean --type Release --compiler clang++

# Debug build for troubleshooting
./build.sh --clean --type Debug

# Cross-compile ARM64 binary from an x64 Linux or macOS host
./build.sh --clean --arch arm64
```

#### Linux & macOS — Using CMake Directly
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

#### Linux & macOS — Manual Compilation (Without CMake)
If you prefer compiling directly without CMake, include `-I./wild_card_nfa -I./test` and `-pthread`:

```bash
mkdir -p build/bin

# GCC (Linux x64 / ARM64 — per-function target attributes build all x64 SIMD backends portably)
g++ -std=c++20 -O3 -DNDEBUG -pthread \
    -I./wild_card_nfa -I./test test/wild_card_matcher_test.cpp \
    -o build/bin/wild_card_matcher_test

# Clang / Apple Clang (Linux & macOS x64 / ARM64)
clang++ -std=c++20 -O3 -DNDEBUG -pthread \
    -I./wild_card_nfa -I./test test/wild_card_matcher_test.cpp \
    -o build/bin/wild_card_matcher_test
```

---

### Running the Test & Benchmark Suite

#### Recommended Step on Linux (`CAP_SYS_NICE`)
`wild_card_matcher_test` calls `setpriority(PRIO_PROCESS, 0, -10)` at startup to elevate process priority and reduce OS scheduler jitter during throughput measurements. To allow priority elevation without running as `root`, grant the executable the `CAP_SYS_NICE` capability:

```bash
# Ubuntu / Debian
sudo apt-get install libcap2-bin

# RHEL / Fedora / CentOS
sudo dnf install libcap

# Grant CAP_SYS_NICE to the built test binary
sudo setcap cap_sys_nice+ep ./build/bin/wild_card_matcher_test
```

#### Execution & CLI Options
Both `WildCardMatcherTest.exe` (Windows) and `./build/bin/wild_card_matcher_test` (Linux / macOS) support the same CLI flags:

```text
Options:
  --type=char|wchar|utf8|both|all                Character/encoding suites to run (default: all)
  --simd=auto|scalar|sse41|avx2|avx512|neon|all  SIMD backend selection or full host sweep (default: auto)
  --mode=all|correctness|perf                    Test phase selection (default: all)
  --list-simd                                    Display host CPU, P-core topology, and SIMD backends
  --help, -h                                     Show this help message
```

```bash
# Inspect host CPU, detected physical P-core threads, and supported SIMD backends
./build/bin/wild_card_matcher_test --list-simd

# Run the full correctness suite only (all character/encoding types, Auto SIMD)
./build/bin/wild_card_matcher_test --mode=correctness

# Run performance benchmarks across every host-supported SIMD backend (Scalar -> SSE4.1 -> AVX2 -> AVX-512/NEON)
./build/bin/wild_card_matcher_test --mode=perf --simd=all

# Run UTF-8 correctness & performance tests pinned to AVX2
./build/bin/wild_card_matcher_test --type=utf8 --simd=avx2
```

*(On Windows, invoke `WildCardMatcherTest.exe` with the identical options; when cross-compiling on Linux, run via `qemu-aarch64 -L /usr/aarch64-linux-gnu ./build/bin/wild_card_matcher_test`.)* Pressing `Ctrl-C` (or sending `SIGTERM`) signals worker threads to stop cleanly and exits with status `130` (`0` on full pass, `1` on test failure, `2` on invalid CLI arguments).

---

## Choosing `WildcardNfa` vs. Alternatives

`WildcardNfa` intentionally scopes its pattern language to `*`, `?`, `|` escapes, and `WildcardScope::PathSegment` boundaries rather than full regular expressions. That constraint keeps the engine a single-include, zero-dependency, `noexcept`, JIT-free C++20 header with fixed compile-time state tables across raw bytes, UTF-8, UTF-16, and UTF-32.

| Engine / API | Pattern Syntax | Multi-Pattern ($K$ Rules) | Native Encodings | Packaging & Runtime Model |
| :--- | :--- | :--- | :--- | :--- |
| **`WildcardNfa`** | `*`, `?`, `\|` escapes + `PathSegment` boundaries | **Shared-state $O(N \cdot W_{\text{active}})$** compiled NFA *(single-pass on homogeneous sets; up to 4.19M states)* | Raw `char`, UTF-8 (`char`/`char8_t`), UTF-16 (`char16_t`/Win `wchar_t`), UTF-32 (`char32_t`/POSIX `wchar_t`) | Header-only (`wild_card_nfa.h`); zero external deps; `noexcept`; no JIT; block-mode |
| **OS Built-Ins**<br>*(`fnmatch`, `PathMatchSpecExW`, `FsRtlIsNameInExpression`)* | `*`, `?` *(plus legacy DOS wildcards in `FsRtl*`)* | **Sequential $O(K)$ evaluation** per rule | OS-fixed (`char` or `WCHAR`) | Built into OS; zero offline compile step for single-pattern checks |
| **Vectorscan / Hyperscan** | Regular expressions + chunked stream mode | **Single-pass** compiled multi-pattern DB + per-thread scratch | Raw bytes / UTF-8 | Compiled native library with external build dependencies; supports cross-buffer streaming |
| **Google `RE2` (`RE2::Set`)** | Non-backtracking regular expressions | **Single-pass** compiled set (lazy DFA with NFA fallback) | UTF-8 / Latin-1 | Compiled C++ library (requires Abseil); bounded DFA cache |
| **`PCRE2` / `std::regex`** | Full regular expressions (captures, lookarounds, backreferences) | Single-pattern APIs (multi-rule requires loops or alternation) | `PCRE2`: separate 8/16/32-bit builds; `std::regex`: `char`/`wchar_t` | `PCRE2`: compiled C library with optional JIT; `std::regex`: standard library |

* **Choose `WildcardNfa`** for C++20 services evaluating tens to hundreds of thousands of `*`/`?` path, URL, header, or text rules simultaneously—especially when you want native Windows `wchar_t`/UTF-16 or multi-byte UTF-8 without heap transcoding, configurable cross-platform `PathSeparatorMode` boundaries, zero external dependencies, deterministic `noexcept` error handling, or JIT-free execution.
* **Choose Vectorscan / Hyperscan** when you need full regular expressions or stateful matching across fragmented network streams and operate on byte/UTF-8 buffers.
* **Choose `RE2::Set`** when you need non-backtracking full regular expressions over UTF-8/Latin-1 text and can link RE2 and Abseil.
* **Choose `PCRE2`, `std::regex`, or OS built-ins (`fnmatch` / `PathMatchSpec`)** when captures, lookarounds, or backreferences are required (`PCRE2` / `std::regex`), or for ad-hoc, uncompiled single-pattern checks ($K = 1$) where an offline `Compile()` pass would not amortize.

---

## Conclusion

`WildcardNfa` delivers shared-state, non-backtracking ($O(N \cdot W_{\text{active}})$) multi-pattern wildcard matching without per-rule matching loops in a single header (`wild_card_nfa.h`)—with no recursion, C++ exceptions, heap transcoding, JIT code generation, or external library dependencies. Across our tested x64 systems (**Windows 10/11 / MSVC 2026** on Intel Core i7-8086K, i7-1165G7, and i7-12700H, and an **Ubuntu 26.04.1 LTS VM / GCC 16** on i7-8086K), the combination of compile-time partitioning, leading-`?` stripping, Radix compression, tiered bitset hierarchies (`Path A` / `B` / `C`), and runtime-dispatched SIMD demonstrated tens of GiB/s streaming bandwidth and near-linear multi-core scaling over 64 MiB cold corpora *(actual results will vary across CPU microarchitectures, cache sizes, memory topologies, compilers, and rule-set structures)*.

For production deployment, use **`MatchFirst()`** as the fast default for existence checks or uniform-action rule sets, and use **`MatchAll()`** with explicit policy precedence only when rule ordering or conflict resolution across overlapping patterns matters (since `MatchFirst()` does not enforce global priority and may early-exit on unrestricted Word-0 `*` rules). Perform live rule reloads offline via RCU or atomic snapshot replacement (such as `std::atomic<std::shared_ptr<T>>` or [`LockFreeSharedPtr`](https://github.com/adanil-code/LockFreeSharedPtr)) rather than locking the read path, select the encoding typedef and `PathSeparatorMode` matching your input domain, and—for high-throughput Path B / Path C rule sets—pre-warm per-worker `WildcardNfaScratch` workspaces for wait-free read execution or periodically call `TrimScratchBuffers()` when using the automatic internal `ScratchPool`.

---

## License

This project is licensed under the Apache License, Version 2.0.

You may not use this file except in compliance with the License. You may obtain a copy of the License at:
[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations.