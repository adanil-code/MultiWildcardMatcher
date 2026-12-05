# `WildcardNfa` Usage Guide & Patterns

`wild_card_nfa.h` provides a lock-free, multi-pattern wildcard matching engine (`WildcardNfa`) for high-throughput C++20 user-mode applications on Windows, Linux, and macOS (x64 and ARM64). Patterns are registered and compiled offline, after which arbitrary reader threads execute queries concurrently with zero mutex contention, automatic SIMD acceleration, and `noexcept` error reporting.

---

## 1. Basic Usage (Cross-Platform Paths, Registration, Compilation & `MatchFirst`)

The standard lifecycle has three phases: register patterns with `AddPattern()`, compile them once with `Compile()`, and query lock-free with `MatchFirst()` or `MatchAll()`.

By default, `WildcardNfa` uses `PathSeparatorMode::Native`, which halts `WildcardScope::PathSegment` wildcards at `\` on Windows and `/` on macOS/Linux. When writing cross-platform code:

* Use `#if defined(_WIN32)` (or your platform's path builder) when authoring **native OS file paths** with `PathSeparatorMode::Native`.
* Pass `PathSeparatorMode::Slash`, `PathSeparatorMode::Backslash`, or `PathSeparatorMode::Both` explicitly when matching **OS-independent formats** (such as URLs, POSIX paths evaluated on Windows, Windows paths evaluated on Linux, or mixed-separator telemetry).

Use `MatchFirst()` when all rules share the same action (such as a pure allowlist, pure blocklist, or boolean filter) and you do not need priority arbitration between overlapping rules.

```cpp
#include <cstdint>
#include <cstdio>
#include <string_view>
#include "wild_card_nfa.h"

void RunBasicFileFilter() noexcept
{
    // WildcardNfaA<TContext> performs exact case-sensitive raw 8-bit char matching.
    // Default constructor uses PathSeparatorMode::Native ('\\' on Windows, '/' on macOS/Linux).
    using Engine = WildcardNfaA<uint32_t>;
    using Scope  = Engine::WildcardScope;
    using Status = Engine::Status;

#if defined(_WIN32)
    constexpr std::string_view kLogRule    = "C:\\logs\\*.log";
    constexpr std::string_view kCacheRule  = "C:\\tmp\\cache\\??\\*";
    constexpr std::string_view kSampleOk   = "C:\\logs\\syslog.log";
    constexpr std::string_view kSampleDeep = "C:\\logs\\nginx\\access.log";
#else
    constexpr std::string_view kLogRule    = "/var/log/*.log";
    // Escape '?' to break up "??/" so g++ and clang++ do not emit -Wtrigraphs
    constexpr std::string_view kCacheRule  = "/tmp/cache/?\?/*";
    constexpr std::string_view kSampleOk   = "/var/log/syslog.log";
    constexpr std::string_view kSampleDeep = "/var/log/nginx/access.log";
#endif

    Engine nfa; // PathSeparatorMode::Native

    // 1. Register wildcard patterns with caller-defined rule IDs (TContext = uint32_t)
    //    - '*' matches zero or more characters
    //    - '?' matches any single character
    //    - '|' escapes literal '*', '?', and '|' (e.g., "|?", "|*", "||")
    if (nfa.AddPattern(kLogRule,   Scope::PathSegment, 100u) != Status::Success ||
        nfa.AddPattern(kCacheRule, Scope::Default,     101u) != Status::Success ||
        nfa.AddPattern("faq|?v=*", Scope::Default,     102u) != Status::Success)
    {
        return;
    }

    // 2. Compile once before querying
    if (nfa.Compile() != Status::Success)
    {
        return;
    }

    // 3. Query lock-free via MatchFirst() (std::string_view overload)
    uint32_t matched_rule_id = 0;

    if (nfa.MatchFirst(kSampleOk, &matched_rule_id))
    {
        std::printf("Matched rule %u\n", static_cast<unsigned>(matched_rule_id)); // Prints 100
    }

    // PathSegment prevents '*' from crossing the native path separator: returns false on all OSes
    bool nested_match = nfa.MatchFirst(kSampleDeep, nullptr);
    std::printf("Nested match: %s\n", nested_match ? "true" : "false"); // Prints false

    // Escaped '|?' matches a literal '?' character
    if (nfa.MatchFirst("faq?v=2", &matched_rule_id))
    {
        std::printf("Matched escaped literal rule %u\n", static_cast<unsigned>(matched_rule_id)); // Prints 102
    }
}
```

---

## 2. EDR / Firewall Rule Resolution with `MatchAll` & Buffer Overflow Handling

`MatchFirst()` is optimized for speed and does **not** guarantee global registration order or security priority—an unrestricted terminal `*` rule (such as `C:\Windows\*` or `/usr/*`) can trigger an early return and preempt a more specific rule.

Whenever overlapping rules can carry **conflicting actions** (e.g., *Allow* vs. *Block* or explicit priority tiers), use `MatchAll()` to collect every matching rule and resolve priority deterministically in caller code. Pass a stack-allocated buffer for the common case and fall back to a heap vector only if `*outMatchCount > buffer.size()`.

> **Large Rule-Set Security Note:** For stack-only rule sets (`GetScratchWordsRequired() == 0`), a `false` return from `MatchAll()` on a compiled engine unambiguously means zero rules matched. For large security rule sets (`GetScratchWordsRequired() > 0`), pass a pre-reserved per-thread `WildcardNfaScratch` (see [Section 4](#4-high-concurrency-large-rule-sets-with-client-provided-wildcardnfascratch)) so a transient internal scratch-pool allocation failure cannot cause `MatchAll()` to return `false`.

```cpp
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include "wild_card_nfa.h"

enum class RuleAction : uint8_t
{
    Allow = 0,
    Alert = 1,
    Block = 2
};

// TContext must be trivially copyable and copy-assignable.
struct SecurityRule
{
    uint32_t   rule_id;
    uint16_t   priority; // Higher number wins
    RuleAction action;
};

using PathPolicyEngine = CaseInsensitiveWildcardNfaW<SecurityRule>;

RuleAction ResolveHighestPriorityAction(const SecurityRule* matches,
                                        uint32_t            count) noexcept
{
    if (matches == nullptr || count == 0u)
    {
        return RuleAction::Allow;
    }

    const SecurityRule* winner = &matches[0];

    for (uint32_t i = 1u; i < count; ++i)
    {
        const SecurityRule& candidate = matches[i];

        // Higher priority wins; on tie, stricter action (Block > Alert > Allow) wins
        if (candidate.priority > winner->priority ||
            (candidate.priority == winner->priority &&
             static_cast<uint8_t>(candidate.action) > static_cast<uint8_t>(winner->action)))
        {
            winner = &candidate;
        }
    }

    return winner->action;
}

// Assumes 'engine' is compiled. For large rule sets (GetScratchWordsRequired() > 0),
// prefer passing a pre-reserved per-thread WildcardNfaScratch to eliminate runtime
// scratch-allocation failures on the evaluation hot path.
RuleAction EvaluateSecurityPath(const PathPolicyEngine& engine,
                                std::wstring_view       file_path)
{
    // Fast path: collect up to 16 matches on the stack with zero heap allocations
    std::array<SecurityRule, 16> stack_matches{};
    uint32_t                     total_matches = 0;

    if (!engine.MatchAll(file_path,
                         stack_matches.data(),
                         static_cast<uint32_t>(stack_matches.size()),
                         &total_matches))
    {
        return RuleAction::Allow; // No rule matched
    }

    // Common case: all matched rules fit in stack_matches
    if (total_matches <= stack_matches.size())
    {
        return ResolveHighestPriorityAction(stack_matches.data(), total_matches);
    }

    // Rare overflow path: allocate exact capacity reported by total_matches and re-query
    std::vector<SecurityRule> full_matches(static_cast<size_t>(total_matches));
    uint32_t                  recount = 0;

    if (engine.MatchAll(file_path,
                        full_matches.data(),
                        static_cast<uint32_t>(full_matches.size()),
                        &recount) &&
        recount > 0u)
    {
        const uint32_t available = static_cast<uint32_t>(
            std::min<size_t>(recount, full_matches.size()));

        return ResolveHighestPriorityAction(full_matches.data(), available);
    }

    // Matches were already proven (> 16), so a failed re-query fails closed
    return RuleAction::Block;
}

// Assumes engine was constructed with default PathSeparatorMode::Native.
// Tip: If a Linux/macOS server evaluates Windows telemetry paths (or vice versa),
// construct PathPolicyEngine with PathSeparatorMode::Backslash or PathSeparatorMode::Both.
bool BuildSampleSecurityRules(PathPolicyEngine& engine) noexcept
{
    using Scope  = PathPolicyEngine::WildcardScope;
    using Status = PathPolicyEngine::Status;

#if defined(_WIN32)
    constexpr std::wstring_view kBroadAllowRule    = L"C:\\Windows\\*";
    constexpr std::wstring_view kSpecificBlockRule = L"C:\\Windows\\System32\\*.bat";
#else
    constexpr std::wstring_view kBroadAllowRule    = L"/usr/*";
    constexpr std::wstring_view kSpecificBlockRule = L"/usr/local/bin/*.sh";
#endif

    // Broad recursive allow rule (priority 10)
    if (engine.AddPattern(kBroadAllowRule,
                          Scope::Default,
                          SecurityRule{ 1u, uint16_t{10}, RuleAction::Allow }) != Status::Success)
    {
        return false;
    }

    // Specific single-directory block override (priority 100)
    if (engine.AddPattern(kSpecificBlockRule,
                          Scope::PathSegment,
                          SecurityRule{ 2u, uint16_t{100}, RuleAction::Block }) != Status::Success)
    {
        return false;
    }

    return engine.Compile() == Status::Success;
}
```

---

## 3. Choosing the Right Semantic Typedef (ASCII, UTF-8, UTF-16, UTF-32, Wide & Turkish)

`wild_card_nfa.h` provides semantic typedefs tailored to each text encoding and case-folding requirement. Choosing the right typedef ensures `?` and `*` treat multi-byte Unicode characters and UTF-16 surrogate pairs properly without manual transcoding.

### A. 7-Bit ASCII Protocols, URLs & DNS (`AsciiWildcardNfaA`)

`AsciiWildcardNfaA<TContext>` folds `'a'..'z'` to `'A'..'Z'` with zero Unicode table overhead and validates at registration time that patterns contain only 7-bit ASCII characters (`<= 0x7F`). When matching URLs on all platforms (including Windows), construct the engine with `PathSeparatorMode::Slash`.

```cpp
#include <cstdint>
#include "wild_card_nfa.h"

void MatchHttpAndDnsHeaders() noexcept
{
    using Engine = AsciiWildcardNfaA<uint32_t>;
    using Scope  = Engine::WildcardScope;
    using Status = Engine::Status;

    // URL paths always use '/', even when running on Windows
    Engine nfa(Engine::PathSeparatorMode::Slash);

    // Valid ASCII patterns
    (void)nfa.AddPattern("*.example.com", Scope::Default,     1u);
    (void)nfa.AddPattern("/api/v1/*",     Scope::PathSegment, 2u);

    // Non-ASCII pattern (> 0x7F, UTF-8 U+00E9) is rejected with Status::InvalidParameter
    Status bad_status = nfa.AddPattern("caf\xC3\xA9" ".*", Scope::Default, 3u);
    if (bad_status == Status::InvalidParameter)
    {
        // Expected: use Utf8CaseInsensitiveWildcardNfa for non-ASCII UTF-8 rules
    }

    if (nfa.Compile() == Status::Success)
    {
        uint32_t id = 0;
        // Case-insensitive match succeeds against uppercase/mixed-case input
        bool hit_host = nfa.MatchFirst("API.EXAMPLE.COM", &id);
        bool hit_url  = nfa.MatchFirst("/API/V1/USERS", &id);
        (void)hit_host;
        (void)hit_url;
    }
}
```

### B. Whole-Character UTF-8 Matching (`Utf8CaseInsensitiveWildcardNfa` & C++20 `CaseInsensitiveWildcardNfaU8`)

In UTF-8 modes, `?` matches **one complete Unicode character** (1 to 4 UTF-8 bytes), and case-folding works directly over UTF-8 buffers without converting to UTF-16 or UTF-32.

```cpp
#include <cstdint>
#include "wild_card_nfa.h"

void MatchUtf8Strings() noexcept
{
    // 1. Standard char UTF-8 strings (case-insensitive)
    using Utf8Engine = Utf8CaseInsensitiveWildcardNfa<uint32_t>;
    Utf8Engine utf8_nfa;

    // "\xC3\xA9" is UTF-8 for U+00E9 (small e with acute, 2 bytes);
    // "\xC3\x89" is UTF-8 for U+00C9 (capital E with acute, 2 bytes).
    // '?' matches one full Unicode character regardless of byte length.
    (void)utf8_nfa.AddPattern("caf\xC3\xA9" "-?.txt", Utf8Engine::WildcardScope::PathSegment, 10u);

    if (utf8_nfa.Compile() == Utf8Engine::Status::Success)
    {
        uint32_t id = 0;
        // '?' matches the 4-byte UTF-8 rocket emoji U+1F680 ("\xF0\x9F\x9A\x80") as 1 character
        bool hit = utf8_nfa.MatchFirst("CAF\xC3\x89" "-\xF0\x9F\x9A\x80" ".TXT", &id);
        (void)hit;
    }

    // 2. Strongly typed C++20 char8_t literals (u8"..." / std::u8string_view)
    using U8Engine = CaseInsensitiveWildcardNfaU8<uint32_t>;
    U8Engine u8_nfa;

    (void)u8_nfa.AddPattern(u8"caf\u00E9-*.json", U8Engine::WildcardScope::Default, 20u);

    if (u8_nfa.Compile() == U8Engine::Status::Success)
    {
        uint32_t id = 0;
        bool hit = u8_nfa.MatchFirst(u8"CAF\u00C9-menu.JSON", &id);
        (void)hit;
    }
}
```

### C. UTF-16 (`char16_t`), UTF-32 (`char32_t`), Wide (`wchar_t`) & Turkish Locale Typedefs

UTF-16 modes (`WildcardNfaU16`, `CaseInsensitiveWildcardNfaU16`, and Windows `wchar_t` typedefs) automatically treat 2-unit surrogate pairs (such as emojis) as a single character for `?` and `*`, matching UTF-32 semantics identically across platforms. Turkish/Azerbaijani typedefs handle dotted and dotless `'I'` (`'i'` ↔ `U+0130`, `U+0131` ↔ `'I'`).

```cpp
#include <cstdint>
#include "wild_card_nfa.h"

void MatchUtf16Utf32AndTurkish() noexcept
{
    // 1. UTF-16 surrogate-pair-aware matching (char16_t)
    using U16Engine = CaseInsensitiveWildcardNfaU16<uint32_t>;
    U16Engine u16_nfa;
    (void)u16_nfa.AddPattern(u"icon-?.png", U16Engine::WildcardScope::Default, 1u);

    if (u16_nfa.Compile() == U16Engine::Status::Success)
    {
        // U+1F680 (rocket emoji) is a 2-unit UTF-16 surrogate pair; '?' matches it as 1 character
        bool matched_emoji = u16_nfa.MatchFirst(u"ICON-\U0001F680.PNG", nullptr);
        (void)matched_emoji;
    }

    // 2. UTF-32 exact matching (char32_t)
    using U32Engine = WildcardNfaU32<uint32_t>;
    U32Engine u32_nfa;
    (void)u32_nfa.AddPattern(U"tag-?-*", U32Engine::WildcardScope::Default, 2u);

    if (u32_nfa.Compile() == U32Engine::Status::Success)
    {
        bool matched_u32 = u32_nfa.MatchFirst(U"tag-\U0001F680-prod", nullptr);
        (void)matched_u32;
    }

    // 3. Turkish/Azerbaijani UTF-8 case-insensitive matching
    using TrEngine = TurkishUtf8CaseInsensitiveWildcardNfa<uint32_t>;
    TrEngine tr_nfa;
    // Lowercase 'i' matches Turkish uppercase dotted I (U+0130, UTF-8 "\xC4\xB0"), NOT ASCII 'I'
    (void)tr_nfa.AddPattern("istanbul*", TrEngine::WildcardScope::Default, 3u);

    if (tr_nfa.Compile() == TrEngine::Status::Success)
    {
        bool matches_dotted  = tr_nfa.MatchFirst("\xC4\xB0" "STANBUL_01", nullptr); // true
        bool matches_ascii_I = tr_nfa.MatchFirst("ISTANBUL_01", nullptr);           // false
        (void)matches_dotted;
        (void)matches_ascii_I;
    }
}
```

---

## 4. High-Concurrency Large Rule Sets with Client-Provided `WildcardNfaScratch`

Small and medium compiled rule sets (`GetStateWordCount() <= 64`, up to `4,096` compiled states) execute entirely on the thread stack with zero scratch allocation (`GetScratchWordsRequired() == 0`).

For large rule sets (`GetScratchWordsRequired() > 0`), give each worker thread its own `WildcardNfaScratch` workspace and pass it to the `MatchFirst(..., scratch)` / `MatchAll(..., scratch)` overloads. This eliminates internal scratch-pool atomic operations and first-call allocations on hot worker threads. Because `WildcardNfaScratch` is **type-erased**, a single per-thread workspace can be reused across any number of `WildcardNfa` engines of different character types and sizes.

```cpp
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include "wild_card_nfa.h"

struct WorkerStats
{
    size_t path_hits = 0;
    size_t host_hits = 0;
};

std::vector<WorkerStats> RunMultiThreadedWithScratch(
    const Utf8CaseInsensitiveWildcardNfa<uint32_t>& path_engine,
    const AsciiWildcardNfaA<uint32_t>&              host_engine,
    const std::vector<std::string>&                 paths,
    const std::vector<std::string>&                 hosts,
    size_t                                          worker_count)
{
    // Compute the largest scratch workspace needed across all engines this worker queries
    const size_t required_words = (std::max)(path_engine.GetScratchWordsRequired(),
                                             host_engine.GetScratchWordsRequired());

    // Declared before workers so stats outlives every worker thread on both
    // normal exit and exception unwinding.
    std::vector<WorkerStats> stats(worker_count);

    {
        std::vector<std::thread> workers;
        workers.reserve(worker_count);

        // Joins all started threads on normal scope exit or if emplace_back() throws
        struct ThreadJoinGuard
        {
            std::vector<std::thread>& threads;

            ~ThreadJoinGuard() noexcept
            {
                for (std::thread& t : threads)
                {
                    if (t.joinable())
                    {
                        t.join();
                    }
                }
            }
        } join_guard{ workers };

        for (size_t tid = 0; tid < worker_count; ++tid)
        {
            workers.emplace_back([&, tid, required_words]() noexcept
            {
                // 1. Allocate one thread-confined WildcardNfaScratch per worker thread.
                //    Never share a single WildcardNfaScratch concurrently across threads.
                WildcardNfaScratch scratch;

                // 2. Pre-warm capacity at worker startup to avoid first-call heap allocation.
                //    (If required_words == 0, Reserve(0) is a fast no-op returning true.)
                if (!scratch.Reserve(required_words))
                {
                    return; // Allocation failed
                }

                size_t local_path_hits = 0;
                size_t local_host_hits = 0;

                // 3. Reuse the exact same scratch object across different WildcardNfa types
                for (size_t i = tid; i < paths.size(); i += worker_count)
                {
                    uint32_t rule_id = 0;
                    if (path_engine.MatchFirst(std::string_view(paths[i]), &rule_id, scratch))
                    {
                        ++local_path_hits;
                    }
                }

                for (size_t i = tid; i < hosts.size(); i += worker_count)
                {
                    std::array<uint32_t, 8> matches{};
                    uint32_t                match_count = 0;
                    if (host_engine.MatchAll(std::string_view(hosts[i]),
                                             matches.data(),
                                             static_cast<uint32_t>(matches.size()),
                                             &match_count,
                                             scratch))
                    {
                        ++local_host_hits;
                    }
                }

                stats[tid].path_hits = local_path_hits;
                stats[tid].host_hits = local_host_hits;

                // 4. Optional: release scratch memory explicitly if the worker is going idle
                if (scratch.CapacityWords() > 0)
                {
                    scratch.Release();
                }
            });
        }
    } // join_guard joins all started threads before stats is returned or destroyed

    return stats;
}
```

---

## 5. Reclaiming Automatic Scratch Pool Memory with `TrimScratchBuffers`

If your application queries a large rule set (`GetScratchWordsRequired() > 0`) using the standard `MatchFirst()` / `MatchAll()` overloads (without passing a `WildcardNfaScratch`), `WildcardNfa` automatically manages a lock-free internal `WildcardNfaDetail::ScratchPool`.

After a temporary burst in concurrent reader threads, call `TrimScratchBuffers(maxRetainedIdleSlots)` to return idle pool buffers to the OS while readers remain active. `TrimScratchBuffers()` is lock-free and safe to call concurrently with `MatchFirst()` and `MatchAll()`.

```cpp
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include "wild_card_nfa.h"

class LargeRulePoolMonitor
{
    Utf8WildcardNfa<uint32_t> m_engine;

public:
    // Called offline before reader threads start (or under external synchronization)
    bool LoadAndCompile(const std::vector<std::string>& patterns) noexcept
    {
        using Scope  = Utf8WildcardNfa<uint32_t>::WildcardScope;
        using Status = Utf8WildcardNfa<uint32_t>::Status;

        m_engine.Clear();

        for (size_t i = 0; i < patterns.size(); ++i)
        {
            if (m_engine.AddPattern(std::string_view(patterns[i]),
                                    Scope::Default,
                                    static_cast<uint32_t>(i)) != Status::Success)
            {
                m_engine.Clear();
                return false;
            }
        }

        return m_engine.Compile() == Status::Success;
    }

    // Called concurrently from arbitrary reader threads (uses automatic internal ScratchPool)
    bool Query(std::string_view input,
               uint32_t*        out_rule_id) const noexcept
    {
        return m_engine.MatchFirst(input, out_rule_id);
    }

    // Called periodically from a background maintenance timer while readers are active
    void OnPeriodicMaintenance(bool is_off_peak) const noexcept
    {
        if (m_engine.GetScratchWordsRequired() == 0)
        {
            return; // Stack-only rule set; no internal scratch pool exists
        }

        if (is_off_peak)
        {
            // Release all currently idle internal scratch buffers
            m_engine.TrimScratchBuffers(0u);
        }
        else
        {
            // Keep 4 warm idle slots for baseline concurrency, release peak spike slots
            m_engine.TrimScratchBuffers(4u);
        }
    }
};
```

---

## 6. Live Rule Hot-Reloading (RCU Snapshot Replacement)

Mutating methods (`AddPattern`, `Compile`, `Clear`) are intentionally not thread-safe so that `MatchFirst()` and `MatchAll()` execute completely lock-free. **Never guard `MatchFirst()` or `MatchAll()` with a `std::mutex`.**

To reload rules dynamically in a live service, construct and compile a new `WildcardNfa` instance offline, then publish the new immutable snapshot to readers. You can implement RCU-style snapshot replacement using either the C++ standard library (`std::shared_ptr`) or [`LockFreeSharedPtr`](https://github.com/adanil-code/LockFreeSharedPtr) (`RundownSharedPtr`).

Choose **`LockFreeSharedPtr`** over `std::atomic<std::shared_ptr<T>>` whenever your service runs high-frequency, short-lived queries across many concurrent cores or multi-socket NUMA systems—where `std::atomic<std::shared_ptr<T>>`'s internal lock and per-read atomic reference-count cache-line bouncing can overshadow the cost of matching itself—or when you need consistent wait-free scaling on toolchains (such as Apple/LLVM `libc++`) that do not implement `std::atomic<std::shared_ptr<T>>`.

* **Use `std::shared_ptr` (Option A)** when you want zero external dependencies and reader concurrency/contention is moderate.
* **Use `LockFreeSharedPtr` / `RundownSharedPtr` (Option B)** for high-performance, high-contention workloads across many cores, where readers acquire wait-free epoch protection with **zero per-object atomic reference-count contention**.

### Option A: Standard Library `std::shared_ptr` (Zero External Dependencies, Moderate Concurrency)

Uses C++20 `std::atomic<std::shared_ptr<const Engine>>` where supported (MSVC STL and GCC `libstdc++` 12+), with an automatic feature-test fallback for toolchains such as LLVM/Apple `libc++` that synchronizes **only** the pointer copy/swap (never `MatchFirst()` or engine destruction).

```cpp
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if !defined(__cpp_lib_atomic_shared_ptr) || (__cpp_lib_atomic_shared_ptr < 201711L)
#include <mutex>
#endif
#include "wild_card_nfa.h"

struct RuleDefinition
{
    std::string pattern;
    bool        path_segment_only;
    uint32_t    rule_id;
};

class StdSharedPtrRuleService
{
public:
    using Engine = Utf8CaseInsensitiveWildcardNfa<uint32_t>;

private:
#if defined(__cpp_lib_atomic_shared_ptr) && (__cpp_lib_atomic_shared_ptr >= 201711L)
    std::atomic<std::shared_ptr<const Engine>> m_active_engine{};
#else
    mutable std::mutex            m_ptr_mutex;
    std::shared_ptr<const Engine> m_active_engine;
#endif

    std::shared_ptr<const Engine> LoadSnapshot() const
    {
#if defined(__cpp_lib_atomic_shared_ptr) && (__cpp_lib_atomic_shared_ptr >= 201711L)
        return m_active_engine.load(std::memory_order_acquire);
#else
        std::lock_guard<std::mutex> lock(m_ptr_mutex);
        return m_active_engine;
#endif
    }

    void PublishSnapshot(std::shared_ptr<const Engine> next_engine)
    {
#if defined(__cpp_lib_atomic_shared_ptr) && (__cpp_lib_atomic_shared_ptr >= 201711L)
        m_active_engine.store(std::move(next_engine), std::memory_order_release);
#else
        {
            std::lock_guard<std::mutex> lock(m_ptr_mutex);
            m_active_engine.swap(next_engine);
        }
        // Displaced engine (now in next_engine) is destroyed after m_ptr_mutex unlocks
#endif
    }

public:
    // Writer Path: Offline Build -> Compile -> Atomic Publish
    bool ReloadRules(const std::vector<RuleDefinition>& rules)
    {
        // PathSeparatorMode::Both halts PathSegment wildcards on both '\\' and '/',
        // supporting mixed Windows and POSIX paths on any host OS.
        auto next_engine = std::make_shared<Engine>(Engine::PathSeparatorMode::Both);

        for (const RuleDefinition& r : rules)
        {
            const auto scope = r.path_segment_only
                ? Engine::WildcardScope::PathSegment
                : Engine::WildcardScope::Default;

            if (next_engine->AddPattern(std::string_view(r.pattern), scope, r.rule_id) !=
                Engine::Status::Success)
            {
                return false; // Keeps the previously published engine active
            }
        }

        if (next_engine->Compile() != Engine::Status::Success)
        {
            return false;
        }

        PublishSnapshot(std::move(next_engine));
        return true;
    }

    // Reader Path: Lock-Free Query on Immutable Snapshot + Thread-Local Scratch
    bool MatchAnyRule(std::string_view input,
                      uint32_t*        out_rule_id) const
    {
        std::shared_ptr<const Engine> snapshot = LoadSnapshot();
        if (!snapshot)
        {
            return false;
        }

        // Thread-local scratch automatically grows if a hot-reloaded rule set is larger
        thread_local WildcardNfaScratch tls_scratch;
        return snapshot->MatchFirst(input, out_rule_id, tls_scratch);
    }
};
```

### Option B: `LockFreeSharedPtr` / `RundownSharedPtr` (High-Performance & High-Contention Workloads)

Pairing `WildcardNfa` with [`LockFreeSharedPtr`](https://github.com/adanil-code/LockFreeSharedPtr) (`rundown_shared_ptr.h`) eliminates per-object reference-count cache-line bouncing on every reader call. Single queries execute inside `m_active_engine.read(...)`, tight batch loops pin the epoch slot in chunks via `m_active_engine.acquire_batched()`, and writers publish new snapshots via `store()`.

Since displaced `WildcardNfa` instances are retired into the lock-free garbage collector rather than destroyed inline during `store()`, **call `ReclaimRetiredEngines()` periodically and asynchronously** (for example, from a background maintenance timer or a dedicated GC worker thread woken via `SharedPtrGarbageCollector::set_wake_callback()`) so replaced engine snapshots are reclaimed promptly once active readers drain.

```cpp
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "rundown_shared_ptr.h" // https://github.com/adanil-code/LockFreeSharedPtr
#include "wild_card_nfa.h"

struct RundownRuleDefinition
{
    std::string pattern;
    bool        path_segment_only;
    uint32_t    rule_id;
};

class RundownRuleService
{
public:
    using Engine = Utf8CaseInsensitiveWildcardNfa<uint32_t>;

private:
    // Epoch-based wait-free publication anchor (zero per-object refcount contention on reads)
    RundownSharedPtr<Engine> m_active_engine;

    // Single per-thread scratch workspace shared across all reader methods on this thread
    static WildcardNfaScratch& ThreadScratch() noexcept
    {
        thread_local WildcardNfaScratch tls_scratch;
        return tls_scratch;
    }

public:
    // ========================================================================
    // Writer Path: Offline Build -> Compile -> Lock-Free Atomic Publish
    // ========================================================================
    bool ReloadRules(const std::vector<RundownRuleDefinition>& rules) noexcept
    {
        // PathSeparatorMode::Both halts PathSegment wildcards on both '\\' and '/',
        // supporting mixed Windows and POSIX paths on any host OS.
        PersistentSharedPtr<Engine> next_engine =
            MakeRundownShared<Engine>(Engine::PathSeparatorMode::Both);
        if (!next_engine)
        {
            return false; // Allocation failed; existing engine stays active
        }

        for (const RundownRuleDefinition& r : rules)
        {
            const auto scope = r.path_segment_only
                ? Engine::WildcardScope::PathSegment
                : Engine::WildcardScope::Default;

            if (next_engine->AddPattern(std::string_view(r.pattern), scope, r.rule_id) !=
                Engine::Status::Success)
            {
                return false; // Keeps the previously published engine active
            }
        }

        if (next_engine->Compile() != Engine::Status::Success)
        {
            return false;
        }

        // Atomically publish the compiled engine and stage any displaced engine for async GC
        return m_active_engine.store(std::move(next_engine));
    }

    // ========================================================================
    // Single-Query Reader Path: Wait-Free Snapshot Read + Thread-Local Scratch
    // ========================================================================
    bool MatchAnyRule(std::string_view input,
                      uint32_t*        out_rule_id) const noexcept
    {
        // Thread-local scratch automatically grows if a hot-reloaded rule set is larger
        WildcardNfaScratch* const scratch = &ThreadScratch();

        // Wait-free epoch-protected read (0 per-object atomic RMWs)
        return m_active_engine.read([input, out_rule_id, scratch](const Engine* snapshot) noexcept -> bool
        {
            if (!snapshot)
            {
                return false;
            }

            return snapshot->MatchFirst(input, out_rule_id, *scratch);
        });
    }

    // ========================================================================
    // Burst Reader Path: Pin Epoch Slot in 32-Item Chunks (0 Atomics per Read)
    // ========================================================================
    size_t CountMatchingBatch(const std::vector<std::string>& inputs) const noexcept
    {
        constexpr size_t          BATCH_CHECKPOINT = 32;
        WildcardNfaScratch* const scratch          = &ThreadScratch();

        size_t hits = 0;
        size_t i    = 0;

        while (i < inputs.size())
        {
            const size_t chunk_end = (std::min)(inputs.size(), i + BATCH_CHECKPOINT);

            // Pin the epoch slot and active engine snapshot once for up to 32 queries
            BatchedRundownGuard<Engine> batch_guard = m_active_engine.acquire_batched();

            for (; i < chunk_end; ++i)
            {
                const std::string_view input(inputs[i]);

                bool matched = batch_guard.read([input, scratch](const Engine* snapshot) noexcept -> bool
                {
                    return snapshot && snapshot->MatchFirst(input, nullptr, *scratch);
                });

                if (matched)
                {
                    ++hits;
                }
            }
        } // batch_guard leaves scope here, refreshing the epoch slot every 32 items

        return hits;
    }

    // ========================================================================
    // Asynchronous Maintenance Path: Reclaim Retired Engine Snapshots
    // ========================================================================
    // Invoke periodically and asynchronously from a background maintenance timer
    // or dedicated GC worker thread (e.g., signaled via set_wake_callback()).
    static void ReclaimRetiredEngines(bool is_flush = false) noexcept
    {
        // is_flush == false: non-blocking epoch advancement and batch reclamation
        //                    (recommended for periodic asynchronous maintenance).
        // is_flush == true : synchronous drain (e.g., after a major reload or before
        //                    shutdown; NEVER call with true from inside a read()
        //                    lambda or while holding a BatchedRundownGuard).
        SharedPtrGarbageCollector::get_instance().process_garbage_pipeline(is_flush);
    }
};
```

---

## 7. Custom Case Policies (`NfaCustomCasePolicy`) & Engine Diagnostics

When you need custom normalization (for example, legacy ISO-8859-1 / Windows-1252 tables, an NTFS `$UpCase` table, or ICU integration), wrap a `const noexcept` idempotent functor in `NfaCustomCasePolicy`. The functor must leave wildcard syntax characters (`'*'`, `'?'`, `'|'`) unchanged.

You can also inspect active SIMD acceleration and compiled automaton metrics at startup for telemetry or testing.

```cpp
#include <cstdint>
#include <cstdio>
#include "wild_card_nfa.h"

// Custom 8-bit ISO-8859-1 (Latin-1) uppercase functor.
// Must be const noexcept, idempotent, and leave '*', '?', and '|' unchanged.
struct Latin1UpcaseFunctor
{
    char operator()(char ch) const noexcept
    {
        const uint32_t c = static_cast<unsigned char>(ch);

        // Fold ASCII 'a'..'z' and Latin-1 lowercase 0xE0..0xFE (excluding U+00F7 division sign)
        if ((c >= static_cast<uint32_t>('a') && c <= static_cast<uint32_t>('z')) ||
            (c >= 0xE0u && c <= 0xFEu && c != 0xF7u))
        {
            return static_cast<char>(c - 0x20u);
        }

        return ch;
    }
};

void RunCustomPolicyAndDiagnostics() noexcept
{
    // IsAsciiStandardFold = true unlocks SIMD/SWAR ASCII fast-paths because
    // Latin1UpcaseFunctor maps 'a'..'z' -> 'A'..'Z' and leaves all other 0x00..0x7F unchanged.
    using Latin1Policy = NfaCustomCasePolicy<char,
                                             Latin1UpcaseFunctor,
                                             /*IsUtf8=*/false,
                                             /*IsAsciiStandardFold=*/true,
                                             /*IsUtf16=*/false>;

    using CustomEngine = WildcardNfa<uint32_t, char, Latin1Policy>;

    // Pass the custom policy instance directly via the policy-first constructor
    CustomEngine engine(Latin1Policy(Latin1UpcaseFunctor{}),
                        CustomEngine::PathSeparatorMode::Native,
                        SimdMode::Auto);

    // Latin-1 0xE9 (U+00E9) folds to 0xC9 (U+00C9)
    (void)engine.AddPattern("caf\xE9" "-*.txt", CustomEngine::WildcardScope::Default, 42u);

    if (engine.Compile() != CustomEngine::Status::Success)
    {
        return;
    }

    uint32_t matched_id = 0;
    bool     matched    = engine.MatchFirst("CAF\xC9" "-2026.TXT", &matched_id);

    // Inspect SIMD support and compiled sizing diagnostics
    const SimdMode best_host_simd = CustomEngine::DetectBestSimdMode();
    const SimdMode active_simd    = engine.GetActiveSimdMode();
    const bool     has_avx2       = CustomEngine::IsSimdModeSupported(SimdMode::Avx2);

    std::printf("Matched: %s (rule %u) | States: %u | StateWords: %u | ScratchWords: %zu\n",
                matched ? "true" : "false",
                static_cast<unsigned>(matched_id),
                static_cast<unsigned>(engine.GetStateCount()),
                static_cast<unsigned>(engine.GetStateWordCount()),
                engine.GetScratchWordsRequired());

    std::printf("Host best SIMD: %u | Active SIMD: %u | AVX2 supported: %s\n",
                static_cast<unsigned>(best_host_simd),
                static_cast<unsigned>(active_simd),
                has_avx2 ? "yes" : "no");

    // Reuse the engine instance offline by clearing all patterns and compiled state
    engine.Clear();
}
```
