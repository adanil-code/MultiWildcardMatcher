# `wild_card_nfa.h` Client API Reference

`wild_card_nfa.h` provides a lock-free, multi-pattern wildcard matching engine (`WildcardNfa`) designed for high-throughput evaluation of hundreds to tens of thousands of wildcard rules simultaneously across Windows, Linux, and macOS (x64 and ARM64). It supports raw 8-bit byte strings (`char`), UTF-8 (`char`, `char8_t`), UTF-16 (`char16_t`, Windows `wchar_t`), and UTF-32 (`char32_t`, macOS/Linux `wchar_t`). Patterns are registered and compiled offline, after which arbitrary reader threads can run queries concurrently with zero mutex contention and deterministic `noexcept` error reporting.

## Table of Contents

1. [Component & Concurrency Summary](#1-component--concurrency-summary)
2. [Pattern Syntax, Unicode Handling & Match Ordering](#2-pattern-syntax-unicode-handling--match-ordering)
   * [Wildcard Syntax & Path Boundaries](#wildcard-syntax--path-boundaries)
   * [How Wildcards Handle Unicode Characters](#how-wildcards-handle-unicode-characters)
   * [Match Ordering & Rule Priority (EDR / Firewall Guidance)](#match-ordering--rule-priority-edr--firewall-guidance)
3. [Core Engine (`WildcardNfa<TContext, TChar, TPolicy>`)](#3-core-engine-wildcardnfatcontext-tchar-tpolicy)
   * [Template Parameters & Member Types](#template-parameters--member-types)
   * [Enumerations (`Status`, `WildcardScope`, `PathSeparatorMode`)](#enumerations-status-wildcardscope-pathseparatormode)
   * [Constructors & Destructor](#constructors--destructor)
   * [`AddPattern`](#addpattern)
   * [`Compile`](#compile)
   * [`Clear`](#clear)
   * [`MatchFirst`](#matchfirst)
   * [`MatchAll`](#matchall)
   * [`GetScratchWordsRequired`](#getscratchwordsrequired)
   * [`TrimScratchBuffers`](#trimscratchbuffers)
   * [`GetStateCount` & `GetStateWordCount`](#getstatecount--getstatewordcount)
   * [`DetectBestSimdMode`, `IsSimdModeSupported` & `GetActiveSimdMode`](#detectbestsimdmode-issimdmodesupported--getactivesimdmode)
4. [Scratch Workspaces (`WildcardNfaScratch` & `WildcardNfaDetail::ScratchPool`)](#4-scratch-workspaces-wildcardnfascratch--wildcardnfadetailscratchpool)
   * [When to Use `WildcardNfaScratch` vs. Automatic `WildcardNfaDetail::ScratchPool`](#when-to-use-wildcardnfascratch-vs-automatic-wildcardnfadetailscratchpool)
   * [Constructors, Move Operations & Destructor](#constructors-move-operations--destructor)
   * [`Reserve`](#reserve)
   * [`Release`](#release)
   * [`CapacityWords`](#capacitywords)
5. [Case & Encoding Policies](#5-case--encoding-policies)
   * [`NfaCaseSensitivePolicy<CharT>`](#nfacasesensitivepolicychart)
   * [`NfaAsciiCaseFoldPolicy<CharT>`](#nfaasciicasefoldpolicychart)
   * [`NfaUnicodeCaseFoldPolicy<CharT, IsTurkish>`](#nfaunicodecasefoldpolicychart-isturkish)
   * [`NfaUtf8CaseSensitivePolicy<CharT>`](#nfautf8casesensitivepolicychart)
   * [`NfaUtf8CaseFoldPolicy<CharT, IsTurkish>`](#nfautf8casefoldpolicychart-isturkish)
   * [`NfaCustomCasePolicy<CharT, TFunctor, IsUtf8, IsAsciiStandardFold, IsUtf16>`](#nfacustomcasepolicychart-tfunctor-isutf8-isasciistandardfold-isutf16)
6. [Convenience Semantic Typedefs](#6-convenience-semantic-typedefs)

---

## 1. Component & Concurrency Summary

All public APIs in `wild_card_nfa.h` are `noexcept` and never throw C++ exceptions. Invalid parameters, policy rejections, memory exhaustion, and capacity limits are reported deterministically via `Status` codes or `bool` return values.

| Component / Function | Role | Exception Specification | Concurrency Guarantee |
| :--- | :--- | :--- | :--- |
| **`WildcardNfa::AddPattern`** | Registers a pattern, scope, and caller payload | `noexcept` | Not thread-safe; synchronize externally against all other calls |
| **`WildcardNfa::Compile`** | Builds and publishes the read-only matching engine | `noexcept` | Not thread-safe; synchronize externally against all other calls |
| **`WildcardNfa::Clear`** | Discards all registered patterns and compiled state | `noexcept` | Not thread-safe; synchronize externally against all other calls |
| **`WildcardNfa::MatchFirst`** | Evaluates text and returns on the first matched pattern | `noexcept` | Lock-free and safe for concurrent readers after `Compile()` |
| **`WildcardNfa::MatchAll`** | Evaluates text and collects all matching patterns | `noexcept` | Lock-free and safe for concurrent readers after `Compile()` |
| **`WildcardNfa::TrimScratchBuffers`** | Releases idle buffers from the internal scratch pool | `noexcept` | Lock-free and safe concurrently with `MatchFirst()` / `MatchAll()` |
| **`WildcardNfa::GetScratchWordsRequired`** | Queries required scratch capacity for large rule sets | `noexcept` | Safe concurrently with read-path calls after `Compile()` |
| **`WildcardNfa::GetStateCount` / `GetStateWordCount`** | Reports compiled engine size and memory tier | `noexcept` | Safe concurrently with read-path calls after `Compile()` |
| **`WildcardNfa::DetectBestSimdMode` / `IsSimdModeSupported` / `GetActiveSimdMode`** | Queries host or bound SIMD capabilities | `noexcept` | Thread-safe |
| **`WildcardNfaScratch`** | Optional caller-owned reusable scratch workspace | `noexcept` | Thread-confined; do not share concurrently across threads |

**Live Rule Reloads (Recommended Usage Pattern):** Do not guard `MatchFirst()` or `MatchAll()` with a `std::mutex`. To update rules dynamically while reader threads are active, use Read-Copy-Update (RCU) or an atomic pointer swap:

1. Construct and populate a new `WildcardNfa` instance offline using `AddPattern()`.
2. Call `Compile()` on the new instance.
3. Atomically publish the compiled instance to readers (for example, via `std::atomic<std::shared_ptr<T>>` or an epoch-based rundown pointer).
4. Readers atomically load the active instance and invoke `MatchFirst()` / `MatchAll()` lock-free.

---

## 2. Pattern Syntax, Unicode Handling & Match Ordering

### Wildcard Syntax & Path Boundaries

Patterns registered via `AddPattern()` match against the **entire** input string (not just a substring unless flanked by `*`):

* **`*`**: Matches zero or more characters.
* **`?`**: Matches any single character (see [How Wildcards Handle Unicode Characters](#how-wildcards-handle-unicode-characters) for raw-byte vs. Unicode behavior).
* **`|`**: Escapes wildcard control characters: `|*` matches a literal `*`, `|?` matches a literal `?`, and `||` matches a literal `|`. When `|` precedes any other character, it is treated as a literal `|`.
* **Empty Pattern (`length == 0`)**: Valid; matches only empty input strings (`length == 0`).
* **Path Boundaries**:
  * `WildcardScope::Default`: `*` and `?` match across path separators freely (useful for recursive rules like `C:\Users\*\AppData\*`).
  * `WildcardScope::PathSegment`: `*` and `?` stop at the path separator(s) configured via `PathSeparatorMode` (useful for single-directory rules like `src/*.cpp` that must not match `src/sub/file.cpp`).

### How Wildcards Handle Unicode Characters

Because modern text encodings can represent a single visual Unicode character across multiple bytes or 16-bit code units, `WildcardNfa` lets you choose between raw byte matching and whole-character Unicode matching via its policies and typedefs:

* **Raw Byte Matching (`WildcardNfaA`, `AsciiWildcardNfaA`):** Treats `char` strings as plain 1-byte units. `?` matches exactly **1 byte**. This is fastest for ASCII protocols and binary signatures, but should not be used with `?` on UTF-8 text because `?` can match half of a multi-byte character.
* **Whole-Character UTF-8 Matching ("Code-Point-Aware" — `Utf8WildcardNfa`, `Utf8CaseInsensitiveWildcardNfa`, `WildcardNfaU8`, etc.):** In UTF-8, a single Unicode character (a *code point*) takes anywhere from 1 to 4 bytes (for example, `'a'` is 1 byte, `'é'` is 2 bytes, `'中'` is 3 bytes, and `'🚀'` is 4 bytes). In UTF-8 mode, `?` matches **one complete Unicode character** regardless of whether it is 1, 2, 3, or 4 bytes long, and `*` never splits a multi-byte character in half.
* **Whole-Character UTF-16 Matching ("Surrogate-Pair-Aware" — `WildcardNfaU16`, Windows `WildcardNfaW`, etc.):** In UTF-16 (`char16_t` and Windows `wchar_t`), most characters fit in one 16-bit unit, while emojis and extended scripts require a pair of two 16-bit units called a *surrogate pair*. In UTF-16 mode, `?` matches **one complete Unicode character** (either a single 16-bit unit or a full 2-unit surrogate pair), and `*` never splits a surrogate pair in half.
* **UTF-32 Matching (`WildcardNfaU32`, macOS/Linux `WildcardNfaW`, etc.):** Every Unicode character is already one 32-bit unit, so UTF-8, UTF-16, and UTF-32 modes all give identical wildcard results for `?` and `*`.
* **Malformed Text Safety:** In UTF-8 and UTF-16 modes, invalid byte sequences or unpaired surrogates (such as arbitrary OS file paths) are preserved safely without crashing, looping, or falsely matching valid Unicode characters.

### Match Ordering & Rule Priority (EDR / Firewall Guidance)

Understanding how `MatchFirst()` and `MatchAll()` order results is critical for security, EDR, DLP, and firewall rule engines:

* **`MatchFirst()` Does Not Guarantee Priority or Global Registration Order:** `MatchFirst()` is optimized to answer *"does any rule match?"* as fast as possible. It does **not** return matches in global `AddPattern()` registration order, nor does it evaluate rule specificity or security priority.
* **Preemption by Terminal `*` Rules:** Patterns registered with `WildcardScope::Default` that end in `*` (for example, `C:\Windows\*` or `*`) can trigger an immediate early return as soon as their prefix matches—preempting more specific rules (such as `C:\Windows\System32\cmd.exe`) that would also match the full string.
* **When to Use `MatchAll()` Instead:** Whenever overlapping rules can carry **conflicting actions** (e.g., *Allow* vs. *Block*, *Exclude* vs. *Alert*, or explicit priority tiers), always call `MatchAll()` to collect every matching context and apply your own deterministic priority or conflict-resolution logic (such as *deny overrides allow* or *highest rule priority wins*).
* **Duplicate Patterns:** If you register the exact same pattern string and scope multiple times with different contexts, those duplicate contexts are preserved in FIFO registration order; however, distinct patterns returned by `MatchAll()` are not guaranteed to appear in global registration order.

---

## 3. Core Engine (`WildcardNfa<TContext, TChar, TPolicy>`)

`WildcardNfa` is the primary engine class managing pattern registration, offline compilation, and lock-free concurrent matching.

### Template Parameters & Member Types

```cpp
template <typename             TContext,
          SupportedNfaChar     TChar   = wchar_t,
          NfaCasePolicy<TChar> TPolicy = NfaCaseSensitivePolicy<TChar>>
class WildcardNfa;
```

* **`TContext`**: Caller-supplied payload type associated with each registered pattern (such as a rule ID, enum, pointer, or small struct). Must be trivially copyable and copy-assignable.
* **`TChar`**: Input character/code-unit type. Must be one of `char`, `char8_t`, `char16_t`, `char32_t`, or `wchar_t` (defaults to `wchar_t`).
* **`TPolicy`**: Compile-time case-folding and encoding policy satisfying `NfaCasePolicy<TChar>` (defaults to `NfaCaseSensitivePolicy<TChar>`). Most callers should prefer the [Convenience Semantic Typedefs](#6-convenience-semantic-typedefs) rather than spelling out `TPolicy` manually.

Public member type aliases:

```cpp
using CharType       = TChar;
using PolicyType     = TPolicy;
using StringViewType = std::basic_string_view<TChar>;
```

### Enumerations (`Status`, `WildcardScope`, `PathSeparatorMode`)

#### `WildcardNfa::Status`

```cpp
enum class Status : uint32_t
{
    Success               = 0,
    InvalidParameter      = 1,
    InsufficientResources = 2
};
```

* **Purpose:** Cross-platform result code returned by `AddPattern()` and `Compile()` instead of throwing exceptions.
* **Values:**
  * `Success`: Operation completed successfully.
  * `InvalidParameter`: A null pointer was passed with a non-zero length, length exceeded supported limits, an invalid `WildcardScope` value was supplied, or `TPolicy::IsValid()` rejected the pattern (e.g., non-ASCII characters passed to `NfaAsciiCaseFoldPolicy`).
  * `InsufficientResources`: Memory allocation failed, pattern capacity overflowed, or the compiled engine exceeded its maximum capacity (`4,194,304` compiled states).

#### `WildcardNfa::WildcardScope`

```cpp
enum class WildcardScope : uint8_t
{
    Default     = 0,
    PathSegment = 1
};
```

* **Purpose:** Controls per-pattern whether `*` and `?` wildcards can match across path separator boundaries.
* **When to Use:**
  * Use `WildcardScope::Default` for generic text, logs, URLs, or recursive path matching where `*` should span directory levels.
  * Use `WildcardScope::PathSegment` when matching a single directory level (such as `src/*.cpp` or `C:\Windows\*`) so wildcards do not match nested subdirectories.

#### `WildcardNfa::PathSeparatorMode`

```cpp
enum class PathSeparatorMode : uint8_t
{
    Native    = 0,
    Backslash = 1,
    Slash     = 2,
    Both      = 3
};
```

* **Purpose:** Selects which path separator character(s) halt `WildcardScope::PathSegment` wildcards across all patterns in the engine.
* **When to Use:**
  * `Native` *(default)*: Uses `\` on Windows and `/` on macOS/Linux.
  * `Backslash`: Treats only `\` as a separator on all platforms (useful for Windows paths evaluated on Linux/macOS).
  * `Slash`: Treats only `/` as a separator on all platforms (useful for POSIX paths or URLs evaluated on Windows).
  * `Both`: Treats both `\` and `/` as separators when inputs may contain mixed delimiters.

---

### Constructors & Destructor

#### `WildcardNfa::WildcardNfa`

```cpp
explicit WildcardNfa(PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                     SimdMode          simdMode      = SimdMode::Auto,
                     TPolicy           policy        = TPolicy{}) noexcept(std::is_nothrow_move_constructible_v<TPolicy>);

explicit WildcardNfa(SimdMode          simdMode,
                     PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                     TPolicy           policy        = TPolicy{}) noexcept(std::is_nothrow_move_constructible_v<TPolicy>);

explicit WildcardNfa(TPolicy           policy,
                     PathSeparatorMode separatorMode = PathSeparatorMode::Native,
                     SimdMode          simdMode      = SimdMode::Auto) noexcept(std::is_nothrow_move_constructible_v<TPolicy>);
```

* **Purpose:** Constructs an empty, uncompiled `WildcardNfa` instance configured with path separator rules, a runtime SIMD execution mode, and a case/encoding policy.
* **When to Use:**
  * Use the first overload for standard construction with default or custom `PathSeparatorMode`.
  * Use the second overload when explicitly overriding `SimdMode` (for example, forcing `SimdMode::Scalar` or `SimdMode::Avx2` during testing or benchmarking).
  * Use the third overload when passing a stateful `NfaCustomCasePolicy` instance directly.
* **Restrictions & Guarantees:**
  * `WildcardNfa` is non-copyable (`WildcardNfa(const WildcardNfa&)` and `operator=` are deleted).
  * `separatorMode` and the resolved `SimdMode` are fixed for the lifetime of the instance. When `SimdMode::Auto` is supplied, the constructor detects and binds the highest SIMD instruction set supported by both the host CPU and OS.
* **Parameters:**
  * `separatorMode`: Path separator policy halting `WildcardScope::PathSegment` wildcards (defaults to `PathSeparatorMode::Native`).
  * `simdMode`: Desired SIMD backend (`SimdMode::Auto`, `Scalar`, `Sse41`, `Avx2`, `Avx512`, or `Neon`; defaults to `SimdMode::Auto`).
  * `policy`: Policy object moved into the engine (default-constructed if omitted).
* **Return Value:** None.

#### `WildcardNfa::~WildcardNfa`

```cpp
~WildcardNfa() noexcept;
```

* **Purpose:** Frees all registered patterns, compiled runtime resources, and any internal scratch pool buffers.
* **Restrictions:** Callers must ensure no concurrent `MatchFirst()`, `MatchAll()`, or `TrimScratchBuffers()` calls are in flight before destroying the instance.
* **Parameters:** None.
* **Return Value:** None.

---

### `AddPattern`

```cpp
Status AddPattern(const TChar*    pattern,
                  size_t          length,
                  WildcardScope   scope,
                  const TContext& context) noexcept;

Status AddPattern(StringViewType  pattern,
                  WildcardScope   scope,
                  const TContext& context) noexcept;
```

* **Purpose:** Registers a wildcard pattern, its wildcard scope, and its caller-defined `context` payload for subsequent compilation. Identical patterns with distinct contexts are supported and preserved in registration order.
* **When to Use:** Call for each rule in your rule set during initialization or offline rule-set construction prior to calling `Compile()`.
* **Restrictions & Guarantees:**
  * **Invalidates Compilation:** Calling `AddPattern()` on an already-compiled instance invalidates the compiled engine; `Compile()` must be called again before querying.
  * **Policy Validation:** Validates `pattern` against `TPolicy::IsValid()` at registration time. For example, `NfaAsciiCaseFoldPolicy` rejects patterns containing code units `> 0x7F` with `Status::InvalidParameter`.
  * **Not Thread-Safe:** Must not be called concurrently with `MatchFirst()`, `MatchAll()`, `TrimScratchBuffers()`, `Compile()`, `Clear()`, or other `AddPattern()` calls.
* **Parameters:**
  * `pattern`: Pointer to the pattern buffer (may be `nullptr` only when `length == 0`) or a `StringViewType` view.
  * `length`: Number of `TChar` code units in `pattern` (pointer overload only).
  * `scope`: Boundary rule (`WildcardScope::Default` or `WildcardScope::PathSegment`).
  * `context`: Trivially copyable caller payload associated with this pattern.
* **Return Value:**
  * `Status::Success` on registration; `Status::InvalidParameter` on null pointer with non-zero length, oversized length, invalid scope, or policy rejection; `Status::InsufficientResources` on allocation failure or capacity overflow.

---

### `Compile`

```cpp
Status Compile() noexcept;
```

* **Purpose:** Compiles all registered patterns into a read-only matching engine and publishes it for lock-free concurrent querying across threads.
* **When to Use:** Call once after registering all desired patterns with `AddPattern()`, before invoking `MatchFirst()` or `MatchAll()`.
* **Restrictions & Guarantees:**
  * If zero patterns are registered, returns `Status::Success` immediately and leaves the engine uncompiled (subsequent queries safely return `false`).
  * On failure (allocation failure or exceeding `4,194,304` compiled states), partially built runtime state is cleaned up while previously staged patterns remain intact.
  * **Not Thread-Safe:** Must not be called concurrently with any queries, trims, or mutations.
* **Parameters:** None.
* **Return Value:**
  * `Status::Success` on success (or when 0 patterns were registered); `Status::InsufficientResources` on allocation failure or capacity limits.

---

### `Clear`

```cpp
void Clear() noexcept;
```

* **Purpose:** Removes all registered patterns and frees compiled state and internal scratch pool buffers, returning the engine to a clean empty state for reuse without destruction and reallocation.
* **When to Use:** Call when resetting an offline or externally synchronized engine instance to load a completely new set of patterns.
* **Restrictions:** Not thread-safe; callers must synchronize externally against concurrent `MatchFirst()`, `MatchAll()`, `TrimScratchBuffers()`, `AddPattern()`, and `Compile()` calls.
* **Parameters:** None.
* **Return Value:** None.

---

### `MatchFirst`

```cpp
bool MatchFirst(const TChar* text,
                size_t       length,
                TContext*    outContext) const noexcept;

bool MatchFirst(StringViewType text,
                TContext*      outContext) const noexcept;

bool MatchFirst(const TChar*        text,
                size_t              length,
                TContext*           outContext,
                WildcardNfaScratch& scratch) const noexcept;

bool MatchFirst(StringViewType      text,
                TContext*           outContext,
                WildcardNfaScratch& scratch) const noexcept;
```

* **Purpose:** Evaluates `text` against all compiled patterns and returns as soon as any match is confirmed, optionally copying the matched pattern's `TContext` into `*outContext`.
* **When to Use:**
  * Prefer `MatchFirst()` over `MatchAll()` when all rules share the same action (such as a pure allowlist, pure blocklist, or boolean *"does anything match?"* check) and you do not need priority arbitration between overlapping rules.
  * **Important for EDR / Firewall Rule Sets:** `MatchFirst()` does **not** guarantee global registration-order or security-priority resolution. Unrestricted terminal `*` rules (`WildcardScope::Default` ending in `*`) may trigger an early return and preempt more specific rules. If overlapping rules can have conflicting actions (e.g., *Allow* vs. *Deny* or priority tiers), use [`MatchAll()`](#matchall) instead.
  * For large rule sets (`GetScratchWordsRequired() > 0`) under high multi-threaded load, use the overloads accepting `WildcardNfaScratch&` (see [Scratch Workspaces](#4-scratch-workspaces-wildcardnfascratch--wildcardnfadetailscratchpool)).
* **Restrictions & Guarantees:**
  * **Concurrency:** Lock-free and safe for concurrent invocation across arbitrary threads after `Compile()` succeeds. When passing `scratch`, that `WildcardNfaScratch` instance must be confined to the calling thread.
  * **Existence-Only Queries:** Passing `outContext == nullptr` is supported for fast boolean checks without copying a context.
  * **Graceful Rejection:** Returns `false` if the engine is uncompiled, `text` is `nullptr` with `length > 0`, no pattern matches, or scratch allocation fails on a large rule set.
* **Parameters:**
  * `text`: Pointer to the target buffer (may be `nullptr` only when `length == 0`) or a `StringViewType` view.
  * `length`: Number of `TChar` code units in `text` (pointer overloads only).
  * `outContext`: Optional out-pointer receiving the matched `TContext` on success; may be `nullptr`.
  * `scratch`: Optional caller-owned, thread-confined `WildcardNfaScratch` workspace (auto-grows as needed; see [Scratch Workspaces](#4-scratch-workspaces-wildcardnfascratch--wildcardnfadetailscratchpool)).
* **Return Value:**
  * `true` if at least one compiled pattern matched `text`; `false` otherwise.

---

### `MatchAll`

```cpp
bool MatchAll(const TChar* text,
              size_t       length,
              TContext*    outContexts,
              uint32_t     maxMatches,
              uint32_t*    outMatchCount) const noexcept;

bool MatchAll(StringViewType text,
              TContext*      outContexts,
              uint32_t       maxMatches,
              uint32_t*      outMatchCount) const noexcept;

bool MatchAll(const TChar*        text,
              size_t              length,
              TContext*           outContexts,
              uint32_t            maxMatches,
              uint32_t*           outMatchCount,
              WildcardNfaScratch& scratch) const noexcept;

bool MatchAll(StringViewType      text,
              TContext*           outContexts,
              uint32_t            maxMatches,
              uint32_t*           outMatchCount,
              WildcardNfaScratch& scratch) const noexcept;
```

* **Purpose:** Evaluates `text` against all compiled patterns, writes up to `maxMatches` matched contexts into `outContexts`, and reports the total number of matching patterns via `outMatchCount`.
* **When to Use:**
  * Use whenever overlapping rules can have **conflicting actions or priorities** (such as EDR exclusions vs. detections, firewall allow/deny policies, or multi-tag classification) so your caller can inspect every matched rule and apply deterministic priority resolution.
  * Also use when you want to count total matches without copying payloads (`outContexts == nullptr`).
  * For large rule sets (`GetScratchWordsRequired() > 0`) under high multi-threaded load, use the overloads accepting `WildcardNfaScratch&` to eliminate internal scratch-pool atomics (see [Scratch Workspaces](#4-scratch-workspaces-wildcardnfascratch--wildcardnfadetailscratchpool)).
* **Restrictions & Guarantees:**
  * **Concurrency:** Lock-free and safe for concurrent invocation across arbitrary threads after `Compile()` succeeds. Any supplied `WildcardNfaScratch` must remain thread-confined.
  * **Match Ordering:** Duplicate registrations of the exact same pattern and scope preserve FIFO registration order, but distinct matching patterns are not guaranteed to be returned in global `AddPattern()` order.
  * **Overflow Detection & Count-Only Queries:** `*outMatchCount` is initialized to `0` on entry and updated with the *total* number of matched patterns even when that count exceeds `maxMatches` or when `outContexts == nullptr`. Compare `*outMatchCount > maxMatches` to detect output truncation and re-query with a larger buffer if needed.
  * **Graceful Rejection:** Returns `false` if uncompiled, `text` is `nullptr` with `length > 0`, zero patterns matched, or scratch allocation fails on a large rule set.
* **Parameters:**
  * `text`: Pointer to the target buffer (may be `nullptr` only when `length == 0`) or a `StringViewType` view.
  * `length`: Number of `TChar` code units in `text` (pointer overloads only).
  * `outContexts`: Optional caller-allocated array receiving up to `maxMatches` matched contexts; pass `nullptr` to count matches without copying.
  * `maxMatches`: Capacity (in `TContext` elements) of `outContexts`.
  * `outMatchCount`: Optional out-pointer receiving the total number of matched patterns (may exceed `maxMatches`); may be `nullptr`.
  * `scratch`: Optional caller-owned, thread-confined `WildcardNfaScratch` workspace (see [Scratch Workspaces](#4-scratch-workspaces-wildcardnfascratch--wildcardnfadetailscratchpool)).
* **Return Value:**
  * `true` if at least one compiled pattern matched (`*outMatchCount > 0`); `false` otherwise.

---

### `GetScratchWordsRequired`

```cpp
size_t GetScratchWordsRequired() const noexcept;
```

* **Purpose:** Returns the scratch workspace size (in 64-bit `uint64_t` words) needed to execute queries against this compiled rule set without heap allocation during matching.
* **When to Use:** Call after `Compile()` and pass the result to `WildcardNfaScratch::Reserve()` at worker thread startup (or after hot-reloading a rule set) to pre-warm caller-owned workspaces. If this returns `0`, the rule set runs entirely on the thread stack and requires no scratch memory.
* **Parameters:** None.
* **Return Value:** Required scratch buffer size in `uint64_t` words, or `0` if the engine is uncompiled or executes purely on the stack (`GetStateWordCount() <= 64`).

---

### `TrimScratchBuffers`

```cpp
void TrimScratchBuffers(uint32_t maxRetainedIdleSlots = 0U) const noexcept;
```

* **Purpose:** Lock-freely releases idle buffers held in the engine's internal `WildcardNfaDetail::ScratchPool` back to the OS/allocator and narrows the pool's active slot footprint to match current concurrency.
* **When to Use:** Call periodically or after temporary concurrency spikes on large rule sets (`GetScratchWordsRequired() > 0`) when queries use the standard (non-`WildcardNfaScratch`) `MatchFirst()` / `MatchAll()` overloads and you want to reclaim peak idle memory.
* **Restrictions & Guarantees:**
  * Lock-free and safe concurrently with `MatchFirst()` and `MatchAll()`.
  * Must be synchronized externally against `AddPattern()`, `Compile()`, `Clear()`, and `~WildcardNfa()`.
  * Safely acts as a no-op if uncompiled or if no internal scratch pool has been created.
* **Parameters:**
  * `maxRetainedIdleSlots`: Number of idle internal pool slots to keep warm for immediate reuse (defaults to `0`, which releases all currently idle buffers).
* **Return Value:** None.

---

### `GetStateCount` & `GetStateWordCount`

```cpp
uint32_t GetStateCount() const noexcept;
uint32_t GetStateWordCount() const noexcept;
```

* **Purpose:** Exposes the compiled size of the rule set for monitoring, capacity planning, and memory tuning.
* **When to Use:** Call after `Compile()` to track compiled rule-set growth, check whether a rule set runs purely on the stack (`GetStateWordCount() <= 64`) or needs scratch workspaces (`> 64`), or determine when very large rule sets may benefit from process-level huge/large-page allocator backing (such as Linux THP or huge-page-enabled `mimalloc`/`jemalloc`/`tcmalloc`).
* **Parameters:** None.
* **Return Value:**
  * `GetStateCount()`: Total compiled live states (up to `4,194,304`), or `0` if uncompiled.
  * `GetStateWordCount()`: Maximum number of 64-bit state words required (`<= 64`: stack-only; `> 64`: scratch-backed), or `0` if uncompiled.

---

### `DetectBestSimdMode`, `IsSimdModeSupported` & `GetActiveSimdMode`

```cpp
static SimdMode DetectBestSimdMode() noexcept;
static bool     IsSimdModeSupported(SimdMode mode) noexcept;
SimdMode        GetActiveSimdMode() const noexcept;
```

* **Purpose:**
  * `DetectBestSimdMode()`: Detects and returns the highest `SimdMode` supported by both the host CPU and OS (`Avx512`, `Avx2`, `Sse41`, `Neon`, or `Scalar`).
  * `IsSimdModeSupported(mode)`: Checks whether a specific `SimdMode` can safely execute on the current host.
  * `GetActiveSimdMode()`: Returns the concrete `SimdMode` bound to this `WildcardNfa` instance at construction time (never returns `SimdMode::Auto`).
* **When to Use:** Use for startup telemetry, logging active hardware acceleration, or validating explicit `SimdMode` overrides in tests and benchmarks.
* **Parameters:**
  * `mode` (`IsSimdModeSupported` only): The `SimdMode` to query.
* **Return Value:**
  * `DetectBestSimdMode()` / `GetActiveSimdMode()`: A concrete `SimdMode` enumerator.
  * `IsSimdModeSupported()`: `true` if `mode` is supported on the current host; `false` otherwise.

---

## 4. Scratch Workspaces (`WildcardNfaScratch` & `WildcardNfaDetail::ScratchPool`)

### When to Use `WildcardNfaScratch` vs. Automatic `WildcardNfaDetail::ScratchPool`

Small and medium compiled rule sets (`GetStateWordCount() <= 64`, up to `4,096` compiled states) execute entirely on the calling thread's stack with zero scratch or heap allocation. Larger rule sets (`GetScratchWordsRequired() > 0`) require temporary scratch memory during matching, supported through two options:

1. **`WildcardNfaDetail::ScratchPool` (Automatic Built-In Pool — Not Client-Constructed):**
   * Whenever you call the standard `MatchFirst()` or `MatchAll()` overloads without a `WildcardNfaScratch` argument on a large rule set, `WildcardNfa` automatically and lazily initializes an internal, lock-free `WildcardNfaDetail::ScratchPool` (supporting up to 512 concurrent slots).
   * Clients do **not** construct, pass, or call methods directly on `WildcardNfaDetail::ScratchPool`. It requires zero setup and consumes zero memory when a rule set fits on the stack or when callers exclusively supply their own `WildcardNfaScratch`.
   * To reclaim idle pool memory after temporary traffic spikes, call `WildcardNfa::TrimScratchBuffers(maxRetainedIdleSlots)`.
2. **`WildcardNfaScratch` (Optional Client-Provided Reusable Workspace):**
   * `WildcardNfaScratch` is the public, optional, caller-owned workspace passed to the `MatchFirst(..., scratch)` and `MatchAll(..., scratch)` overloads.
   * **When to Use:** Allocate one `WildcardNfaScratch` per worker thread (e.g., `thread_local` or on a worker context object) and pre-warm it via `scratch.Reserve(nfa.GetScratchWordsRequired())` when running large rule sets under heavy multi-threaded traffic. This eliminates internal `ScratchPool` atomic operations and first-call heap allocations on the hot path.
   * **Cross-Engine Reuse:** `WildcardNfaScratch` is type-erased, so a single per-thread instance can be reused across any number of `WildcardNfa<TContext, TChar, TPolicy>` instances of different character types, context types, and sizes; it grows automatically if a larger rule set is queried.
   * **Concurrency & Re-Entrancy Safety:** Do not share a single `WildcardNfaScratch` concurrently across different threads without external synchronization. If the same thread accidentally re-enters a query using the same `WildcardNfaScratch` (for example, inside a custom policy callback), the engine detects same-thread re-entrancy safely and falls back to its internal `WildcardNfaDetail::ScratchPool` rather than corrupting the outer query.

### Constructors, Move Operations & Destructor

```cpp
WildcardNfaScratch() noexcept = default;
~WildcardNfaScratch() noexcept;

WildcardNfaScratch(WildcardNfaScratch&& other) noexcept;
WildcardNfaScratch& operator=(WildcardNfaScratch&& other) noexcept;

WildcardNfaScratch(const WildcardNfaScratch&)            = delete;
WildcardNfaScratch& operator=(const WildcardNfaScratch&) = delete;
```

* **Purpose:**
  * **Default Constructor:** Creates an empty workspace with zero initial heap allocation (`CapacityWords() == 0`).
  * **Move Constructor / Move Assignment:** Transfers owned scratch buffer ownership without reallocating.
  * **Destructor:** Releases any owned scratch buffer via `Release()`.
* **Restrictions & Guarantees:**
  * Non-copyable.
  * If `other` (or `*this` during move assignment) is currently active inside an in-flight query on the call stack, buffer transfer is safely suppressed (move construction leaves the new workspace empty; move assignment becomes a no-op).
* **Parameters:**
  * `other`: Source workspace whose buffer ownership is transferred.
* **Return Value:** `operator=` returns a reference to `*this`.

### `Reserve`

```cpp
bool Reserve(size_t scratchWords) noexcept;
```

* **Purpose:** Pre-allocates the scratch workspace to hold at least `scratchWords` 64-bit words so subsequent `MatchFirst()` / `MatchAll()` calls incur zero heap allocation.
* **When to Use:** Call at worker thread startup or immediately after compiling/reloading a large `WildcardNfa`, passing `nfa.GetScratchWordsRequired()`.
* **Restrictions & Guarantees:**
  * Reuses the existing buffer without reallocating if `CapacityWords() >= scratchWords`.
  * Preserves any previously owned buffer untouched if growth allocation fails.
* **Parameters:**
  * `scratchWords`: Desired minimum capacity in `uint64_t` words (`0` is a no-op returning `true`).
* **Return Value:**
  * `true` if capacity is satisfied (or `scratchWords == 0`); `false` if the workspace is currently active on the call stack or if allocation failed.

### `Release`

```cpp
void Release() noexcept;
```

* **Purpose:** Frees the owned scratch buffer back to the OS/allocator and resets `CapacityWords()` to `0`.
* **When to Use:** Call when a worker thread enters an extended idle state or after unloading large rule sets to return workspace memory.
* **Restrictions:** Safely acts as a no-op if the workspace is currently active on the call stack.
* **Parameters:** None.
* **Return Value:** None.

### `CapacityWords`

```cpp
size_t CapacityWords() const noexcept;
```

* **Purpose:** Returns the currently allocated buffer capacity of this workspace in `uint64_t` words.
* **Parameters:** None.
* **Return Value:** Allocated capacity in 64-bit words, or `0` if no buffer is currently allocated.

---

## 5. Case & Encoding Policies

Policies are supplied via the `TPolicy` template parameter of `WildcardNfa` to define encoding boundaries and case-matching rules at compile time. Most clients can select a ready-made alias from [Convenience Semantic Typedefs](#6-convenience-semantic-typedefs) instead of specifying policies directly.

### `NfaCaseSensitivePolicy<CharT>`

```cpp
template <SupportedNfaChar CharT>
struct NfaCaseSensitivePolicy;
```

* **Purpose:** Enforces exact character equality with zero case conversion across all 8-bit, 16-bit, and 32-bit character types. On 16-bit types (`char16_t`, Windows `wchar_t`), automatically handles 2-unit UTF-16 surrogate pairs so `?` matches one complete Unicode character and `*` never splits a surrogate pair.
* **Validation:** Accepts all input strings unconditionally.
* **When to Use:** Default peak-throughput policy for case-sensitive identifiers, binary byte signatures, raw POSIX paths, and exact UTF-16/UTF-32 strings.

### `NfaAsciiCaseFoldPolicy<CharT>`

```cpp
template <SupportedNfaChar CharT>
struct NfaAsciiCaseFoldPolicy;
```

* **Purpose:** Performs 7-bit ASCII case-insensitive matching (`'a'..'z'` folded to `'A'..'Z'`), leaving characters `>= 0x80` unchanged. On 16-bit types (`char16_t`, Windows `wchar_t`), preserves UTF-16 surrogate-pair boundaries for `?` and `*`.
* **Validation:** Rejects any pattern containing non-ASCII code units (`> 0x7F`) at `AddPattern()` time via `Status::InvalidParameter`.
* **When to Use:** Protocol headers (HTTP, SIP, MIME), DNS names, URI schemes, ASCII file extensions (`*.exe`, `*.dll`, `*.log`), and high-throughput ASCII paths. When matching 8-bit UTF-8 text containing `?` wildcards, prefer `NfaUtf8CaseFoldPolicy` so `?` does not cut multi-byte UTF-8 characters in half.

### `NfaUnicodeCaseFoldPolicy<CharT, IsTurkish>`

```cpp
template <SupportedNfaChar CharT, IsTurkish="false" bool>
    requires (sizeof(CharT) >= 2)
struct NfaUnicodeCaseFoldPolicy;
```

* **Purpose:** Performs locale-independent 1:1 Unicode case-insensitive matching for precomposed (NFC) UTF-16 (`char16_t`, Windows `wchar_t`) and UTF-32 (`char32_t`, macOS/Linux `wchar_t`) strings with full surrogate-pair handling and zero CRT `setlocale` dependency.
  * When `IsTurkish == false` *(default)*: Standard 1:1 invariant Unicode case folding across standard and supplementary Unicode characters (including international scripts and emojis).
  * When `IsTurkish == true`: Enables Turkish/Azerbaijani dotted/dotless `I` folding (`'i'` ↔ `'İ'` [U+0130], `'ı'` [U+0131] ↔ `'I'`).
* **Validation:** Accepts all UTF-16 and UTF-32 input unconditionally; constrained at compile time to `sizeof(CharT) >= 2`.
* **When to Use:** Windows NTFS, registry, and user paths (`wchar_t` / `char16_t`), and cross-platform internationalized UTF-16/UTF-32 matching.

### `NfaUtf8CaseSensitivePolicy<CharT>`

```cpp
template <SupportedNfaChar CharT="char">
    requires (sizeof(CharT) == 1)
struct NfaUtf8CaseSensitivePolicy;
```

* **Purpose:** Full RFC 3629 whole-character (code-point-aware), case-sensitive UTF-8 matching directly over `char` or `char8_t` buffers without converting to UTF-16/UTF-32. `?` matches one complete Unicode character (1–4 bytes), `*` respects character boundaries, and malformed UTF-8 bytes are preserved safely.
* **Validation:** Accepts all byte/UTF-8 input unconditionally; constrained at compile time to `sizeof(CharT) == 1`.
* **When to Use:** POSIX/Linux/macOS UTF-8 file paths, URLs, JSON keys, and log lines requiring exact case matching with true Unicode character semantics for `?` and `*`.

### `NfaUtf8CaseFoldPolicy<CharT, IsTurkish>`

```cpp
template <SupportedNfaChar CharT="char," IsTurkish="false" bool>
    requires (sizeof(CharT) == 1)
struct NfaUtf8CaseFoldPolicy;
```

* **Purpose:** Full RFC 3629 whole-character (code-point-aware) UTF-8 matching with locale-independent 1:1 Unicode case-insensitive folding directly over `char` or `char8_t` buffers (zero transcoding), including case mappings that change UTF-8 byte length (such as 2-byte `'ſ'` [U+017F] ↔ 1-byte `'S'`, and when `IsTurkish == true`, 1-byte `'i'` ↔ 2-byte `'İ'` [U+0130] and 2-byte `'ı'` [U+0131] ↔ 1-byte `'I'`).
* **Validation:** Accepts all byte/UTF-8 input unconditionally; constrained at compile time to `sizeof(CharT) == 1`.
* **When to Use:** Case-insensitive UTF-8 path matching, search filters, telemetry rules, and internationalized UTF-8 text streams where converting to UTF-16/UTF-32 is undesirable.

### `NfaCustomCasePolicy<CharT, TFunctor, IsUtf8, IsAsciiStandardFold, IsUtf16>`

```cpp
template <SupportedNfaChar CharT, IsAsciiStandardFold="false," IsUtf16="false" IsUtf8="false," TFunctor, bool typename>
struct NfaCustomCasePolicy
{
    using CodePointT = std::conditional_t<IsUtf8 CharT IsUtf16, uint32_t, ||>;

    explicit NfaCustomCasePolicy(TFunctor userFunctor = TFunctor())
        noexcept(std::is_nothrow_move_constructible_v<TFunctor>);
};
```

* **Purpose:** Adapts a caller-supplied normalization callable (`TFunctor`) into a compile-time `WildcardNfa` policy.
* **When to Use:** Integrating custom 64 KB NTFS `$UpCase` tables, ICU (`u_toupper`), bespoke locale rules, or legacy 8-bit codepages (such as Windows-1252 or ISO-8859-1).
* **Restrictions & Guarantees:**
  * `TFunctor::operator()` must be `const noexcept`, idempotent, leave wildcard syntax characters (`'*'`, `'?'`, `'|'`) unchanged, and accept/return `CodePointT` (`uint32_t` when `IsUtf8` or `IsUtf16` is `true`; otherwise `CharT`).
  * `IsUtf8` requires `sizeof(CharT) == 1`, `IsUtf16` requires `sizeof(CharT) == 2`, and `IsUtf8` and `IsUtf16` cannot both be `true`.
  * In UTF-8 and UTF-16 modes, malformed byte/surrogate sequences automatically bypass `TFunctor` untouched.
  * Set `IsAsciiStandardFold = true` if your functor maps ASCII `'a'..'z'` to `'A'..'Z'` and leaves all other `0x00..0x7F` values unchanged to maximize ASCII throughput; leave `false` *(default)* for non-standard ASCII mappings.
  * Stateless functors add zero bytes to `WildcardNfa`.

---

## 6. Convenience Semantic Typedefs

`wild_card_nfa.h` provides semantic template aliases for all standard encoding and case-folding configurations so callers can pick the exact desired behavior without spelling out policy template arguments manually.

| Typedef | Underlying Instantiation | Description & When to Use |
| :--- | :--- | :--- |
| **`WildcardNfaA<TContext>`** | `WildcardNfa<TContext, char, NfaCaseSensitivePolicy<char>>` | Exact case-sensitive raw 8-bit `char` matching (`?` matches 1 byte). Use for binary streams, raw byte signatures, and case-sensitive ASCII/POSIX strings. |
| **`AsciiWildcardNfaA<TContext>`** | `WildcardNfa<TContext, char, NfaAsciiCaseFoldPolicy<char>>` | Explicit 7-bit ASCII case-insensitive `char` matching (`'a'..'z'` → `'A'..'Z'`); rejects non-ASCII patterns (`> 0x7F`) at `AddPattern()` time. Use for HTTP/MIME headers, DNS names, and ASCII paths. |
| **`Utf8WildcardNfa<TContext>`** | `WildcardNfa<TContext, char, NfaUtf8CaseSensitivePolicy<char>>` | Whole-character UTF-8 case-sensitive matching over `char`. `?` matches 1 complete Unicode character (1–4 bytes) with safe handling of malformed bytes. |
| **`Utf8CaseInsensitiveWildcardNfa<TContext>`** | `WildcardNfa<TContext, char, NfaUtf8CaseFoldPolicy<char>>` | Whole-character UTF-8 locale-independent Unicode case-insensitive matching over `char`, including case folds that change UTF-8 byte length (e.g., `'ſ'` [U+017F] ↔ `'S'`). |
| **`WildcardNfaU8<TContext>`** | `WildcardNfa<TContext, char8_t, NfaUtf8CaseSensitivePolicy<char8_t>>` | Whole-character UTF-8 case-sensitive matching for C++20 `char8_t` (`u8"..."` literals and `std::u8string_view`). |
| **`CaseInsensitiveWildcardNfaU8<TContext>`** | `WildcardNfa<TContext, char8_t, NfaUtf8CaseFoldPolicy<char8_t>>` | Whole-character UTF-8 locale-independent Unicode case-insensitive matching for C++20 `char8_t`. |
| **`WildcardNfaW<TContext>`** | `WildcardNfa<TContext, wchar_t, NfaCaseSensitivePolicy<wchar_t>>` | Exact case-sensitive `wchar_t` matching. Automatically treats 2-unit UTF-16 surrogate pairs as single characters on Windows and uses native UTF-32 on macOS/Linux so wildcards behave identically across platforms. |
| **`CaseInsensitiveWildcardNfaW<TContext>`** | `WildcardNfa<TContext, wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t>>` | Locale-independent 1:1 Unicode case-insensitive `wchar_t` matching across Windows (UTF-16) and macOS/Linux (UTF-32) with zero CRT `setlocale` dependency. |
| **`WildcardNfaU16<TContext>`** | `WildcardNfa<TContext, char16_t, NfaCaseSensitivePolicy<char16_t>>` | Exact case-sensitive UTF-16 matching for `char16_t`, treating 2-unit surrogate pairs (e.g., emojis) as single characters and preserving unpaired surrogates safely. |
| **`CaseInsensitiveWildcardNfaU16<TContext>`** | `WildcardNfa<TContext, char16_t, NfaUnicodeCaseFoldPolicy<char16_t>>` | Locale-independent 1:1 Unicode case-insensitive UTF-16 matching for `char16_t` across standard and supplementary Unicode characters. |
| **`WildcardNfaU32<TContext>`** | `WildcardNfa<TContext, char32_t, NfaCaseSensitivePolicy<char32_t>>` | Exact case-sensitive 32-bit UTF-32 Unicode character matching for `char32_t`. |
| **`CaseInsensitiveWildcardNfaU32<TContext>`** | `WildcardNfa<TContext, char32_t, NfaUnicodeCaseFoldPolicy<char32_t>>` | Locale-independent 1:1 Unicode case-insensitive UTF-32 matching for `char32_t` across standard and supplementary Unicode characters. |
| **`TurkishCaseInsensitiveWildcardNfaW<TContext>`** | `WildcardNfa<TContext, wchar_t, NfaUnicodeCaseFoldPolicy<wchar_t, true>>` | Turkish/Azerbaijani Unicode case-insensitive `wchar_t` matching (`'i'` ↔ `'İ'` [U+0130], `'ı'` [U+0131] ↔ `'I'`) for precomposed (NFC) text. |
| **`TurkishCaseInsensitiveWildcardNfaU16<TContext>`** | `WildcardNfa<TContext, char16_t, NfaUnicodeCaseFoldPolicy<char16_t, true>>` | Turkish/Azerbaijani UTF-16 case-insensitive matching for `char16_t` with full surrogate-pair handling. |
| **`TurkishCaseInsensitiveWildcardNfaU32<TContext>`** | `WildcardNfa<TContext, char32_t, NfaUnicodeCaseFoldPolicy<char32_t, true>>` | Turkish/Azerbaijani UTF-32 Unicode case-insensitive matching for `char32_t`. |
| **`TurkishUtf8CaseInsensitiveWildcardNfa<TContext>`** | `WildcardNfa<TContext, char, NfaUtf8CaseFoldPolicy<char, true>>` | Turkish/Azerbaijani whole-character UTF-8 case-insensitive matching over `char`, handling cross-byte-length dotted/dotless `I` folds. |
| **`TurkishCaseInsensitiveWildcardNfaU8<TContext>`** | `WildcardNfa<TContext, char8_t, NfaUtf8CaseFoldPolicy<char8_t, true>>` | Turkish/Azerbaijani whole-character UTF-8 case-insensitive matching for C++20 `char8_t` (`u8"..."` literals and `std::u8string_view`). |