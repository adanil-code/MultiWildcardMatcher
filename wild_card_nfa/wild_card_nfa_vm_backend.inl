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

// ---------------------------------------------------------------------------------
// Templated ISA-Specialized VM Execution Engine (Included inside WildcardNfa).
//
// Architectural Overview:
//   Keeps Path A (tiered 16-word & 64-word stack fast-paths), Path B (3-level
//   superMask for 65..4,096 words / 262,144 states), and Path C (4-level hyperMask
//   for 4,097..65,536 words / 4,194,304 states) 100% scalar-clean (zero YMM/XMM
//   stack variables, zero stack realignment, zero Windows x64 xmm6..xmm15 prologue
//   saves/restores, zero scalar register spills), while dispatching direct
//   non-indirect calls into TTraits SIMD kernels once spans exceed TTraits thresholds.
//
// Runtime Execution Pipeline:
//   1. Single-Entry Dispatch (ExecuteVmDispatch / ExecuteVmDispatchExtended):
//      Tail-jumps < 64-byte inputs straight to TraitsScalar, checks m_compiled with
//      Acquire semantics, and coordinates partitioned leading-'*' / stripped leading-'?'
//      sub-passes when enabled.
//   2. Root Prefix Fast-Forward (ExecuteVmRunForStart):
//      Verifies any shared anchored literal prefix (>= CHARS_PER_QUAD) in SIMD/SWAR
//      and dispatches to the minimal state-tracking tier (Path A-16, A-64, B, or C).
//   3. Hot VM Loop Accelerations (Path A / Path B / Path C):
//      - Permanent accepting Word-0 '*' early exit (MatchFirst).
//      - Root & stack-cached dynamic Word-0 '*' steady-state SIMD/SWAR skipping.
//      - Single-active-state Radix / unbranched literal-run SIMD/SWAR fast-forward.
//      - 64-way bit-parallel SWAR state filtering (FilterActiveStatesSwar) with
//        inline zeroing so swapped buffers maintain the pre-zeroed invariant.
// ---------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------
// Shared inline VM helpers deduplicating permanent-accept mask setup, Word-0 '*'
// steady-state entry guard, and Path B / Path C scratch acquisition & release.
// ---------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------
// Computes the effective Word-0 permanent accepting-state early-exit mask for the
// current VM pass. Returns 0 for MatchAll queries; restricts the mask to links
// valid for startReqKey when compile-time leading-'?' stripping is active.
//
// Parameters:
//   matchFirst  - True for MatchFirst (early-exit enabled), false for MatchAll.
//   startReqKey - Encoded start offset and PathSegment flag for stripped passes.
//
// Return:
//   Word-0 bitmask of permanent accepting states that immediately resolve MatchFirst.
// ---------------------------------------------------------------------------------
NFA_FORCEINLINE uint64_t ComputePermAcceptMask(bool     matchFirst,
                                               uint32_t startReqKey) const noexcept
{
    // Hoisting permAcceptMask collapses the per-iteration early-exit check to a single
    // branch with identical branch direction for both MatchFirst and MatchAll, and checking
    // Cache Line 0 m_strippedStartCount != 0 avoids touching Cache Line 3 on normal NFAs.
    uint64_t permAcceptMask = matchFirst ? m_word0PermanentAcceptMask : 0ULL;
    if (permAcceptMask != 0 && m_strippedStartCount != 0) [[unlikely]]
    {
        permAcceptMask = FilterPermAcceptMaskForStart(startReqKey);
    }

    return permAcceptMask;
}

// ---------------------------------------------------------------------------------
// Inline 2-cycle pre-guard deciding whether to invoke outlined TrySkipWord0SteadyState.
// Avoids function call overhead when fewer than one quad remains, states0 is a known
// transient non-steady bitmask, or an uncached dynamic classification cannot amortize.
//
// Parameters:
//   states0         - Current Word-0 active state bitmask (sole active word).
//   dynamicStarMask - Non-root Word-0 Default Op::Star states eligible for dynamic skip.
//   offset          - Current input cursor position in TChar units.
//   length          - Total input buffer length in TChar units.
//   cache           - Per-call dynamic steady-state cache on the VM stack.
//
// Return:
//   True if TrySkipWord0SteadyState should be invoked at this step, false otherwise.
// ---------------------------------------------------------------------------------
NFA_FORCEINLINE bool CanTryWord0SteadySkip(uint64_t                     states0,
                                           uint64_t                     dynamicStarMask,
                                           size_t                       offset,
                                           size_t                       length,
                                           const Word0DynamicSkipCache& cache) const noexcept
{
    // Fast inline guard avoids entering outlined TrySkipWord0SteadyState when no Word-0 '*'
    // is active, fewer than CHARS_PER_QUAD chars remain, or states0 is a known transient state.
    // Precomputed root steady states and already-classified dynamic steady states skip down
    // to CHARS_PER_QUAD remaining units; uncached dynamic classification requires >= 64
    // remaining units so cold ClassifyWord0DynamicSteadyState() / LUT setup always amortizes.
    constexpr size_t DYNAMIC_SKIP_MIN_CHARS = 64;

    return offset + CHARS_PER_QUAD <= length &&
           states0 != cache.lastNotSteadyWord0 &&
           (states0 == m_steadyStateWord0 ||
            ((states0 & dynamicStarMask) != 0 &&
             (states0 == cache.cachedSteadyWord0 ||
              (length - offset) >= DYNAMIC_SKIP_MIN_CHARS)));
}

// ---------------------------------------------------------------------------------
// Acquires a pre-zeroed Path B / Path C scratch buffer, preferring a caller-owned
// WildcardNfaScratch (0 atomics, 0 TLS) before falling back to the internal
// lock-free ScratchPool (or a standalone allocation on pool OOM).
//
// Parameters:
//   scratchWords     - Required scratch size in uint64_t words.
//   externalScratch  - Optional caller-owned WildcardNfaScratch (may be nullptr).
//   outAcquiredSlot  - Out-pointer receiving the acquired ScratchPool slot (or nullptr).
//   outUsingExternal - Out-flag set to true iff externalScratch was claimed.
//
// Return:
//   Pointer to a pre-zeroed scratch buffer of >= scratchWords, or nullptr on OOM.
// ---------------------------------------------------------------------------------
NFA_FORCEINLINE uint64_t* AcquireVmScratch(size_t                                        scratchWords,
                                           WildcardNfaScratch*                           externalScratch,
                                           WildcardNfaDetail::ScratchSlot*& NFA_RESTRICT outAcquiredSlot,
                                           bool& NFA_RESTRICT                            outUsingExternal) const noexcept
{
    outAcquiredSlot  = nullptr;
    outUsingExternal = false;

    // Fast path: caller-owned WildcardNfaScratch (0 atomics, 0 TLS). If already
    // active due to same-thread recursion inside a custom policy, fall back
    // to the internal lock-free ScratchPool.
    if (externalScratch != nullptr && !externalScratch->m_inUse)
    {
        uint64_t* scratchBase = externalScratch->EnsureCapacity(scratchWords);
        if (scratchBase == nullptr)
        {
            return nullptr;
        }

        externalScratch->m_inUse = true;
        outUsingExternal         = true;
        return scratchBase;
    }

    return AcquireScratchBuffer(scratchWords, outAcquiredSlot);
}

// ---------------------------------------------------------------------------------
// Releases a previously acquired external or pooled scratch buffer after sparse
// cleanup has restored the all-zero invariant.
//
// Parameters:
//   externalScratch      - Caller-owned scratch pointer (valid when usingExternalScratch).
//   acquiredSlot         - Pool slot pointer (valid when !usingExternalScratch).
//   usingExternalScratch - True if externalScratch owns the buffer; false for ScratchPool.
// ---------------------------------------------------------------------------------
static NFA_FORCEINLINE void ReleaseVmScratch(WildcardNfaScratch*             externalScratch,
                                             WildcardNfaDetail::ScratchSlot* acquiredSlot,
                                             bool                            usingExternalScratch) noexcept
{
    if (usingExternalScratch)
    {
        // Thread-confined workspace: non-atomic clear avoids any barrier cost
        externalScratch->m_inUse = false;
    }
    else
    {
        // Release semantics publish all sparse-zeroing writes before another thread claims the slot
        acquiredSlot->inUse.store(0, std::memory_order_release);
    }
}

// ---------------------------------------------------------------------------------
// Unified SIMD ASCII-set scanner supporting both:
//   - IsTeddy2 == false (AsciiSetLut): Adaptive inline SWAR pre-probing + 1-char
//     nibble LUT for root and dynamic Word-0 steady states. Probes BASE_PROBE_QUADS
//     inline (8 chars for 1/2-byte types on AVX2/AVX-512) so short prose gaps avoid
//     out-of-line SIMD call/vzeroupper overhead. If SkipAsciiSet hits inside its very
//     first vector (setup not amortized), doubles probeQuads up to 2 * MIN_LUT_CHARS;
//     the moment SkipAsciiSet crosses >= 1 full vector, immediately snaps probeQuads
//     back to BASE_PROBE_QUADS for full SIMD bandwidth.
//   - IsTeddy2 == true (AsciiSetTeddy2): Direct 2-char 8-bucket Teddy SIMD scanning
//     rejecting false 1st-char hits and cross-pattern pairs in vector registers.
//
// Parameters:
//   exitStateMask   - Word-0 bitmask of active exit states (used by SWAR pre-probe).
//   asciiLut64      - Pre-replicated 64-byte nibble LUT or 4x16B Teddy2 table.
//   stopOnNonAscii1 - True if primary character scan must halt on code units >= 0x80.
//   stopOnNonAscii2 - True if Teddy2 2nd-character check must halt on code units >= 0x80.
//   probeQuads      - In/out adaptive inline SWAR pre-probe budget (unused for Teddy2).
//   text            - Input code-unit buffer.
//   length          - Total input buffer length in TChar units.
//   offset          - In/out input cursor advanced to the hit or post-SIMD tail.
//
// Return:
//   True if a hit (or UTF-8/UTF-16 boundary) was found; false when the caller should
//   finish any remaining (< MIN_REQ_CHARS) tail (or non-ASCII UTF-16/UTF-32
//   stop-on-non-ASCII run) via TryProbeQuadsSwar.
// ---------------------------------------------------------------------------------
template <typename TTraits, bool IsTeddy2 = false>
NFA_FORCEINLINE bool TrySkipAsciiSetSimd(uint64_t                    exitStateMask,
                                         const uint8_t* NFA_RESTRICT asciiLut64,
                                         bool                        stopOnNonAscii1,
                                         bool                        stopOnNonAscii2,
                                         uint8_t& NFA_RESTRICT       probeQuads,
                                         const TChar* NFA_RESTRICT   text,
                                         size_t                      length,
                                         size_t& NFA_RESTRICT        offset) const noexcept
{
    static_assert(TTraits::IS_SIMD);

    // 2-char Teddy reads 1 code unit ahead of each vector chunk, requiring +1 lookahead unit
    constexpr size_t MIN_LUT_CHARS = TTraits::template MinAsciiSetChars<TChar>();
    constexpr size_t MIN_REQ_CHARS = MIN_LUT_CHARS + (IsTeddy2 ? 1U : 0U);

    if ((length - offset) < MIN_REQ_CHARS)
    {
        return false;
    }

    if (stopOnNonAscii1 && ToUnsignedCode(text[offset]) >= 0x80U)
    {
        if constexpr (IS_UTF8)
        {
            // Already on a non-ASCII stop byte: return immediately without touching SIMD
            return true;
        }
        else if constexpr (IsTeddy2)
        {
            // Let TryProbeQuadsSwar / FindFirstMatchingNonAsciiQuad fold & skip non-ASCII
            // UTF-16/UTF-32 quads in SWAR instead of waking out-of-line SIMD at lane 0.
            return false;
        }
    }

    [[maybe_unused]] constexpr uint8_t BASE_PROBE_QUADS = static_cast<uint8_t>(((MIN_LUT_CHARS >= 16) ? 8U : 4U) / CHARS_PER_QUAD);
    [[maybe_unused]] constexpr uint8_t MAX_PROBE_QUADS  = static_cast<uint8_t>((MIN_LUT_CHARS * 2U) / CHARS_PER_QUAD);
    [[maybe_unused]] uint8_t           currentProbeQ    = 0;

    if constexpr (!IsTeddy2)
    {
        currentProbeQ = probeQuads;
        if (currentProbeQ == 0)
        {
            currentProbeQ = BASE_PROBE_QUADS;
            probeQuads    = BASE_PROBE_QUADS;
        }

        // When !stopOnNonAscii1 and positioned on non-ASCII UTF-8 text, jump straight into
        // SIMD SkipAsciiSet (32-64 B/iter) instead of probing byte-by-byte in SWAR.
        bool skipSwarPreProbe = false;
        if constexpr (IS_UTF8)
        {
            skipSwarPreProbe = (static_cast<uint8_t>(text[offset]) >= 0x80U);
        }

        if (!skipSwarPreProbe)
        {
            size_t remaining  = length - offset;
            size_t probeChars = static_cast<size_t>(currentProbeQ) * CHARS_PER_QUAD;
            size_t probeEnd   = offset + ((probeChars < remaining) ? probeChars : remaining);

            // Pre-probe inline in 64-bit SWAR before paying out-of-line SIMD/vzeroupper cost
            if (TryProbeQuadsSwar(exitStateMask, text, probeEnd, offset, stopOnNonAscii1))
            {
                return true;
            }
        }
    }
    else
    {
        (void)exitStateMask;
        (void)probeQuads;
    }

    if ((length - offset) >= MIN_REQ_CHARS)
    {
        // Bit 0 encodes primary non-ASCII stop; bit 1 encodes Teddy2 secondary non-ASCII stop
        const uint32_t stopFlags = (stopOnNonAscii1 ? 1U : 0U) | (stopOnNonAscii2 ? 2U : 0U);
        size_t         simdStart = offset;
        bool           simdHit   = TTraits::template SkipAsciiSet<IsTeddy2, TChar>(text,
                                                                                   length,
                                                                                   asciiLut64,
                                                                                   stopFlags,
                                                                                   offset);

        if constexpr (!IsTeddy2)
        {
            size_t simdSpan = offset - simdStart;

            if (simdSpan < MIN_LUT_CHARS)
            {
                // SIMD hit within its first vector (call/vzeroupper not amortized):
                // double inline SWAR probe budget up to MAX_PROBE_QUADS.
                uint8_t nextQ = static_cast<uint8_t>(currentProbeQ << 1);
                probeQuads    = (nextQ > MAX_PROBE_QUADS) ? MAX_PROBE_QUADS : nextQ;
            }
            else
            {
                // SIMD crossed >= 1 full vector without hitting: restore fast base probe.
                probeQuads = BASE_PROBE_QUADS;
            }
        }
        else
        {
            (void)simdStart;
        }

        if (simdHit)
        {
            return true;
        }

        if constexpr (IS_UTF16)
        {
            // Never leave offset on the trailing code unit of a UTF-16 surrogate pair
            // on the non-hit tail path (on simdHit == true, SkipAsciiSet stops strictly
            // on an ASCII hit or the leading unit of a non-ASCII boundary).
            if (offset > 0 &&
                offset < length &&
                (static_cast<uint16_t>(text[offset]) & 0xFC00U) == 0xDC00U &&
                (static_cast<uint16_t>(text[offset - 1]) & 0xFC00U) == 0xD800U)
            {
                offset--;
            }
        }
    }

    return false;
}

// ---------------------------------------------------------------------------------
// Hybrid SIMD + SWAR Optimization 3A: Compares an unbranched run of Op::Literal
// characters (>= CHARS_PER_QUAD). Runs >= TTraits::MIN_VERIFY_BYTES dispatch directly
// to TTraits::VerifyLiteralRun; shorter runs stay in inline 64-bit SWAR with zero
// call overhead and zero AVX-SSE transition stalls. Outputs the exact input TChar
// elements consumed (may exceed runLen when UTF-8/UTF-16 folding changes length).
//
// Parameters:
//   text         - Input slice starting at the expected literal run.
//   remainingLen - Remaining input code units available in text.
//   expected     - Pre-normalized literal run stored in m_literalRuns.
//   runLen       - Length of expected in TChar elements (>= CHARS_PER_QUAD).
//   outConsumed  - Out-parameter receiving exact input TChar units consumed on match (0 on fail).
//
// Return:
//   True if the literal run matched completely, false on mismatch or insufficient length.
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_FORCEINLINE bool VerifyLiteralRunForBackend(const TChar* NFA_RESTRICT text,
                                                size_t                    remainingLen,
                                                const TChar* NFA_RESTRICT expected,
                                                uint32_t                  runLen,
                                                size_t& NFA_RESTRICT      outConsumed) const noexcept
{
    // Even in UTF-8 / UTF-16 mode, every code point takes >= 1 unit, so remainingLen < runLen always fails
    if (remainingLen < runLen)
    {
        outConsumed = 0;
        return false;
    }

    // Dispatch >= TTraits::MIN_VERIFY_BYTES literal runs directly to the active SIMD backend.
    // Scalar int64_t return keeps outConsumed / startOffset strictly in registers (zero stack spill).
    if constexpr (TTraits::IS_SIMD && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD))
    {
        constexpr uint32_t MIN_VEC_CHARS = static_cast<uint32_t>(TTraits::MIN_VERIFY_BYTES / sizeof(TChar));
        if (runLen >= MIN_VEC_CHARS)
        {
            int64_t res = TTraits::template VerifyLiteralRun<TChar, TPolicy>(text, expected, runLen, m_policy);
            if (res == static_cast<int64_t>(runLen)) [[likely]]
            {
                outConsumed = runLen;
                return true;
            }

            if (res < 0)
            {
                outConsumed = 0;
                return false;
            }

            // UTF-8 CI encountered a byte >= 0x80 or UTF-16 CI encountered a surrogate after verifying res units
            if constexpr ((IS_UTF8 || IS_UTF16) && IS_CASE_INSENSITIVE)
            {
                return FinishMultiUnitRunFallback(text, remainingLen, expected, runLen, static_cast<size_t>(res), outConsumed);
            }

            outConsumed = 0;
            return false;
        }
    }

    return VerifyLiteralRunSwarOnly(text, remainingLen, expected, runLen, outConsumed);
}

// ---------------------------------------------------------------------------------
// Hybrid SIMD + 64-bit SWAR broadcast scanner supporting DualOr, NextChar (2-char
// SIMD digraph), and NextLut. Packs exits and return status into registers so
// stateless policies pass <= 4 register args on Windows x64 with zero offset spill.
// StopOnNonAscii is a compile-time parameter so non-UTF-8 and non-stopping UTF-8
// paths incur zero extra arguments and zero inner-loop branches.
//
// Parameters:
//   text            - Input code-unit buffer.
//   length          - Total input buffer length in TChar units.
//   exit1           - Primary broadcast character (or UTF-8 lead byte) replicated per lane.
//   exit2           - Secondary broadcast character (DualOr) or 2nd digraph char (NextChar).
//   nextLut16       - 16-byte 2nd-character nibble LUT (used strictly when Mode == NextLut).
//   stopOnNonAscii2 - True if NextLut's 2nd-char test must accept non-ASCII units >= 0x80.
//   offset          - In/out input cursor advanced to the first candidate hit or safe tail.
// ---------------------------------------------------------------------------------
template <typename TTraits, WildcardNfaDetail::BroadcastScanMode Mode, bool StopOnNonAscii = false>
NFA_FORCEINLINE void SkipBroadcastForBackend(const TChar* NFA_RESTRICT   text,
                                             size_t                      length,
                                             uint64_t                    exit1,
                                             uint64_t                    exit2,
                                             const uint8_t* NFA_RESTRICT nextLut16,
                                             bool                        stopOnNonAscii2,
                                             size_t& NFA_RESTRICT        offset) const noexcept
{
    if constexpr (IS_UTF8 && IS_CASE_INSENSITIVE && StopOnNonAscii)
    {
        // Fast-return in 1 cycle when already positioned on a non-ASCII UTF-8 byte
        // so we never pay out-of-line SIMD + vzeroupper only to stop at lane 0.
        if (static_cast<uint8_t>(text[offset]) >= 0x80U)
        {
            return;
        }
    }

    if constexpr (TTraits::IS_SIMD && (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD))
    {
        constexpr bool   NEEDS_LOOKAHEAD = (Mode != WildcardNfaDetail::BroadcastScanMode::DualOr);
        constexpr size_t MIN_VEC_CHARS   = (TTraits::MIN_SIMD_BYTES / sizeof(TChar)) + (NEEDS_LOOKAHEAD ? 1U : 0U);

        if ((length - offset) >= MIN_VEC_CHARS)
        {
            uint64_t packedResult = 0;

            if constexpr (Mode == WildcardNfaDetail::BroadcastScanMode::NextLut)
            {
                // Pack primary exit char (low 32 bits) and stopOnNonAscii2 flag (bit 32) into one register
                uint64_t exitAndStop = static_cast<uint64_t>(ToUnsignedCode(static_cast<TChar>(exit1))) |
                                       (stopOnNonAscii2 ? (1ULL << 32) : 0ULL);

                // Omit m_policy argument for stateless policies to keep Windows x64 register args minimal
                if constexpr (std::is_empty_v<TPolicy>)
                {
                    packedResult = TTraits::template SkipBroadcastNextLut<StopOnNonAscii, TChar, TPolicy>(text,
                                                                                                          length,
                                                                                                          offset,
                                                                                                          exitAndStop,
                                                                                                          nextLut16);
                }
                else
                {
                    packedResult = TTraits::template SkipBroadcastNextLut<StopOnNonAscii, TChar, TPolicy>(text,
                                                                                                          length,
                                                                                                          offset,
                                                                                                          exitAndStop,
                                                                                                          nextLut16,
                                                                                                          m_policy);
                }
            }
            else
            {
                // Pack exit1 (low 32 bits) and exit2 (high 32 bits) into a single 64-bit register argument
                constexpr bool IS_NEXT_CHAR = (Mode == WildcardNfaDetail::BroadcastScanMode::NextChar);
                uint64_t       packedExits  = static_cast<uint64_t>(ToUnsignedCode(static_cast<TChar>(exit1))) |
                                              (static_cast<uint64_t>(ToUnsignedCode(static_cast<TChar>(exit2))) << 32);

                if constexpr (std::is_empty_v<TPolicy>)
                {
                    packedResult = TTraits::template SkipBroadcastPair<IS_NEXT_CHAR, StopOnNonAscii, TChar, TPolicy>(text,
                                                                                                                     length,
                                                                                                                     offset,
                                                                                                                     packedExits);
                }
                else
                {
                    packedResult = TTraits::template SkipBroadcastPair<IS_NEXT_CHAR, StopOnNonAscii, TChar, TPolicy>(text,
                                                                                                                     length,
                                                                                                                     offset,
                                                                                                                     packedExits,
                                                                                                                     m_policy);
                }
            }

            // Unpack updated cursor (low bits) and hit indicator (MSB SIMD_SKIP_HIT_BIT)
            offset = static_cast<size_t>(packedResult & ~WildcardNfaDetail::SIMD_SKIP_HIT_BIT);
            if ((packedResult & WildcardNfaDetail::SIMD_SKIP_HIT_BIT) != 0)
            {
                // On a SIMD hit, exit1/exit2 are guaranteed non-surrogate BMP and ScanNonAsciiChunk
                // halts on leading surrogates, so offset is already on a valid UTF-16 boundary.
                return;
            }
        }
    }

    SkipBroadcastSwarTail<Mode, StopOnNonAscii>(text, length, exit1, exit2, nextLut16, stopOnNonAscii2, offset);

    if constexpr (IS_UTF16)
    {
        // Never leave offset on the trailing code unit of a UTF-16 surrogate pair
        if (offset > 0 &&
            offset < length &&
            (static_cast<uint16_t>(text[offset]) & 0xFC00U) == 0xDC00U &&
            (static_cast<uint16_t>(text[offset - 1]) & 0xFC00U) == 0xD800U)
        {
            offset--;
        }
    }
}

// ---------------------------------------------------------------------------------
// Dispatches runtime stopOnNonAscii1 onto compile-time SkipBroadcastForBackend
// specializations strictly for UTF-8 case-insensitive mode (zero overhead otherwise).
// ---------------------------------------------------------------------------------
template <typename TTraits, WildcardNfaDetail::BroadcastScanMode Mode>
NFA_FORCEINLINE void DispatchSkipBroadcastForBackend(const TChar* NFA_RESTRICT   text,
                                                     size_t                      length,
                                                     uint64_t                    exit1,
                                                     uint64_t                    exit2,
                                                     const uint8_t* NFA_RESTRICT nextLut16,
                                                     bool                        stopOnNonAscii1,
                                                     bool                        stopOnNonAscii2,
                                                     size_t& NFA_RESTRICT        offset) const noexcept
{
    if constexpr (IS_UTF8 && IS_CASE_INSENSITIVE)
    {
        if (stopOnNonAscii1)
        {
            SkipBroadcastForBackend<TTraits, Mode, true>(text, length, exit1, exit2, nextLut16, stopOnNonAscii2, offset);
            return;
        }
    }

    (void)stopOnNonAscii1;
    SkipBroadcastForBackend<TTraits, Mode, false>(text, length, exit1, exit2, nextLut16, stopOnNonAscii2, offset);
}

// ---------------------------------------------------------------------------------
// SWAR / SIMD Optimization 2B: Performs steady-state '*' skipping when only Word 0
// is active. Outlined from the main VM loop behind a 2-cycle inline guard so its
// SIMD call sites never add register pressure to non-steady branching steps.
// Returns the updated offset by value (in RAX/X0) so caller VM loops never take
// &offset. Unifies root and dynamic DualBroadcast, AsciiSetLut, and SWAR filter
// tails onto single dispatch sites to keep I-cache / DSB uop-cache footprint minimal.
// Supports:
//   1. Precomputed root '*' steady state (2-char SingleExitWithNextChar digraph,
//      2-char SingleExitWithNextLut prefilter, 1-2 exit / lead-byte DualBroadcast,
//      precomputed UTF-8 SkipToNonAscii, 3+ exit 2-char 8-bucket AsciiSetTeddy2,
//      and 3+ exit pre-replicated 64-byte pshufb/vqtbl1q_u8 AsciiSetLut).
//   2. Stack-cached dynamic Word-0 steady states sustained by m_word0DefaultStarMask
//      (dual-broadcast, UTF-8 non-ASCII skipping, cached 64-byte SIMD LUT with
//      adaptive inline SWAR pre-probing, and unrolled 64-bit SWAR filter cascade).
//
// Parameters:
//   states0 - Active Word-0 state bitmask (precondition: sole non-zero state word).
//   text    - Input code-unit buffer.
//   length  - Total input buffer length in TChar units.
//   offset  - Current input cursor position.
//   cache   - Per-call stack cache storing classified dynamic steady-state parameters.
//
// Return:
//   Updated input offset after skipping non-matching characters (<= length).
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_NOINLINE size_t TrySkipWord0SteadyState(uint64_t                            states0,
                                            const TChar* NFA_RESTRICT           text,
                                            size_t                              length,
                                            size_t                              offset,
                                            Word0DynamicSkipCache& NFA_RESTRICT cache) const noexcept
{
    DynamicSkipKind                 activeKind     = DynamicSkipKind::None;
    uint64_t                        exitStateMask  = 0;
    [[maybe_unused]] uint64_t       broadcast1     = 0;
    [[maybe_unused]] uint64_t       broadcast2     = 0;
    [[maybe_unused]] const uint8_t* lutPtr         = nullptr;
    // Default stopOnNonAscii to true so SwarFilter with Op::Any ('?') exits never skips non-ASCII
    bool                            stopOnNonAscii = true;
    [[maybe_unused]] uint8_t*       probeQuadsPtr  = nullptr;

    // Fast path 1: precomputed root '*' steady state (2-char digraph, next-LUT, dual-broadcast, SkipToNonAscii, Teddy2, or multi-exit LUT).
    // Note: states0 is guaranteed non-zero when Word 0 is active, and m_steadyStateWord0
    // is 0 unless root steady-state skipping is enabled.
    if (states0 == m_steadyStateWord0)
    {
        if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
        {
            if (m_rootSteadyStateKind == RootSteadyStateKind::SingleExitWithNextChar)
            {
                DispatchSkipBroadcastForBackend<TTraits, WildcardNfaDetail::BroadcastScanMode::NextChar>(text,
                                                                                                         length,
                                                                                                         m_starExitBroadcast1,
                                                                                                         m_starExitBroadcast2,
                                                                                                         nullptr,
                                                                                                         m_rootStarStopOnNonAscii,
                                                                                                         false,
                                                                                                         offset);
                return offset;
            }

            if (m_rootSteadyStateKind == RootSteadyStateKind::SingleExitWithNextLut)
            {
                DispatchSkipBroadcastForBackend<TTraits, WildcardNfaDetail::BroadcastScanMode::NextLut>(text,
                                                                                                        length,
                                                                                                        m_starExitBroadcast1,
                                                                                                        m_starExitBroadcast1,
                                                                                                        m_rootStarAsciiLut,
                                                                                                        m_rootStarStopOnNonAscii,
                                                                                                        m_rootStarNextStopOnNonAscii,
                                                                                                        offset);
                return offset;
            }

            if (m_rootSteadyStateKind == RootSteadyStateKind::DualBroadcast)
            {
                activeKind     = DynamicSkipKind::DualBroadcast;
                broadcast1     = m_starExitBroadcast1;
                broadcast2     = m_starExitBroadcast2;
                stopOnNonAscii = m_rootStarStopOnNonAscii;
            }
            else if constexpr (IS_UTF8)
            {
                if (m_rootSteadyStateKind == RootSteadyStateKind::SkipToNonAscii)
                {
                    activeKind = DynamicSkipKind::SkipToNonAscii;
                }
            }
        }

        if (m_rootSteadyStateKind == RootSteadyStateKind::AsciiSetTeddy2 ||
            m_rootSteadyStateKind == RootSteadyStateKind::AsciiSetLut)
        {
            exitStateMask  = m_steadyStateWord0 & ~m_word0DefaultStarMask;
            stopOnNonAscii = m_rootStarStopOnNonAscii;
            if constexpr (TTraits::IS_SIMD)
            {
                if (m_rootSteadyStateKind == RootSteadyStateKind::AsciiSetTeddy2)
                {
                    if (TrySkipAsciiSetSimd<TTraits, true>(exitStateMask,
                                                           m_rootStarAsciiLut,
                                                           stopOnNonAscii,
                                                           m_rootStarNextStopOnNonAscii,
                                                           cache.rootLutProbeQ,
                                                           text,
                                                           length,
                                                           offset))
                    {
                        return offset;
                    }

                    // Reuse the existing SwarFilter tail below for the remaining <= STEP chars
                    // (or non-ASCII UTF-16/UTF-32 stop-on-non-ASCII runs).
                    activeKind = DynamicSkipKind::SwarFilter;
                }
                else
                {
                    activeKind    = DynamicSkipKind::AsciiSetLut;
                    lutPtr        = m_rootStarAsciiLut;
                    probeQuadsPtr = &cache.rootLutProbeQ;
                }
            }
            else
            {
                // Short inputs (< 64 B) tail-called into TraitsScalar route straight to SWAR without
                // falling through to ClassifyWord0DynamicSteadyState or rebuilding an unused SIMD LUT.
                activeKind = DynamicSkipKind::SwarFilter;
            }
        }
    }

    // Fast path 2: stack-cached dynamic Word-0 steady state; classify once on miss.
    // Only read mode-specific cache fields under their matching activeKind so
    // uninitialized slots in Word0DynamicSkipCache are never touched.
    if (activeKind == DynamicSkipKind::None)
    {
        if (states0 != cache.cachedSteadyWord0 && !ClassifyWord0DynamicSteadyState(states0, TTraits::IS_SIMD, cache))
        {
            return offset;
        }

        activeKind    = cache.kind;
        exitStateMask = cache.exitStateMask;

        if (activeKind == DynamicSkipKind::DualBroadcast ||
            activeKind == DynamicSkipKind::AsciiSetLut ||
            activeKind == DynamicSkipKind::SwarFilter)
        {
            stopOnNonAscii = cache.stopOnNonAscii;
        }

        if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
        {
            if (activeKind == DynamicSkipKind::DualBroadcast)
            {
                broadcast1 = cache.exitBroadcast1;
                broadcast2 = cache.exitBroadcast2;
            }
        }

        if constexpr (TTraits::IS_SIMD)
        {
            if (activeKind == DynamicSkipKind::AsciiSetLut)
            {
                lutPtr        = cache.asciiLut;
                probeQuadsPtr = &cache.asciiLutProbeQ;
            }
        }
    }

    switch (activeKind)
    {
        case DynamicSkipKind::Absorbing:
            // Zero exits escape states0: remaining input cannot change active states
            return length;

        case DynamicSkipKind::DualBroadcast:
            if constexpr (!IS_CASE_INSENSITIVE || IS_ASCII_STANDARD_FOLD)
            {
                DispatchSkipBroadcastForBackend<TTraits, WildcardNfaDetail::BroadcastScanMode::DualOr>(text,
                                                                                                       length,
                                                                                                       broadcast1,
                                                                                                       broadcast2,
                                                                                                       nullptr,
                                                                                                       stopOnNonAscii,
                                                                                                       false,
                                                                                                       offset);
            }

            return offset;

        case DynamicSkipKind::SkipToNonAscii:
            if constexpr (IS_UTF8)
            {
                // Fast-return in 1 cycle when already positioned on a non-ASCII UTF-8 byte
                // so we never pay out-of-line SIMD + vzeroupper only to stop at lane 0.
                if (static_cast<uint8_t>(text[offset]) >= 0x80U)
                {
                    return offset;
                }

                if constexpr (TTraits::IS_SIMD)
                {
                    if ((length - offset) >= TTraits::MIN_SIMD_BYTES &&
                        TTraits::template SkipToNonAscii<TChar>(text, length, offset))
                    {
                        return offset;
                    }
                }

                // 64-bit SWAR tail for remaining < MIN_SIMD_BYTES pure-ASCII spans
                size_t cursor = offset;
                while (cursor + CHARS_PER_QUAD <= length)
                {
                    uint64_t nonAscii = Read64Safe(text + cursor) & 0x8080808080808080ULL;
                    if (nonAscii == 0)
                    {
                        cursor += CHARS_PER_QUAD;
                        continue;
                    }

                    cursor += (BitScanForward64(nonAscii) >> LANE_BITS_SHIFT);
                    break;
                }

                offset = cursor;
            }

            return offset;

        case DynamicSkipKind::AsciiSetLut:
            if constexpr (TTraits::IS_SIMD)
            {
                if (TrySkipAsciiSetSimd<TTraits, false>(exitStateMask,
                                                        lutPtr,
                                                        stopOnNonAscii,
                                                        false,
                                                        *probeQuadsPtr,
                                                        text,
                                                        length,
                                                        offset))
                {
                    return offset;
                }
            }
            // Fall through to finish the < MIN_LUT_CHARS tail in inline 64-bit SWAR
            [[fallthrough]];

        case DynamicSkipKind::SwarFilter:
            (void)TryProbeQuadsSwar(exitStateMask, text, length, offset, stopOnNonAscii);
            return offset;

        case DynamicSkipKind::None:
        default:
            return offset;
    }
}

// ---------------------------------------------------------------------------------
// Attempts to fast-forward over an unbranched Op::Literal run >= CHARS_PER_QUAD
// when only a single NFA state is currently active.
// Checks NFA_INST_LITERAL_RUN_FLAG directly on the hot 16-byte NfaInstruction and
// indexes the compact L2-resident LiteralRunDesc (which inlines endInst), avoiding
// both m_stateMetadata[head] and m_instructions[endState] lookups.
//
// Parameters:
//   singleStateIdx - Index of the sole active NFA state.
//   text           - Input code-unit buffer.
//   length         - Total input buffer length in TChar units.
//   offset         - In/out input cursor advanced past the verified literal run on match.
//   outEndInst     - Out-pointer receiving desc.endInst when return value == 1.
//
// Return:
//   0 : State does not start a literal run >= CHARS_PER_QUAD (continue normal step).
//   1 : Run matched and offset was advanced; outEndInst receives the end state.
//  -1 : Run failed to match (abort VM with false).
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_FORCEINLINE int TryAdvanceLiteralRunForBackend(uint32_t                            singleStateIdx,
                                                   const TChar* NFA_RESTRICT           text,
                                                   size_t                              length,
                                                   size_t& NFA_RESTRICT                offset,
                                                   const NfaInstruction*& NFA_RESTRICT outEndInst) const noexcept
{
    // Fast check on the hot instruction word before touching literal-run descriptors
    const NfaInstruction& singleInst = m_instructions[singleStateIdx];
    if ((singleInst.extraOffset & NFA_INST_LITERAL_RUN_FLAG) == 0)
    {
        outEndInst = nullptr;
        return 0;
    }

    const LiteralRunDesc& desc     = m_literalRunDescs[singleInst.extraOffset & ~NFA_INST_LITERAL_RUN_FLAG];
    size_t                consumed = 0;

    if (!VerifyLiteralRunForBackend<TTraits>(text + offset,
                                             length - offset,
                                             m_literalRuns + desc.runOffset,
                                             desc.runLength,
                                             consumed))
    {
        outEndInst = nullptr;
        return -1;
    }

    // End state's outgoing transition is inlined in LiteralRunDesc (same cache line).
    // Note: Op::Literal nodes always have at least one child (e.g., Op::Accept), so targetBits != 0.
    offset     += consumed;
    outEndInst  = &desc.endInst;
    return 1;
}

// ---------------------------------------------------------------------------------
// PATH A: <= 64 State Words Stack Fast-Path
// Outlined from ExecuteVm so Path B / Path C do not pay for stack state buffers and
// small automata (<= 16 state words) execute with a minimal thread stack frame.
// Maintains all active states on the stack and tracks non-zero state words
// inside a single 64-bit register (currentWordsMask).
//
// Parameters:
//   text          - Input code-unit buffer.
//   length        - Total input length in TChar units.
//   startOffset   - Starting index in text (post-stripped leading '?' and post-root-prefix).
//   outContexts   - Optional output buffer for matched pattern contexts.
//   maxMatches    - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst    - True for MatchFirst early-exit semantics, false for MatchAll.
//   startReqKey   - Encoded stripped leading-'?' start offset & PathSegment filter key.
//
// Return:
//   True if at least one pattern matched, false otherwise.
// ---------------------------------------------------------------------------------
template <typename TTraits, uint32_t MaxStackWords>
NFA_NOINLINE bool ExecuteVmStackFastPath(const TChar* NFA_RESTRICT text,
                                         size_t                    length,
                                         size_t                    startOffset,
                                         TContext* NFA_RESTRICT    outContexts,
                                         uint32_t                  maxMatches,
                                         uint32_t* NFA_RESTRICT    outMatchCount,
                                         bool                      matchFirst,
                                         uint32_t                  startReqKey = 0U) const noexcept
{
    size_t                             offset       = startOffset;
    const uint64_t* NFA_RESTRICT       initStates   = m_initialStates;
    const uint64_t* NFA_RESTRICT       initMask     = GetInitialWordsMask();
    const NfaInstruction* NFA_RESTRICT instructions = m_instructions;

    uint64_t statesBufferA[MaxStackWords];
    uint64_t statesBufferB[MaxStackWords];

    uint64_t* currentStates = statesBufferA;
    uint64_t* nextStates    = statesBufferB;
    size_t    stateBytes    = static_cast<size_t>(m_stateWords64) * sizeof(uint64_t);

    std::memcpy(currentStates, initStates, stateBytes);
    std::memset(nextStates, 0, stateBytes);

    // Invariant: m_compiled == true guarantees at least one active initial state.
    // Masking out m_steadyStateWord0 from m_word0DefaultStarMask avoids entering dynamic
    // steady-state classification on transient post-hit states where only the root '*' is active.
    const uint64_t        permAcceptMask   = ComputePermAcceptMask(matchFirst, startReqKey);
    const uint64_t        dynamicStarMask  = m_word0DefaultStarMask & ~m_steadyStateWord0;
    uint64_t              currentWordsMask = initMask[0];
    uint64_t              nextWordsMask    = 0;
    Word0DynamicSkipCache dynamicCache;

    while (offset < length)
    {
        // Single consolidated early-exit check covering initial states,
        // post-literal-run states, and per-character transition states.
        uint64_t permAcceptBits = currentStates[0] & permAcceptMask;
        if (permAcceptBits != 0) [[unlikely]]
        {
            return CheckWord0PermanentAccept(permAcceptBits, outContexts, startReqKey);
        }

        // SWAR / SIMD Optimization 2: Root & Stack-Cached Dynamic Word-0 '*' Steady-State Skip.
        if (currentWordsMask == 1ULL &&
            CanTryWord0SteadySkip(currentStates[0], dynamicStarMask, offset, length, dynamicCache))
        {
            offset = TrySkipWord0SteadyState<TTraits>(currentStates[0], text, length, offset, dynamicCache);
            if (offset >= length)
            {
                break;
            }
        }

        // SWAR / SIMD Optimization 3A: Unbranched Literal-Run Fast-Forward when 1 state is active.
        // Power-of-two test (x & (x - 1)) == 0 verifies exactly 1 word and 1 bit are set in O(1).
        if ((currentWordsMask & (currentWordsMask - 1)) == 0)
        {
            uint32_t singleWordIdx    = BitScanForward64(currentWordsMask);
            uint64_t singleWordStates = currentStates[singleWordIdx];

            if ((singleWordStates & (singleWordStates - 1)) == 0)
            {
                uint32_t              singleBit = BitScanForward64(singleWordStates);
                const NfaInstruction* endInst   = nullptr;
                int                   runStatus = TryAdvanceLiteralRunForBackend<TTraits>((singleWordIdx << 6) + singleBit,
                                                                                          text,
                                                                                          length,
                                                                                          offset,
                                                                                          endInst);

                if (runStatus < 0)
                {
                    return false;
                }

                if (runStatus > 0)
                {
                    // Clear the single starting state and apply the end-of-run state's outgoing transitions in-place
                    currentStates[singleWordIdx] = 0;
                    currentWordsMask             = 0;

                    ApplyInstructionTargetsStack(*endInst, currentStates, currentWordsMask);
                    continue;
                }
            }
        }

        CodePointT ch = ReadNextNormalizedSymbol(text, length, offset);

        // Scoped restricted aliases valid strictly for this character step prior to buffer swap
        {
            uint64_t* NFA_RESTRICT curStates  = currentStates;
            uint64_t* NFA_RESTRICT nxtStates  = nextStates;
            uint64_t               activeMask = currentWordsMask;

            // Iterate only over non-zero 64-bit state words using Kernighan bit-clearing
            while (activeMask != 0)
            {
                uint32_t wordIdx = BitScanForward64(activeMask);
                activeMask &= (activeMask - 1);

                // Consume and zero curStates[wordIdx] inline so it is clean when buffers swap
                uint64_t rawStates = curStates[wordIdx];
                curStates[wordIdx] = 0;

                // SWAR Optimization 4: Filter all 64 states in parallel before bit-scan
                uint64_t activeStates = FilterActiveStatesSwar(wordIdx, rawStates, ch);
                uint32_t baseStateIdx = wordIdx << 6;

                while (activeStates != 0)
                {
                    uint32_t stateBit = BitScanForward64(activeStates);
                    activeStates &= (activeStates - 1);

                    ApplyInstructionTargetsStack(instructions[baseStateIdx + stateBit],
                                                 nxtStates,
                                                 nextWordsMask);
                }
            }
        }

        // Single-instruction early exit if all active states died out
        if (!nextWordsMask)
        {
            return false;
        }

        // Swap current and next state buffers for the next input character
        uint64_t* tempStates = currentStates;
        currentStates        = nextStates;
        nextStates           = tempStates;

        currentWordsMask     = nextWordsMask;
        nextWordsMask        = 0;
    }

    // Extract matched pattern contexts from surviving accepting states
    uint32_t matched = 0;

    while (currentWordsMask != 0)
    {
        uint32_t wordIdx = BitScanForward64(currentWordsMask);
        currentWordsMask &= (currentWordsMask - 1);

        if (HarvestWordMatches(wordIdx,
                               currentStates[wordIdx],
                               outContexts,
                               maxMatches,
                               matched,
                               matchFirst,
                               startReqKey))
        {
            return true;
        }
    }

    if (outMatchCount != nullptr)
    {
        *outMatchCount = matched;
    }

    return (matched > 0);
}

// ---------------------------------------------------------------------------------
// PATH B: 65 .. 4,096 State Words Hierarchical superMask Path
// Outlined from ExecuteVm to avoid allocating Path A's stack buffers on its frame.
// Uses a 64-bit register (superMask) where bit m indicates that
// currentWordsMask[m] is non-zero. Uses a caller-owned WildcardNfaScratch (when
// provided) or a pre-zeroed slot from m_scratchPool with sparse superMask
// initialization and unified cleanup.
//
// Parameters:
//   text            - Input code-unit buffer.
//   length          - Total input length in TChar units.
//   startOffset     - Starting index in text (post-stripped leading '?' and post-root-prefix).
//   outContexts     - Optional output buffer for matched pattern contexts.
//   maxMatches      - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount   - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst      - True for MatchFirst early-exit semantics, false for MatchAll.
//   externalScratch - Optional caller-owned WildcardNfaScratch workspace (may be nullptr).
//   startReqKey     - Encoded stripped leading-'?' start offset & PathSegment filter key.
//
// Return:
//   True if at least one pattern matched, false otherwise (including scratch OOM).
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_NOINLINE bool ExecuteVmSuperMaskPath(const TChar* NFA_RESTRICT text,
                                         size_t                    length,
                                         size_t                    startOffset,
                                         TContext* NFA_RESTRICT    outContexts,
                                         uint32_t                  maxMatches,
                                         uint32_t* NFA_RESTRICT    outMatchCount,
                                         bool                      matchFirst,
                                         WildcardNfaScratch*       externalScratch,
                                         uint32_t                  startReqKey = 0U) const noexcept
{
    // Invariant: m_compiled == true guarantees m_initialTopMask != 0
    uint64_t                           initSuper            = m_initialTopMask;
    size_t                             offset               = startOffset;
    const uint64_t* NFA_RESTRICT       initStates           = m_initialStates;
    const uint64_t* NFA_RESTRICT       initMask             = GetInitialWordsMask();
    const NfaInstruction* NFA_RESTRICT instructions         = m_instructions;
    uint32_t                           activeMaskWords64    = GetActiveMaskWords64();
    size_t                             scratchWords         = static_cast<size_t>(m_stateWords64 + activeMaskWords64) * 2;
    WildcardNfaDetail::ScratchSlot*    acquiredSlot         = nullptr;
    bool                               usingExternalScratch = false;
    uint64_t* NFA_RESTRICT             scratchBase          = AcquireVmScratch(scratchWords,
                                                                               externalScratch,
                                                                               acquiredSlot,
                                                                               usingExternalScratch);
    if (scratchBase == nullptr)
    {
        return false;
    }

    // Partition the scratch allocation with small L2 wordsMask double-buffers at the
    // front so sparse calls keep L2 masks and low L1 state words on the same first page.
    uint64_t*             currentWordsMask = scratchBase;
    uint64_t*             nextWordsMask    = currentWordsMask + activeMaskWords64;
    uint64_t*             currentStates    = nextWordsMask + activeMaskWords64;
    uint64_t*             nextStates       = currentStates + m_stateWords64;

    const uint64_t        permAcceptMask   = ComputePermAcceptMask(matchFirst, startReqKey);
    const uint64_t        dynamicStarMask  = m_word0DefaultStarMask & ~m_steadyStateWord0;
    uint64_t              superMask        = initSuper;
    uint64_t              nextSuperMask    = 0;
    bool                  finalResult      = false;
    Word0DynamicSkipCache dynamicCache;

    // Sparse superMask initialization: touch only active mask and state words
    uint64_t initSuperWalk = initSuper;
    while (initSuperWalk != 0)
    {
        uint32_t maskWordIdx = BitScanForward64(initSuperWalk);
        initSuperWalk &= (initSuperWalk - 1);

        uint64_t wordsMask            = initMask[maskWordIdx];
        currentWordsMask[maskWordIdx] = wordsMask;
        uint32_t baseWordIdx          = maskWordIdx << 6;

        while (wordsMask != 0)
        {
            uint32_t wordBit = BitScanForward64(wordsMask);
            wordsMask &= (wordsMask - 1);

            uint32_t wordIdx       = baseWordIdx + wordBit;
            currentStates[wordIdx] = initStates[wordIdx];
        }
    }

    while (offset < length)
    {
        // Single consolidated early-exit check covering initial states,
        // post-literal-run states, and per-character transition states.
        uint64_t permAcceptBits = currentStates[0] & permAcceptMask;
        if (permAcceptBits != 0) [[unlikely]]
        {
            finalResult = CheckWord0PermanentAccept(permAcceptBits, outContexts, startReqKey);
            goto cleanup;
        }

        // SWAR / SIMD Optimization 2: Root & Stack-Cached Dynamic Word-0 '*' Steady-State Skip.
        if (superMask == 1ULL &&
            currentWordsMask[0] == 1ULL &&
            CanTryWord0SteadySkip(currentStates[0], dynamicStarMask, offset, length, dynamicCache))
        {
            offset = TrySkipWord0SteadyState<TTraits>(currentStates[0], text, length, offset, dynamicCache);
            if (offset >= length)
            {
                break;
            }
        }

        // SWAR / SIMD Optimization 3A: Unbranched Literal-Run Fast-Forward when 1 state is active.
        // Cascaded power-of-two checks across L3 -> L2 -> L1 confirm a single live state in O(1).
        if ((superMask & (superMask - 1)) == 0)
        {
            uint32_t singleMaskWordIdx = BitScanForward64(superMask);
            uint64_t singleWordsMask   = currentWordsMask[singleMaskWordIdx];

            if ((singleWordsMask & (singleWordsMask - 1)) == 0)
            {
                uint32_t singleWordBit    = BitScanForward64(singleWordsMask);
                uint32_t singleWordIdx    = (singleMaskWordIdx << 6) + singleWordBit;
                uint64_t singleWordStates = currentStates[singleWordIdx];

                if ((singleWordStates & (singleWordStates - 1)) == 0)
                {
                    uint32_t              singleBit = BitScanForward64(singleWordStates);
                    const NfaInstruction* endInst   = nullptr;
                    int                   runStatus = TryAdvanceLiteralRunForBackend<TTraits>((singleWordIdx << 6) + singleBit,
                                                                                              text,
                                                                                              length,
                                                                                              offset,
                                                                                              endInst);

                    if (runStatus < 0)
                    {
                        goto cleanup;
                    }

                    if (runStatus > 0)
                    {
                        // Clear the single active state across all 3 hierarchy levels and apply end-of-run targets
                        currentStates[singleWordIdx]        = 0;
                        currentWordsMask[singleMaskWordIdx] = 0;
                        superMask                           = 0;

                        ApplyInstructionTargetsSuper(*endInst,
                                                     currentStates,
                                                     currentWordsMask,
                                                     superMask);
                        continue;
                    }
                }
            }
        }

        CodePointT ch = ReadNextNormalizedSymbol(text, length, offset);

        // Scoped restricted aliases valid strictly for this character step prior to buffer swap
        {
            uint64_t* NFA_RESTRICT curStates    = currentStates;
            uint64_t* NFA_RESTRICT nxtStates    = nextStates;
            uint64_t* NFA_RESTRICT curWordsMask = currentWordsMask;
            uint64_t* NFA_RESTRICT nxtWordsMask = nextWordsMask;
            uint64_t               activeSuper  = superMask;

            // Traverse the 3-level hierarchy (superMask -> wordsMask -> stateWord), zeroing consumed words inline
            while (activeSuper != 0)
            {
                uint32_t maskWordIdx = BitScanForward64(activeSuper);
                activeSuper &= (activeSuper - 1);

                uint64_t wordsMask        = curWordsMask[maskWordIdx];
                curWordsMask[maskWordIdx] = 0;
                uint32_t baseWordIdx      = maskWordIdx << 6;

                while (wordsMask != 0)
                {
                    uint32_t wordBit = BitScanForward64(wordsMask);
                    wordsMask &= (wordsMask - 1);

                    uint32_t wordIdx   = baseWordIdx + wordBit;
                    uint64_t rawStates = curStates[wordIdx];
                    curStates[wordIdx] = 0;

                    // SWAR Optimization 4: Filter all 64 states in parallel before bit-scan
                    uint64_t activeStates = FilterActiveStatesSwar(wordIdx, rawStates, ch);
                    uint32_t baseStateIdx = wordIdx << 6;

                    while (activeStates != 0)
                    {
                        uint32_t stateBit = BitScanForward64(activeStates);
                        activeStates &= (activeStates - 1);

                        ApplyInstructionTargetsSuper(instructions[baseStateIdx + stateBit],
                                                     nxtStates,
                                                     nxtWordsMask,
                                                     nextSuperMask);
                    }
                }
            }
        }

        // Single-instruction early exit check when all states die out.
        // Note: currentStates and currentWordsMask were zeroed inline above, so clearing
        // superMask skips redundant sparse cleanup on exit.
        if (!nextSuperMask)
        {
            superMask = 0;
            goto cleanup;
        }

        // Swap current and next state and 2nd-level mask buffers for the next character step
        uint64_t* tempStates = currentStates;
        currentStates        = nextStates;
        nextStates           = tempStates;

        uint64_t* tempMask   = currentWordsMask;
        currentWordsMask     = nextWordsMask;
        nextWordsMask        = tempMask;

        superMask            = nextSuperMask;
        nextSuperMask        = 0;
    }

    // Extract matched pattern contexts using a copy of superMask so
    // unified cleanup below can perform sparse zeroing uniformly
    {
        uint32_t matched     = 0;
        uint64_t acceptSuper = superMask;

        while (acceptSuper != 0)
        {
            uint32_t maskWordIdx = BitScanForward64(acceptSuper);
            acceptSuper &= (acceptSuper - 1);

            uint64_t wordsMask   = currentWordsMask[maskWordIdx];
            uint32_t baseWordIdx = maskWordIdx << 6;

            while (wordsMask != 0)
            {
                uint32_t wordBit = BitScanForward64(wordsMask);
                wordsMask &= (wordsMask - 1);

                uint32_t wordIdx = baseWordIdx + wordBit;

                if (HarvestWordMatches(wordIdx,
                                       currentStates[wordIdx],
                                       outContexts,
                                       maxMatches,
                                       matched,
                                       matchFirst,
                                       startReqKey))
                {
                    finalResult = true;
                    goto cleanup;
                }
            }
        }

        if (outMatchCount != nullptr)
        {
            *outMatchCount = matched;
        }

        finalResult = (matched > 0);
    }

cleanup:
    // Perform sparse superMask cleanup before releasing the scratch buffer so it
    // remains strictly pre-zeroed for the next caller. Uses memory_order_release
    // on pooled slots so all zeroing writes (and any lazy buffer allocation) are
    // globally visible on ARM64/x64 before slot.inUse is cleared.
    if (usingExternalScratch || acquiredSlot != nullptr)
    {
        while (superMask != 0)
        {
            uint32_t maskWordIdx = BitScanForward64(superMask);
            superMask &= (superMask - 1);

            uint64_t wordsMask            = currentWordsMask[maskWordIdx];
            currentWordsMask[maskWordIdx] = 0;
            uint32_t baseWordIdx          = maskWordIdx << 6;

            while (wordsMask != 0)
            {
                uint32_t wordBit = BitScanForward64(wordsMask);
                wordsMask &= (wordsMask - 1);

                currentStates[baseWordIdx + wordBit] = 0;
            }
        }

        ReleaseVmScratch(externalScratch, acquiredSlot, usingExternalScratch);
    }
    else
    {
        // Standalone OOM fallback allocation is owned solely by this call: free directly
        WildcardNfaDetail::FreeScratchMemory(scratchBase, scratchWords);
    }

    return finalResult;
}

// ---------------------------------------------------------------------------------
// PATH C: 4,097 .. 65,536 State Words (Up to 4,194,304 States) 4-Level Hierarchical
// hyperMask Path.
// Outlined from ExecuteVmDispatch so Path A and Path B incur zero stack-frame or
// register-pressure overhead. Places L3 superMask and L2 wordsMask double-buffers
// at the front of the pre-zeroed pooled scratch allocation (backed by
// WildcardNfaScratch or m_scratchPool) to eliminate unconditional per-call stack
// zeroing and maximize first-page TLB locality with sparse 4-level init and cleanup.
//
// Parameters:
//   text            - Input code-unit buffer.
//   length          - Total input length in TChar units.
//   startOffset     - Starting index in text (post-stripped leading '?' and post-root-prefix).
//   outContexts     - Optional output buffer for matched pattern contexts.
//   maxMatches      - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount   - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst      - True for MatchFirst early-exit semantics, false for MatchAll.
//   externalScratch - Optional caller-owned WildcardNfaScratch workspace (may be nullptr).
//   startReqKey     - Encoded stripped leading-'?' start offset & PathSegment filter key.
//
// Return:
//   True if at least one pattern matched, false otherwise (including scratch OOM).
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_NOINLINE bool ExecuteVmHyperMaskPath(const TChar* NFA_RESTRICT text,
                                         size_t                    length,
                                         size_t                    startOffset,
                                         TContext* NFA_RESTRICT    outContexts,
                                         uint32_t                  maxMatches,
                                         uint32_t* NFA_RESTRICT    outMatchCount,
                                         bool                      matchFirst,
                                         WildcardNfaScratch*       externalScratch,
                                         uint32_t                  startReqKey = 0U) const noexcept
{
    // Invariant: m_compiled == true guarantees m_initialTopMask != 0
    uint64_t                           initHyper            = m_initialTopMask;
    size_t                             offset               = startOffset;
    const uint64_t* NFA_RESTRICT       initStates           = m_initialStates;
    const uint64_t* NFA_RESTRICT       initMask             = GetInitialWordsMask();
    const uint64_t* NFA_RESTRICT       initSuper            = GetInitialSuperMask();
    const NfaInstruction* NFA_RESTRICT instructions         = m_instructions;
    uint32_t                           activeMaskWords64    = GetActiveMaskWords64();
    uint32_t                           superMaskWords64     = GetSuperMaskWords64();
    size_t                             scratchWords         = static_cast<size_t>(m_stateWords64 + activeMaskWords64 + superMaskWords64) * 2;
    WildcardNfaDetail::ScratchSlot*    acquiredSlot         = nullptr;
    bool                               usingExternalScratch = false;
    uint64_t* NFA_RESTRICT             scratchBase          = AcquireVmScratch(scratchWords,
                                                                               externalScratch,
                                                                               acquiredSlot,
                                                                               usingExternalScratch);
    if (scratchBase == nullptr)
    {
        return false;
    }

    // Partition pre-zeroed scratch with small L3 superMask and L2 wordsMask double-buffers
    // at the front so sparse Path C calls keep L3, L2, and low L1 words on the same page
    // while avoiding 256 bytes of unconditional stack zeroing on entry.
    uint64_t*             currentSuperMask = scratchBase;
    uint64_t*             nextSuperMask    = currentSuperMask + superMaskWords64;
    uint64_t*             currentWordsMask = nextSuperMask + superMaskWords64;
    uint64_t*             nextWordsMask    = currentWordsMask + activeMaskWords64;
    uint64_t*             currentStates    = nextWordsMask + activeMaskWords64;
    uint64_t*             nextStates       = currentStates + m_stateWords64;

    const uint64_t        permAcceptMask   = ComputePermAcceptMask(matchFirst, startReqKey);
    const uint64_t        dynamicStarMask  = m_word0DefaultStarMask & ~m_steadyStateWord0;
    uint64_t              hyperMask        = initHyper;
    uint64_t              nextHyperMask    = 0;
    bool                  finalResult      = false;
    Word0DynamicSkipCache dynamicCache;

    // Sparse 4-level initialization: touch only active L3, L2, and L1 words
    uint64_t initHyperWalk = initHyper;
    while (initHyperWalk != 0)
    {
        uint32_t superIdx          = BitScanForward64(initHyperWalk);
        initHyperWalk             &= (initHyperWalk - 1);

        uint64_t superBits         = initSuper[superIdx];
        currentSuperMask[superIdx] = superBits;
        uint32_t baseMaskIdx       = superIdx << 6;

        while (superBits != 0)
        {
            uint32_t maskBit              = BitScanForward64(superBits);
            superBits                    &= (superBits - 1);

            uint32_t maskWordIdx          = baseMaskIdx + maskBit;
            uint64_t wordsMask            = initMask[maskWordIdx];
            currentWordsMask[maskWordIdx] = wordsMask;
            uint32_t baseWordIdx          = maskWordIdx << 6;

            while (wordsMask != 0)
            {
                uint32_t wordBit       = BitScanForward64(wordsMask);
                wordsMask             &= (wordsMask - 1);

                uint32_t wordIdx       = baseWordIdx + wordBit;
                currentStates[wordIdx] = initStates[wordIdx];
            }
        }
    }

    while (offset < length)
    {
        // Single consolidated early-exit check covering initial states,
        // post-literal-run states, and per-character transition states.
        uint64_t permAcceptBits = currentStates[0] & permAcceptMask;
        if (permAcceptBits != 0) [[unlikely]]
        {
            finalResult = CheckWord0PermanentAccept(permAcceptBits, outContexts, startReqKey);
            goto cleanup;
        }

        // SWAR / SIMD Optimization 2: Root & Stack-Cached Dynamic Word-0 '*' Steady-State Skip.
        if (hyperMask == 1ULL &&
            currentSuperMask[0] == 1ULL &&
            currentWordsMask[0] == 1ULL &&
            CanTryWord0SteadySkip(currentStates[0], dynamicStarMask, offset, length, dynamicCache))
        {
            offset = TrySkipWord0SteadyState<TTraits>(currentStates[0], text, length, offset, dynamicCache);
            if (offset >= length)
            {
                break;
            }
        }

        // SWAR / SIMD Optimization 3A: Unbranched Literal-Run Fast-Forward when 1 state is active.
        // Cascaded power-of-two checks across L4 -> L3 -> L2 -> L1 confirm a single live state in O(1).
        if ((hyperMask & (hyperMask - 1)) == 0)
        {
            uint32_t singleSuperIdx  = BitScanForward64(hyperMask);
            uint64_t singleSuperBits = currentSuperMask[singleSuperIdx];

            if ((singleSuperBits & (singleSuperBits - 1)) == 0)
            {
                uint32_t singleMaskBit     = BitScanForward64(singleSuperBits);
                uint32_t singleMaskWordIdx = (singleSuperIdx << 6) + singleMaskBit;
                uint64_t singleWordsMask   = currentWordsMask[singleMaskWordIdx];

                if ((singleWordsMask & (singleWordsMask - 1)) == 0)
                {
                    uint32_t singleWordBit    = BitScanForward64(singleWordsMask);
                    uint32_t singleWordIdx    = (singleMaskWordIdx << 6) + singleWordBit;
                    uint64_t singleWordStates = currentStates[singleWordIdx];

                    if ((singleWordStates & (singleWordStates - 1)) == 0)
                    {
                        uint32_t              singleBit = BitScanForward64(singleWordStates);
                        const NfaInstruction* endInst   = nullptr;
                        int                   runStatus = TryAdvanceLiteralRunForBackend<TTraits>((singleWordIdx << 6) + singleBit,
                                                                                                  text,
                                                                                                  length,
                                                                                                  offset,
                                                                                                  endInst);

                        if (runStatus < 0)
                        {
                            goto cleanup;
                        }

                        if (runStatus > 0)
                        {
                            // Clear the single active state across all 4 hierarchy levels and apply end-of-run targets
                            currentStates[singleWordIdx]        = 0;
                            currentWordsMask[singleMaskWordIdx] = 0;
                            currentSuperMask[singleSuperIdx]    = 0;
                            hyperMask                           = 0;

                            ApplyInstructionTargetsHyper(*endInst,
                                                         currentStates,
                                                         currentWordsMask,
                                                         currentSuperMask,
                                                         hyperMask);
                            continue;
                        }
                    }
                }
            }
        }

        CodePointT ch = ReadNextNormalizedSymbol(text, length, offset);

        // Scoped restricted aliases valid strictly for this character step prior to buffer swap
        {
            uint64_t* NFA_RESTRICT curStates    = currentStates;
            uint64_t* NFA_RESTRICT nxtStates    = nextStates;
            uint64_t* NFA_RESTRICT curWordsMask = currentWordsMask;
            uint64_t* NFA_RESTRICT nxtWordsMask = nextWordsMask;
            uint64_t* NFA_RESTRICT curSuperMask = currentSuperMask;
            uint64_t* NFA_RESTRICT nxtSuperMask = nextSuperMask;
            uint64_t               activeHyper  = hyperMask;

            // Traverse the 4-level hierarchy (hyperMask -> superMask -> wordsMask -> stateWord),
            // zeroing consumed words inline so buffers remain strictly clean across swaps.
            while (activeHyper != 0)
            {
                uint32_t superIdx      = BitScanForward64(activeHyper);
                activeHyper           &= (activeHyper - 1);

                uint64_t superBits     = curSuperMask[superIdx];
                curSuperMask[superIdx] = 0;
                uint32_t baseMaskIdx   = superIdx << 6;

                while (superBits != 0)
                {
                    uint32_t maskBit          = BitScanForward64(superBits);
                    superBits                &= (superBits - 1);

                    uint32_t maskWordIdx      = baseMaskIdx + maskBit;
                    uint64_t wordsMask        = curWordsMask[maskWordIdx];
                    curWordsMask[maskWordIdx] = 0;
                    uint32_t baseWordIdx      = maskWordIdx << 6;

                    while (wordsMask != 0)
                    {
                        uint32_t wordBit   = BitScanForward64(wordsMask);
                        wordsMask         &= (wordsMask - 1);

                        uint32_t wordIdx   = baseWordIdx + wordBit;
                        uint64_t rawStates = curStates[wordIdx];
                        curStates[wordIdx] = 0;

                        // SWAR Optimization 4: Filter all 64 states in parallel before bit-scan
                        uint64_t activeStates = FilterActiveStatesSwar(wordIdx, rawStates, ch);
                        uint32_t baseStateIdx = wordIdx << 6;

                        while (activeStates != 0)
                        {
                            uint32_t stateBit = BitScanForward64(activeStates);
                            activeStates     &= (activeStates - 1);

                            ApplyInstructionTargetsHyper(instructions[baseStateIdx + stateBit],
                                                         nxtStates,
                                                         nxtWordsMask,
                                                         nxtSuperMask,
                                                         nextHyperMask);
                        }
                    }
                }
            }
        }

        // Single-instruction early exit check when all states die out.
        // Note: currentStates, currentWordsMask, and currentSuperMask were zeroed inline above,
        // so clearing hyperMask skips redundant sparse cleanup on exit.
        if (!nextHyperMask)
        {
            hyperMask = 0;
            goto cleanup;
        }

        // Swap current and next state, L2 wordsMask, and L3 superMask buffers for the next character step
        uint64_t* tempStates = currentStates;
        currentStates        = nextStates;
        nextStates           = tempStates;

        uint64_t* tempMask   = currentWordsMask;
        currentWordsMask     = nextWordsMask;
        nextWordsMask        = tempMask;

        uint64_t* tempSuper  = currentSuperMask;
        currentSuperMask     = nextSuperMask;
        nextSuperMask        = tempSuper;

        hyperMask            = nextHyperMask;
        nextHyperMask        = 0;
    }

    // Extract matched pattern contexts using a copy of hyperMask so
    // unified cleanup below can perform sparse zeroing uniformly
    {
        uint32_t matched     = 0;
        uint64_t acceptHyper = hyperMask;

        while (acceptHyper != 0)
        {
            uint32_t superIdx    = BitScanForward64(acceptHyper);
            acceptHyper         &= (acceptHyper - 1);

            uint64_t superBits   = currentSuperMask[superIdx];
            uint32_t baseMaskIdx = superIdx << 6;

            while (superBits != 0)
            {
                uint32_t maskBit     = BitScanForward64(superBits);
                superBits           &= (superBits - 1);

                uint32_t maskWordIdx = baseMaskIdx + maskBit;
                uint64_t wordsMask   = currentWordsMask[maskWordIdx];
                uint32_t baseWordIdx = maskWordIdx << 6;

                while (wordsMask != 0)
                {
                    uint32_t wordBit = BitScanForward64(wordsMask);
                    wordsMask       &= (wordsMask - 1);

                    uint32_t wordIdx = baseWordIdx + wordBit;

                    if (HarvestWordMatches(wordIdx,
                                           currentStates[wordIdx],
                                           outContexts,
                                           maxMatches,
                                           matched,
                                           matchFirst,
                                           startReqKey))
                    {
                        finalResult = true;
                        goto cleanup;
                    }
                }
            }
        }

        if (outMatchCount != nullptr)
        {
            *outMatchCount = matched;
        }

        finalResult = (matched > 0);
    }

cleanup:
    // Perform sparse 4-level cleanup of L3 superMask, L2 wordsMask, and L1 states
    // before releasing the scratch buffer so it remains strictly pre-zeroed for the
    // next caller. Uses memory_order_release on pooled slots so all zeroing writes
    // (and any lazy buffer allocation) are globally visible on ARM64/x64 before
    // slot.inUse is cleared.
    if (usingExternalScratch || acquiredSlot != nullptr)
    {
        while (hyperMask != 0)
        {
            uint32_t superIdx = BitScanForward64(hyperMask);
            hyperMask         &= (hyperMask - 1);

            uint64_t superBits         = currentSuperMask[superIdx];
            currentSuperMask[superIdx] = 0;
            uint32_t baseMaskIdx       = superIdx << 6;

            while (superBits != 0)
            {
                uint32_t maskBit  = BitScanForward64(superBits);
                superBits         &= (superBits - 1);

                uint32_t maskWordIdx          = baseMaskIdx + maskBit;
                uint64_t wordsMask            = currentWordsMask[maskWordIdx];
                currentWordsMask[maskWordIdx] = 0;
                uint32_t baseWordIdx          = maskWordIdx << 6;

                while (wordsMask != 0)
                {
                    uint32_t wordBit = BitScanForward64(wordsMask);
                    wordsMask       &= (wordsMask - 1);

                    currentStates[baseWordIdx + wordBit] = 0;
                }
            }
        }

        ReleaseVmScratch(externalScratch, acquiredSlot, usingExternalScratch);
    }
    else
    {
        // Standalone OOM fallback allocation is owned solely by this call: free directly
        WildcardNfaDetail::FreeScratchMemory(scratchBase, scratchWords);
    }

    return finalResult;
}

// ---------------------------------------------------------------------------------
// Shared tier-dispatch core executing a single primary VM pass from baseOffset with
// optional shared anchored literal prefix verification and startReqKey leaf filter.
//
// Parameters:
//   text            - Input code-unit buffer.
//   length          - Total input length in TChar units.
//   baseOffset      - Initial offset into text (0 or post-stripped leading-'?' offset).
//   outContexts     - Optional output buffer for matched pattern contexts.
//   maxMatches      - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount   - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst      - True for MatchFirst early-exit semantics, false for MatchAll.
//   externalScratch - Optional caller-owned WildcardNfaScratch workspace (may be nullptr).
//   startReqKey     - Encoded stripped leading-'?' start offset & PathSegment filter key.
//
// Return:
//   True if at least one pattern matched during this pass, false otherwise.
// ---------------------------------------------------------------------------------
template <typename TTraits>
NFA_FORCEINLINE bool ExecuteVmRunForStart(const TChar* NFA_RESTRICT text,
                                          size_t                    length,
                                          size_t                    baseOffset,
                                          TContext* NFA_RESTRICT    outContexts,
                                          uint32_t                  maxMatches,
                                          uint32_t* NFA_RESTRICT    outMatchCount,
                                          bool                      matchFirst,
                                          WildcardNfaScratch*       externalScratch,
                                          uint32_t                  startReqKey) const noexcept
{
    // SWAR / SIMD Optimization 3: Fast-forward over shared anchored literal prefix (if any).
    // When m_prefixLength > 0, m_initialStates, GetInitialWordsMask(), GetInitialSuperMask(),
    // and m_initialTopMask already hold the precomputed post-prefix closure.
    size_t startOffset = baseOffset;
    if (m_prefixLength > 0)
    {
        size_t consumed = 0;
        if (!VerifyLiteralRunForBackend<TTraits>(text + startOffset,
                                                 length - startOffset,
                                                 m_literalRuns,
                                                 m_prefixLength,
                                                 consumed))
        {
            return false;
        }

        startOffset += consumed;
    }

    // Dispatch to outlined Path A (tiered stack fast-path), Path B (3-level superMask),
    // or Path C (4-level hyperMask for > 4,096 state words / up to 4,194,304 states).
    if (m_stateWords64 <= STACK_SMALL_FAST_PATH_WORDS)
    {
        return ExecuteVmStackFastPath<TTraits, STACK_SMALL_FAST_PATH_WORDS>(text,
                                                                            length,
                                                                            startOffset,
                                                                            outContexts,
                                                                            maxMatches,
                                                                            outMatchCount,
                                                                            matchFirst,
                                                                            startReqKey);
    }

    if (m_stateWords64 <= STACK_FAST_PATH_WORDS)
    {
        return ExecuteVmStackFastPath<TTraits, STACK_FAST_PATH_WORDS>(text,
                                                                      length,
                                                                      startOffset,
                                                                      outContexts,
                                                                      maxMatches,
                                                                      outMatchCount,
                                                                      matchFirst,
                                                                      startReqKey);
    }

    if (m_stateWords64 <= SUPERMASK_FAST_PATH_WORDS)
    {
        return ExecuteVmSuperMaskPath<TTraits>(text,
                                               length,
                                               startOffset,
                                               outContexts,
                                               maxMatches,
                                               outMatchCount,
                                               matchFirst,
                                               externalScratch,
                                               startReqKey);
    }

    return ExecuteVmHyperMaskPath<TTraits>(text,
                                           length,
                                           startOffset,
                                           outContexts,
                                           maxMatches,
                                           outMatchCount,
                                           matchFirst,
                                           externalScratch,
                                           startReqKey);
}

// ---------------------------------------------------------------------------------
// ISA-specialized fast VM entry point invoked for normal (non-partitioned,
// non-stripped-leading-'?') automata. Zero extra branches or leading-'?' overhead.
// Tail-calls TraitsScalar on short inputs (< 64 bytes) that cannot amortize SIMD
// call/vzeroupper overhead, and verifies any shared anchored root literal prefix
// before dispatching to outlined Path A (tiered stack fast-path), Path B
// (3-level superMask), or Path C (4-level hyperMask).
//
// Parameters:
//   self            - Target WildcardNfa instance.
//   text            - Input code-unit buffer.
//   length          - Total input length in TChar units.
//   outContexts     - Optional output buffer for matched pattern contexts.
//   maxMatches      - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount   - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst      - True for MatchFirst, false for MatchAll.
//   externalScratch - Optional caller-owned WildcardNfaScratch workspace (may be nullptr).
//
// Return:
//   True if at least one compiled pattern matched, false otherwise.
// ---------------------------------------------------------------------------------
template <typename TTraits>
static bool ExecuteVmDispatch(const WildcardNfa* NFA_RESTRICT self,
                              const TChar* NFA_RESTRICT       text,
                              size_t                          length,
                              TContext* NFA_RESTRICT          outContexts,
                              uint32_t                        maxMatches,
                              uint32_t* NFA_RESTRICT          outMatchCount,
                              bool                            matchFirst,
                              WildcardNfaScratch*             externalScratch) noexcept
{
    if constexpr (TTraits::IS_SIMD)
    {
        // Inputs < 64 bytes (< 2 AVX2 vectors / < 1 AVX-512 vector) cannot amortize
        // out-of-line SIMD + vzeroupper overhead; sibling tail-jump directly to the
        // already-instantiated pure-scalar VM (zero XMM/YMM/ZMM usage, zero bloat).
        constexpr size_t SCALAR_FAST_PATH_CHARS = 64 / sizeof(TChar);
        if (length < SCALAR_FAST_PATH_CHARS)
        {
            return ExecuteVmDispatch<WildcardNfaDetail::TraitsScalar>(self,
                                                                      text,
                                                                      length,
                                                                      outContexts,
                                                                      maxMatches,
                                                                      outMatchCount,
                                                                      matchFirst,
                                                                      externalScratch);
        }
    }

    if (outMatchCount != nullptr)
    {
        *outMatchCount = 0;
    }

    // Pair with memory_order_release in Compile() to ensure all NFA tables are visible
    if (!self->m_compiled.load(std::memory_order_acquire))
    {
        return false;
    }

    if (text == nullptr && length > 0)
    {
        return false;
    }

    return self->template ExecuteVmRunForStart<TTraits>(text,
                                                        length,
                                                        0,
                                                        outContexts,
                                                        maxMatches,
                                                        outMatchCount,
                                                        matchFirst,
                                                        externalScratch,
                                                        0U);
}

// ---------------------------------------------------------------------------------
// Extended ISA-specialized VM entry point selected at Compile() time strictly when
// compile-time Anchored / Leading-'*' partitioning (m_starSubNfa != nullptr) and/or
// compile-time Leading-'?' stripping (m_strippedStartCount > 0) is active.
// Keeps ExecuteVmDispatch 100% free of multi-start or partitioning overhead.
//
// Parameters:
//   self            - Target WildcardNfa instance.
//   text            - Input code-unit buffer.
//   length          - Total input length in TChar units.
//   outContexts     - Optional output buffer for matched pattern contexts.
//   maxMatches      - Capacity of outContexts (1 for MatchFirst).
//   outMatchCount   - Optional out-pointer receiving total match count (MatchAll only).
//   matchFirst      - True for MatchFirst, false for MatchAll.
//   externalScratch - Optional caller-owned WildcardNfaScratch workspace (may be nullptr).
//
// Return:
//   True if at least one compiled pattern matched across any pass, false otherwise.
// ---------------------------------------------------------------------------------
template <typename TTraits>
static bool ExecuteVmDispatchExtended(const WildcardNfa* NFA_RESTRICT self,
                                      const TChar* NFA_RESTRICT       text,
                                      size_t                          length,
                                      TContext* NFA_RESTRICT          outContexts,
                                      uint32_t                        maxMatches,
                                      uint32_t* NFA_RESTRICT          outMatchCount,
                                      bool                            matchFirst,
                                      WildcardNfaScratch*             externalScratch) noexcept
{
    if constexpr (TTraits::IS_SIMD)
    {
        // Sibling tail-jump short inputs (< 64 bytes) to pure-scalar extended dispatcher
        constexpr size_t SCALAR_FAST_PATH_CHARS = 64 / sizeof(TChar);
        if (length < SCALAR_FAST_PATH_CHARS)
        {
            return ExecuteVmDispatchExtended<WildcardNfaDetail::TraitsScalar>(self,
                                                                              text,
                                                                              length,
                                                                              outContexts,
                                                                              maxMatches,
                                                                              outMatchCount,
                                                                              matchFirst,
                                                                              externalScratch);
        }
    }

    if (outMatchCount != nullptr)
    {
        *outMatchCount = 0;
    }

    // Pair with memory_order_release in Compile() to ensure all NFA tables and sub-NFAs are visible
    if (!self->m_compiled.load(std::memory_order_acquire))
    {
        return false;
    }

    if (text == nullptr && length > 0)
    {
        return false;
    }

    uint32_t totalMatched = 0;

    // Executes one VM pass against target, advancing outContexts and clamping remaining
    // maxMatches for MatchAll while preserving total match counting across all passes.
    auto runSubPass = [&](const WildcardNfa* target,
                          size_t             baseOffset,
                          uint32_t           startReqKey) noexcept -> bool
    {
        uint32_t  runMatched = 0;
        TContext* runOut     = matchFirst
            ? outContexts
            : ((outContexts != nullptr && totalMatched < maxMatches) ? (outContexts + totalMatched) : nullptr);
        uint32_t  runMax     = matchFirst
            ? 1U
            : ((totalMatched < maxMatches) ? (maxMatches - totalMatched) : 0U);

        if (target->template ExecuteVmRunForStart<TTraits>(text,
                                                           length,
                                                           baseOffset,
                                                           runOut,
                                                           runMax,
                                                           matchFirst ? nullptr : &runMatched,
                                                           matchFirst,
                                                           externalScratch,
                                                           startReqKey))
        {
            if (matchFirst)
            {
                return true;
            }

            totalMatched += runMatched;
        }

        return false;
    };

    // Step 1A: Evaluate primary start == 0 patterns (always when m_strippedStartCount == 0,
    // or when start == 0 patterns coexist alongside stripped leading-'?' patterns).
    if (self->m_strippedStartCount == 0 || self->m_hasStart0Patterns)
    {
        if (runSubPass(self, 0, 0U))
        {
            return true;
        }
    }

    // Step 1B: Evaluate each distinct ascending stripped leading-'?' start offset with
    // O(1) 128-bit first-character prefiltering before touching the VM or scratch memory.
    if (self->m_strippedStartCount != 0)
    {
        size_t   pos          = 0;
        uint32_t cpPos        = 0;
        bool     prefixHadSep = false;

        for (uint32_t sIdx = 0; sIdx < self->m_strippedStartCount; sIdx++)
        {
            const StrippedStartInfo& info = self->m_strippedStarts[sIdx];
            if (!self->AdvanceCodePointsForStart(text, length, info.startCodePoints, pos, cpPos, prefixHadSep))
            {
                // Input exhausted before reaching startCodePoints; all larger ascending starts fail too
                break;
            }

            // Skip start entirely if a path separator was crossed and only PathSegment patterns exist here
            if (prefixHadSep && !info.hasDefaultPattern)
            {
                continue;
            }

            // Fast O(1) prefilter: check empty-suffix acceptance at EOF or 128-bit first-char mask
            if (pos == length)
            {
                if (!info.canAcceptAtStart)
                {
                    continue;
                }
            }
            else if (!MatchesStrippedStartFirstChar(info, text[pos]))
            {
                continue;
            }

            // Encode required start code-point count (bits 0..5) and crossed-separator flag (bit 6)
            uint32_t startReqKey = static_cast<uint32_t>(info.startCodePoints) |
                                   (prefixHadSep ? static_cast<uint32_t>(MATCH_REQ_PATH_SEG_BIT) : 0U);
            if (runSubPass(self, pos, startReqKey))
            {
                return true;
            }
        }
    }

    // Step 2: Evaluate the partitioned leading-'*' sub-NFA directly (zero indirect call;
    // m_starSubNfa is guaranteed compiled with m_strippedStartCount == 0 whenever non-null).
    if (self->m_starSubNfa != nullptr && runSubPass(self->m_starSubNfa, 0, 0U))
    {
        return true;
    }

    if (outMatchCount != nullptr)
    {
        *outMatchCount = totalMatched;
    }

    return (totalMatched > 0);
}