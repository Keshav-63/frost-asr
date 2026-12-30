# Task 0.1c — paired alternating `off` vs `digit` timing (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/paired_digit_timing.py --limit 40 --reps 2` → `results/earnings22_digit_paired_timing.json`
(40 Earnings22 chunks × 2 arms × 2 reps = 80 complete pairs, alternating off/digit then digit/off,
same quiet window, U24 threads=2 rescue=off; run finished 15:00:52, 2026-12-23).

- **RTF: off 0.15781 → digit 0.19356** (Δ +0.03576).
- **Digit overhead: mean +719.4 ms/chunk, median +378.3 ms/chunk = +22.66% wall** over 80 pairs.
- Encoder RTF essentially unchanged (0.13735 → 0.14029); the cost is the stop-time whole-file
  refinement, as designed. EOS finalize p50: off 0.0 s vs digit 0.508 s.
- Sanity: **digit transcripts identical to the archived digit bench on every run**
  (`digit_transcript_all_equal=true`); no WER inferred from this timing harness.
- 16 collapse-fallback arm-runs occurred (counted over repetitions, not unique chunks) and are
  included in wall time, per the plan's instruction to measure true end-to-end overhead.
- This **replaces the contended archived 0.2301 RTF quote**; the digit gate's accuracy benefit
  (7.645→7.184% raw, 7.112% with views) therefore costs ~22.7% wall on this 40-chunk sample —
  it remains an opt-in finance profile, not the default.

Phase 0 is now fully complete: 0.1 (scores + paired timing), 0.2, 0.3, 0.4, 0.5.
