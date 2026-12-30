# H15 corrected frame-synchronous TDT beam + TDT-SAFE logging (Wave-13, 2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: stored-frame decoder-only experiment completed by swarm worker (interrupted by model maintenance before final write-up; this report is assembled from saved logs/parts). No encoder run; small TDT joiner/predictor ORT sessions, threads=1. Metrics are legacy Whisper (`whisper`) edits on LibriSpeech stored frames unless stated; no OASR Libri run exists.

## Parity and greedy anchors (MEASURED)

- Greedy Libri90 (U24 streaming frames): **42 edits / 1739 words = 2.415%**, 3979 joins, 3556 decoder calls, 0 empties/loops; plain greedy wall 1.78 s (RTF 0.00284), cross-checks wave-12 greedy exactly (90/90 text+tokens+joins).
- Greedy whole117 (whole-file frames): **63 edits / 2889 words = 2.181%**, 6571 joins, 0 empties/loops.
- B=1 parity: `argmaxd` mode reproduces greedy exactly (90/90). Semi-Markov B=1 diverges (82/90 exact, 44 edits) as expected — all-duration scoring is a different decoder, reported separately.

## Beam results (MEASURED; semimarkov, topk=2, tau=0.001)

| Dataset | B | Raw edits | Anchored/length-rule best | Empties (raw) | Verdict vs ≥3% rel gate |
|---|---:|---:|---|---:|---|
| Libri90 (greedy 42) | 2 | 41 (−1 edit, 2.38% rel) | 41 under all α/β rules | 0 | FAIL (<3%) |
| Libri90 | 4 | 108 (raw) | 42 (α rules, anchored) / 43 (β=0.4) = 0 saved | 2 | FAIL |
| Libri90 | 8 | 111 (raw) | 44 (α/β≤0.2) / 46 (β=0.4) = worse | 2 | FAIL |
| whole117 (greedy 63) | 2 | 63 (0 saved) | 63 (α rules) / 65 (β=0.4) | 0 | FAIL |
| whole117 | 4 | 64 (−1) | 64 under all rules | 0 | FAIL |

Empty-output diagnosis (`empty_scores_libri90.json`): at B=4/8 the raw best hypothesis for `test-clean:1720` and `test-other:2813` is the empty transcript (raw scores −2.50/−2.45 beating greedy-finished −3.71/−3.06), while the semi-Markov greedy path scores −16.39/−10.56 — i.e. beam raw-score comparison still prefers empty/short paths at larger B; length rules only recover ties. No loops at any B. Beam wall: B=2 ≈52 s, B=4 ≈76 s, B=8 ≈156 s on Libri90 (threads=1, contended host) vs plain greedy 1.78 s.

## TDT-SAFE duration logging (MEASURED, free inside greedy anchor)

- Libri90: high-entropy fraction (`H_norm>0.55`) 4.55% of joins; frontier (last 25% of 16-frame chunk) triggers 27/3979 (0.68%), 18 changed durations. Forced `d_safe` arms (`safe_chunk16`, `safe_look40`): **42 edits = greedy, 0 utts changed (raw or Whisper-normalized), joins +0.30%/+0.23%**.
- whole117: triggers 51/6571 (0.78%), arms again **63 edits = greedy, 0 changed**, joins +0.20%/+0.15%.
- Duration argmax histogram (Libri90 joins): d0 27, d1 1161, d2 1872, d3 701, d4 218; mean `E[d]` 1.95. The gate is real (duration-confident decoder) — there is almost nothing for safe-skip to fix.

## Verdict: KILL / CLOSE beam line

H15 fails its pre-registered gate (≥3% relative edit cut on both sets, zero empties/loops): best valid result is B=2 Libri90 −1 edit (2.38% rel), whole117 0 edits, B=4/8 negative with raw empties. This confirms the Wave-13/07 expectation: high-resource in-domain TDT beam-only upside is near zero; literature gains concentrate in low-resource/LM settings. **No streaming or stop-time beam integration.** TDT-SAFE forced arms change nothing (0 edits, 0 changed utts) — close as a standalone lever; keep only the logging idea if a future LM-fusion beam is ever tried.

Artifacts (`%LOCALAPPDATA%\Temp\opencode\wave13_work\`): `h15_tdt_beam.py`, `logs_beam_b2_b4.txt`, `logs_beam_b8.txt`, `logs_beam_whole_b2_b4.txt`, `parts/{parity,greedy_safe,beam_*,empty_scores,greedy_plain_timing}_*.json`.
