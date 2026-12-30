# Exp 1A — Free lookahead-row speculative decode + WER(h) horizon curve (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/exp1a_lookahead.py --datasets libri90,long27,tv,canaries --with-offline`
(4 min on 2026-12-23, U24 single pass, running norm; `results/exp1a_lookahead.json`,
per-dataset re-pool `results/exp1a_lookahead_by_dataset.json`, rows `wave15/exp1a_ckpt/rows.jsonl`).

## Libri90 (90 utts, 1,739 ref words, Whisper proxy) — the pre-registered gate corpus

| horizon h | frames of lookahead used | WER(h) |
|---|---|---|
| 0 | rows up to 39 (0 ms) | 15.6412% |
| 2 | | 14.9511% |
| 4 | | 18.1714% |
| 6 | 480 ms | **16.7338%** |
| 8 | 640 ms | 12.6509% |
| 12 | 960 ms | 7.5331% |
| 16 | 1.28 s | **5.0604%** |
| 20 | 1.60 s | 3.2777% |
| 23 | 1.84 s | 2.9327% |
| committed spine | — | **2.5302%** (44/1739) |

Token survival vs committed (pooled over all 121 rows): h=0 0.653, h=6 0.800, h=8 0.909,
h=12 0.985, h=16 0.986, h=20 0.990, h=23 0.986.

## Verdict on the pre-registered Go/No-Go

- **NO-GO for h=6 as a free final-quality preview**: 16.73% ≫ 5.5% on Libri90. Lookahead tokens
  at 480 ms are far too unstable to show as committed-quality text.
- **h=16 (1.28 s) meets the ≤5.5% bar (5.06%)** and h=20 (1.60 s) is 3.28% vs 2.53% committed —
  so free lookahead decode is only usable as a *late* preview, or as a visibly mutable preview
  under the Exp 1C anti-flicker policy. This directly calibrates MT-KV `A_min`: small-horizon
  provisional text needs to stay mutable; do not commit early from lookahead rows.
- Extra speculative decode cost: **5.61 ms/chunk mean** (p50 5.84, p95 13.08, max 26.06; 941 chunks),
  above the plan's <3 ms expectation but still ~3% of a ~190 ms chunk; e2e RTF of the instrumented
  pass 0.1479 on this subset.

## Caveats (reported, not hidden)

- The h-grid is **not monotonic** (h=4 worse than h=2/h=6 on Libri90 and long27): the tiler takes
  the earliest preview covering each frame, so adjacent horizons can select different chunk/row
  provenance; treat small non-monotonicities as a tiling artifact of the diagnostic, not physics.
- The pooled 121-row combined number (spine 5.695%) mixes long-27 collapse clips and 3 canary rows;
  use the per-dataset table, not the combined figure, for gates.
- **Canary aggregation caveat:** the shared checkpoint keyed rows by utterance key, so the 12
  canary keys collided with libri90/long27 rows and only 3 `canaries`-labelled rows survive in the
  aggregate (their committed WER 65.5% is a collapse-clip artifact, not a model regression).
  The MT-KV canary gate uses its own run and is unaffected.
- `mutable_wer_by_h` remains the diagnostic tiler's output; no latency promotion is claimed from
  this experiment alone.
