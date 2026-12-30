# Exp 2E — tiny-Q negative control + H14 chunk-0 ramp (MEASURED, canaries)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp2e_negative_control.py` on the 12 standing canaries (84 tiny/clean rows + 12 H14 rows;
`results/exp2e_tiny_canaries.json`, `results/exp2e_h14_canaries.json`). Resumed from checkpoint after
a disk-full abort; no rows lost. "Collapse" is the harness detector (`zero_speech_tail_cancelled`),
which is related to but not identical with high WER — read both columns.

## Tiny-Q poisoned controls vs MT-KV clean spine (committed text)

| Arm | WER | collapse rate | blank join fraction |
|---|---|---|---|
| Q4/A4 zero-pad | **82.94%** | 11/12 | 0.797 |
| Q4/A4 mean-halo | 19.63% | 12/12 | 0.326 |
| Q4/A6 zero-pad | 51.64% | 11/12 | 0.563 |
| Q4/A6 mean-halo | 19.86% | 12/12 | 0.298 |
| Q8/A6 zero-pad | 41.59% | 9/12 | 0.443 |
| Q8/A6 mean-halo | **7.94%** | 5/12 | 0.180 |
| MT-KV A6 h=6 probe | 27.57% | 4/12 | 0.218 |

Read-across:
- Deliberately shrinking the clean window is catastrophic for zero-pad (82.9% / 51.6% / 41.6% WER),
  confirming the negative control actually poisons the encoder.
- Mean-halo rescues token WER dramatically (up to 7.94% at Q8/A6) but **does not fix the collapse
  detector's tail behaviour** (Q4 halo arms still collapse on 12/12).
- MT-KV's h=6 *preview* is bad on these collapse-heavy canaries (27.57%) — consistent with Exp 1A's
  h=6 NO-GO — while its **committed spine stays bit-exact with U24** (proven separately on 90/90
  Libri90 + 12/12 canaries). Preview quality and spine correctness are different claims; do not mix.
- Paired exact-h6 comparison: Q4/A6 zero-pad is 24.07 pp worse than the MT-KV h=6 probe; Q4/A6 halo
  is 7.71 pp better on WER but with 100% vs 33% collapse rate. No arm is promoted.

## H14 (chunk-0 A16+mean-halo ramp → steady A24 zero-pad)

- **WER 2.8037%** on the same canary set where the MT-KV/U24 canary spine scored 22.196% (that set
  contains deliberate collapse clips), blank join fraction 0.124, zero-token chunks only 5/139.
- Collapse on 2/12 canaries (test-other:2702 and one other), **zero events on the pre-registered
  kill keys `known:1008` / `known:1533`** (`h14_kill_events=[]`).
- The harness still labels the arm FAIL (its any-collapse criterion); H14 is therefore **not
  promoted**, but the kill-key condition did not fire and the accuracy/collapse trade-off is the
  strongest seen in Phase 2 so far. Next per plan: H14 on long-47, then Libri90, before any decision.
