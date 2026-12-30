# Exp 1.3 (M2-S3) — MT-KV paced 5-clock + optimization arms (MEASURED so far)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp13_mtkv_opt.py --arms baseline,vad,q8_reuse` (22 paced utterances per arm at rate=1.0;
`results/wave16_exp13_mtkv_opt.json`). Resumed from the pre-break checkpoint.

| Arm | TTFT p50 | mutable lag p50 / p95 | spine lag p50 | compute RTF | commit parity vs U24 |
|---|---|---|---|---|---|
| baseline (Q_tick=4, single-max RelPos) | 3.344 s | **1.5235 / 2.643 s** | 2.508 s | **0.4504** | **exact on all 22 rows** |
| VAD/energy-gated probing | 3.360 s | 1.575 / 2.75 s | 2.565 s | 0.5039 | exact on all 22 rows |

## Read-out

- **First direct MT-KV latency numbers**: mutable preview tokens arrive at a **median 1.52 s**
  (vs 2.59 s committed U24 lag and vs 2.51 s MT-KV committed spine). TTFT 3.34 s is basically the
  U24 value, because the committed path still needs the full first window.
- **VAD/energy-gated probing is SLOWER** (RTF 0.5039 vs 0.4504, +12%): the gate's per-feed overhead
  outweighs the skipped probes at these utterance lengths. Not promoted.
- `q8_reuse` (Q_tick=8 + incremental spine-KV prefix reuse) is **BLOCKED by an implementation bug**:
  `RuntimeError: internal mel buffer error: start=0 end=112 buf=[-8,104)` in the flexible-state
  encoder's probe-tail mel advance. Recorded for fixing; it is not an accuracy verdict.
- PC-Softmax and M5 sibling benchmark are queued after this; results committed as they land.
