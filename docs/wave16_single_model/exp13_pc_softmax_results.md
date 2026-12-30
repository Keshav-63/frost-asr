# Exp 1.3 PC-Softmax + Mean-Field v_bg (MEASURED, KILL both variants)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp13_pc_softmax_probe.py --ort-adapter experiments.exp13c_pc_softmax_graph:create_executor
--targets q8a6,mtkv_h6 --variants v0,mean_field` → `results/wave16_exp13_pc_softmax.json`.

| Variant | MT-KV h=6 WER (90 Libri90 clips) | Δ vs baseline 15.5837% | Q8/A6 collapse rescues | U24 regressions | verdict |
|---|---|---|---|---|---|
| v0 (denominator mass only) | 15.9287% | **+0.345 pp (worse)** | 2/11 (18.2%) | 0 | **KILL** |
| mean-field (mass + mean value) | **15.2961%** | **−0.288 pp (better)** | 1/11 (9.1%) | 0 | **KILL** |

- PASS required ≥2.0 pp h=6 WER cut or ≥50% collapse rescues with zero U24 regressions. Neither
  variant comes close; the mean-field numerator helps slightly (−0.29 pp) but is far below the
  1.5 pp kill threshold.
- **Negative-ledger entry:** PC-Softmax / Mean-Field background-mass correction is not a viable
  training-free fix for small-lookahead attention on Parakeet-TDT-0.6B-v2. Do not retry without a
  fundamentally different mechanism. The graph transform itself was validated (exact-off parity,
  `onnx.checker` pass) — the *hypothesis* is what failed.
- Rejected variant graphs were deleted after saving the JSON (disk reclaimed for the M5 benchmark).
