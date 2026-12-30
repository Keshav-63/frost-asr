# MT-KV + RelPos single-max — Libri90 re-run (MEASURED, parity exact, large speed recovery)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/mtkv_proto.py --dataset libri90 --parity --relpos-single-max` → `results/mtkv_libri90_single_max.json`
(90/90 utts, 2026-12-23 18:06). Baseline for comparison: `results/mtkv_libri90.json` (same harness, flag off).

| Metric | default LinPos | `relpos_single_max=True` | Δ |
|---|---|---|---|
| committed spine vs U24 | exact 90/90 | **exact 90/90** (maxabs 0.0, 0 token diffs) | unchanged |
| spine WER | 2.5302% | **2.5302%** | 0.00 pp |
| e2e RTF | 0.60930 | **0.45436** | **−25.4%** |
| enc RTF | 0.56877 | **0.41340** | −27.3% |
| probe RTF | 0.42926 | **0.29738** | −30.7% |
| total encoder s | 356.48 | 259.11 | −27.3% |
| wall s (90 utts + parity) | 381.89 | 284.78 | −25.4% |
| tick ms mean | 186.27 | 139.81 | −24.9% |
| peak RSS MB | 2629 | 2763 | +134 MB (slice cache) |

The single-max RelPos slice cache removes almost all prefix recompute and cuts MT-KV wall time by a
quarter with **zero numerical change**. MT-KV is still ~2.3× U24's streaming RTF (~0.19), so the
remaining overhead is the probe re-encode itself, not position projection — next lever is probe
schedule/state reuse, not more RelPos work. Latency (TTFT/mutable-lag) remains unmeasured.
