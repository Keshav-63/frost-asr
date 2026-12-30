# Static DQL calibration test — Parakeet 0.6B int8 encoder

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Repo untouched. Temp dir: `%LOCALAPPDATA%\Temp\opencode\dql_static` (only scripts + small JSON/NPZ kept; all model copies deleted).

## What was done
- Inspected `models-native/parakeet06b-v2/encoder.int8.onnx`: 223 `DynamicQuantizeLinear` nodes
  (7 outside layers: 5 `pre_encode/conv` + `pre_encode/Reshape` + `pos_enc/Slice`; 24 layers x 9:
  norm_ff1, ff1/activation, norm_self_att, self_attn/Reshape_8, conv/Transpose, conv/depthwise Pad,
  conv/activation, norm_ff2, ff2/activation). Consumers of quantized/scale/zp are only
  MatMulInteger(217) / ConvInteger(77) / Mul(294).
- Probe model (`build_stats_probe.py`): added ReduceMin/ReduceMax outputs for all 223 DQL inputs
  (446 scalars) -> low memory; ran on full 43.4 s `testing_video_english_16k.wav` (128-mel sherpa
  frontend, whole-file per-feature norm; encoder run 8.9 s, T=4338 mel / 543 enc frames).
- Also calibrated a mixed 19-file set (TV + 6 Monsoon + 12 Libri, ~2 min audio; 25.6 s total).
- Patched model (`build_static_ext.py`): each DQL -> `QuantizeLinear(x, scale_const, zp_const)` -> same
  quantized tensor name; scale/zp exported as initializers with the original `_scale`/`_zero_point`
  names, so all consumers are untouched. For disk-tight testing the patched model is 42 MB with weights
  as external-data offset/length refs into `weights.bin` (hardlink to the repo encoder; ORT loads it,
  `onnx.checker` rejects hardlinked external data). A production build would just save the ~622 MB
  self-contained model.
- Calibration formula: dmin=min(0,min), dmax=max(0,max), scale=(dmax-dmin)/255 (float32),
  zp=clip(round(-dmin/scale),0,255). No zero-range nodes.

## Results

### WER (sherpa greedy TDT, threads=2)
| model | TV WER/CER | Monsoon6 WER/CER | Libri clean 60 WER/CER | Libri other 30 WER/CER |
|---|---|---|---|---|
| original int8 (dynamic DQL), measured now | 0.00 / 0.00 | 6.38 / 2.23 | 2.45 / 0.86 | 2.80 / 0.92 |
| static on TV full-file (43.4 s) | 0.00 / 0.00 | 6.38 / 2.23 | 2.45 / 0.86 | 2.64 / 0.85 |
| static on TV+Monsoon6+Libri12 (19 files) | 0.00 / 0.00 | 7.45 / 2.84 | 2.54 / 0.90 | 2.47 / 0.82 |

- TV-calibrated static: no regression anywhere (TV/Monsoon6 hypotheses: WER/CER identical; Libri
  clean identical, other -0.16 pp WER).
- Full-file parity on TV (the calibration file): static vs original encoder output bit-exact,
  `max_abs=0.0`, `exact_frac=1.0` (outputs 1x1024x543).
- Range choice matters: mixed min/max over heterogeneous audio is dominated by rare outliers.
  `/layers.1/conv/activation/Mul_output_0` has TV range [-0.278, 0.566] but 41.11 max on Monsoon
  `0005_...wav` (49x range) and 9.75 on Libri-other 978 (11.9x). With the 49x wider scale, typical
  values lose ~5.6 bits of resolution; encoder output changed (rel_l2 0.16 on TV, still same TV WER)
  and Monsoon6 WER rose 6.38->7.45% (one word: "No experience" -> "No expedient"). Across all 223
  nodes, all/tv range ratio: median 1.11, p90 1.41, 18 nodes >1.5x, 5 nodes >2x.
  -> Prefer calibrating on typical/clean speech, or use percentile-clipped ranges instead of raw
  min/max across noisy corpora. Static TV scaling effectively clips rare positive spikes (better
  bulk resolution) and did not hurt WER on Monsoon/Libri here.

### Chunked vs batch exactness (small slice, layer-0 attention incl. KV cache, real TV x_norm)
Real TV layer-0 attention input slices (frames 0-80, 200-280, 400-480 of 543), chunks [30,30,20];
chunk row [s0:e] compared to full call on prefix `[:, :e]` rows [s0:e] (only causally comparable rows):
- static DQL chunked cached vs static full-prefix: **max_abs 0.0, exact_frac 1.0 in all 9/9 chunk
  comparisons** (three slices).
- original dynamic DQL chunked cached vs original full-prefix: chunk0 0.0; chunks 1-2
  max_rel_to_peak 0.84-1.46%, rel_l2 1.0-1.5%, max_abs 3.6-5.7 (peak ~380-480) — same mechanism as
  the 0.2-0.4% wave-8 observation (magnitude depends on slice/layer).
- TV-calibrated static chunked vs original dynamic-DQL prefix: 0.9-3.0% peak — the static reference
  differs from per-call DQL params on short slices, but the chunk-dependent component is exactly 0.
- All 3 DQLs in the layer-0 subgraph were fixed (norm_self_att x, attn Reshape_8 out, pos_enc Slice).

## Approach / effort to apply to all 223 nodes
1. Calibration probe: add ReduceMin/ReduceMax (or graph outputs) for all DQL inputs, run on
   representative audio. Already covers all 223; ~25 s with 19 files, 9 s with TV alone (incl. model
   load). Could be a one-off script.
2. Patch pass: ~60 lines (`build_static_ext.py` / `build_static.py`) replaces `DynamicQuantizeLinear`
   with `QuantizeLinear` + two constant initializers per node, renames kept. ~10 s, no weight changes,
   identical model I/O, no runtime/API changes. Optionally removes 223 per-call min/max computations.
3. Decisions needed for production: calibration audio set / range clipping policy (raw min/max on
   clean audio worked here; avoid mixing noisy corpora without clipping) and whether scales are baked
   into the exported encoder at build time (recommended) or patched post-export.

## Files kept (temp)
`build_probe.py`, `build_stats_probe.py`, `collect_calib.py`, `collect_perfile.py`, `build_static_ext.py`,
`build_static.py`, `parity_check.py`, `chunk_exactness_l0.py`, `chunk_exactness_l0_v2.py`,
`analyze_perfile.py`, `dbg_chunk.py`, `dql_nodes.json`, `calib_tv.json`, `calib_all.json`,
`perfile_stats.npz`, `eval_*.json`, `parity_*.json`, `chunk_exactness_l0.json`, `summary.json`.
