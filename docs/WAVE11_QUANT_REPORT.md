# Wave-11 — int8 DQL quantization error propagation & mixed-precision audit (math-level)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Scope:** temp-only research; **no repo edits**. Work dir `%LOCALAPPDATA%\Temp\opencode\wave11_quant\` (all scripts, JSONs, raw probe/slice arrays kept there; model never modified on disk). Heavy ORT always under shared `heavy_eval.lock`, threads=2, one session at a time, in-memory graph builds; results JSONs + this report are the deliverable.

## 0. TL;DR / verdicts

- **What dominates the streaming gap is geometry, not int8 DQL.** With a fixed static DQL lattice (clip150) streaming-vs-whole output divergence is still rel_L2 **0.404 (cos 0.921)** on TV vs **0.392 (cos 0.925)** for dynamic DQL; changing calibration dynamic→static moves the output by only rel_L2 0.145 (TV) / 0.090–0.117 (Libri). Hidden-state error grows through layers (pre 0.044 → L0 0.113 → plateau 0.18–0.21 → late layers 0.22→0.36 → final 0.392); final `norm_out` rms is ~110× smaller than intermediate hidden states (0.077 vs 8.5), so relative error at the final output is inflated.
- **Quantization error is small and uniformly distributed across depth and DQL type** (activation SNR 22–41 dB; float-bypass of any one layer contributes final rel_L2 0.054–0.080; any one DQL type 0.067–0.104; mild hotspots = FFN activations, attention QKV, pre_encode, conv/activation, matching the lowest-SNR / highest channel-skew nodes). No single sensitive layer/type makes mixed-precision float or partial residual high-leverage.
- **Schemes tested (streaming U24, dynamic baseline: TV 3.66 / Monsoon6 6.38 / Libri90 2.629+3.130 / known7 13.48 % with known:1455 collapse):**
  - **MSE-optimal static DQL** (`calib_mse_tv`): TV 2.44 (−2 edits) but Monsoon6 7.45 (+1) — same single-token trade as wave-9 tvre → reject. Pooled TV+Libri (`calib_mse_tvlib`): TV 3.66, Monsoon6 6.38, Libri clean 2.629/1.046 (parity WER, better CER), other 3.460 (+2 edits); **rescues known:1455 collapse** (39→105 tok, 63.3→2.0 %, known7 2.25 % vs 13.48 %) but static calibration shifts collapses (wave-10 clip150 collapsed `test-clean_long:319`), so collapse identity is chaotic and long27 validation is mandatory. Activation SNR +1.8 dB (TV) / +1.7 dB (pooled) vs dynamic bounds.
  - **SmoothQuant-style per-channel smoothing** (`smoothauto:tv:0.5:20`, 215 DQLs + per-column weight requant, zero FLOPs): TV 3.66, Monsoon6 6.38 unchanged, **Libri90 2.980 / 3.624 (+4 / +3 edits worse)**, known7 identical (1455 still collapses) → reject. Root cause: migration inflates per-column weight rounding error more than it reduces activation span (proxy output rel_L2 vs int8 baseline rises 0.20 / 0.36 / 0.58 for α 0.5 / 0.75 / 1.0).
  - **Two-term int8 residual** (`resid:all`: hi+lo int8 activation compensation, all 270 units, ~220× lower activation-quant error in synthetic test, RTF 0.42–0.49 vs 0.19–0.24 = **2.2× slower**): TV 3.66, Monsoon6 7.45, known7 13.48 % **identical hyps to baseline incl. known:1455 collapse** (39 tok, 63.3 %); A16 known7 29.96 % (+44 edits, 4/7 utts degrade incl known:1533 collapse) → **better quantization does NOT rescue A16/A20 or collapses, and does not change TV**; reject for deployment.
  - **MSE-optimal static clipping precision limits (proxy only)**: head25 variant TV rel_L2 0.131 / Libri 0.080 (closest to dynamic); clip+DQL(mse_tvlib) 0.156 / 0.103; perchan+static 0.161 / 0.105.
- **Recommendation:** keep U24 dynamic DQL; use wave-10 mean-halo for collapse/lookahead; no training-free quantization scheme tested gives a robust WER gain. Full details/tables in §2–§6 and `schemes_tested.json`.

---

## 1. System under study

- Frozen Parakeet-TDT-0.6B-v2 int8 encoder, repo stateful graph `DEFAULT_GRAPH_OPTS = ("linpos_cache","linpos_pt","dw_exact","nomask","pre_nomask")`, U24 (Q=16 core, A=24 lookahead, L=128, W=128).
- Optimized graph: 5007 nodes; **222 `DynamicQuantizeLinear` (DQL)** nodes (223 in the unoptimized export minus `pos_enc/Slice`, replaced by the per-`T_total` int8 `linpos` prefix cache). They feed **270 quantized units**:
  - 193 `MatMulInteger` (FFN1/FFN2 linear1+linear2 = 96, QKV = 72 from 24 shared-norm DQLs, attention out-proj = 24, pre_encode out = 1),
  - 53 `ConvInteger` (pre_encode convs 5, pointwise conv1 24, pointwise conv2 24),
  - 24 depthwise `gopt/dw` units (exact-int float `Conv` on DQL-quantized `Pad` output).
- All weight tensors are **uint8 per-tensor with scalar zero-point and scalar scale** (`MatMulInteger` weights `[K,N]`; `ConvInteger` `[M,C/g,kh,kw]`; `dw` `[1024,1,9]` exact integer floats). Activations are **per-tensor dynamic uint8** per graph call: `s=(max(0,max x)−min(0,min x))/255`, `zp=round(−min(0,min x)/s)`, `y=clip(round(x/s)+zp,0,255)`, `x̂=(y−zp)·s`. In streaming every chunk call (window E=40 frames) computes its own scales; whole-file encode computes one scale over T frames.
- Parameter budget: ~552 MB uint8 weights total; **per layer 23 MB uint8 = 92 MB float32**; full 24-layer float32 dequantized graph would need **≈2.2 GB of weights alone** (plus serialized copy during build). On this 8 GB box (≈2.9–3.5 GB available to a locked process) a full fp32-dequant model is **not buildable without OOM**; the audit therefore uses (a) activation-level continuous-vs-quantized error from probes, (b) **per-layer / per-DQL-type float-bypass Jacobian attribution** (only the bypassed group's weights are float32: 92 MB/layer, 0.2–0.4 GB/type), (c) global float bypass on a *tiny synthetic* model to validate patch exactness. This is stated wherever "FP32 reference" is used.

---

## 2. Task 1 — Layerwise quantization error

### 2.1 Activation-level quantization error per DQL node (probe on TV + Monsoon0 + 3 Libri clips)

Method (`stage1_probe.py`, `analyze_probe.py`): probe graph = optimized graph + per-DQL input `Slice(step=8 along time)` (≈68 frames × 1024 ch for TV; 278k values for FFN activations with K=4096) + exact `ReduceMin/Max` outputs; run whole-file (TV 5.3 s, run under lock) and streaming U24 (TV 8.7 s, 34 chunks); 222 nodes. Quantization simulated exactly as ONNX uint8 `QuantizeLinear/DequantizeLinear` (round-half-even, saturate).

Results (TV samples, mean over 24 layers per DQL type):

| DQL type (input of) | n | dyn SNR dB (min) | MSE-opt clip SNR dB | step/std | best clip % values | SmoothQuant eff. gain a=0.75 dB (median / max) |
|---|---|---|---|---|---|---|
| norm_ff1 → FFN1 linear1 | 24 | 29.23 (24.92) | 30.63 | 0.128 | – | **13.60 / 20.88** |
| ff1 activation (QuickGelu) → FFN1 linear2 | 24 | **26.65 (22.57)** | 28.73 | 0.196 | – | 10.95 / 14.94 |
| norm_self_att → Q,K,V (shared) | 24 | 32.01 (26.97) | 34.00 | 0.090 | – | 8.59 / 12.53 |
| attn out Reshape_8 → linear_out | 24 | 32.39 (29.29) | 34.32 | 0.085 | – | 7.77 / 10.51 |
| conv/Transpose → pointwise_conv1 | 24 | 29.50 (24.51) | 31.39 | 0.123 | – | 10.18 / 15.21 |
| conv/depthwise Pad → dw conv | 24 | 33.33 (31.20) | 34.53 | 0.081 | – | 7.14 / 8.25 |
| conv/activation → pointwise_conv2 | 24 | 29.20 (22.36) | 31.67 | 0.131 | – | 8.83 / 14.90 |
| norm_ff2 → FFN2 linear1 | 24 | 31.65 (26.69) | 32.85 | 0.095 | – | 12.31 / 14.90 |
| ff2 activation → FFN2 linear2 | 24 | 27.35 (24.15) | 29.61 | 0.169 | – | 10.52 / 14.45 |
| pre_encode conv Mul_3/9/13/17/21 + Reshape | 6 | 24.7–40.5 (Mul_13 25.8, Mul_21 24.7, Reshape 32.5) | +1.4…+3.1 dB | 0.03–0.21 | – | n/a (not smoothed) |

- Activation quant SNR spans **22.4–40.5 dB**; the worst nodes are **FFN1 activations in layers 9–16** (dyn 22.4–24.1 dB), **conv/activation in layers 21/23**, **layer-1/6 `norm_ff1`**, **pre_encode Mul_13/Mul_21**.
- **MSE-optimal clipping** (grid over lower/upper percentiles + local span refine, zero included, minimises simulated MSE on TV samples) raises mean SNR **30.22 → 32.05 dB on TV** (+1.83 dB; "+1.72 dB" on TV+Libri pooled samples) and **29.86 → 31.26 dB on held-out clips** (`mse_tvlib`), clipping only **0.4–0.8 %** of values for most nodes (1.5–5.7 % on the heavy-tailed FFN/conv activations, where gains are +3…+6 dB e.g. L21 conv/act 22.36→28.39, L22 ff1a 24.84→29.86, L14 conv/act 24.66→29.25). It dominates raw min/max (dyn) and **percentile clipping is harmful** for MSE (p99.9 TV: 19.98 dB!) because outliers are *channel-structured*: clipping at a global percentile cuts entire high-magnitude channels/frames that carry large squared error.
- **Outlier-channel structure (SmoothQuant potential):** per-input-channel peak across time is highly skewed: `peak_max/median` = **28.8× (ff1a), 29.5× (ff2a), 14.6× (norm_ff1, max 53×), 9.0× (norm_ff2), 8.2× (conv/act), 5.7× (pw1), 4.5× (norm_self_att), 4.1× (attn out), 3.6× (dw)**. Per-channel scaling `x' = x/s` with `s_k=(peak_k/median)^alpha` shrinks the activation span by up to 15×; an isotropic-weight effective-gain proxy `span_ratio/sqrt(mean(s²))` gives **median 7–14 dB** for `alpha=0.75` across all 9 DQL types. Global percentiles fail because the outliers are *persistent channels*, which is exactly the SmoothQuant regime (migrate channel scale into weights, requantize weights per output channel).

**Per-node data:** `probe_analysis.json` (222 nodes: ranges, percentiles, dyn/MSE/p99.9 MSE & SNR, cross-clip eval for 7 candidate bounds), `probe_channel_stats.json`, `probe_type_summary.json`, `probe_raw/` (samples float16). Calibration JSONs generated from them: `calib_mse_tv.json`, `calib_mse_tvlib.json`, `calib_mse_tvmon.json`, `calib_*_head25/head125.json`, `calib_p999*.json` (in optimized-graph tensor names).

### 2.2 Chunked vs whole-run DQL range statistics (TV, 34 streaming chunks, E=40)

From exact per-chunk `ReduceMin/Max` of all 222 DQL inputs (`probe_raw/chunkminmax_tv.npz`, `chunk_stats.json`):

| DQL type | span CV across chunks (median / max) | median chunk step / whole step (min–max) | chunks with >1.5× span jump (median / max) |
|---|---|---|---|
| ff1 activation | 0.139 / 0.235 | 0.742 (0.614–0.876) | 0 / 3 |
| ff2 activation | 0.135 / 0.181 | 0.749 (0.641–0.887) | 0.5 / 4 |
| conv/activation (GLU) | **0.215 / 0.500** | **0.673 (0.309–1.000)** | **2.0 / 11** (max jump 2.79×) |
| attn out Reshape_8 | 0.130 / 0.360 | 0.810 (0.409–0.979) | 0 / 4 |
| conv/Transpose | 0.090 / 0.107 | 0.822 (0.742–0.894) | 0 / 0 |
| norm_self_att | 0.083 / 0.130 | 0.800 (0.738–0.908) | 0 / 0 |
| dw Pad | 0.062 / 0.115 | 0.862 (0.728–0.918) | 0 / 0 |
| norm_ff1 | 0.049 / 0.181 | 0.873 (0.634–0.944) | 0 / 2 |
| norm_ff2 | 0.047 / 0.070 | 0.889 (0.815–0.935) | 0 / 0 |

- Chunk DQL steps are **median 0.67–0.89× of the whole-file step** (finer), but vary across chunks by **CV 5–22 % (p90 18 %)**, and **conv/activation + FFN activations jump >1.5× in up to 11 of 34 chunks** (step ratio chunk/whole as low as 0.31 → a 3.2× step change for one chunk). The most jumpy nodes are `/layers.21/conv/activation` (CV 0.50, 4.65× span max/min), `/layers.22/conv/activation` (11 jumps), `/layers.4/conv/activation`, `/layers.1/self_attn/Reshape_8`, `/layers.14/conv/activation`.

### 2.3 Hidden-state divergence & error growth through 24 layers (`stage1_diag.py`, `diag_from_npz.py`)

Method: optimize graph + 25 extra outputs: `pre_encode` embedding (rms≈125 on TV) → layer 0..23 `norm_out` outputs (intermediate rms≈8.0–9.0; **final layer-23 `norm_out` output rms≈0.074–0.080 — final encoder outputs are ≈110× smaller than intermediate hidden states**, so relative error at the final output is correspondingly inflated; absolute frame rms error is also reported). Variants: **A** int8 dynamic DQL, **B** static clip150 DQL. Whole-file TV (T=543) + 3 Libri clips (T=44/24/29); streaming U24 on TV (34 chunks) + Libri test-clean:0 (3 chunks). Raw layer arrays saved in `diag_raw/*.npz`; metrics in `diag_analysis_offline.json`.

| comparison (TV) | hidden rel_L2 at pre / L0 / L2 / L6 / L12 / L18 / L22 / final (L23) | final cos | final max_abs | abs rms err |
|---|---|---|---|---|
| **A stream vs A whole** (chunk drift + geometry) | 0.044 / 0.113 / 0.143 / 0.182 / 0.186 / 0.181 / 0.311 / **0.392** | 0.9245 | 0.438 | 0.029 |
| **B static whole vs A whole** (DQL calibration change) | — | 0.9897 | 0.467 | 0.0107 (TV) ; Libri rel_L2 0.090–0.117 (cos 0.993–0.996) |
| **B stream vs A stream** (static vs dynamic *in streaming*) | — | 0.9674* | — | rel_L2 0.127 (TV), 0.260 (test-clean:0) |
| **B stream vs B whole** (pure streaming geometry, DQL fixed) | — | 0.921 | 0.536 | rel_L2 0.404 (TV), 0.469 (test-clean:0) |

(*cos 0.9674/rel 0.260 is test-clean:0 B_stream vs A_stream; TV B_stream vs A_stream rel_L2 = 0.127.)

- **Error growth through layers (A stream vs A whole, TV):** divergence starts at the subsampling/embedding edge (pre 0.044, L0 0.113), rises to a plateau ≈0.18–0.21 over layers 2–17 (residual stream + LayerNorm keep relative error bounded), then **accelerates in the last 5 layers** (L18 0.181 → L19 0.206 → L20 0.225 → L21 0.281 → L22 0.311 → L23 0.363 → final 0.392). The Libri test-clean:0 clip shows the same shape (L0 0.054 → plateau 0.10–0.13 → L18 0.190 → L22 0.349 → 0.396).
- **The streaming-vs-whole gap is dominated by streaming geometry, not by DQL:** even with a fixed static DQL lattice (B), stream-vs-whole output rel_L2 = 0.404 (cos 0.921) ≈ dynamic's 0.392 (cos 0.925). Static DQL removes only the chunk-dependent *scale jitter*; the remaining drift comes from conv right-edge zero padding (A=24 truncation), bounded left window L=128, discarded lookahead state and KV-slicing. This matches wave-10's feature-drift finding (dynamic vs whole cos 0.924, envelope 0.918–0.926). Changing calibration dynamic→static (B vs A) moves the whole-file output by rel_L2 ≈0.145 (TV) / 0.090–0.117 (Libri) — real but ~2.7× smaller than the streaming-geometry gap, and static-vs-dynamic in streaming is 0.127 (TV) / 0.260 (Libri clip).
- Per-channel weight requantization (variant C) hit a `MemoryError` after patching at the OOM-prone point of the box (270 units patched; no result). Its proxy screen is in §3 (`perchan+static:mse_tvlib`: TV rel_L2 0.161, Libri 0.105).

### 2.4 Per-layer and per-DQL-type float-bypass attribution (`stage1c_inject.py`, `inject_results.json`)

Method: start from int8 dynamic; convert **one layer's 9 DQL units (11 quantized ops incl. QKV×3 + dw)** or **all 24 layers of one DQL type** to float32 (dequantized weights + float activations), everything else stays int8; compare against int8 baseline on **TV first 160 frames (12.8 s)** and **Libri test-clean:0 (44 frames)**. `local` = hidden-state rel_L2 change at that layer's `norm_out` output (level k, rms≈8.5); `final` = output rel_L2/max_abs change (level 23, rms≈0.08); `amp` = final/local.

**Per DQL type (TV slice / Libri clip), bypass = remove type's activation + weight quant error:**

| type bypassed | units | final rel_L2 TV | final max_abs TV | max hidden rel_L2 TV | final rel_L2 Libri | local-to-final profile (hidden rel_L2 at L1,L6,L12,L18,L23) |
|---|---|---|---|---|---|---|
| pre_encode (all 6) | 6 | 0.087 | 0.098 | 0.080 | 0.240 | 0.056, 0.077, 0.063, 0.060, 0.087 |
| ff1 norm → linear1 | 24 | 0.067 | 0.052 | 0.067 | 0.226 | 0.013, 0.067, 0.059, 0.051, 0.067 |
| **ff1 activation → linear2** | 24 | **0.104** | 0.290 | 0.100 | 0.071 | 0.008, 0.061, 0.068, 0.064, 0.104 |
| attn norm → Q,K,V | 72 | **0.090** | 0.251 | 0.084 | 0.083 | 0.007, 0.059, 0.075, 0.062, 0.090 |
| attn out → linear_out | 24 | 0.075 | 0.077 | 0.066 | 0.061 | 0.007, 0.058, 0.062, 0.054, 0.075 |
| pw1 (conv/Transpose) | 24 | 0.071 | 0.066 | 0.074 | 0.067 | 0.012, 0.059, 0.074, 0.061, 0.071 |
| depthwise (dw) | 24 | 0.075 | 0.061 | 0.068 | 0.074 | 0.007, 0.059, 0.058, 0.054, 0.075 |
| pw2 (conv/activation) | 24 | 0.072 | 0.077 | 0.064 | 0.121 | 0.005, 0.058, 0.063, 0.054, 0.072 |
| ff2 norm → linear1 | 24 | 0.073 | 0.091 | 0.090 | 0.215 | 0.008, 0.057, 0.088, 0.069, 0.073 |
| ff2 activation → linear2 | 24 | 0.079 | 0.071 | 0.084 | 0.066 | 0.002, 0.062, 0.083, 0.067, 0.079 |

**Per layer (bypass all 9 DQLs of layer k), TV slice:** local hidden rel_L2 = 0.015 (L0), 0.020–0.042 (L1–L8), 0.022–0.027 (L9–L23); final output rel_L2 is remarkably uniform at **0.054–0.080 for every layer L0–L23** (amplification `final/local` 1.0–2.8 for L1–L23, 4.9 for L0); with Libri test-clean:0 mostly 0.058–0.078 (exceptions L0 0.231, L2 0.133 driven by last-3-layer amplification on that short clip). Full 24-layer table in `layer_sensitivity_table.json` / `tables.md`.

**Interpretation (which layers/nodes contribute most):**
- Every layer and every DQL type contributes a **similar** output divergence (type-wise 0.067–0.104 TV; layer-wise 0.054–0.080 TV before late-layer amplification). Quantization error is **distributed almost uniformly across depth and type**, not concentrated in a few sensitive layers. The mild hotspots are **FFN activations (ff1a/ff2a), attention QKV (attn), pre_encode, and conv/activation** — the same nodes with the lowest activation SNR (22–27 dB) and largest outlier-channel skew (§2.1).
- Because contributions are uniform, keeping 2–3 types or a few layers in float only removes a small fraction of the total squared error (e.g., top-3 types ff1a+attn+pre: √(0.104²+0.090²+0.087²)=0.162 out of total ≈√(Σ types²)≈0.26 → ~38 % of type-sum error, i.e. ~10–15 % of total output error after accounting for correlated residuals) while costing 2–3× the FLOPs of those units. **No small mixed-precision float patch is a high-leverage accuracy fix**; the 2×-cost two-term int8 residual on all units (§3, §4) removes activation noise almost completely and is the clean upper-bound experiment.
- On the short Libri clip the last layers (L20–L23) amplify hidden divergence ~2–5× in relative terms (hidden rms drops 110× at the final `norm_out`), so small hidden differences become relatively large final-output perturbations; this matches the late-layer acceleration seen in streaming drift (§2.3).

---

## 3. Task 2 — Quantization improvement schemes: results

All schemes implemented as in-memory graph patches (validated on synthetic models: float bypass exact 1.4e-6, per-column requant exact to formula, residual int8 error 5.8e-3→2.6e-5 rel. vs float reference, SmoothQuant exact to per-column requant analytic). `q_patch.py` / `scheme_lib.py` / `stage2_screen.py` / `stage3_wer.py`. **Whole-file proxy** = single-shot encode TV + 3 short Libri clips compared to dynamic-int8 whole-file frames; **WER** = repo `StatefulParakeetSession`, streaming U24 (Q=16, A=24, L=128, W=128, utterance pop-norm, greedy TDT, threads=2). Consolidated table: `schemes_tested.json`; raw WER analyses: `wer_analysis_all.json`, `screen_results.json`.

### 3.1 Streaming WER / collapses

| scheme | TV WER/CER | Monsoon6 | Libri90 clean / other | known7 (A24) | A16/A20 | collapses | enc RTF (stream) | verdict |
|---|---|---|---|---|---|---|---|---|
| dynamic U24 (baseline, wave-9/10) | 3.66/1.00 | 6.38/2.43 | 2.629/1.095 / 3.130/1.082 | 13.48 % (36 ed; 1455 63.3 %, 39 tok) | A16 zero-pad 8/27 coll; A20 1/27 | 1455 (+1790 long27) | 0.16–0.20 | reference |
| static clip150 (wave-9/10 control) | 2.44/0.88 | 6.38/2.43 | 2.717/1.129 / 3.295/1.181 | — | — | 319 collapses (long27) | ~same | rejected earlier |
| envelope env_c150_m25 (wave-10) | 2.44/0.88 | 6.38/2.43 | 2.892 / 3.295 (+3/+1 ed) | — | — | 0 new on long27 | ~same | not accuracy fix |
| **static:mse_tv** | **2.44/0.88** (−2 ed) | **7.45/3.04** (+1 ed "expedient") | not run | not run | not run | none TV/Mon | 0.22–0.28 | reject (single-token trade, Monsoon regress) |
| **static:mse_tvlib** | 3.66/1.00 (=dyn) | 6.38/2.43 (=dyn) | **2.629/1.046** (30 ed, =) / **3.460/1.181** (21 ed, **+2**) | **2.25 %** (6 ed, **−30**; **rescues 1455**: 105 tok 2.0 %; others identical) | not run | none Libri90/known7; rescues 1455 (static collapse-roulette risk) | 0.19–0.23 | neutral TV/Mon; −2 Libri-other ed; rescues 1455; not robust without long27 |
| **smoothauto:tv:0.5:20** | 3.66/1.00 (=dyn) | 6.38/2.43 (=dyn) | **2.980/1.328** (34 ed, **+4**, 4 worse/1 better) / **3.624/1.214** (**+3**, 2 worse) | 13.48 % identical hyps (1455 63.3 % 38 tok) | not run | 1455 unchanged | 0.19–0.25 | **reject** (Libri90 +7 ed; weight rounding damage) |
| **resid:all** (2-term int8) | 3.66/1.00 (=dyn) | 7.45/3.04 (+1 ed) | not run | 13.483 % (**identical hyps**, 1455 39 tok 63.3 %) | **A16 known7: 29.96 % (+44 ed, 4/7 worse; 1533 91.7 % collapse, 1701 66.7, 1029 50, 567 29.4; 1455 20.4)**; A20 aborted (ORT bad_alloc) | 1455 unchanged; A16 1533 + 3 partial | **0.42–0.49 (2.2×)** | **reject** (0 gain, 2.2× cost); proves collapses/gap not activation-quant driven |

Notes: TV/Monsoon6 single word = 0.61 / 1.06 pp; Libri90 other +2 edits on static:mse_tvlib include formatting (`I am`→`I'm`) and 1 word on known:1455; smoothauto Libri90 diffs: 8 clean utts (4 worse, 1 better) +2 other, net +7 edits. known7 = 7 failure-enriched long clips (`known:258,567,1008,1029,1455,1533,1701`, 267 words, 104 s); wave-10 zero-pad A16 total 8/27 long collapses, A20 1/27 (1455). A20 resid:all eval hit a transient ORT `bad allocation` at 14:38 (box memory pressure from concurrent agent), not rerun; A24 identical-to-baseline + A16 result already show no rescue.

### 3.2 Whole-file proxy screening (TV + 3 short Libri clips, rel_L2 vs int8 dynamic whole-file baseline)

| scheme | TV rel_L2 / cos | TV whole-file edits ref (base=2) | Libri mean rel_L2 | Libri edits (base 0) | notes |
|---|---|---|---|---|---|
| static:clip150_ref | 0.1445 / 0.9897 | 1 | 0.1058 | 0 | calibration-change reference |
| static:mse_tv | 0.1412 / 0.9900 | 1 | 0.0960 | 0 | |
| static:mse_tvlib | 0.1474 / 0.9891 | 1 | 0.0993 | 0 | |
| static:mse_tvlib_head25 | **0.1306 / 0.9914** | 1 | **0.0795** | 0 | closest to dynamic baseline |
| static:mse_tvmon | 0.2016 / 0.9796 | 1 | 0.1422 | 0 | widest bounds |
| clipdql:mse_tvlib | 0.1557 / 0.9878 | 1 | 0.1030 | 0 | Clip+DQL |
| perchan+static:mse_tvlib | 0.1608 / 0.9870 | 1 | 0.1053 | 0 | +weight per-column requant |
| smoothauto:tv:0.5:20 | 0.2538 / 0.9676 | **0** | 0.1879 | 0 | divergence grows with α |
| smoothauto:tv:0.75:20 | 0.3828 / 0.9249 | 4 | 0.3020 | 0 | |
| smooth:tv_a05 | 0.2016 / 0.9796 | 1 | 0.1065 | 0 | activation-peak scales only |
| smooth:tv_a075 | 0.3636 / 0.9322 | 3 | 0.2617 | 0 | |
| smooth:tv_a10 | 0.5778 / 0.8197 | **11** | 0.5412 | 1 | |
| resid:ff1a,ff2a | 0.1504 / 0.9886 | 1 | 0.0824 | 0 | +48 MatMuls (~+17 % FFN matmul) |
| float:pre | 0.1005 / 0.9950 | 1 | 0.1353 | 0 | pre_encode float32 |
| float:ff1a,ff2a | — | — | — | — | MemoryError during screen (not rerun; inject attribution covers it) |

### 3.3 Why SmoothQuant smoothing failed here (weight-side math)

With per-tensor uint8 weights as baseline, migrating activation channel scale `s_k` into weights (`W' = W·diag(s)`) and requantizing each output column `n` with `scale_n = max_k |W_kn s_k|/127` gives weight rounding error in W' space `δW' ~ scale_n/√12`; in original space/output this contributes `δW'·x'_k` with `x'=x/s`. Although the activation span shrinks (estimated 6–14 dB effective gain), `scale_n` inflates by the smoothing range (median s range 9–27× for α=0.5–0.75, capped at 20; s range up to 400×), so weight rounding error in output space grows more than activation error shrinks: measured whole-file divergence vs int8 baseline grows monotonically 0.20→0.36→0.58 with α 0.5→0.75→1.0 and TV whole-file edits 1→3→11. Weight-aware s (`peak_x^α / peak_W^(1-α)`) still suffered (0.25 at α=0.5). Fix would need two-term (hi+lo) weight quantization or an error-objective-aware s with tight cap, at 2× weight matmul cost — not attractive given residual-int8 result (zero WER gain).

### 3.4 Speed / memory summary

- Static/clipDQL/perchan/smooth schemes: **zero extra matmul FLOPs** (static removes 222 per-call min/max; smooth adds 1 broadcast Mul per DQL ~1 ms/chunk; perchan uses vector scale in existing Mul). Streaming enc RTF measured 0.19–0.25 (contention noise; baseline 0.16–0.20 quiet) — no resolvable speed change. Session build 12–25 s (model load/patch/ORT session) under contention; RSS 1.6–2.4 GB (probe graph with 740 outputs peaked 3.56 GB).
- resid:all: +270 quantized ops ≈ 2× matmul/conv FLOPs → streaming enc RTF 0.42–0.49 (**2.2–2.5× slower**); graph +~1300 nodes; weights unchanged (552 MB uint8); float bypass per layer = 92 MB float32 weights (full fp32 graph 2.2 GB infeasible on 8 GB RAM; serialization copy would peak >4 GB).
- Calibration files (`calib_mse_*.json`, 223 params each) are ~90 KB; smooth scale/peaks JSONs 5–8 MB each; all schemes preserve the 101-input / 74-output interface and model weight footprint (~587 MB serialized) except float/resid variants.

---

## 4. Task 3 — Why int8 DQL chunk drift is non-monotone/chaotic; error compensation math

### 4.1 Quantization-error model
For DQL node n in call c, with `s_{n,c}=(hi_{n,c}-lo_{n,c})/255` and `z_{n,c}=round(-lo_{n,c}/s)`:
`Q(x) = s·(clip(rint(x/s)+z,0,255)-z)`, `e = Q(x)-x`.
- For |x| inside the supported interval and rounding to nearest: `e` is a deterministic sawtooth in `[-s/2, s/2]` with `E[e]≈0`, `Var(e)≈s²/12` (plus rare large error when clipping).
- Therefore **node SNR ≈ 10 log10(12·(rms(x)/s)²) = 10 log10(12·255² (rms/span)²)**, i.e. controlled only by **span/rms** (crest factor). Measured dynamic SNRs 22–40 dB correspond to `span/rms` 8–160×; channel outliers inflate the span by 3–50× and cost 10–30 dB.
- Total output perturbation to first order: `Δy = Σ_l J_l E_l`, where `E_l` stacks quantization errors of layer l's DQL inputs and `J_l` is the downstream Jacobian (residual stream + LayerNorm + attention softmax + conv). Because DQL error is (nearly) zero-mean and roughly white, the output error is a sum of many weakly correlated contributions.

### 4.2 Why chunk drift is non-monotone / chaotic
1. **Discontinuous re-latticing:** a DQL step is a function of the *chunk extrema*. For heavy-tailed channel-outlier nodes (conv/activation, FFN activations, norm_ff1) the chunk min/max can change by 1.5–4.6× between adjacent chunks when one outlier frame enters/leaves the 40-frame window (measured above: up to 11 jumps >1.5× per clip). Every activation in that chunk then lands on a different quantization lattice (`e` changes by a different sawtooth phase over the whole tensor) — the perturbation is not a small continuous function of the input, it is a step change.
2. **Feedback through state & range estimation:** streaming carries float32 conv-state and KV cache produced by earlier (differently quantized) chunks, and each new chunk's DQL ranges are computed from activations that already contain upstream quantization perturbations. The map `chunk output → next chunk DQL scales → next chunk output` is nonlinear with memory: two chunks with nearly identical input ranges can diverge when one outlier flips a range.
3. **Decoder argmax / TDT quantization:** the WER effect is dominated by greedy token decisions at frame boundaries (`▁T`/`V`, `Media Tech`/`MediaTech`, "to" dropped). A continuous output perturbation of relative L2 ~1e-2 (output errors below) only changes WER when a logit margin crosses zero at some frame; token flips are therefore discrete and **non-monotone in the perturbation size** (TV: A=24 3.66 % → A=28 1.22 % → A=32 3.66 %; 1 word = 0.61 pp on TV; Monsoon6 1 word = 1.06 pp; static TV 2.44 % / Monsoon 7.45 % vs clip150 2.44/6.38 vs dynamic 3.66/6.38 — wave-9/10 results reproduced here).
4. **Normalization coupling:** LayerNorm renormalises per frame, so a common scale error is removed but channel-wise errors are amplified relative to per-frame std; attention softmax exponentiates QK^T perturbations; these amplify certain directions non-uniformly, making error growth layer-dependent rather than monotone.

### 4.3 Error-compensation / mitigation math (training-free)
| Mechanism | Math | Cost | Expected gain | Verdict |
|---|---|---|---|---|
| **Two-term int8 residual ("int16 via 2×int8")** | `x = x̂1 + r`, `r = x − Q1(x)`; `Q2(r)` with DQL on r (step ≈ s1/255); `Wx ≈ W q1 s1 + W q2 s2`. Effective activation error `≤ s1/(2·255)` (≈16-bit); Kahan-style residual feedback inside each activation. Validated on synthetic graph: activation-quant-induced rel error 5.8e-3 → 2.6e-5 (~220×). | +1 MatMulInteger/ConvInteger per patched unit (2× int8 compute on those units only); no extra memory beyond q2 path; exact-int ORT ops | Removes ~99 % of activation quant error on patched DQLs; only worth it on the most sensitive nodes/types | **Tested `resid:all`: reject** — 2.2× slower (RTF 0.42–0.49), TV 3.66 unchanged, known7 identical to baseline incl. 1455 collapse, A16 29.96 % (+44 edits). Activation-quant error is not the failure driver |
| **SmoothQuant-style per-input-channel scaling** | `x' = x/s` (Mul before DQL), `W' = W·diag(s)` fold, requantize W' per output channel (symmetric uint8, zp=128, scale vector). Choose `s_k = peak(x_k)^α / peak_n|W_kn|^(1-α)` (weight-aware) or `(peak_k/g)^α`; equivalent function in reals; equalizes channel peaks so per-tensor span drops 3–15× and chunk range becomes less outlier-driven. | 1 broadcast Mul per DQL (≈1–2 ms/chunk total), weights same size, no extra ops; **zero extra matmul FLOPs** | Activation SNR +6–14 dB estimated from TV samples; chunk-range CV should drop; weight-side penalty bounded by per-column requant | **Tested `smoothauto:tv:0.5:20`: reject** — TV 3.66/Mon 6.38 unchanged, Libri90 +4/+3 edits worse; per-column weight rounding error inflates more than activation error shrinks (proxy rel_L2 0.25/0.38/0.58 for α 0.5/0.75/1.0) |
| **MSE-optimal static clipping per node** | Freeze `s,z` per node at bounds minimising `E[(x−Q(x))²]` on calibration samples (grid + refine; zero included). Removes chunk dependence **exactly** (lattice fixed; wave-9 layer-0 chunked == prefix bit-exact). | 0 runtime cost (DQL → QuantizeLinear with constants, removes per-call min/max) | +1.8 dB activation SNR (TV) / +1.7 dB pooled; risk: cross-domain clipping (wave-9 static TV clip150 cost +0.09/+0.17 pp WER on Libri90, Monsoon 6.38 with clip150); MSE bounds are wider than clip150 on outlier nodes and narrower on heavy bulk | **Tested `static:mse_tv` and `static:mse_tvlib`: not an accuracy fix** — mse_tv: TV 2.44 but Monsoon 7.45; mse_tvlib: TV 3.66/Mon 6.38/Libri clean 2.629 (+CER better) / other 3.460 (+2 edits) and rescues known:1455 collapse; static collapse roulette (clip150 collapsed 319) requires full long27 validation |
| **Clip + dynamic DQL** (`Clip(x, lo, hi)` before DQL) | caps outliers per chunk, keeps chunk adaptivity inside bounds | 1 Clip per DQL (≈0.5 ms/chunk) | stops 49× outlier blowups (wave-9 Clip+DQL TV-bounds: TV 2.44/6.38); MSE bounds better chosen | **Proxy only** `clipdql:mse_tvlib`: TV rel_L2 0.156, Libri 0.103, whole edits 1/2; not WER-tested |
| **Per-channel weight requantization** | dequantize uint8 weight, per-output-column symmetric quant (`s_c=max|W_col|/127`, zp=128); removes per-tensor weight noise (time-invariant) | 0 runtime cost (scale vector in existing Mul) | Reduces int8-vs-float weight error; weight noise is static so expected WER ~0 | **Proxy only** `perchan+static:mse_tvlib`: TV 0.161/Libri 0.105; zero FLOPs; weight noise not the limiting factor (see SmoothQuant weight-error analysis) |
| **Float bypass of sensitive DQLs/layers** | replace selected `MatMulInteger/ConvInteger` (+DQL) by float32 MatMul/Conv with dequantized weights | float32 weights: 92 MB/layer; float MatMul ~2× slower (docs: fp32 FFN 0.4–0.55×) | Diagnostic upper bound; feasible only for cheap units (dw, pre_encode) or ≤1–2 layers | **Diagnostic only** — inject attribution shows every layer/type contributes uniformly (0.054–0.104 final rel_L2); float:pre proxy 0.1005/0.1353; full fp32 infeasible (2.2 GB weights); no high-leverage small patch |
| **Temporal DQL scale envelope / hysteresis** (wave-10 P1) | per-utterance monotone running range envelope; smooths scales across chunks | ~0 | wave-10 results: TV 1.83–3.66, Monsoon 6.38–7.45, Libri 2.63–2.89 / 3.29 — same single-token noise band as static, no robust gain | negative/neutral (already measured wave10_dql) |
| **Kahan-style cross-chunk residual sums** | state carried across chunks (conv_state, KV) is float32, not a long int-sum; errors do not accumulate as a scalar sum that Kahan could cancel; each chunk recomputes fresh. Only per-activation residual (row above) is meaningful | – | bounded by activation quant noise (~30 dB) | not applicable as global accumulator |

---

## 5. Literature (compact)

See `lit_refs.json` for full list. Key anchors:
- **SmoothQuant** (Xiao et al., ICML 2023, arXiv:2211.10438): training-free per-channel smoothing `s = max|X|^α / max|W|^(1-α)`, migrating activation outlier difficulty to weights for W8A8 — adapted here to Conformer DQL inputs with per-output-channel symmetric weight requantization.
- **LLM.int8()** (Dettmers et al., NeurIPS 2022, arXiv:2208.07339): outlier feature channels dominate int8 range; mixed-precision decomposition for outlier dimensions — our channel-outlier statistics (peak/median 4–53×) and optional float / residual-int8 bypass are the 0.6B analogue.
- **AWQ** (Lin et al., MLSys 2024, arXiv:2306.00978): activation-aware per-channel weight scaling to protect salient channels.
- **GPTQ** (Frantar et al., ICLR 2023, arXiv:2210.17323): layer-wise error-compensating weight rounding (Hessian); weight noise is time-invariant and secondary to activation DQL noise here (not applied).
- **StableQuant** (Hong et al., 2025, arXiv:2504.14915): layer-adaptive PTQ calibration for speech foundation models (≈0.3 % WER delta at 8-bit) — our per-node MSE-optimal clipping bounds are the training-free calibration counterpart; **Activation Outliers in Transformer Quantization** (arXiv:2603.04308) and **Outlier Reduction with Gated Attention** (Wagner et al., Interspeech 2024) report the same channel-persistent outlier behaviour in Conformer/Transformer activations.
- **Diagnostic-Driven Layer-Wise Compensation for PTQ of Encoder-Decoder ASR** (arXiv:2601.02455, 2026): layer-wise diagnosis/compensation, analogous to our per-layer / per-type float-bypass attribution and residual-int8 compensation.
- **Pushing the Limits of On-Device Streaming ASR** (arXiv:2604.14493, 2026): mixed-precision/k-quant and importance-weighted quantization for streaming encoders — matches our mixed-precision recommendation direction.

---

## 6. Recommendations

1. **Keep U24 dynamic DQL as committed.** No training-free quantization change tested here (MSE-optimal static clipping, clip+DQL, SmoothQuant-style channel smoothing, per-channel weight requantization, two-term int8 residual activations, float pre_encode) gives a robust accuracy gain across TV / Monsoon6 / Libri90 / known7. Changes are either neutral or cost single-token edits, and TV/Monsoon differences are 1-word noise (TV 1 word = 0.61 pp, Monsoon6 1 word = 1.06 pp; TV U24 3.66 % = 6 edits of which 4 are spacing/tokenisation, glued CER 0.63 % vs whole 1.26 %).
2. **Do not spend on mixed precision/int16 emulation for accuracy.** Quantization error is uniformly distributed (every layer 0.054–0.080 and every DQL type 0.067–0.104 final rel_L2 on TV slice) and small (~30 dB activation SNR). Near-lossless activation quant (`resid:all`, 2.2× slower) leaves TV 3.66 %, Monsoon 6.38–7.45 %, known:1455 collapse unchanged, and A16 still collapses (29.96 % known7, 4/7 utts degraded). The streaming-vs-whole gap is dominated by streaming geometry (fixed-lattice static stream-vs-whole rel_L2 0.404, cos 0.921).
3. **For collapse robustness and lookahead reduction, use the wave-10 mean-extrapolated conv right halo, not quantization.** Wave-10 halo gives 0/27 collapses at U24 & A20 (and 2.26–2.52 % raw long27 WER); quantization improvements do not rescue known:1455 or A16. If a calibrated-static DQL build is ever desired for zero runtime cost or long-clip insurance, use per-node **MSE-optimal bounds pooled over clean+varied speech** (`calib_mse_tvlib.json` / headroom `calib_mse_tvlib_head25.json`), never raw TV-only ranges, and validate on full long27 + Libri90 + Monsoon6 because collapse identity is chaotic (mse_tvlib rescued 1455, yet wave-10 static clip150 collapsed test-clean_long:319; envelope `env_c150_m25` avoided 319 but cost +3 Libri90 clean edits).
4. **SmoothQuant-style smoothing would need weight-error compensation** (two-term hi+lo weights, or a tight weight-error-aware objective) since per-column weight rounding inflation cancels the activation-span gain in this per-tensor-weight model; at 2× matmul cost it is not competitive given result (2).
5. **Measurement hygiene:** intermediate hidden states have rms ≈8.5 while final `norm_out` output rms ≈0.077 (110× smaller) — report absolute frame rms + glued CER + token edit lists, not only final relative error; single-clip TV/Monsoon deltas are tokenisation noise; any future quantization work should shortlist via activation SNR/chunk-range stability and then WER on held-out Libri90/long27.
6. **Calibration/policy artifacts delivered** if wanted for future builds: `calib_mse_tvlib.json`, `calib_mse_tvlib_head25.json`, `calib_mse_tv.json`, `calib_p999*.json` (DQL-name → scale/zp/bounds, 223 nodes), `q_patch.py` patches (float bypass, per-channel weights, two-term residual, SmoothQuant auto/fixed, probe outputs) and `q_run.py` runners.

---

## 7. Caveats & artifacts

- Probes sample 1-in-8 frames (68 frames TV, 16–68 frames per Libri clip, 18 frames Monsoon0); MSE-optimal bounds are estimated on those samples (16k subsample grid + exact full-v evaluation), not exhaustive histograms. The 3 Libri clips are short (1.9–3.5 s; 24–44 encoder frames) and Monsoon0 is 1.5 s; calibration diversity is limited — WER evaluation uses full Libri90 / Monsoon6 / long27.
- Full fp32-dequant reference graph is infeasible on 8 GB RAM (2.2 GB float weights + serialization copy); "vs FP32" claims at output level are replaced by float-bypass attribution + activation-level SNR. Output-level floor effect of activation quant alone is bounded by the sum of per-layer bypass responses.
- The heavy-eval lock was heavily contended during this wave (other wave-10/11 agents); some ORT runs were split into chained steps under one lock hold, and all timings are 2-thread under lock (no other heavy ORT session, but host background load may vary).
- **Artifacts (all in `%LOCALAPPDATA%\Temp\opencode\wave11_quant\`)**: `REPORT.md`; **consolidated JSON** `schemes_tested.json` (schemes | TV | Monsoon6 | Libri60+30 | A16/A20 | collapses | speed/mem | verdict); **tables** `layer_sensitivity_table.json`, `type_sensitivity_table.json`, `node_sensitivity_table.json`, `schemes_table.json`, `tables.md`, `wer_analysis_all.json`; probe stats `probe_analysis.json`, `probe_channel_stats.json`, `probe_type_summary.json`, `chunk_stats.json` (raw samples `probe_raw/` 63 MB kept for calibration reproduction); diag `diag_analysis_offline.json` (raw layer npz in `diag_raw/` deleted after analysis to keep temp ≈103 MB); attribution `inject_results.json`; screens `screen_results.json`, `screen_base_frames.npz`; WER JSONs `wer_*.json` (+ logs); calibs `calib_*.json`, `smooth_*.json`; code `q_patch.py`, `q_run.py`, `scheme_lib.py`, `stage1_probe.py`, `analyze_probe.py`, `make_smooth_scales.py`, `fast_calib.py`, `stage1_diag.py`, `diag_from_npz.py`, `stage1c_inject.py`, `stage2_screen.py`, `stage3_wer.py`, `probe_collect.py`, `master.py`, `post_master.py`, `mk_tables.py`, `analyze_wer.py`, `test_patch_tiny.py`, `test_dw_tiny.py`, `lit_refs.json`.
- **Incidents/caveats from execution:** (a) stage1_diag C (per-chain perchan) hit `ArrayMemoryError` at the OOM-prone point after patching; its WER/proxy substitute is perchan+static (screen_c, works after fixing 2D-conv weight-scale shape for pre_encode); (b) wer_smoothauto05 first attempt hit `ArrayMemoryError` in libri90 under memory pressure; rerun with arena=0, pin=0, iobind=0 succeeded (`wer_smoothauto05_libri_known.json`); (c) resid:all A20 known7 aborted with ORT `bad allocation` (Transpose) under concurrent memory pressure, not rerun — A24/A16 already establish no collapse rescue; (d) screen float:ff1a,ff2a hit MemoryError; inject type bypass covers it; (e) residual-int8 / perchan / smooth graph patches validated on synthetic models (`test_patch_tiny.py`, `test_dw_tiny.py`); full model runs of all evaluated schemes succeeded; (f) A16 known7 "collapse" flags use heuristic tokens≤25 % ref words (known:1533 flagged); residual partial collapses (1701/1029/567) are token/WER degradation not flagged as full collapse; (g) all timings 2 threads under lock with host memory contention (RTF varies 10–30 %).
