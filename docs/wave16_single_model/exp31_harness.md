# Exp 3.1 (M3) — Zero-Backprop Sequential Causal-CORP Harness

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23
Status: **implementation + pure tests complete; calibration/eval ORT NOT run**.

Constraints honored:
- No ORT session/model inference; no `heavy_eval.lock` acquisition; no pip install; no git commit/push.
- No existing tracked file edited (`experiments/exp11_sliding_prefix_la.py`, `exp12_minphase_dwconv.py`, `exp13_mtkv_opt.py` untouched).
- ORT is imported only lazily inside `HeavyLock` in the later `calibrate` / `eval` commands.

## Files created

| File | Purpose |
|---|---|
| `experiments/exp31_causal_corp.py` | Streaming float64 Gram/DWConv accumulators, damped ridge-toward-Identity + Orthogonal Procrustes solvers, fold rules, ONNX tap/patch helpers, sequential exposure-matched L0->L23 calibration driver, held-out lambda sweep, HeavyLock-guarded eval driver, ablation/PASS/KILL schema, checkpoint/resume. |
| `tests/test_exp31_causal_corp.py` | 31 pure unit tests (no ORT/model inference). |
| `%LOCALAPPDATA%\Temp\opencode\wave16\exp31_harness.md` | This report. |

## Implementation summary

### 1. Streaming Gram accumulator (`StreamingGramAccumulator`)
- Float64 `G_xx [d,d]`, `G_xy [d,out]`, optional `G_yy [out,out]`, and `sum_x/sum_y` sufficient statistics for `mu_x/mu_y`.
- `update(x, y)` takes one clip `[T,d]/[T,out]` and retains nothing from it; memory is constant in clip count (tested).
- `merge`, `copy`, `to_state/from_state`, `reset`.
- `StreamingPairedStats` and `LayerCosineRecorder` record per-layer `cos(H_caus, H_off)`, cosine distance, exposure-matched MSE and relative MSE clip-wise without storing activations.
- `gram_mse(Gxx, Gxy, Gyy, N, M)` computes exact dev MSE from Gram statistics; optional centered mode uses `b = mu_y - mu_x @ M`.

### 2. Per-channel causal DWConv ridge
- `PerChannelRidgeAccumulator` accumulates per-channel `9x9` Gram `G_c`, RHS `b_c`, `G_yy[c]` clip-wise (channel-blocked; feature window resets zero history at each clip start, matching zero initial causal `conv_state`).
- Feature order is chronological offsets `-8..0`, which is exactly ONNX weight index order (`index j -> offset j-8`).
- `dwconv_ridge_fit` compares initialization arms on dev:
  - `orig_trunc`: centered source `h[-4..+4]` truncated to causal offsets `-4..0` (ONNX indices `4..8`; equals exp12 `arm_a` storage).
  - `minphase`: `exp12.to_min_phase_fir(h)` real-cepstrum lifter, reversed to chronological; equals exp12 `arm_c` storage.
  - Records dev init MSE for both arms, selects lower dev arm, then solves per-channel ridge on train clips: `lam_c = lam_rel * trace(G_c)/9`, sweeps `DWCONV_LAM_REL_GRID = (1e-6,1e-4,1e-2,1e-1)` on dev. Optional `--dwconv-prior-mode selected_init` damps toward the selected init; default is the plan's unconstrained per-channel normal equation.

### 3. Linear solvers and fold rules
- `damped_ridge_identity`: `M = (G_xx + lam I)^-1 (G_xy + lam I)`; `lam = lam_rel * trace(G_xx)/d`; relative grid `(1e-2, 1e-1, 1.0, 10.0)`.
- `orthogonal_procrustes`: `Q = U V^T` from `svd(G_xy)`.
- `sweep_fold_candidates`: evaluates Identity (guard), ridge grid, and Procrustes on **dev calibration clips only**; selects lowest dev Gram MSE; returns candidate tables plus `ridge_best` and `procrustes` matrices for ablation arms.
- **W_o fold (post-matmul):** `W_o' = W_o @ M`. Because folding is `X @ (W_o @ M)`, the solved target is the **post-W_o** attention output (`attn_post_wo`), i.e. `(A_caus @ W_o) @ M ~ (A_off @ W_o)`; using pre-W_o would require left-multiplying `M @ W_o`.
- **FFN2.linear2 fold:** `W2' = W2 @ M`; `b2' = b2 @ M + (mu_y - mu_x @ M)` with `mu_x = mean(causal linear2 output)`, `mu_y = mean(offline linear2 output)`, both `[1024]`. Target is the pre-residual-scale linear2 output; the graph's unchanged `0.5` `Mul_1` is applied afterward.
- Graph has bias-free `linear_out` and `linear2` (`MatMulInteger`). W_o folding is linear only (optional explicit bias only if means are supplied). FFN2 bias insertion adds an `Add` node after `linear2/MatMul_quant_output_scale_mul` (tensor `/layers.l/feed_forward2/linear2/MatMul_output_0`), before `/layers.l/Mul_1`, with bias shape `[1,1,1024]`.
- Linear weights are per-tensor `uint8` `MatMulInteger`. Folds replace the weight initializer and its scale/zero-point initializers with a recomputed per-tensor `uint8` quantization; `quantization_relative_error` is recorded per layer. (Precision risk is a real later-run diagnostic, not measured here.)
- DWConv folds use the `dw_exact` float path: `gopt/dw/<l>/w_adj = kernel / weight_scale` (`[1024,1,9]` float32), with exp12 causal geometry (`conv_state` width 8, zero Pad, `convsub/state_slice_k` end `16+8`).

### 4. Sequential exposure-matched driver (`run_calibrate`)
For each lookahead `R` separately (mask `q-128 <= k <= q+R`, `Q=16`, `core_q=16`, causal DWConv geometry all layers):
- Start from base causal model where all layers use `--dwconv-init-arm` (default `minphase`); checkpoint resume replays already-saved layers 0..l-1 folds first.
- For layer `l = 0..23`:
  - **Pass A:** clip-wise paired causal/offline pass (same `norm_R` mel) accumulates DWConv train/dev per-channel Grams (`dwconv_in` causal vs `dwconv_out` offline), W_o train/dev Grams (`attn_post_wo` causal vs offline), and baseline layer-output cosine/MSE on dev.
  - Fit DWConv ridge + compare `orig_trunc` vs `minphase` on dev; sweep W_o ridge/Procrustes/Identity on dev; apply DWConv kernel + selected W_o fold to the in-memory model.
  - **Pass B:** after DWConv+W_o, accumulate FFN2 train/dev Grams (`ffn2_post` causal vs offline) and layer-output cosine/MSE on dev (`after_dwconv_wo`).
  - **FFN2 gate:** prerequisite `eligible_to_fit` iff `(cos_dist_baseline - cos_dist_after_dwconv_wo)/cos_dist_baseline >= 0.10`; if eligible sweep `FFN2_LAM_REL_GRID=(1,10,100)` on dev, tentatively patch, run **Pass C** on dev, accept iff `eligible and cos_dist_after_ffn2 <= cos_dist_after_dwconv_wo and full_gain >= 0.10`; otherwise restore the pre-FFN2 snapshot.
  - Record per-layer metadata (init-arm comparison, all candidate dev MSEs, selected method/lambda, FFN2 acceptance, baseline/after_wo/after_ffn2/final cosine+MSE, exposure-matched flag) and save arrays to checkpoint. Because layer `l` folds are written before layer `l+1` Pass A, inputs to layer `l+1` are exposure-matched by construction.
- After 24 layers: save `parakeet06b-v2-causal-corp.R{R}.int8.onnx` under `WAVE16/models`, plus `%LOCALAPPDATA%\Temp\opencode\wave16\exp31_calibration_R{R}.json`.
- Checkpoint: `%LOCALAPPDATA%\Temp\opencode\wave16\exp31_causal_corp_ckpt\R{R}\{run_signature.json, layers.jsonl, folds/layer_XX.npz}`; out-of-order layers refused, signature mismatch refused, resume replays folds and continues at `next_layer`.

### 5. Dataset split discipline
- `held_out_libri_keys()` = all `(set, idx)` from `meta_libri90.json` + `meta_long27.json` + resolved `CANARY_12` (including `test-clean:1630`, `test-other:2702`; all matching splits added for colliding `known:*` indices) = 118 pairs on current data (116 Libri90∪long27 + 2 extra canary pairs e.g. `test-clean:1630`, `test-other:2702`).
- `split_calibration_indices()` draws train/dev only from **other** `test.clean.parquet` / `test.other.parquet` row indices, deterministically shuffled (`seed=20261223`), stratified half clean/half other, default 260 train + 24 dev; asserts train/dev disjoint and neither intersects held-out keys.
- `load_calibration_mels()` uses `e1a._parquet_rows` + `e1a._raw_logmel`; keeps only `raw_mel`, key, split, idx, dur; discards transcript text (`unlabeled=True`).
- Eval driver only accepts `libri90`, `long27`, `tv`, `canaries` via `e1a.load_dataset_items`; calibration never uses `testing_video_english_16k.wav`, Libri90, long27, or canaries. Lambda sweep and FFN2 cosine gate use dev calibration clips only (never Libri90).

## Structural blockers / exact tap requirements

1. **New graph outputs ARE required for per-layer activations.** The stock patched graph (77 inputs / 74 outputs) exposes only `outputs`, `encoded_lengths`, 24 `conv_state_next_k`, 24 `present_key_k`, 24 `present_value_k`. ORT cannot fetch intermediate tensors unless they are graph outputs.
   - `add_taps_to_model(model)` appends (copies existing `value_info` shapes when present, otherwise fallback shapes) these exact tensors as graph outputs, leaving the first 74 outputs in order:
     - `dwconv_in`: `/layers.{l}/conv/Where_output_0` — `[1,1024,T]` (bct), pre-conv-state-concat GLU+mask input before DWConv; after patched Phase 1, the graph concat is `convsub/conv_in_{l} = Concat([conv_state_l, Where_output_0], axis=2)`, so the causal 9-tap window over `Where` with zero 8-frame initial history matches the streaming conv.
     - `dwconv_out`: `/layers.{l}/conv/depthwise_conv/Conv_output_0` — `[1,1024,T]` (bct), post-bias DWConv output.
     - `attn_post_wo`: `/layers.{l}/self_attn/linear_out/MatMul_output_0` — `[1,T,1024]` (btc), post-`W_o`, input to `/layers.{l}/Add_1`; target/Gxx tap for W_o fold.
     - `ffn2_post`: `/layers.{l}/feed_forward2/linear2/MatMul_output_0` — `[1,T,1024]` (btc), pre-residual-scale linear2 output, input to `/layers.{l}/Mul_1`.
     - `layer_out`: `/layers.{l}/norm_out/LayerNormalization_output_0` — `[1,T,1024]` (btc), canonical `H_l` fed to layer `l+1` (for layer 23, final encoder norm output).
   - Layer input (diagnostic only): `layer_input_tensor_name(0) == "convsub/pre_encode_out"` (patched graph rewires `/pre_encode/out/Add_output_0` to the slice node); for `l>0`, `/layers.{l-1}/norm_out/LayerNormalization_output_0`.
   - During chunked causal runs the layer tap tensors have `E = Q+R` rows; the first `core` rows are the emitted frames and are sliced before concatenation (`tap_array_to_frames(..., core=core)`). Taps are requested per target layer with an explicit output-name subset (`session.run(base_names + layer_taps, feeds)`) to avoid returning 120 outputs per call. `TapSessionView` hides extra outputs from `exp12.Exp12StatefulEncoder` (`get_outputs` filters to base 74; `run(None)` requests base+taps and returns base, stashing taps in `last_extra`). Stock `single_shot_encode` / `exp12_single_shot_encode` reject output counts != 74, so this module uses its own `_offline_feeds` + `offline_single_shot_frames` / `run_offline_clip_taps`.
2. **Teacher graph vs folded student graph:** teacher is built with `_build_patched_model_ex(graph_opts=("dw_exact","pre_nomask"))` leaving stock centered DWConv/pad/state-width-4; student is built with `exp12.apply_arm_to_combined_model` causal geometry (8-left-history, pad zeros, state Slice width 8). Both are fed the identical `norm_R` mel per clip so only context/causality differs.
3. **FFN2 bias node:** original `linear2` is bias-free; the folded bias must be inserted explicitly as `Add([corp/ffn2_prebias/{l}, corp/ffn2_bias_init/{l}] -> /layers.{l}/feed_forward2/linear2/MatMul_output_0)` after `MatMul_quant_output_scale_mul` and before `Mul_1`, bias shape `[1,1,1024]` float32. Restore path removes it and renames the producer output back.
4. **Linear int8 requantization:** folded `W_o'` / `W2'` are requantized to per-tensor `uint8` with recomputed `scale`/`zero_point` initializers (same graph node types, zero extra FLOPs). This is lossy; per-layer `quantization_relative_error` is stored and should be inspected in the later run.
5. **Runtime/memory/disk:** sequential calibration rebuilds an ORT session after each patch (model proto in RAM; teacher + student model protos ~2x encoder graph plus serialized bytes). Fold arrays are stored float32 matrices (`wo_ridge_M`, `wo_procrustes_Q`, optional `ffn2_M`) ~12 MB/layer max; all four R calibrations ~1.2 GB under WAVE16/ckpt plus exported models. Keep `C:` >=2 GB free; models are written only under `%LOCALAPPDATA%\Temp\opencode\wave16\models`.
6. **Paced lag evidence is not produced by this driver.** The schema's PASS gate requires `lag_reduction_s >= 1.8`; the eval driver computes accuracy/canary/RTF/offline from its own rows but must receive measured paced lag via `--lag-evidence-json` (e.g. `{"baseline_lag_s": 2.585, "candidate_lag_s": {"4": 0.35, "6": 0.40}}`). Without it, qualifying points stay false and the verdict cannot be PASS (honest, no fabricated lag).
7. **Optional stacked arm** `phase2_g1_g3_plus_causal_corp` needs `--phase2-encoder <path>`; table entry is always emitted if arm requested, status `NOT_RUN` otherwise.
8. **Per-lookahead folds:** folds depend on `R`. Folded ablation/final eval rows for a given `R` require calibration at that same `R` (calibration directories `.../R{R}`). Calibrate every `R` you evaluate with folded arms.

## Exact commands

### Verification (already run)

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python -m py_compile experiments/exp31_causal_corp.py tests/test_exp31_causal_corp.py
python -m pytest -q tests/test_exp31_causal_corp.py
```

Result: **31 passed in ~3.3 s** (py_compile exit 0). The environment's `google_cloud_aiplatform-...pth` startup warning and pytest-asyncio deprecation warning are non-fatal.

### Later ORT calibration (NOT run in this task; HeavyLock inside)

Mandatory ablation points first (`R=4,6`, default 260 train + 24 dev non-held-out clips):

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python experiments/exp31_causal_corp.py calibrate `
  --encoder models-native/parakeet06b-v2/encoder.int8.onnx `
  --lookahead 4,6 `
  --calib-train-clips 260 --calib-dev-clips 24 --calib-seed 20261223 `
  --dwconv-init-arm minphase --dwconv-prior-mode none `
  --threads 2 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\exp31_causal_corp_ckpt" `
  --calib-out-dir "$env:LOCALAPPDATA\Temp\opencode\wave16" `
  --models-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\models"
```

Resume after interruption: rerun the identical command; `CorpCheckpoint` skips completed layers (signature-checked) and replays saved folds. Optional extra lookaheads for the full `R <= 7` sweep:

```powershell
python experiments/exp31_causal_corp.py calibrate --lookahead 2,7 --threads 2 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\exp31_causal_corp_ckpt" `
  --calib-out-dir "$env:LOCALAPPDATA\Temp\opencode\wave16" `
  --models-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\models"
```

### Later ORT evaluation (NOT run in this task; HeavyLock inside)

First gate pass using calibrated `R=4,6` (sets `--final-lookahead 4,6` so no uncalibrated R is requested):

```powershell
python experiments/exp31_causal_corp.py eval `
  --datasets libri90,long27,tv,canaries `
  --arms raw_causal,minphase_dwconv,causal_dwconv_ridge,plus_wo_ridge,plus_wo_procrustes,plus_ffn2_ridge `
  --lookahead 4,6 --final-lookahead 4,6 --attention causal `
  --threads 2 `
  --model-dir models-native/parakeet06b-v2 `
  --encoder models-native/parakeet06b-v2/encoder.int8.onnx `
  --calib-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\exp31_causal_corp_ckpt" `
  --calib-out-dir "$env:LOCALAPPDATA\Temp\opencode\wave16" `
  --out-json results/wave16_causal_corp.json `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\exp31_causal_corp_eval_ckpt" `
  --lag-evidence-json "<path-to-paced-lag-evidence.json>"
```

Full `R <= 7` sweep after calibrating `2,7` too: use `--final-lookahead 2,4,6,7` (default) and note folded final rows at 2 and 7 require calibrated `R2`/`R7` dirs. Optional stacked Phase 2 arm: append `phase2_g1_g3_plus_causal_corp` to `--arms` and pass `--phase2-encoder <graft_i8.onnx>`. Resume is automatic through `CorpRowsCheckpoint` (`row_id` keyed, signature checked).

## Result schema (`results/wave16_causal_corp.json`, emitted by `eval`)

Top-level keys: `schema_version`, `experiment_id="exp31_causal_corp"`, `track="M3"`, `measurement_label`, `constraints` (single-model / zero-backprop / zero-grad / zero-extra-FLOPs / zero-extra-params / calibration-unlabeled), `dataset_discipline` (calibration split summary, `libri90_used_for_lambda_selection=false`, dev-only lambda/gate note), `config` (R lists, Q/L/W, lambda grids, DWConv init arms, FFN2 threshold/formula, taps, `layer_zero_input`), `calibration` (`by_lookahead`, `layers`, `layer_cos_curve`, `exposure_matched_mse_by_lookahead`), `ablation_table`, `pass_gate` (`comparisons`, `qualifying_points`), `kill_gate` (`events`, `triggered`), `protocol` (`required_conditions`, `missing_conditions`), `full_protocol_complete`, `gate_verdict`, `error`, `runtime`, `ckpt_dir`.

- Mandatory `ablation_table` always lists `raw_causal`, `minphase_dwconv`, `causal_dwconv_ridge`, `plus_wo_ridge`, `plus_wo_procrustes`, `plus_ffn2_ridge` at `R=4,6` causal (plus `plus_ffn2_ridge` offline at 4,6 and final Rs; `phase2_g1_g3_plus_causal_corp` when requested); unrun rows stay `status="NOT_RUN"` with null metrics.
- `new_canary_collapses` is candidate collapsed keys minus `raw_causal` collapsed keys at the same R/attention.
- PASS requires full protocol complete + a candidate `plus_ffn2_ridge` causal point at `R <= 7` with Libri90 WER `<= 4.0%` (stretch `<= 3.0%`), `0` new canary collapses, `e2e_rtf <= 0.20`, measured lag reduction `>= 1.8 s`, and measured offline Libri90 WER.
- KILL fires if any complete calibration has exposure-matched per-layer output MSE improvement `< 15%` OR any complete candidate `plus_ffn2_ridge` (or stacked Phase 2 arm) causal Libri90 `R=6` WER `> 6.5%`.
- On no data: `gate_verdict="NOT_MEASURED"`, `measurement_label="NOT_MEASURED"`. Partial rows/conditions: `INCOMPLETE` (unless KILL).

## Test inventory — 31 passed

- Solvers: ridge vs closed-form least squares (`lam=0`), damped-ridge normal equations/augmented-LS/objective optimum/identity limit, relative lambda formula, Procrustes orthogonality/norm/optimality/recovery, Gram MSE uncentered/centered vs direct, dev-lambda sweep selection + JSON-safe candidate table.
- Accumulators: clip-wise Gram == batched Gram, constant memory/no stored activations, merge/copy/state round-trip, invalid inputs; paired stats / LayerCosineRecorder streaming vs direct; per-channel DWConv ridge recovers synthetic causal kernels and equals per-channel lstsq; clip-wise history reset (no cross-clip leakage) + MSE vs direct; DWConv init arms (`orig_trunc`/`minphase` == exp12 storage) + dev init comparison + prior mode.
- Folds/quant: `X@(W@M) == (X@W)@M`, affine bias formula and mean matching, `fold_wo` shapes/optional bias, `fold_ffn2_linear2` full-shape bias formula and sample equivalence, `quantize_per_tensor_uint8` relative error, `dwconv_to_w_adj`, synthetic ONNX `gopt/dw/0/w_adj` patch, `W_o` fold + bias-node insertion, FFN2 fold + bias insertion + snapshot/restore.
- Sequential/gate/checkpoint: strict L0->L23 book order, cos curve, MSE summary, FFN2 10% threshold/accept/reject/not-evaluated cases, checkpoint signature/resume/out-of-order/missing-signature refusal, toy two-layer exposure-matching proof (folding layer 0 changes layer 1 input/Gram).
- Dataset discipline: synthetic held-out key resolution (known/explicit-split canaries), deterministic stratified split non-overlap with held-out, real meta split check (`held_out >= 116`, explicit canaries excluded), eval dataset allowlist, calibration loader discards transcript and marks unlabeled.
- Taps/ONNX/schema/CLI: exact tap names/layouts, synthetic ONNX `add_taps_to_model` idempotence + base-output preservation + fallback shape, `TapSessionView` output filtering/tap stashing, tap frame layout conversion, schema no-data `NOT_MEASURED` + mandatory ablation table arms, full-protocol PASS case, KILL via MSE improvement and R=6 WER, missing-lag/missing-offline/new-canary-collapse behavior, calibrate dry-run touches no ORT/HeavyLock, CLI defaults/grid parsing.
