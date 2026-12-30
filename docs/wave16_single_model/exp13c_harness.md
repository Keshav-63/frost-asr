# Exp 1.3C Harness Report — Post-Softmax PC-Softmax / Mean-Field `v_bg` ONNX Graph Transform

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-23  
**Repo:** `C:\Users\Keshav suthar\Desktop\frost-asr`  
**Scope executed:** coding + pure tests + read-only ONNX graph inspection only.

**Constraints honored**
- No ORT session or real-model inference executed.
- No `heavy_eval.lock` acquisition.
- No pip install, download, git commit/push.
- No existing tracked file edited (Phase 1 queue files untouched).
- Production ONNX files untouched; real-graph inspection was read-only streaming protobuf parsing that skipped initializer weight bytes.

---

## 1. Files created

| File | Purpose |
|---|---|
| `experiments/exp13c_pc_softmax_graph.py` | Exact in-memory post-softmax PC-Softmax/Mean-Field ONNX transform (`apply_pc_softmax_graph`, `audit_pc_softmax_graph`), NumPy post-softmax reference, scalar feed/proxy plumbing, lock-guarded `create_executor` adapter for `exp13_pc_softmax_probe.py`. |
| `tests/test_exp13c_pc_softmax_graph.py` | **17 pure tests**: NumPy PC parity (v0 + mean-field), exact-off/bypass, node wiring via ModelProto inspection, tiny synthetic graph execution via `onnx.reference.ReferenceEvaluator` (no ORT), BLOCKED audits, mask guard, adapter factory/feed/accounting checks. |
| `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\exp13c_harness.md` | This report. |

Scratch-only inspection helpers (not part of deliverables): `%LOCALAPPDATA%\Temp\opencode\wave16\inspect_attn_detail.py`, `validate_real_skeleton.py`.

---

## 2. Commands run and results

From `C:\Users\Keshav suthar\Desktop\frost-asr`:

```powershell
python -m py_compile experiments/exp13c_pc_softmax_graph.py tests/test_exp13c_pc_softmax_graph.py
python -m pytest -q tests/test_exp13c_pc_softmax_graph.py
```

- `py_compile`: PASS (exit 0).
- `pytest -q tests/test_exp13c_pc_softmax_graph.py`: **17 passed in 2.74s**.
- Factory import check: `create_executor()` returns `PCSoftmaxExecutor`, and `onnxruntime` / `onnx` are **not** imported at module import or factory time.
- Scratch real-skeleton check on actual layer-23 node/value_info protos extracted from the cached stateful nomask graph: audit `SUPPORTED`; transform + `onnx.checker.check_model` PASS (51 nodes after transform; `Transpose_6` rewired to `exp13c/pc/l23/pc_out`).
- Python startup prints a benign unrelated `google_cloud_aiplatform-1.95.1-py3.10-nspkg.pth` site warning; it does not affect results. Do not use `python -m unittest tests.test_exp13c_pc_softmax_graph` (the machine has an unrelated installed `tests` package; use pytest or direct script path).

---

## 3. Actual exported attention subgraph (read-only audit)

Inspected models (opset **17**):

1. `models-native\parakeet06b-v2\encoder.int8.onnx` — 652,282,309 bytes, 6118 nodes, 1229 initializers, 2 inputs / 2 outputs, 4977 value_info (mask-capable export).
2. Cached stateful nomask graph `%LOCALAPPDATA%\Temp\opencode\wave12\rewind_onnx_cache\stateful_encoder_la16_g5bf2c955f2_src652282309_1797237234955680000.onnx` — 586,537,075 bytes, 5007 nodes, 1117 initializers, 101 inputs / 74 outputs, 3817 value_info. Hash `5bf2c955f2` corresponds to `graph_opts=("linpos_cache","linpos_pt","dw_exact","nomask","pre_nomask")`; adding `"conv_halo"` is hash `4789f7f8f5`. This is the live default graph shape the adapter uses.

Per layer `k` (checked L0 and L23 in both, all 24 layers have the same Softmax/MatMul_2 names):

| Item | Nomask stateful graph | Stock mask-capable export |
|---|---|---|
| Pre-softmax chain | `Add_2` (MatMul_1 content + Slice_3 rel-pos) → `Div` (`/layers.k/self_attn/Div`) | same, then `Where(Cast_1, Constant_fill=-10000.0, Div_output_0)` |
| **Softmax node** | `/layers.k/self_attn/Softmax`, `op_type=Softmax`, `axis=-1` | same node/axis, input is `Where_output_0` |
| Softmax input shape | `/layers.k/self_attn/Div_output_0`, float32 `[B, 8, T_new, T_total]` (symbolic `unk__*` dims, static head axis 8) | `Where_output_0` has no declared value_info; `Div_output_0` declares float32 rank 4 `[B, 8, T_new, T_total]` |
| Softmax output | `/layers.k/self_attn/Softmax_output_0` (no declared shape) | same; consumed by `Where_1(Cast_2, 0.0, Softmax_output_0)` |
| Value input to `MatMul_2` | `present_value_k`, graph output float32 `[B, 8, T_total, 128]` | `/layers.k/self_attn/Transpose_output_0`, float32 rank 4 symbolic `[unk, unk, unk, unk]` (same `[B,8,T_total,128]` layout) |
| Attention output matmul | `/layers.k/self_attn/MatMul_2` inputs `[Softmax_output_0, present_value_k]` | `MatMul_2` inputs `[Where_1_output_0, Transpose_output_0]` |
| `MatMul_2` output | `/layers.k/self_attn/MatMul_2_output_0` `[B, 8, T_new, 128]` (no declared value_info) | same |
| Multi-head output reshape | `Transpose_6` perm `[0,2,1,3]` → `[B,T_new,8,128]` → `Reshape_8` → `[B,T_new,1024]` (rank-3 value_info) → `DynamicQuantizeLinear` → `linear_out` | same |
| Div scale / fill constants | — | `Constant_108 = 11.3137083` (sqrt(128)); mask fill score `-10000.0`; masked probability `0.0` |

The transform is inserted **between `MatMul_2` and `Transpose_6`** on the head-major `[B, 8, T_new, 128]` tensor, so it needs no KV-cache shape change, no new key, and no relative-position change.

---

## 4. Formula implemented (and one reconciliation note)

Let active pre-softmax logits be `s_i` over the key axis (`W_act = K = Shape(scores)[3]`):

- `m = max(0, T_ref - W_act)`
- trim top `floor(0.15 * W_act)` logits → `mu_bg = mean(trimmed)`, `sigma_bg = min(3, 1.25 * std(trimmed, ddof=0))`
- `b_pc = log(m) + mu_bg + 0.5 * sigma_bg^2`
- `w = exp(b_pc - s_max)` (the probe's stabilized background **weight**)
- `S = sum_i exp(s_i - s_max)` → `r = w / S` (**relative denominator mass**)
- `out = ordinary attention output`; ordinary softmax probabilities are unchanged.
- `v0`: `out' = out / (1 + r)`
- `mean_field`: `out' = out / (1 + r) + (r / (1 + r)) * ReduceMean(values, axis=2, keepdims=1)` (mean of active values `[B,8,T_total,128]`).

**Reconciliation with the task shorthand:** `out/(1+D) + D/(1+D)*v_bg` with `D = exp(b_pc - s_max)` is exact only when `D` means the *relative* mass `r = w/S`. Using the unnormalized probe weight `w` literally gives a different number whenever `S != 1` and would not match `exp13_pc_softmax_probe.pc_attention`. The graph computes both `weight = w` and `active_sum = S`, then uses `rel_mass = w / S`; the pure tests pin exact equality with `pc_attention`/`background_stats` and include an explicit test showing the literal-weight formula differs.

**Graph nodes per selected layer** (prefix `exp13c/pc/l{k}/`): `Shape → Gather[3] → m → log_m`; `TopK(scores, k_keep=W_act−n_trim, axis=3, largest=0, sorted=0) → mu → centered → var → Sqrt → sigma_raw → Min(3) → b_pc`; `s_max → exp_arg → Exp → weight`; `exp(scores−s_max) → ReduceSum → active_sum`; `rel_mass = Div(weight, active_sum)`; `one_plus_r, scale = 1/(1+r)`, optional `bias = r/(1+r)`, `scaled_out = Mul(out, scale)`, optional `v_bg_mean = ReduceMean(value, axes=[2])`, `bg_term = Mul(v_bg_mean, bias)`, `Add`; final `Where(cond, transformed, out)`.

**Graph inputs (once per model):**
- `exp13c_pc_enable` (BOOL scalar): `False` selects the original `MatMul_2` output tensor via `Where` (exact-off parity / U24 guard).
- `exp13c_pc_T_ref` (INT64 scalar): graph derives `W_act = Shape(scores)[3]` and `m = max(0, T_ref − W_act)`. Feed `T_ref = T_total + (reference_future − active_future)` = `T_total + 18` for Q8/A6 and MT-KV h=6. `m=0` is also exact original output (extra `m_pos` gate folded into the `Where` condition).

Default layer set is **L18..23** (`LATE_LAYERS`); `layers="all"` selects L0..23; any explicit subset is supported. Metadata `frost.exp13c.pc_softmax` records transform version, layers, mean_field, opset, inputs, and formula.

### Mask-capable graph handling
For the stock `Where/Where_1` export, the transform inserts a mask guard: `Cast(mask, FLOAT) → ReduceMax(all axes) → Greater(0) → Not`, OR-ed across both mask tensors, then AND-ed with `exp13c_pc_enable` and `m>0`. Any `True` mask entry forces the original `MatMul_2` output for that graph call, so masked `-10000` fill values never enter the top-15% trim. **Per-row PC-Softmax under a partial mask is not applied**; this is recorded in `audit_pc_softmax_graph()["blocked_modes"]` as `partial_mask_rows` (guarded/bypassed, never approximated). All-False mask calls transform exactly (tested numerically).

### BLOCKED cases (raise `PCSoftmaxGraphBlocked`, never fake)
Audited per layer and raised before mutation:
- opset < 13 (Softmax axis semantics / lowering);
- Softmax axis other than `-1`/`3`;
- missing/duplicate Softmax, or pre-softmax producer not `Div` (nomask) / `Where(mask, fill, Div)` (mask graph);
- `Div.input[0]` not produced by `/layers.k/self_attn/Add_2`;
- scores tensor or value tensor without declared rank-4 float32 shape, static head dim != 8 (scores/value) or value last dim != 128;
- `MatMul_2` output is a graph output, has no unique consumer, or consumer is not `Transpose_6` with `perm=[0,2,1,3]` followed by unique `Reshape_8` with rank-3 output;
- transform re-application (inputs/namespace already present).

Also documented: `nonfinite_runtime_scores` (`-inf`/NaN active logits) are outside the finite-active contract and are not sanitized by the graph; the live nomask/conv_halo graph with `attn_mask` all-False produces finite scores. No BLOCKED condition occurs on the actual exported nomask stateful graph or on the stock graph's all-False-mask path.

**Bottom line: graph transform is fully runnable, not blocked.** Actual nomask stateful attention layers L0/L23 audit `SUPPORTED`; the layer-23 real-node skeleton transforms and passes `onnx.checker`. Stock mask export is supported with the mask guard above.

---

## 5. ORT adapter status (implemented, NOT RUN)

Factory: `experiments.exp13c_pc_softmax_graph:create_executor` → `PCSoftmaxExecutor` callable with `executor(target=..., variant=..., hook=...)`.

- Factory does **no** ORT import / model I/O / lock; validation (`target`, `variant`, `hook.variant`, `hook.active_future/reference_future`) occurs before any heavy import. Defaults: `layers=L18..23`, `threads=2`, cache dir `%LOCALAPPDATA%\Temp\opencode\wave16\exp13c_onnx_cache`, `include_u24_guard=True`; optional kwargs `model_dir`, `cache_dir`, `libri90_limit`, `canary_keys`, `verbose`.
- All heavy work runs inside the probe driver's `HeavyLock`. The executor builds stock/transformed stateful encoder sessions with `graph_opts=DEFAULT_GRAPH_OPTS + ("conv_halo",)`; Q8/A6 uses `lookahead_q=8`, MT-KV h=6 / U24 uses `lookahead_q=16`.
- **Feed injection:** transformed graphs add two scalar inputs; `PCFeedSession` hides them from `StatefulParakeetEncoder`'s stock input-count guard and injects `exp13c_pc_enable` + `exp13c_pc_T_ref = attn_mask.shape[3] + missing_future` into every `run`. `PCMTKVEncoder` (lazy MTKVEncoder subclass) injects the same feeds into its IOBinding `_io_run` path and plain `session.run` tail path. `missing_future = max(0, hook.reference_future - hook.active_future)` = 18 for the probe's `PCSoftmaxHook`.
- **`q8a6` target:** 12 canaries; runs both Exp 2E arms `q8a6_zero` and `q8a6_halo` via `exp2e_negative_control.run_direct` on `StatefulParakeetEncoder(core_q=8, lookahead=6, chunk_full, hide_lookahead_keys=False, L=W=128, conv_halo="none")`. An utterance counts as a baseline collapse if either arm collapses; rescued iff it was a baseline collapse and neither variant arm collapses. Returns `q8a6_rows=12`, `q8a6_baseline_collapses`, `q8a6_rescued` (+ per-arm/new-collapse diagnostics ignored by the probe).
- **`mtkv_h6` target:** 90 Libri90 clips; `MTKVEncoder(core_q=16, lookahead=24)` + `MTKVEngine(q_tick=4, q_commit=16, a_commit=24, a_min=6, preview_mode="auto", keep_commit_frames=False, horizons=(6,))`, evaluated with `tile_mtkv_probe(row, 6)` and `exp1a_lookahead.wer_counts`; returns pooled `h6_baseline_edits/words`, `h6_variant_edits/words`.
- **U24 guard:** target-dataset U24 run (`mtkv_proto.run_u24_baseline`, Q16/A24) with the transformed graph's `exp13c_pc_enable=False` (exact-off bypass); a row is a regression if committed token ids differ from baseline or variant WER edits exceed baseline. `q8a6` target guards 12 canaries; `mtkv_h6` target guards 90 Libri90. Counts pool to `u24_regressions`.
- **Target semantics:** for the variant call, PC scalar feeds are enabled on every attention graph call replayed by the target (all Q8/A6 chunks; MT-KV probe and commit ticks), using the hook's fixed `missing_future`. Committed baselines are measured with the stock untransformed graph and cached in-memory once per executor under the lock. U24 guard runs the transformed graph with bypass off.
- **Future-run disk side effect:** the first real run builds/caches the patched stock graph and transformed ONNX (`v0`/`mean_field`, la8/la16) under `%LOCALAPPDATA%\Temp\opencode\wave16\exp13c_onnx_cache`; production `models-native` ONNX is never modified. Transforming the 586 MB stateful graph in memory peaks at roughly 2+ GB, so it must run under `HeavyLock` as designed; transformed ONNX files make later runs reuse the graph surgery.
- **Not measured:** no ORT inference, WER, RTF, parity counts, or verdict has been produced or claimed here. All probe gate results remain unmeasured until the real run.

---

## 6. Exact later real-run commands

From `C:\Users\Keshav suthar\Desktop\frost-asr` (full run; holds `HeavyLock` inside the probe driver):

```powershell
python -m py_compile experiments/exp13c_pc_softmax_graph.py tests/test_exp13c_pc_softmax_graph.py
python -m pytest -q tests/test_exp13c_pc_softmax_graph.py

python experiments/exp13_pc_softmax_probe.py `
  --ort-adapter experiments.exp13c_pc_softmax_graph:create_executor `
  --targets q8a6,mtkv_h6 `
  --variants v0,mean_field `
  --out-json results/wave16_exp13_pc_softmax.json
```

Optional `--lock-max-wait <seconds>` is supported by the probe CLI. A reduced smoke can call the factory directly, e.g. `create_executor(include_u24_guard=False, libri90_limit=2)`; the probe CLI itself uses the full defaults above (12 canaries + 90 Libri90 × 2 variants + U24 guards).

---

## 7. Test inventory — 17 passed

`tests/test_exp13c_pc_softmax_graph.py`:

- **TestPostSoftmaxFormula (5):** probe constants; vectorized post-softmax vs `pc_attention`/`background_stats` for v0 and mean-field; relative-mass reconciliation (literal `D=weight` mismatch shown); `m=0`/disabled exact plain attention + invalid input; scalar feed contract and L18..23/all layer selection.
- **TestAuditAndBlocked (3):** audit identifies real Softmax names/axis/shapes, value shape, `Transpose_6[0,2,1,3] -> Reshape_8` rank-3 multi-head layout; mask graph audit records fill `-10000`/`0` and guard mode; 9 BLOCKED cases raise `PCSoftmaxGraphBlocked` without mutating the model.
- **TestGraphTransformWiring (3):** nomask node insertion/wiring + Softmax/MatMul_2 untouched + single rewire + non-idempotence + metadata; mean-field `ReduceMean(value, axes=[2], keepdims=1)` + bias/bg_term/Add wiring; layer subset leaves untouched layer intact.
- **TestGraphNumericReference (3):** tiny synthetic graph executed via `onnx.reference.ReferenceEvaluator` (no ORT): v0 and mean-field match NumPy PC-Softmax; `enable=False` and `m=0` are exactly equal to baseline output; mask graph all-False matches PC-Softmax and any-True mask equals untouched baseline exactly.
- **TestAdapterPlumbing (3):** factory callable/validation before heavy work; `PCFeedSession` hides PC inputs and injects bool/int64 scalars with `T_ref = T_total + missing_future` (20+18=38, then 20+0=20); pure Q8/A6 aggregate rescue accounting and U24 regression rule.

**Final count: 17 tests passed.**
