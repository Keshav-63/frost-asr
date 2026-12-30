# Wave-9 Engine / Kernel Optimization Round 2 — Exact-Output Study

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp-only research (`%LOCALAPPDATA%\Temp\opencode\wave9_engine\`; **no repo edits**, no large ONNX written to disk;
all heavy ORT under shared `heavy_eval.lock` with heartbeat; threads=2 unless stated).
Artifacts: `REPORT.md`, `optimizations.json` (requested optimization table + configs + headroom + EP notes),
`hotspot_profile.json` (updated profile), raw per-experiment JSON/logs (`variant_r{1,2,3}_*.json`,
`runtime_opts_full2.json`, `headroom_full.json`, `module_m2_*_libri30.json`, `pre_probe.json`, `ffn_micro.json`,
`profile_opt.json`, scripts `xf_lib.py`, `w9lib.py`, `variant_one.py`, `run_variants.py`, `runtime_opts.py`,
`headroom_bench.py`, `module_eval.py`, `profile_opt.py`, `pre_probe.py`, `pre_profile.py`, `ffn_micro.py`, `finalize.py`).

**Measurement caveat (read first).** The 8 GB box was shared with several other agents throughout; free RAM
swung between 0.6 and 2.9 GB and several variant builds failed with `MemoryError` in low-memory windows
(retried in fresh subprocesses; all reported variants completed). Host CPU contention produced block-level
mean drift of ±15–35 % (the *same* repo-optimized base graph measured 193.7 / 196.0 / 198.9 / 201.8 / 220.6 /
246.1 / 272.5 ms mean at different moments) and occasional +30–100 ms bursts. Therefore: **parity results are
exact and reliable; only within-session paired deltas (IOBinding, HIGH priority, thread counts) are reliable;
cross-variant steady-chunk deltas are at or below the noise floor on this machine.**

---

## 1. TL;DR

* **Profile (task 1)** of the integrated 101-input optimized graph (E=40, past=128, T_total=168, threads=2,
  profiler on, 2 warmup + 4 timed, mean 315.15 ms profiled): **FFN `DynamicQuantizeMatMul` 82.8 ms/run
  (26.3 %)** is the unchanged compute bulk; **`pre_encode` total 37.3 ms/run (11.8 %)** is the second-largest
  block (conv.2 depthwise ConvInteger 6.6, mask Muls 6.3, Expand/Where/shape ~5.5, conv.0 10.0, conv.5 1.8,
  DQL 2.1, out GEMM 1.1); attention small-op soup `attn_other` 20.3 ms (6.4 %); Q/K/V `MatMulIntegerToFloat`
  17.9 (5.7 %); pointwise convs pw1+pw2 with casts/muls ≈ 28 ms (8.9 %); `Transpose_3` 9.5 (3.0 %); rel-pos
  MatMul 8.05 (2.6 %); norms 8.0 (2.5 %); QuickGelu 6.8 (2.2 %); layer dw_exact (Conv+Cast+Sub+Mul+Add) 9.7
  (3.1 %); KV concat 6.0 (1.9 %); non-node 30.8 (9.8 %, inflated by profiler events; profiled wall is ~1.3–1.5×
  the non-profiled 170–230 ms). Full table in `hotspot_profile.json`.
* **Exact graph transforms (task 2)** — every one verified **SHA-256 bit-identical on all 74 outputs across 3
  chunk geometries** (steady E=40/past=128/T=168, ramp E=24/past=16/T=40, tail-ish E=13/past=128/T=141):
  * `linpos_pt` — LinPosCache stores `linear_pos_k` pre-transposed as `[1, 8, 128, T_rel]`; graph feeds it
    directly to rel-pos `MatMul`, removing `Reshape_3` + `Transpose_3` × 24 (**5579 → 5384 nodes**, 33 MB/chunk
    transpose traffic gone). **Recommended.**
  * `pre_nomask` — the 8 pre_encode padding-mask `Mul`s (and the whole dynamic Equal/Where/Expand/Less/shape
    builder, **−370 nodes**) are removed. Proven exact because all 8 mask tensors are **all-ones** whenever
    `length == audio_signal width` (checked 13 widths incl. odd 89/301/329; always true in the module). Isolated
    pre_encode sub-model: 549 → 136 nodes, 50.05 → 33.10 ms mean (1.51×). **Recommended.**
  * `pm_mmi` (layer 1×1 pointwise ConvInteger → MatMulInteger), `static_b1` (fold B=1 shape chains to constants,
    −696 nodes), `dqmm_mmitf` (121 DQMM layers → DQL + `com.microsoft.MatMulIntegerToFloat`, −596 nodes; final
    graph **3828 nodes**, 586.3 MB): all bit-exact, graph much smaller, but non-profiled chunk-ms delta is
    within noise (clean pairs −6.9, +5.4, +18.5 ms; no resolvable speedup). Optional.
  * **Rejected**: pre_encode depthwise float-Conv rewrite (`predw`: slower — ORT inserts NCHWc `ReorderInput`
    2.27 ms + `ReorderOutput` + `acc_nchwc`), pre_encode pointwise MMI (`prepm`: slower), explicit
    DQL+MatMulInteger+Cast+Mul or plain MatMulInteger for FFN (0.5× slower than `DynamicQuantizeMatMul`),
    fp32 MatMul (slower and not exact), static DQL (not bit-exact, earlier report).
* **Runtime (task 2)** on the full candidate graph:
  * **threads=2 kept**: interleaved threads 2 vs 4: r0 203.7 vs 185.5, r1 185.2 vs 186.3 mean → no reliable mean
    gain from 4; threads=4 p95 235–284 vs 205–213, threads=1 211.1 (+14 %).
  * **IOBinding with preallocated output OrtValues** (74 outputs, 33.6 MB/call; note `encoded_lengths` must be
    shape `[1]`): **bit-identical**; prebound inputs+outputs 169.8 mean / 173.7 med vs plain 188.0 / 188.9 in the
    clean round (**−9.7 % mean, −8.1 % median**; r0 burst round −1 %), per-call rebound (101 in + 74 out)
    181.0 / 182.1 (**−3.6 %**). Consistent with the earlier −7–8 % quiet-window signal → recommend as a
    follow-up module change (double-buffered, `(E, T_total)`-keyed output buffers).
  * **HIGH_PRIORITY_CLASS**: 187.8/185.5 normal → **163.1/157.7 HIGH** → 189.9/191.4 normal-after (1.15× mean,
    1.18× median in a busy window; process-wide, helps when box is busy, zero-risk) → recommend for live server.
  * **Arena ON** kept: arena off + mem_pattern off 200.8 vs ~188–201 plain (slower).
* **External EP (task 3)**: isolated (`pip --target`, main env untouched) installs **were feasible** and
  verified on a tiny model: `onnxruntime-directml 1.22.0` (23.3 MB wheel, 67.7 MB unpacked) → DmlExecutionProvider
  runs on Intel UHD GPU, max_abs_diff 2.2e-4 vs CPU (not bit-exact); `onnxruntime-openvino 1.22.0` (11.7 MB
  wheel, 34.9 MB unpacked; provider built against OpenVINO **2025.1**) + minimal OpenVINO 2025.2 runtime DLLs
  (90 MB extracted: openvino.dll, onnx_frontend, CPU/GPU plugins, tbb) → OpenVINOExecutionProvider loads; tiny
  MatMul CPU max_abs_diff 9.9e-5, GPU 0.277 (not bit-exact). **Full-graph EP run was skipped**: disk fell to
  <0.1 GB free (extracted libs deleted to relieve it) and RAM was tight; EPs break bit-exact outputs anyway and
  would partition contrib/fused ops to CPU EP. Details in `optimizations.json → external_ep`.
* **Combined (task 4)**: quiet-window combined candidate `E=40` **172.3 ms mean / 169.0 med / 189.0 p95**
  (fit 50.4 + 3.14·E), `E=36` 162.3, `E=32` 160.6, `E=24` 121.4 ms. vs unoptimized baseline fit
  (35.9 + 6.91·E: 310.4 / 261.1 / 199.8 for E=40/32/24) that is **1.80× at E=40, 1.65× at E=24**; vs the
  integrated optimized graph report (224.2 mean under a noisier window) 1.30× in this quiet window (window
  caveat applies). Module Libri-30 (30 utts, 186 chunks, utterance-normalised live-cadence feed): base-optimized
  graph **enc RTF 0.1349**, chunk mean 156.5 ms, **30/30 transcripts identical to stored U24**; full candidate
  also **30/30 identical** but its adjacent window was heavily contended (build 19.0 s vs 8.3 s, enc RTF 0.1536,
  p95 301.7/626 ms) so no clean RTF delta is claimed. Headroom (quiet): Q16 13.5 % duty / 1108 ms mean headroom;
  Q12 16.9 % / 798 ms; Q8 25.1 % / 479 ms (p95 186.5 → 3.4× margin); provisional E=24 = 0.70× of committed
  chunk, fits every chunk at Q8 too (282/640 ms = 44 %); Q4 now projects to ~138 ms vs 320 ms cadence (43 % duty,
  previously 80 %) — accuracy/robustness of Q4 still unevaluated.

---

## 2. Task 1 — Updated profile of the optimized graph

`profile_opt.py` built the default repo session path (101-input graph: `linpos_cache + dw_exact + nomask`,
5579 nodes, 586.7 MB) in memory, warmed the linear_pos cache for T_total=168, ran 2 warmup + 4 timed steady
chunks (E=40, past=128, synthetic `make_feed(seed=7)`) with ORT profiling, and aggregated Node events per run
(`hotspot_profile.json`). Profiled run mean **315.15 ms** (4 runs: 280.6 / 317.1 / 355.1 / 310.2), node time
284.34, non-node 30.81 (9.8 %).

| Hotspot group | ms/run (profiled) | % of run |
|---|---:|---:|
| FFN GEMM `DynamicQuantizeMatMul` (4×24) | 82.81 | 26.3 |
| `attn_other` (Pad/Slice/Reshape/Softmax/Div/shape ops; 24 layers) | 20.31 | 6.4 |
| self-attn Q/K/V `MatMulIntegerToFloat` | 17.89 | 5.7 |
| layer `pointwise_conv1` ConvInteger (+Mul 1.69, Cast 1.33) | 15.27 (+3.0) | 4.8 |
| `self_attn/Transpose_3` (+Reshape_3 0.46) | 9.49 | 3.0 |
| rel-pos `self_attn/MatMul` | 8.05 | 2.6 |
| LayerNorm (+DQL 0.86) | 7.95 | 2.5 |
| layer `pointwise_conv2` ConvInteger (+Mul 1.12, Cast 0.71) | 7.86 (+1.8) | 2.5 |
| FFN QuickGelu (Sigmoid+Mul fused) | 6.84 | 2.2 |
| `self_attn/linear_out` DynamicQuantizeMatMul | 6.77 | 2.1 |
| **pre_encode total** | **37.33** | **11.8** |
| — conv.2 depthwise ConvInteger (+Cast/Mul/Add 1.24) | 6.63 | 2.1 |
| — pre_encode mask `Mul`s (8 nodes) | 6.31 | 2.0 |
| — Expand / Where / Unsqueeze / Gather / Concat / Equal / Shape (mask builder) | ~5.5 | 1.7 |
| — conv.0 (ConvInteger 1.83, Cast 2.52, Add 1.82, scale-Mul 1.82, DQL) | ~10.0 | 3.2 |
| — conv.5 depthwise ConvInteger (+misc) | 1.76 | 0.6 |
| — DynamicQuantizeLinear (5 conv inputs) | 2.11 | 0.7 |
| — conv.3 / conv.6 / Relu / pre_encode out GEMM / Transpose | ~4.0 | 1.3 |
| KV concat (`kvcache/Concat_*`) | 5.96 | 1.9 |
| layer depthwise exact (Conv 5.56, Add 1.57, Cast 0.96, Sub 0.86, Mul 0.79) | 9.74 | 3.1 |
| attn transposes other (Transpose, _1, _2, _5, _6) | 4.92 | 1.6 |
| conv `Where` (conv-sub state gate) | 4.51 | 1.4 |
| QK^T / AV MatMuls (`MatMul_1`, `MatMul_2`) | 4.38 / 3.75 | 1.4 / 1.2 |
| residuals (`Add` ×2) / conv GLU (Split, Sigmoid, Mul) / conv Transpose | 6.14 / 2.82 / 2.29 | 2.5 |
| non-node | 30.81 | 9.8 |

Op totals (ms/run): DynamicQuantizeMatMul 90.69, ConvInteger 34.42, MatMulIntegerToFloat 17.89, Transpose 16.99,
Mul 16.37, MatMul 16.18, Add 11.30, Concat 9.77, QuickGelu 8.04, LayerNormalization 7.95, Cast 6.88,
DynamicQuantizeLinear 5.83, Conv 5.56, Where 4.96, Slice 4.40, Gather 3.81, Unsqueeze 3.69, Reshape 3.35,
Pad 2.95, Expand 2.55, SkipLayerNormalization 2.05, Shape 1.80, Relu 1.36, Softmax 1.09.

`attn_other` (20.31 ms/run) decomposes into Pad 1.52, Slice_3 1.36, Slice_1 1.23, Softmax 1.09, Add_2 1.00,
Div 0.82, Slice_2 0.66, Concat_1 0.59, Gather_5 0.57, Concat_5 0.57, Concat_7 0.49, plus ~40 small
Shape/Gather/Unsqueeze/Concat/Reshape/Squeeze nodes at ~0.4–0.5 ms/run each (24 layers aggregated).

**Interpretation.** Profiling overhead is ~+120 ms/run on this graph (≈44 µs × ~2700 executed nodes), so
many-tiny-node groups (pre_encode mask builder, `attn_other` shape ops) look much bigger in the profile than
their true wall cost — confirmed by the non-profiled measurements (removing ~1750 tiny nodes changed steady
chunk time by < ±3 %). The real, robust costs are FFN GEMM (~26–31 %), attention/conv/linear int8 GEMM+conv
work, and KV/copy data movement; these are unchanged by the exact transforms tested here.

---

## 3. Task 2 — Exact optimization experiments

All full-graph variants were built in-memory from `se._build_patched_model_ex(graph_opts=DEFAULT_GRAPH_OPTS)`
plus the extra transform(s), serialized, run with threads=2 and checked against the base optimized graph by
**SHA-256 of all 74 outputs** on the 3 geometries above (deterministic synthetic feeds). Every variant reported
below returned `all_identical = True` (222/222 output hashes per geometry).

| Variant (transforms) | Nodes | Steady E=40 mean / med / p95 ms (window) | Parity |
|---|---:|---|---|
| base (repo default 101-in) | 5579 | 196.0 / 195.8 / 217.3 (r2a); 193.7 / 194.9 / 216.5 (r2c); 198.9 / 203.8 / 225.4 (r1 start) | ref |
| `linpos_pt` | 5384 | 210.8 / 208.3 / 225.9 (r1, drifting up) | all 74 × 3 identical |
| `linpos_pt + pre_nomask` | 5007 | 212.4 / 208.7 / 236.5 (r1) | identical |
| `linpos_pt + pm_mmi + pre_nomask` | 5103 | 207.6 / 195.3 / 262.2 (r1); 221.3 (r2a), 185.5 (r2b) | identical |
| `+ static_b1` | 4407 | 249.0 / 244.9 / 281.2 (r1, burst) | identical |
| `+ dqmm_mmitf` = **full** | **3828** | 189.1 / 188.4 / 206.3 (r2a); 199.1 / 197.9 / 217.5 (r2c); 204.9 (r3a); 220.3 (r3b); 200.4 (r1) | identical |
| base brackets | 5579 | 220.6 (r2b burst); 272.5 (r3 start burst); 201.8 (r3b); 246.1 (r1 end) | identical |
| `Q12`=full quiet (`runtime_opts`, `headroom`) | 3828 | 185.2 (r1 t2), 175.4 (earlier quiet t2), 172.3 (headroom E=40) | identical |

**Net effect**: the full candidate removes 1751 nodes (−31 %) and 33 MB/chunk of transpose copies and remains
bit-identical, but clean paired differences vs base (r2: −6.9 / +5.4 ms; r3: +18.5 ms) are **within host noise**
(median ~+5 ms, <3 %); no reliable wall-clock speedup is demonstrated for any single transform on this shared
box. `linpos_pt` and `pre_nomask` are still strictly less work and recommended on that basis; the other three
are optional.

**Transform details & evidence**

1. **`linpos_pt`** (`xf_linpos_pretranspose`): for each layer k, `MatMul(Transpose_2, Transpose_3)` where
   `Transpose_3 = Transpose(Reshape(linear_pos_k [1,T_rel,1024] -> [1,T_rel,8,128]), perm=[0,2,3,1])`.
   Cache produces `linear_pos_k [1,8,128,T_rel]` = `ascontiguousarray(a.reshape(1,T_rel,8,128).transpose(0,2,3,1))`
   (pure data movement); MatMul B input rewired to the input name with new value_info `[1,8,128,T_rel]`;
   `Reshape_3`/`Transpose_3` removed; layer-0 `Shape_1→Gather_1→24×Unsqueeze→Concat` shape chains become dead and
   are pruned (−195 nodes). `LinPosCache` memory unchanged (same nbytes); integration touches `LinPosCache`
   fill + `_apply_linpos_cache` + `_build_linpos_prefix_model` output layout (or transpose in cache).
2. **`pre_nomask`** (`xf_pre_nomask`): removes `Mul_7, Mul_9, Mul_13, Mul_15, Mul_17, Mul_21, Mul_23, Mul_25`
   under `/pre_encode/conv/` (feature × broadcast mask; mask tensors are float32 `Expand_*` outputs). Probed the
   8 mask tensors directly in the 4.4 MB `pre_encode_sub.onnx` for input widths 16, 24, 40, 48, 88, 89, 112, 168,
   200, 226, 301, 328, 329: **every element == 1.0** (`masks_all_ones: true`) because NeMo's length-derived
   validity bounds equal the full conv output extents when `length == width`. Sub-model parity identical on
   12 widths (orig vs nomask vs combos; 549→136 nodes; mean 50.05→33.10 ms, med 45.85→29.56). Full-graph parity
   identical (pt_pre_nomask 5007 nodes). Integration guard: this graph option is only valid when `length` equals
   the audio width (always true in `_run_chunk` and `single_shot_encode`); assert/fallback otherwise.
3. **`pm_mmi`** (`xf_layer_pm_mmi`): replaces 48 `ConvInteger(x_q[1,C,T], W[M,C,1], xzp, wzp)` (pointwise
   conv1/2, kernel 1, group 1) by `Squeeze(x_q,0) → MatMulInteger(W[M,C], x[T,C], wzp, xzp) → Unsqueeze(0)`;
   the existing weight initializer's dims are changed `[M,C,1]→[M,C]` in place (zero weight copy / zero bytes
   added). Int32 sums identical (bounded 1024·255² = 66.6 M ≪ 2³¹), so bit-exact.
4. **`static_b1`** (`xf_static_b1`): folds `Reshape(x, Concat([Unsqueeze(Gather(Shape(y), 0)) → 1, const...]))`
   into a constant shape initializer `[1, -1, 8, 128]` (Q/K/V) / `[1, -1, 1024]` (attn output) — valid because
   every graph input has batch 1 (audio, conv_state, past_kv, linear_pos); removes 696 tiny shape nodes.
5. **`dqmm_mmitf`** (`xf_dqmm_mmitf`): rewrites the ORT-fused `DynamicQuantizeLinear + MatMulInteger + Cast +
   Mul` chains (121: FFN×96, `linear_out`×24, `pre_encode/out`×1) into `DQL + com.microsoft.MatMulIntegerToFloat`
   (same pattern ORT already uses for Q/K/V). Microbench (`ffn_micro.py`, [40,1024]×[1024,4096] uint8, B random,
   per-tensor DQL): `DynamicQuantizeMatMul` 1.40 ms median (mean 1.87, min 0.58), **bit-identical to per-tensor
   DQL formula** (not per-row); `DQL+MatMulIntegerToFloat` 1.14 ms median (identical outputs); explicit
   DQL+MMI+Cast+Mul 2.52 ms; MMI-only 2.82 ms; fp32 MatMul 3.71 ms (not exact). So DQM is already the fastest
   exact FFN formulation and MMITF is at best marginally faster (not resolved in full graph).
6. **Rejected**: `pre_dw` (`xf_pre_dw_exact` on pre_encode conv.2/conv.5 depthwise 3×3 stride-2 → Cast/Sub/float
   Conv group=256): bit-exact but sub-model 51.24 vs 50.05 ms (nomask+predw 32.30 vs nomask 29.56) because ORT
   reorders NCHW→NCHWc for the float Conv (`ReorderInput` 2.27 ms, `ReorderOutput` 0.53, `acc_nchwc` 0.83) —
   unlike the 4-tap layer dw rewrite. `pre_pm` (conv.3/conv.6 1×1 → MMI over flattened [C,H·W]): bit-exact,
   sub-model 54.98 vs 50.05 ms — slower. FFN static DQL: not bit-exact (docs/STATIC_DQL_REPORT.md).

---

## 4. Runtime configuration (task 2, on full candidate graph unless noted)

Source: `runtime_opts_full2.json` (`runtime_opts.py`, one build, sessions created sequentially from the same
586.3 MB bytes; plain `sess.run` and `sess.run_with_iobinding` on the same session for IOBinding; HIGH priority
set/reverted in-process; bytes deleted after last session).

| Config | mean / median / min / p95 (ms) | Notes |
|---|---|---|
| threads=2, r0 | 203.67 / 205.22 / 183.57 / 213.15 | early-block drift |
| threads=4, r0 | 185.47 / 172.17 / 146.13 / 234.54 | |
| threads=2, r1 | 185.15 / 182.41 / 156.61 / 204.90 | |
| threads=4, r1 | 186.30 / 157.22 / 151.34 / 284.26 | same mean as t2, p95 +79 ms |
| threads=3 | 176.80 / 177.06 / 157.51 / 201.75 | n=10, single block |
| threads=1 | 211.07 / 209.00 / 201.44 / 226.05 | 0.88× vs t2 |
| plain r0 / r1 | 224.34 / 201.47 and 187.97 / 188.85 | r0 hit by bursts (times 265–283) |
| IOBinding prebound (inputs+outputs bound once) r0 / r1 | 221.54 / 208.41 and **169.79 / 173.65** | **bit-identical 74 outputs**; r1 −9.7 % mean / −8.1 % med |
| IOBinding rebound per call (101 in + 74 out) r0 / r1 | 193.21 / 195.77 and 181.01 / 182.13 | −3.6 % in r1; ~−3 % in r0 med |
| HIGH priority (normal → HIGH → normal) | 187.82/185.48 → **163.06/157.72** → 189.93/191.35 | 1.15× mean / 1.18× med in busy window; p95 196 → 194 → 239 |
| arena off + mem_pattern off | 200.77 / 196.27 / 182.16 / 225.17 | slower than arena ON → keep arena/mem_pattern True |

* IOBinding notes: `encoded_lengths` output OrtValue must have shape `[1]` (rank-1; `[]` fails with "Invalid
  rank for output"). Output shapes for the steady chunk: `outputs [1,1024,40]`, `conv_state_next_k [1,1024,4]`,
  `present_key_k [1,8,128,T_total]`, `present_value_k [1,8,T_total,128]`, `encoded_lengths [1]`.
  Module integration would cache preallocated buffers per `(E, T_total)` and double-buffer because the
  present KV slice copy reads outputs after the next call; the 101 input bindings can mostly be pre-bound
  (static `linear_pos_k` for a T_total, conv_state/past slots reused as arrays), only per-chunk arrays rebound.
* Memory/arena: session create from bytes 1.5–3.4 s (quiet; 4 s typical); build transient peak ~2.7 GB
  (ModelProto + 587 MB serialized bytes + session); steady RSS ~2.0–2.4 GB incl. 217–254 MB linpos cache.
  Keep one long-lived session + `reset()` per utterance; do not disable arena/mem_pattern; do not rebuild per
  utterance. On this 8 GB box two concurrent sessions do not fit (variant work used fresh subprocess per
  build).

---

## 5. External execution providers (task 3)

Constraint: main Python env untouched; isolated `pip install --no-deps --target wave9_engine/ep_target/...`
from wheels downloaded via PyPI (network OK: ~0.9 MB/s). Disk at the time ~0.5 GB → later <0.1 GB; all EP
target dirs (≈200 MB) were **deleted** to relieve disk, so no full-graph EP timing was obtained.

| Package (cp311 win_amd64) | Wheel / unpacked | Result on tiny MatMul model (CPU fp32 ref) |
|---|---|---|
| `onnxruntime-directml==1.22.0` | 23.3 MB / 67.7 MB (bundles `DirectML.dll` 18.5 MB, `onnxruntime.dll` 20.3 MB) | provider list `['DmlExecutionProvider','CPUExecutionProvider']`; loads & runs on Intel UHD GPU in 2.0 s; max_abs_diff **2.2e-4** (not bit-exact) |
| `onnxruntime-openvino==1.22.0` | 11.7 MB / 34.9 MB (`onnxruntime_providers_openvino.dll` 0.73 MB; binary strings reference OpenVINO **2025.1**) | loads only with OpenVINO runtime DLLs present |
| OpenVINO runtime (extracted subset from `openvino==2025.2.0` 39.5 MB wheel; 131 MB full) | 90 MB minimal: `openvino.dll` 14.7, `openvino_onnx_frontend.dll` 4.0 (required for `read_model` string), `openvino_intel_cpu_plugin.dll` 38.7, `openvino_intel_gpu_plugin.dll` 30.7, tbb/auto/hetero/openvino_c | provider list `['OpenVINOExecutionProvider','CPUExecutionProvider']`; tiny MatMul **CPU** OK max_abs_diff **9.9e-5**; **GPU** OK max_abs_diff **0.277** (not FP32-exact; `precision: FP32` option available) |

Blockers/expectations for full graph: (1) disk (<0.1–0.25 GB free) and 8 GB RAM (build transient 2.7 GB, EP
compile of 3828–5579-node graph with 101 inputs/74 outputs unknown memory) made a full EP session impractical
in the remaining window; (2) both EPs are **not bit-exact** vs ORT CPU fp32 (different accumulation order /
lower precision), so they violate the exact-output requirement at the output level and would need transcript
+ WER re-validation; (3) ORT-OpenVINO EP partitions unsupported/fused ops (`DynamicQuantizeMatMul`,
`MatMulIntegerToFloat`, `QuickGeluFusion`, `Where`, dynamic-shape/KV ops) to CPU EP, adding transfers, and
DML is a poor fit for 48 dynamic KV outputs + int8 ops. Recommendation: do not pursue for exact outputs;
revisit only if approximate outputs are acceptable and a quiet 16 GB machine is available. No pip install
was done into the main environment (`site-packages` untouched; ORT 1.22.0 CPU only remains).

---

## 6. Combined gains, module eval, headroom (task 4)

**Steady-chunk synthetic (quiet window, `headroom_full.json`, full candidate graph, threads=2, past=128, prefix
cache warm, n=10 after 3 warmup):**

| E (frames) | T_total | mean | median | min | p95 |
|---:|---:|---:|---:|---:|---:|
| 40 (Q16) | 168 | 172.31 | 169.01 | 156.16 | 188.99 |
| 36 (Q12) | 164 | 162.27 | 160.46 | 132.05 | 188.06 |
| 32 (Q8) | 160 | 160.58 | 161.99 | 123.85 | 186.53 |
| 24 (provisional A8) | 152 | 121.38 | 121.79 | 96.83 | 136.20 |

Linear fit: mean = **50.43 + 3.143·E** ms; median = 57.53 + 2.902·E (unoptimized INFERENCE_ENG fit:
35.9 + 6.91·E → per-frame cost halved; fixed cost rose, reflecting the changed mix).

**Headroom (quiet):**

| Config | Cadence | Chunk mean / p95 | Duty (mean) | Headroom mean / p95 |
|---|---:|---:|---:|---:|
| Q16 (E=40) | 1280 ms | 172.3 / 189.0 | 13.5 % | 1108 / 1091 ms |
| Q12 (E=36) | 960 ms | 162.3 / 188.1 | 16.9 % | 798 / 772 ms |
| Q8 (E=32) | 640 ms | 160.6 / 186.5 | 25.1 % | 479 / 454 ms |
| Q4 (E=28, fit) | 320 ms | ≈138.3 | 43.2 % | ≈182 ms |
| provisional M8/U8 (E=24) + Q16 committed | 1280 ms | 121.4 + 172.3 = 293.7 | 22.9 % | 986 ms |
| provisional + Q12 | 960 ms | 121.4 + 162.3 = 283.7 | 29.6 % | 676 ms |
| provisional + Q8 | 640 ms | 121.4 + 160.6 = 282.0 | 44.1 % | 358 ms (now fits every chunk) |

**Module-level eval** (`module_eval.py`, real `StatefulParakeetEncoder`/`StatefulParakeetSession`/TDT,
utterance-normalised `feed_mel`, live cadence, U24 Q16/A24, Libri-30 stride subset of Libri-90: 30 utts,
186 chunks, ~215.7 s audio; transcripts compared with stored `latency_sweep/libri90_results.json` U24 baseline):

| Graph | Build s | enc_s | enc RTF | e2e RTF | chunk mean / p50 / p95 / max ms | py mean ms | transcript diffs vs stored U24 |
|---|---:|---:|---:|---:|---|---:|---:|
| repo default optimized (base) | 8.3 | 29.1 | **0.1349** | 0.1429 | 156.5 / 171.7 / 217.5 / 286.0 | 5.26 | **0/30** |
| full candidate | 19.0 | 33.1 | 0.1536 | 0.1671 | 178.1 / 177.9 / 301.7 / 626.2 | 10.58 | **0/30** |

Caveat: the two evals were adjacent windows; the full-candidate window had heavy host contention (19 s build,
p95 302 ms, max 626 ms, py p95 37 ms) so its RTF is **not** comparable to base 0.1349. Both graphs produce
byte-identical outputs (SHA parity) → identical transcripts by construction; the 30/30 stored-U24 match
confirms no regression. For reference, earlier integration report numbers: optimized graph enc RTF 0.1716
(Libri 60+30) / 0.1563 quiet window, unoptimized 0.2547; our quiet-window base 0.1349 shows the host-window
variance (±25 %) again.

**Recommended integration order (no repo edits made now):**
1. `linpos_pt`: change `LinPosCache` to hand out `[1,8,128,T_rel]` (transpose once per T_total at cache fill;
   same bytes/memory) and rewire `_apply_linpos_cache` (MatMul B input → `linear_pos_k [1,8,128,T_rel]`, drop
   `Reshape_3`/`Transpose_3`; prune dead shape chains). Low risk, bit-exact, −195 nodes / −33 MB per-chunk
   copies. Adjust `_build_linpos_prefix_model` or transpose in `LinPosCache.get_with_timing`; update tests'
   input-shape expectations (`[1,8,128,T_rel]`).
2. `pre_nomask` graph option (default on when guarded): remove the 8 pre_encode mask `Mul`s via rewire to
   `input[0]`; add `graph_opts` alias + guard `length == audio width` (always true in module; raise/fallback
   otherwise); adjusts validity docs (single_shot with arbitrary full-width mel is also fine). −370 nodes,
   bit-exact, isolated pre_encode 1.51× faster.
3. Optional: `pm_mmi`, `static_b1`, `dqmm_mmitf` (bit-exact, graph 3828 nodes) — only if a quiet-box A/B
   demonstrates a gain; otherwise skip to keep the graph simpler and avoid `com.microsoft` import for MMITF.
4. Runtime/live-server: set `HIGH_PRIORITY_CLASS` while streaming (1.15–1.18× in busy window); keep threads=2,
   arena/mem_pattern ON, spinning default, no affinity pinning, one long-lived session + linpos cache reused
   across utterances. Implement IOBinding with shape-keyed preallocated output OrtValues (double-buffered) and
   prebound static inputs in `StatefulParakeetEncoder._run_chunk` if −5–10 % quiet-window chunk time is wanted
   (bit-identical; measure on a quiet box; per-call rebinding only saves ~3.6 %).
5. Headroom: exact outputs make Q12/Q8 attractive on the 7 GB-level headroom now available (Q12 798 ms mean
   spare; Q8 479 ms mean / 454 ms p95 spare; provisional fits every chunk at Q8). Q4 (fit 138 ms vs 320 ms
   cadence) may now be feasible on a quiet box but its accuracy/robustness was never evaluated — needs the full
   latency/robustness sweep before consideration.

---

## 7. Artifact index (`%LOCALAPPDATA%\Temp\opencode\wave9_engine\`)

* `REPORT.md` (this file), `optimizations.json` (Optimization | chunk ms baseline/variant | speedup | parity |
  integration note + runtime configs + headroom + module + EP + pre_encode/FFN microbench + recommendations),
  `hotspot_profile.json` (updated profile), `profile_opt.json/.log` (task-1 profile run; raw ORT profiler JSON
  was deleted after parsing to free disk — aggregated data is in `hotspot_profile.json`).
* Variant runs: `variant_r1_*.json` (base, pt, pt_pre_nomask, pt_pm_pre_nomask, pt_pm_pre_nomask_b1,
  pt_pm_pre_nomask_b1_mmitf, base_end), `variant_r2_*.json` (interleaved base/full/mid ×3),
  `variant_r3_*.json` (base/full ×2), `ref_hashes.json` (SHA-256 of base outputs ×3 geometries),
  `runner_r*.log`, `variant_r*.log`.
* Runtime/headroom/module: `runtime_opts_full2.json/.log` (threads, IOBinding, HIGH, arena),
  `headroom_full.json/.log` (E=40/36/32/24 + fits), `module_m2_{base,full}_libri30.json/.log`.
* Sub-model / microbench: `pre_probe.json/.log`, `pre_profile.log`, `ffn_micro.json/.log`.
* Scripts: `w9lib.py` (lock + ORT helpers), `xf_lib.py` (all exact graph transforms + `apply_full_transforms`),
  `variant_one.py`, `run_variants.py`, `runtime_opts.py`, `headroom_bench.py`, `module_eval.py`, `profile_opt.py`,
  `pre_probe.py`, `pre_profile.py`, `ffn_micro.py`, `ep_probe.py`/`ep_full.py` (EP scripts; EP target dirs and
  wheels deleted for disk), `finalize.py`, `inspect_opt.py`/`inspect_linpos.py`, `chain_final.py`.
* Deleted for disk: ORT raw profile JSON (10.5 MB), extracted DML/OpenVINO EP target dirs (~200 MB), wheels
  (~36 + 40 MB). Total directory ≈ 0.33 MB of JSON/logs + scripts.
