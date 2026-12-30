# Layer-0 KV-cache attention surgery spec + equivalence results (Parakeet 0.6B v2 encoder.int8.onnx)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

All artifacts in `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\kvcache_proto\`. No repo edits.

## 1. Model facts (original graph, 6118 nodes, opset 17, ir 8)

- Attention input (layer 0): `/layers.0/norm_self_att/LayerNormalization_output_0` = `x_norm` (B, T, 1024), computed from `/layers.0/Add_output_0` (= pre_encode out + 0.5*FFN1(pre_encode out)).
- Heads: H=8, head dim D=128, d_model=1024, scale const 11.313708 = sqrt(128).
- Shared-constant relpos/mask nodes live once under `/layers.0/...` and are consumed by all 24 layers (e.g. `/pos_enc/Slice_output_0`, `/pos_enc/Slice_output_0_quantized`, `/layers.0/self_attn/Unsqueeze_35_output_0` mask, `/layers.0/self_attn/Constant*`, `Concat_3`, `Concat_4`).
- Sinusoidal relpos table: Constant node `Constant_2339` -> `onnx::Slice_1244`, shape (1, 9999, 1024), center index 4999 = distance 0 (max_len=5000).
- `/pos_enc/Slice` (node 2596) slices axis 1: start = 5000 - T, end = (5000 + T) - 1, step 1 -> (1, 2T-1, 1024), P_T[m] = table[5000 - T + m].

## 2. Exact edits (applied in build_full_cached.py; temp copy enc_l0cached.onnx)

### New graph inputs (appended after audio_signal, length)
| name | type | shape | meaning |
|---|---|---|---|
| `past_key` | float32 | [B, 8, 128, T_past] | cached K in K^T-per-head layout (= `Transpose_5_output_0` layout), T_past = cache_len |
| `past_value` | float32 | [B, 8, T_past, 128] | cached V (= `Transpose_output_0` layout) |
| `cache_len` | int64 | [] scalar (MUST be 0-D) | T_past |
| `attn_mask` | bool | [B, 1, T_new, T_total] | True = masked (scores -> -10000, probs -> 0). All-False for unpadded full-prefix attention. |

### New graph outputs (appended)
| name | type | shape | meaning |
|---|---|---|---|
| `/layers.0/norm_self_att/LayerNormalization_output_0` | float32 | [B, T_new, 1024] | layer-0 attention input (test/debug) |
| `/layers.0/self_attn/linear_out/MatMul_output_0` | float32 | [B, T_new, 1024] | layer-0 attention output (post linear_out, pre residual Add_1) |
| `kvcache/present_key` | float32 | [B, 8, 128, T_total] | combined K cache = Concat(past_key, Transpose_5) |
| `kvcache/present_value` | float32 | [B, 8, T_total, 128] | combined V cache = Concat(past_value, Transpose) |

### New nodes (3)
| name | op | inputs | output | attrs |
|---|---|---|---|---|
| `kvcache/Add_total_len` | Add | `/Gather_output_0` (T_new, int64 scalar, already exists: Shape(pre_encode_out)[1]), `cache_len` | `kvcache/T_total` | inserted right after `/Gather` |
| `kvcache/Concat_key` | Concat | `past_key`, `/layers.0/self_attn/Transpose_5_output_0` (B,8,128,T_new) | `kvcache/present_key` | axis=3; inserted before `MatMul_1` |
| `kvcache/Concat_value` | Concat | `past_value`, `/layers.0/self_attn/Transpose_output_0` (B,8,T_new,128) | `kvcache/present_value` | axis=2; inserted before `MatMul_1` |

### Modified nodes (6 layer-0 / pos_enc nodes; no other nodes touched)
| node name | original inputs | new inputs |
|---|---|---|
| `/pos_enc/Sub` | `/pos_enc/Constant_output_0` (5000), `/Gather_output_0` (T_new) | `/pos_enc/Constant_output_0`, `kvcache/T_total` -> start = 5000 - T_total |
| `/pos_enc/Add` | `/pos_enc/Constant_1_output_0` (5000), `/Gather_output_0` | `/pos_enc/Constant_1_output_0`, `kvcache/T_total` -> end = (5000 + T_total) - 1 |
| `/layers.0/self_attn/Cast_1` | `/layers.0/self_attn/Unsqueeze_35_output_0` | `attn_mask` |
| `/layers.0/self_attn/Cast_2` | `/layers.0/self_attn/Unsqueeze_35_output_0` | `attn_mask` |
| `/layers.0/self_attn/MatMul_1` | `Transpose_1_output_0` (Q_u^T), `Transpose_5_output_0` (K_new^T) | `Transpose_1_output_0`, `kvcache/present_key` -> (B,8,T_new,T_total) |
| `/layers.0/self_attn/MatMul_2` | `Where_1_output_0` (probs), `Transpose_output_0` (V_new) | `Where_1_output_0`, `kvcache/present_value` -> (B,8,T_new,128) |

### Unchanged nodes that adapt automatically (why rel_shift needs zero edits)
- `/pos_enc/Slice_output_0` becomes (1, 2*T_total-1, 1024) -> DQL -> `/layers.0/self_attn/linear_pos/MatMul_quant` -> `Reshape_3` (shape Concat_3 = [Shape(pos_slice)[0]=1, -1, 8, 128]) -> `Transpose_3`: P_total^T (1, 8, 128, 2*T_total-1).
- `/layers.0/self_attn/MatMul` (rel term): Q_v^T (B,8,T_new,128) x P_total^T -> raw (B,8,T_new, 2*T_total-1).
- rel_shift chain `/layers.0/self_attn/Pad` (pads `Cast_output_0` = [0,0,0,1,0,0,0,0]: prepend one zero on last dim -> 2*T_total), `Reshape_6` (shape [B,8,-1,Gather_4] with Gather_4 = Shape(raw)[2] = T_new -> (B,8,2*T_total,T_new)), `Slice_1` (axis 2 from 1 -> (B,8,2*T_total-1,T_new)), `Reshape_7` ([B,8,T_new,2*T_total-1]), `Slice_3` (axis 3, start 0, end = `Unsqueeze_34` from `Shape_6`=Shape(MatMul_1_output_0) last dim = T_total -> (B,8,T_new,T_total)).
- Resulting rel-pos score: bd[i,j] = raw[i, j + T_new - 1 - i] = (q_v[p_i]) . P_total[j + T_new - 1 - i]; P_total[m] = table[5000 - T_total + m] => table index = 5000 - T_total + j + T_new - 1 - i = 4999 - ((cache_len + i) - j) = 4999 - (p_i - j). Exact signed distance of global query position p_i = cache_len + i to key j (0..T_total-1).
- Score/softmax path unchanged: Add_2 -> Div (sqrt128) -> Where (Cast_1, -10000) -> Softmax(-1) -> Where_1 (Cast_2, 0.0) -> MatMul_2 -> Transpose_6 -> Reshape_8 ([B,-1,1024]) -> DQL -> linear_out.

### Call protocol
Chunk 1: past_key (B,8,128,0), past_value (B,8,0,128), cache_len=0, attn_mask (B,1,T1,T1) [all False or pad columns].
Each chunk: out, present_key, present_value = run(x_chunk, ..., past_key, past_value, cache_len, attn_mask(B,1,T_new,T_total)); next past_* = present_*; cache_len += T_new.
Table limit: T_total <= 5000 (negative slice start if exceeded).

## 3. Numerical test results (ORT CPU, float32)

Data: real activations from extracted encoder prefix (`prefix_l0input.onnx`, audio (1,128,640) randn*0.3, length 640 -> T=80; x_norm std 0.067; mask all-False), plus synthetic LN-like inputs (std 1) for edge cases.

| test | config | max abs diff | notes |
|---|---|---|---|
| Full temp copy `enc_l0cached.onnx`, cache_len=0, empty cache, one shot T=80 | vs unmodified extracted pieces | **0.0** | x_norm, layer0 attn out, present_key, present_value all bit-exact; onnx.checker+ORT pass |
| Extracted orig int8 vs float-weight (dequant weights) full T=80 | real act | 3.225 | 0.40% of peak (810); baseline int8 quantization noise |
| Identity: cached graph (int8 & f32) cache_len=0 vs orig same precision | real act T=80 | **0.0** | bit-exact |
| Chunked f32 [30,30,20] vs orig f32 on prefix T_c (each chunk) and full-seq last chunk | real act | **0.0** all 3 chunks | bit-exact; final cache == full K_t/V_t (0.0) |
| Chunked f32 [40,40], masked pad columns, T_new=1 edge chunks [1,1,28,1,29], B=2 | synthetic | **0.0** vs prefix refs; masked full-seq last chunk 0.0 | exact for all |
| Chunked int8 [30,30,20] or [40,40] vs orig int8 on prefix / full-seq last chunk | real act | chunk0: 0.0; chunk1: max 2.95 (0.36% peak); chunk2/last: max 1.83 (0.23% peak) | per-chunk DynamicQuantizeLinear re-quantization of x_norm and attn_out; same magnitude as int8-vs-float (0.40%) |
| Chunked int8 with fixed DQL scale/zp (QuantizeLinear with full-run scale/zp) | real act [30,30,20] | **0.0** vs fixed-DQL orig on prefix; last chunk vs unmodified orig int8 full seq: **0.0** | proves cache/relpos/int8 ops exact; DQL per-chunk scale is sole drift source |
| Masked cached keys f32 [24,16,20], pad cols [0,1,17,18,35] | real act | 0.0 vs masked orig on prefix; last chunk vs masked full-seq rows 0.0 | earlier chunks differ from full only because full attention is non-causal |

## 4. Obstacles / notes
- Full attention is bidirectional: chunked-with-cache row equivalence is exact vs full-sequence attention over the prefix of length T_c (and the newest chunk equals full-sequence rows for its positions). Earlier chunks cannot equal full-sequence rows (they have not seen future chunks); that is inherent streaming semantics, not a bug. If strict causality inside the new chunk is wanted, set upper-triangular `attn_mask[:, :, i, cache_len+i+1:] = True`.
- DynamicQuantizeLinear is per-tensor; chunked int8 changes scale/zp per chunk for x_norm and attn_out, giving ~0.2-0.4% peak drift vs full-prefix int8 (fixed-scale test: 0.0). For full streaming encoder this drift exists at every layer.
- Temp copy changes shared `/pos_enc/Slice` length for ALL 24 layers: valid for one-shot (cache_len=0) and layer-0 outputs; layers 1..23 remain non-cached, so full chunked encoder output is NOT equivalent until all layers get per-layer K/V cache concat + cache-aware masks (same pattern per layer k: Transpose_5/Transpose -> Concat with past_key[k]/past_value[k]; MatMul_1/MatMul_2 rewired; Cast_1/Cast_2 use cache-aware mask; shared pos_enc slice then already works for all layers).
- `attn_mask` replaces shared `Unsqueeze_35_output_0` only for layer 0's Cast_1/Cast_2; other layers still use old mask.
- Conv/depthwise-conv/subsampling/FFN/mel caching not addressed (separate from this layer-0 attention prototype).

## 5. Files
- build_full_cached.py -> enc_l0cached.onnx (622 MB temp copy, tested single-shot)
- build_standalone.py -> orig_l0attn.onnx (44 MB exact layer-0 attention subgraph)
- build_cached.py -> orig_l0attn_f32.onnx, cached_l0attn.onnx, cached_l0attn_f32.onnx
- build_prefix.py -> prefix_l0input.onnx (12 MB, audio_signal/length -> layer0 x_norm, mask)
- run_tests.py -> test_results.json (synthetic)
- real_act_tests.py -> real_act_results.json (real activations)
- fixed_dql_test.py -> fixed_dql_results.json (fixed-DQL proof + masked full-ref)
- test_full_cached.py -> full_cached_test_results.json
