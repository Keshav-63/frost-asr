# Conv-cache + subsampling-cache graph surgery (Parakeet 0.6B v2 encoder.int8.onnx) — temp report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

All artifacts in `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\convsub` (no repo edits; no big onnx copies left, ~19 MB total).
Real audio: `testing_video_english_16k.wav`; mel from `preenc/mel_full.npy` (128x4338, 543 frames full; clip48 = first 384 mel = 3.84 s / 48 encoder frames; clip50 = 400 mel / 50 frames tail test).

## Scripts
| script | role |
|---|---|
| `build_enc_stream.py` | builds patched encoder in memory (`build_model()` / `build_bytes()`, 652.3 MB serialized, `onnx.checker` OK). Inputs: audio_signal, length, `sub_start` int64 [1], `conv_state_0..23` f32 [1,1024,4]. Outputs: outputs, encoded_lengths (patched `raw - sub_start`), `conv_state_next_0..23` [1,1024,4], debug pre_encode raw/sliced + per-layer norm_conv/Where/conv-branch. Edits: `Slice(pre_encode, starts=sub_start, axis=1)` rewires all 3 consumers (`/Shape`, layer0 FFN1 LN, layer0 Add); per layer `Concat(conv_state_k, Where_output)` axis=2 -> `Pad([0,0,0,0,0,4])` replaces `Pad(Where, [0,0,4,0,0,4])`; `conv_state_next_k = Slice(Concat(conv_state_k, Where), starts=-4, axis=2)` (= last 4 GLU frames for T>=4, stays 4 frames for T<4). Attention untouched. |
| `subsampling_test.py` | builds `pre_encode_stream.onnx` (4.4 MB: pre_encode_sub + Slice[:,1:,:]); `SubsamplingMelCache` runner caches last 8 raw mel frames; float64 emulation + ORT int8 Q sweep 1..32 on full 543-frame mel. |
| `conv_submodel_test.py` | float64 depthwise-k9 emulation (dequantized weights, real post-Where GLU) + extracts each layer's conv block from the real int8 graph as standalone patched submodel (single-shot & multi-chunk Q=8, carried left cache 4) on real activations from clip48 (`acts.npz`). |
| `full_encoder_test.py` | original encoder vs patched (in-memory) single-shot exactness; chunked Q=8/16 full encoder stream; tail T3=50 test; writes `acts.npz`, `full_results.json`. |
| `latency_bench.py` | minimal-output patched model (26 outputs, no debug), best-of-3 latency for Q=4/8/16 vs original; `latency_results.json`. |
| `dump_nodes.py`, `trace.py`, `show.py` | graph inspection helpers. |

## 1) Subsampling (pre_encode) streaming — protocol
- Chunk 0: **no left context** -> window = `[1,128,8*Q]` real mel, `sub_start=0` (no drop, Q frames), cache = last 8 raw mel frames.
- Steady state: window = `[cache(8 raw frames) | new 8*Q-block] = [1,128,8*(Q+1)]`, `sub_start=1` -> pre_encode emits Q+1, graph `Slice[:,1:,:]` drops first -> Q frames; cache = last 8 raw frames of block.
- Tail chunk: NO zero-padding; window = `cache(8) + actual remaining mel` (e.g. 24 frames for 16 remaining), `sub_start=1` -> emits `ceil(tail/8)` frames; `encoded_lengths == n_valid` every chunk.
- Why: zero-left-context causes frame 0 error max 294 (float64) because conv biases generate non-zero features in zero "valid" frames at intermediate stages; zero-padding a short tail makes last frame error 139.5 for the same reason.

Results (full 543-frame real mel):
| test | exact / frames | max abs diff | cos overall | cos min frame | rel L2 |
|---|---|---|---|---|---|
| float64 emul Q=1,2,4,8,16 (tol 1e-3 = f32 rounding of replica) | 543/543 all Q | 6.1e-4 | 1.000000 | 1.000000 | 2e-7 |
| int8 ORT Q=8 vs full-seq int8 | 0/543 | 74.95 | 0.999142 | 0.998229 | 0.0431 |
| int8 ORT Q=4 / Q=16 | 0/543 | 79.09 / 74.13 | 0.999167 / 0.999107 | 0.998229 / 0.998319 | 0.0426 / 0.0437 |
| baseline: float64 replica vs full-seq int8 | 0/543 | 68.32 | 0.999341 | 0.998790 | 0.0388 |
| protocol Q=8 chunk0 (no left ctx) cache==mel[:,56:64] | exact cache | 72.63 vs ref int8 | — | — | — |
| protocol Q=8 chunk1 (72 win, drop-first) cache==mel[:,120:128] | exact cache | 34.67 vs ref int8 | — | — | — |

Int8 chunked drift (~0.9991 cos, 75-94 max on full file) is the same magnitude as the int8-vs-float baseline = per-window DynamicQuantizeLinear input-scale noise, not a structural error.

## 2) Conv cache — float64 emulation (depthwise k=9, dequant weights, real Where GLU, clip48 T=48, Q=8)
All 24 layers: single-shot (cache zeros) max diff **0.0**; multi-chunk interior max diff **0.0**; final-chunk edge (true sequence end, right zeros match full Pad) **0.0**; non-final right-edge boundary error:
| layer | peak | edge max (pos 4/5/6/7 = missing 4/3/2/1 future frames) |
|---|---|---|
| 0 | 48.25 | 54.87 (17.16 / 21.58 / 34.35 / 54.87) |
| 1 | 44.53 | 37.80 (0.02 / 0.03 / 36.39 / 37.80) |
| 5 | 5.49 | 3.81 (1.57 / 2.18 / 2.60 / 3.81) |
| 11 | 5.80 | 3.73 (1.29 / 1.82 / 2.82 / 3.73) |
| 17 | 7.09 | 4.96 (1.90 / 2.90 / 3.87 / 4.96) |
| 23 | 7.57 | 3.20 (0.58 / 2.64 / 3.20 / 2.60) |
| all 24 | — | range 0.0616 .. 54.87 (layer 22 tiny: 0.0616) |

## 3) Conv cache — patched int8 graph (per-layer conv submodel, real activations, Q=8)
- Single-shot (cache_len=0, zeros) vs full-sequence conv branch: **0.0 exact for all 24/24 layers**; state_next slice error **0.0 all layers**.
- Multi-chunk carried left cache vs full-sequence:
| layer | interior max (DQL drift) | right-edge non-final max (boundary) | final-chunk edge max (end) | interior rel_peak |
|---|---|---|---|---|
| 0 | 40.85 | 338.61 | 40.80 | 3.8% |
| 1 | 0.37 | 1.70 | 0.12 | 2.3% |
| 5 | 1.10 | 15.48 | 0.96 | 5.2% |
| 11 | 0.71 | 14.09 | 0.68 | 3.1% |
| 17 | 0.91 | 15.93 | 0.75 | 4.7% |
| 23 | 8.55 | 26.42 | 2.75 | 1.7% |
| all 24 | 0.37 .. 40.85 | 1.70 .. 338.61 | 0.12 .. 40.80 | 1.4% .. 9.1% |
(Layer 22 edge 2.32 ≈ interior 2.43: its boundary weights are tiny as float emulation shows.)
Interior int8 drift is per-chunk DynamicQuantizeLinear re-quantization; float64 emulation proves structural exactness 0.0 interior, single-shot 0.0, final-end 0.0.

## 4) Full patched encoder on real audio (clip48, 4 threads, in-memory model)
| check | result |
|---|---|
| single-shot patched (sub_start=0, conv_state=0) vs original `outputs` | **max abs diff 0.0 (bit-exact)**, encoded_lengths [48] equal |
| single-shot pre_encode raw/sliced vs pre_encode_sub | 0.0 / 0.0 |
| single-shot conv_state_next_k vs Where last 4 | 0.0 all 24 |
| chunked Q=8: graph Slice exactness (`pre_encode_out == raw[:,1:]`) / state_next slice error / shape errors / encoded_lengths | 0.0 / 0.0 / [] / [8,8,8,8,8,8] |
| chunked Q=8 pre_encode emitted vs clip48 int8 ref | cos 0.999392, cosmin 0.998558, max 36.51, rel 0.0350 |
| chunked Q=16 pre_encode emitted vs clip48 int8 ref | cos 0.999513, cosmin 0.998876, max 30.70, rel 0.0313 |
| tail T3=50 Q=8: chunks (k0,n_valid,mel_win,sub_start) | (0,8,64,0) + 5x(8..40,8,72,1) + (48,2,24,1); shape_errs [], slice 0.0, state 0.0, pre_encode cos 0.999389, max 36.51 |
| chunked final encoder output vs full-sequence original (attention chunk-local, no KV cache) | Q=8 cos 0.322 (cosmin -0.029, rel_l2 1.027); Q=16 cos 0.547 (rel_l2 0.856) — expected divergence from uncached attention, not conv cache |
| per-layer conv-branch cos vs full-seq (Q=8) | L0 0.913, L1 0.993, L5 0.764, L11 0.527, L17 0.476, L23 0.935 (layer0 conv-branch interior max 182.7, right-edge 360.0; includes layer0 attention divergence, so not a clean conv metric — submodel table above isolates conv) |

## 5) Per-chunk latency (4 threads, minimal-output patched graph, best-of-3 passes; shared/noisy machine)
| run | chunks | chunk audio | ms/chunk mean (best-of-3) | p50 / p95 | total best | RTF (mean / total) |
|---|---|---|---|---|---|---|
| original single-shot (2 outputs) | 1 (48 fr) | 3.84 s | 454 ms (443-476) | — | 443 ms | 0.118 |
| patched single-shot (26 outputs) | 1 (48 fr) | 3.84 s | 463 ms (424-497) | — | 424 ms | 0.121 |
| patched chunked Q=4 | 12 | 0.32 s | 108.6 ms | 111.1 / 128.4 | 1493 ms | 0.339 / 0.389 |
| patched chunked Q=8 | 6 | 0.64 s | 224.5 ms | 226.8 / 238.6 | 1406 ms | 0.351 / 0.366 |
| patched chunked Q=16 | 3 | 1.28 s | 315.3 ms | 325.4 / 330.1 | 946 ms | 0.246 / 0.246 |
Debug-output session (100 outputs) Q=8 mean 204 ms / total 1227 ms; Q=16 mean 258 ms / total 774 ms (earlier run, noise). Pre_encode subgraph 1-thread end-to-end on 543 frames: Q=8 ~13-35 ms/chunk (p95 71), Q=16 ~32-43 ms/chunk.

## 6) Obstacles / notes
1. First chunk needs real boundary (sub_start=0, 8*Q mel, no left cache); zero left cache biases frame 0 by ~294.
2. Last partial block must not be zero-padded to 8*Q (trailing valid zeros bias last frame by 139.5); feed cache+actual tail, window length not 8*(Q+1). Requires runner to know final chunk (available since streaming input ends) or a "partial/last" flag.
3. Int8 DynamicQuantizeLinear per-tensor noise at every chunk boundary (pre_encode ~0.9991 cos; conv submodel interior up to 40.85 layer0); structural exactness only in float emulation / single-shot int8 (0.0).
4. Depthwise kernel 9 right lookahead 4: with right zero pad, last 4 frames of each non-final chunk have boundary error (layer0 float peak 48.2, edge 54.9; int8 submodel edge 338.6). Q=8 -> 50% frames at right edge; Q=16 -> 25%; true sequence end is exact (right zeros match full Pad). Right-lookahead window (4 extra encoder frames) or overlap-discard not implemented.
5. Attention stays unmasked whole-attention inside the chunk (no KV cache), so end-to-end chunked encoder output is NOT equivalent to full-sequence (cos 0.32-0.55) and per-layer conv-branch divergence for layers >0 is dominated by chunk-local attention. Full streaming encoder needs the per-layer KV cache work; per-layer conv submodel tests isolate conv cache exactness.
6. ORT prints non-fatal `[W:onnxruntime ExecutionFrame::AllocateMLValueTensorPreAllocateBuffer] Shape mismatch attempting to re-use buffer {1,9,1024} != {1,8,1024}` when debug outputs with different T (raw pre_encode T+1 vs emitted T) are graph outputs; outputs still exact.
7. Disk was tight (~0.6-0.8 GB free): patched 652 MB encoder kept in RAM bytes (no temp file saved); temp dir ~19 MB (acts.npz 14.6 MB + pre_encode_stream.onnx 4.4 MB + JSONs/scripts).
8. `sub_start` is a [1] int64 graph input used as Slice starts and subtracted from encoded_lengths; ORT accepts dynamic starts. `conv_state_next` uses Slice(Concat(cache, Where), -4) which equals last 4 GLU frames for Q>=4 and stays [1,1024,4] for short tail chunks.
