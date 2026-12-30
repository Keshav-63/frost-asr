# All-24-layer KV-cache attention surgery + verification (temp artifacts only, no repo edits)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Dir: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\kvcache_all\`

## 1. Patched model (all 24 layers)

Built by `build_all_cached.py` from `models-native/parakeet06b-v2/encoder.int8.onnx` (622.1 MB, 3.8–10.5 s,
onnx.checker + ORT pass). **The 622 MB copy was deleted after verification per disk constraint**; regenerate with
`python C:\Users\Keshav suthar\AppData\Local\Temp\opencode\kvcache_all\build_all_cached.py`.

Graph surgery (verified structurally, `build_stats.json`):
- 48 new graph inputs / 48 new outputs:
  - inputs (ordered): `audio_signal [B,128,T_mel]`, `length [B]`, `attn_mask bool [B,1,T_new,T_total]` (True=masked),
    `cache_len int64 []` (0-D scalar), then for k=0..23: `past_key_k [B,8,128,T_past]`, `past_value_k [B,8,T_past,128]` (52 inputs).
  - outputs: `outputs [B,1024,T_new]`, `encoded_lengths [B]`, then for k=0..23:
    `present_key_k [B,8,128,T_total]`, `present_value_k [B,8,T_total,128]` (50 outputs).
- `kvcache/Add_total_len`: `Add(/Gather_output_0, cache_len) -> kvcache/T_total`; `/pos_enc/Sub` and `/pos_enc/Add`
  input[1] rewired from `/Gather_output_0` to `kvcache/T_total` (shared pos slice length 2*T_total-1 for all layers).
- For every layer k=0..23: `kvcache/Concat_key_k = Concat(past_key_k, /layers.k/self_attn/Transpose_5_output_0, axis=3)`
  -> `present_key_k`; `kvcache/Concat_value_k = Concat(past_value_k, /layers.k/self_attn/Transpose_output_0, axis=2)`
  -> `present_value_k`; `MatMul_1` input[1] -> `present_key_k`; `MatMul_2` input[1] -> `present_value_k`.
- All 48 `Cast_1`/`Cast_2` (24 layers × 2) input[0] -> single `attn_mask` (0 remaining consumers of shared old mask).
- Counts: 48 Casts, 24 key Concat, 24 value Concat, 24 MatMul_1, 24 MatMul_2.

Note on shapes: encoder subsamples mel frames ×8 (`audio_signal` length `8*T_new` gives `T_new` encoder frames).
640 mel frames -> T=80 encoder frames; T=64 needs 512 mel frames.

## 2. Verification results (ORT CPU, real speech only)

Real audio: `testing_video_english_16k.wav`, sherpa 128-mel pop-norm (`prepare_audio.py`):
`real_mel_512.npy` (512 mel -> T=64) and `real_mel_640.npy` (640 mel -> T=80).

| test | config | result |
|---|---|---|
| One-shot identity, all 24 layers (`ref_results.json`) | cache_len=0, T_past=0, empty cache, attn_mask all False, T=64 and T=80, **cached model vs original encoder** | **0.0 max_abs** both (outputs bit-exact; present_key/value shapes `[1,8,128,T]`/`[1,8,T,128]` ok all 24 layers) |
| Whole-sequence masked-window ref (`ref_results.json`) | `causal_mask_experiment.py --L 32 --R 16` model vs cached model one-shot cache_len=0 with full `[1,1,T,T]` L32/R16 mask, T=64 and T=80 | **0.0 max_abs** both (cached one-shot with mask is identical to patched-mask model) |
| **All-layer attention-cache exactness** (`convin_fixdql_results.json`) | Fixed whole-run DQL scales (all 217 DQLs replaced by QuantizeLinear with whole-run scale/zp), whole-run pre_encode features + whole-run per-layer ConvModule outputs injected; **causal window L=32,R=0**; chunks T_new=16 ×4 (cache_len 0/16/32/48, T_past 0/16/32/48), masks `[1,1,16,16/32/48/64]`; **chunked vs whole-sequence** | **0.0 max_abs / 0.0 mean / 0.0 rel** for all 64 frames; per-chunk max_abs `[0.0,0.0,0.0,0.0]`; final `present_key_k`/`present_value_k` vs whole-run cache **0.0 for every layer k=0..23** (key and value) |
| Int8 DQL-only drift, same isolated setup, default DQL (`convin_default_results.json`) | Same injected features/conv outputs, causal R0, chunked 4×16 with dynamic per-chunk DQL vs whole | max_abs **0.02810**, mean_abs **0.002442**, **4.69 % of peak** (peak 0.5995); per-chunk max_abs `[0.02810, 0.01607, 0.02360, 0.01705]` |
| Requested raw-audio chunked, L=32,R=16 (`chunk_raw_results.json`) | audio_signal chunks `[1,128,128]` (16 enc frames each), cache growing, global-position mask R16; vs whole L32/R16 masked ref | **DOES NOT MATCH**: T=64 overall max_abs **0.8280** (mean 0.0535, 117.3 % of ref peak 0.7061); per-chunk max_abs `[0.8280,0.6402,0.7341,0.5164]`. T=80 (5 chunks): max_abs 0.7965, rel 1.1257; per-chunk `[0.7965,0.6566,0.7638,0.5577,0.3201]` |
| Raw-audio chunked causal L=32,R=0 (`chunk_raw_results.json`) | same but R=0 | **DOES NOT MATCH**: T=64 max_abs 0.6362 (106 % peak), per-chunk `[0.5375,0.5172,0.6362,0.5993]` |

### Why raw-audio chunked ≠ whole (3 independent causes beyond the attention surgery)
1. **Per-layer ConvModule (depthwise k=9, Pad 4 left+right) is not cached.** Layer 0 K/V cache is exact; layer 1 K/V differs
   by 1.27 (11.4 % of peak) even with fixed DQL, because chunked layers run the conv module on 16 frames with local padding
   (`fixdql_results.json`, `layer_probe_out.txt`). Injecting whole-run conv outputs makes chunked R0 exactly 0.0.
2. **pre_encode subsampling conv (ConvInteger pads [1,1,1,1], stride 2 ×3) is not cached.** Whole vs raw-chunk pre_encode
   features differ up to 381.6 / 1931 = 19.8 % of feature peak at T=64 and 433.9 / 1944 = 22.3 % at T=80 (chunk starts)
   (`featin_results.json`, `pre_encode_whole_vs_rawchunks_*`). Feeding whole-run features removes this cause.
3. **R=16 right lookahead semantics.** Whole-sequence L32/R16 lets early queries attend up to 16 future keys that do not
   exist in cache when that chunk is processed (e.g. query 0 attends keys 0..16 in whole, only 0..15 in chunk 0). Pure
   sequential cache cannot reproduce whole-sequence rows for early chunks with R>0; causal R=0 (or delayed/recomputed
   lookahead) is required for streaming equality.
4. **Int8 DQL per-chunk re-quantization:** even with 1–3 removed, default dynamic int8 drifts 4.69 % of peak end-to-end
   across 24 layers (layer-0 alone was ~0.3–0.4 %); fixed whole-run DQL scales give exact 0.0.

## 3. Timings (`timing_arena_results.json`; ORT CPU 4 intra threads, arena/mem_pattern default on, 15 reps, warmup 3)

| workload | whole encode | chunked (per-chunk median) |
|---|---|---|
| 512 mel (T=64), original encoder whole | 0.3844 s (mean 0.391, min 0.369) | — |
| 512 mel (T=64), cached model one-shot with R16 whole mask | 0.3791 s (min 0.343) | 4×16 frames: `[0.1185, 0.1252, 0.1318, 0.1326]` s, total median **0.5172 s** (min 0.463) |
| 640 mel (T=80), original encoder whole | 0.4658 s (mean 0.485, min 0.453) | — |
| 640 mel (T=80), cached model one-shot with R16 whole mask | 0.4397 s (min 0.424) | 5×16 frames: `[0.1159, 0.1236, 0.1303, 0.1327, 0.1419]` s, total median **0.6541 s** (min 0.592) |

Chunked total is slower than whole at T=16 chunks (per-call/per-layer + cache copy overhead; attention matrix is tiny).
With arena disabled (`timing_results.json`): cached whole T64 1.0165 s, chunked total 1.4018 s; T80 whole 1.2636 s, chunked 1.7778 s.

## 4. Scripts
- `build_all_cached.py` — all-24-layer surgery + structural checks -> `enc_all_cached.onnx` (regenerate; deleted after tests)
- `kvcommon.py` — masks (`whole_mask`, `chunk_mask`, True=masked), cached/orig run helpers, stats, sessions
- `prepare_audio.py` — real 512/640 mel features from repo wav -> `real_mel_512.npy`, `real_mel_640.npy`
- `ref_whole.py` — original refs, runs original `causal_mask_experiment.py --L 32 --R 16` temp model, one-shot checks, R0 refs
- `chunk_raw.py` — raw-audio chunked R16/R0 runs on cached model -> `chunk_raw_results.json`
- `build_diag.py` (creates small `prefix_preencode.onnx` 4.2 MB; full diagnostic models deleted)
- `test_features.py` — pre_encode edge-effect + feature-injected chunked R16/R0 -> `featin_results.json`
- `layer_probe.py` — per-layer K/V divergence whole vs chunked -> `layer_probe_out.txt`
- `fixdql_extract.py`, `fixdql_build.py`, `fixdql_test.py` — locate conv-module cause; extract all 217 whole-run DQL scales -> `dql_fixed_values.npz`
- `extract_convout.py` — whole-run per-layer conv outputs -> `convout_whole_R0_T64.npy`
- `build_convin_fixdql.py` + `convin_test_fixdql.py` — **0.0 exactness proof** -> `convin_fixdql_results.json`
- `build_convin_default.py` + `convin_test_default.py` — DQL-only drift -> `convin_default_results.json`
- `timing_bench3.py` — final timings (arena on) -> `timing_arena_results.json`; `timing_bench2.py` arena off -> `timing_results.json`

## 5. Cleanup
All big diagnostic/masked/patched onnx copies (622 MB, 618 MB, 545 MB etc.) deleted. Dir now ~13 MB (scripts, jsons,
small npys, `prefix_preencode.onnx` 4.2 MB). Free disk after cleanup 1.27 GB (down from 1.81 GB before session;
pagefile.sys grew during ORT runs).
