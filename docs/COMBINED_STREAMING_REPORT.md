# Combined stateful streaming Parakeet-0.6B-v2 encoder — build, verification, streaming WER/CER

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp dir: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\combined_stream\` (no repo edits, no big onnx
on disk; model built as in-memory bytes, deleted after session creation). Threads = 2 (intra_op=2,
inter_op=1) for all ORT encoder/decoder/joiner sessions. Shared `heavy_eval.lock` used for all evals.

## Scripts
| file | role |
|---|---|
| `combined_lib.py` | **combined graph surgery** `build_model()/build_bytes()` (convsub slice + conv_state_k x24 + all-24-layer KV cache + optional static-DQL patch + optional `lookahead_q` variant), ORT session/mask helpers, `TDTDecoder`, `IncrementalTDT`, `CombinedStreamer.run()` (as-specified schedule) and `run_lookahead()` (experimental conv right-lookahead), mel frontend, Libri loader. |
| `verify_combined.py` / `verify_results.json` | STEP 1 checks: onnx.checker, single-shot bit-exactness vs original encoder, streaming smoke. |
| `eval_combined.py` | STEP 3 evaluation of the as-specified combined graph (dynamic or TV-static DQL) on Libri 60+30. |
| `eval_lookahead.py` | bonus evaluation of the conv right-lookahead variant (`lookahead_q=16`). |
| `eval_baseline.py` | matched whole-file single-shot baselines with the same manual frontend/TDT harness. |
| `diag2.py`, `diag3.py`, `diag_lookahead.py`, `diag_la_variants.py`, `diag_stream.py` | diagnostics isolating attention pattern vs conv-cache boundary vs DQL drift. |
| `summarize.py`, `showlog.py` | JSON/log summarizers. |
| `eval_dynamic.json`, `eval_static.json`, `eval_lookahead_dynamic.json`, `eval_lookahead_static.json`, `eval_baseline.json` | per-config + per-utterance results (refs, hyps, frames, chunk timings, token counts). |

## 1. Combined graph (as specified)
Merges `convsub/build_enc_stream.py` (sub_start slice of `/pre_encode/out/Add_output_0` + per-layer
depthwise-conv left cache) and `kvcache_all/build_all_cached.py` (all-24-layer KV cache) onto
`models-native/parakeet06b-v2/encoder.int8.onnx`, in memory only.

- **Order-critical detail**: convsub patch applied first rewires all 3 consumers of raw pre_encode
  (`/Shape`, `/layers.0/norm_feed_forward1/LayerNormalization`, `/layers.0/Add`) to
  `convsub/pre_encode_out` (post-slice). `/Gather` reading `/Shape_output_0` therefore yields
  **T_new = Q (post-slice)**; `kvcache/Add_total_len = Add(/Gather_output_0, cache_len) -> kvcache/T_total`
  feeds `/pos_enc/Sub` and `/pos_enc/Add`, so T_total = T_new + cache_len = cache_len + Q.
- New inputs (77 total): `audio_signal[B,128,T_mel]`, `length[B]`, `sub_start int64[1]`,
  `conv_state_0..23[1,1024,4]`, `attn_mask bool[B,1,T_new,T_total]` (True=masked), `cache_len int64[]`
  (0-D scalar), `past_key_0..23[B,8,128,T_past]`, `past_value_0..23[B,8,T_past,128]`.
- New outputs (74 total): `outputs[B,1024,T_new]`, `encoded_lengths[B]` (raw - sub_start),
  `conv_state_next_0..23[1,1024,4]`, `present_key_0..23[B,8,128,T_total]`, `present_value_0..23[B,8,T_total,128]`.
- Structural checks in build: 48 Cast_1/Cast_2 -> `attn_mask`; 24 key + 24 value Concat; MatMul_1/2 rewired;
  `conv_in_k = Concat(conv_state_k, Where_output_0)` -> Pad right 4; `encoded_lengths` Sub;
  `kvcache/T_total` has 2 consumers; `convsub/pre_encode_out` 3 consumers.
- `onnx.checker.check_model`: **OK** (~1.3–2 s). Build+serialize 652.3 MB bytes in ~4–6 s; ORT session
  from bytes in ~3 s.

### STEP 1 exactness (`verify_results.json`, dynamic DQL, combined vs original `encoder.int8.onnx`)
| check | utt0 (clean, 3.505 s, 351 mel, 44 fr) | utt1 (other, 2.095 s, 210 mel, 27 fr) |
|---|---|---|
| single-shot, cache_len=0, empty past, sub_start=0, conv_state=0, all-False attn_mask | **max_abs 0.0, mean 0.0, bit_exact True**; enc_len [44]; shapes ok | **max_abs 0.0, mean 0.0, bit_exact True**; enc_len [27]; shapes ok |
| streaming smoke Q=16 L=32 chunk_full | frames 44/44, chunks 3: (mel_win,T_new,T_total)=(128,16,16),(136,16,32),(103,12,44); incremental TDT == batch TDT True | — |

## 2. Streaming protocol implemented (`CombinedStreamer.run`)
- Frontend: `sherpa_logmel(128)` (frost.frontend.sherpa_mel, `normalize="none"`) + per-feature
  population norm over the utterance (same as sherpa harness / `chunked_masked_stream.mel_window`).
- Q=16 (or 8) frames/chunk = 8Q mel frames (1.28 s / 0.64 s). Chunk 0: window=8Q mel, sub_start=0.
  Steady/tail: window = last 8 raw mel frames cache + up to 8Q new raw mel frames, sub_start=1;
  T_new = ceil(win/8)-1 = ceil(new/8); no zero padding of tail; cache = last 8 raw frames of block.
- Masks (True=masked, global query q=cache_len+i, keys 0..T_total-1):
  - `chunk_full`: allow all k >= cache_len - L (all current-chunk keys + cached keys newer than L).
  - `sliding`: allow q-L <= k <= q (causal per query).
- Conv states and KV caches carried every chunk; `cache_len` int64 scalar = total emitted frames.
- Incremental greedy TDT (`IncrementalTDT`): joiner `encoder_outputs[1,1024,1]`,`decoder_outputs[1,640,1]`
  -> logits [1,1,1,1030]; blank=1024, durations 1025..1029; decoder LSTM state carried across chunks;
  tokens append-only, duration skips can cross chunk boundaries. Asserted equal to batch TDT on the
  first utterance of every set/config (all True). Emitted frame total == ceil(T_mel/8) for every utt.

## 3. WER/CER (Libri test-clean 60 + test-other 30 stride subset, frost.wer marks-kept normaliser)

| System | WER clean / other | CER clean / other |
|---|---|---|
| **Prior refs (not rerun)** direct whole-file int8 (sherpa) | 2.45% / 2.80% | 0.86% / 0.92% |
| Prior whole masked L=-1,R=16 | 3.07% / 3.46% | 1.53% / 1.34% |
| Prior chunked-window c2.0_l4.0_r3.2 | 3.59% / 4.12% | 1.73% / 2.16% |
| Matched manual harness: combined graph single-shot **whole** (all-False mask; = original encoder) | 2.54% / 2.31% | 0.96% / 0.75% |
| Matched manual harness: **one-shot block-chunk mask** Q=16,L=32 chunk_full (attention pattern of config A, no streaming cache/boundary) | 3.33% / 5.44% | 1.49% / 2.85% |
| **A — combined stateful Q=16 L=32 chunk-full (NeMo style), dynamic DQL — PRIMARY** | **46.28% / 48.43%** | **44.51% / 43.46%** |
| B — combined stateful Q=16 L=32 per-query sliding [p-L,p], dynamic DQL | 48.29% / 50.08% | 46.27% / 44.51% |
| C — combined stateful Q=8 L=32 chunk-full, dynamic DQL | 86.68% / 92.26% | 83.29% / 89.31% |
| A-static — combined Q=16 L=32 chunk-full, TV-calibrated static DQL (all 223 DQLs fixed) | 48.38% / 51.07% | 47.29% / 46.21% |
| B-static — combined Q=16 L=32 sliding, static DQL | 53.55% / 50.25% | 50.57% / 45.23% |
| *Bonus* LK4 — Q=16 L=32 chunk-full + conv lookahead 4 (lookahead keys masked), dynamic DQL | 11.57% / 11.37% | 8.28% / 8.17% |
| *Bonus* LK8 — Q=16 L=32 chunk-full + conv lookahead 8 (lookahead keys masked), dynamic DQL | 5.00% / 5.77% | 2.85% / 2.56% |
| *Bonus* LK8-static — same with TV-calibrated static DQL | 4.82% / 5.93% | 2.95% / 2.53% |

## 4. Encoder latency / RTF (threads=2, arena on, chunk-full/steady; per-utterance mels precomputed)

| Config | enc RTF clean / other | end2end RTF (enc+TDT) clean / other | chunk ms mean / p50 / p95 / max (clean) | chunk ms mean / p50 / p95 / max (other) | chunks (clean+other) |
|---|---|---|---|---|---|
| A (Q16 chunk_full) | 0.1226 / 0.1234 | 0.1257 / 0.1265 | 142.7 / 140.9 / 184.7 / 268.4 | 145.8 / 142.9 / 187.1 / 242.3 | 359 + 177 = 536 |
| B (Q16 sliding) | 0.1339 / 0.1270 | 0.1374 / 0.1302 | 155.8 / 150.1 / 210.0 / 550.3 | 150.0 / 147.2 / 202.8 / 301.4 | 359 + 177 = 536 |
| C (Q8 chunk_full) | 0.1810 / 0.1892 | 0.1833 / 0.1912 | 110.4 / 107.3 / 147.2 / 197.2 | 115.3 / 109.8 / 158.8 / 289.0 | 685 + 343 = 1028 |
| A-static | 0.1259 / 0.1913* | 0.1288 / 0.1960 | 146.5 / 141.0 / 200.0 / 571.2 | 225.9 / 178.8 / 432.0 / 1893.7* | 359 + 177 |
| B-static | 0.1374 / 0.1461 | 0.1406 / 0.1496 | 159.8 / 154.3 / 229.1 / 466.6 | 172.5 / 159.5 / 250.4 / 744.9 | 359 + 177 |
| LK4 (lookahead 4) | 0.1529 / 0.1460 | 0.1577 / 0.1502 | 177.9 / 175.3 / 232.0 / 290.0 | 172.5 / 170.4 / 224.9 / 267.1 | 359 + 177 |
| LK8 (lookahead 8) | 0.1665 / 0.1652 | 0.1708 / 0.1691 | 193.7 / 191.6 / 257.3 / 341.2 | 195.1 / 193.1 / 260.2 / 352.2 | 359 + 177 |
| LK8-static | 0.2036* / 0.1858* | 0.2090* / 0.1904* | 236.9 / 226.3 / 321.2 / 1233.9* | 219.4 / 218.8 / 285.2 / 373.0* | 359 + 177 |
| Baseline whole single-shot | 0.0896 / 0.1045 | 0.0935 / 0.1092 | — (1 call/utt) | — | 90 calls |
| Baseline blockmask single-shot | 0.0885 / 0.0858 | 0.0927 / 0.0892 | — | — | 90 calls |

\* static-DQL runs showed host-contention spikes (chunk max 1.2–1.9 s); treat those timing cells as noisy.
Total audio: clean 417.71 s, other 209.05 s; ~5252 + 2628 encoder frames. Decoder+joiner time is ~2–3% of
encoder time (e2e RTF ≈ enc RTF × 1.03). Streaming Q=16 encoder is ~37–40% slower than whole-file single-shot
(0.123 vs ~0.090 RTF); Q=8 is ~2× whole-file.

## 5. Diagnosis of the primary result (why A/B/C fail)
1. **Per-layer depthwise conv right-edge boundary error (dominant).** Each layer's ConvModule depthwise
   conv kernel=9 pads 4 right; the convsub cache is left-only, so the last 4 frames of every non-final
   chunk are computed against zero right padding (already documented as caveat #4/#5 in
   `convsub/REPORT.md`; edge error layer0 float max 54.9 vs peak 48.2; int8 submodel edge 338.6). With 24
   layers this error propagates backwards via attention into all frames of the chunk. Corrupted frames
   fraction = 4/Q → Q=16: 25% (WER 46–48%), Q=8: 50% (WER 87–92%).
2. **Not dynamic-DQL drift.** TV-static DQL (all 223 DQLs fixed; verified exact on layer-0 chunked test
   by the other agent) gives the same or slightly worse streaming WER (A 48.38/51.07, B 53.55/50.25);
   one-shot static vs dynamic streams differ from same-mask one-shot by nearly identical magnitudes
   (~0.6–0.86 max_abs, cos 0.25–0.6 in diag2/diag3). DQL re-quantization noise is ~0.02–0.05 per frame
   for early frames of chunk 0 (diag3 sliding per-frame: first 6 frames 0.01–0.04) vs 0.3–0.8 at
   conv-edge frames.
3. **Attention pattern alone is much milder.** One-shot whole-sequence combined graph with the exact
   config-A block-chunk mask gives 3.33%/5.44% WER (no conv-cache/subsampling/DQL chunk effects). The
   causal sliding pattern (config B) is additionally hurt by missing right context (prior whole causal
   R=0: 44%/54% WER; one-shot sliding here: 4-utt samples 0.375–1.0 WER).
4. **Bonus: conv right-lookahead variant** (`build_bytes(lookahead_q=16)`: `conv_state_next_k =
   Slice(conv_in_k, [16:20])`; each call feeds Q=16 core + A lookahead frames, keeps first 16 frames'
   outputs/KV, lookahead keys masked in attention). LK4 → 11.6/11.4% WER, LK8 → 5.0/5.8% WER (static
   4.8/5.9%), close to the 3.33/5.44% one-shot block-mask reference; residual is deeper-layer conv
   relying on lookahead-frame hidden states (which are themselves computed with truncated right context
   at layers ≥1) plus DQL noise. Cost: 25% (A=4) / 50% (A=8) more encoder compute per chunk
   (enc RTF 0.153 / 0.166). This is an experimental extra, NOT the as-specified graph/schedule.

## 6. Caveats / notes
- Whole-utterance per-feature mel normalization (as in the reference harness) is non-causal (two-pass);
  streaming encoder latency excludes mel frontend.
- Attention mask semantics implemented exactly as requested (`chunk_full`: keys k >= cache_len-L; no
  causal mask inside chunk; `sliding`: [q-L, q]).
- Dynamic DQL introduces small per-chunk jitter; static DQL does not fix the boundary error. In
  diag3 (static, sliding) frames 0–5 still differ by 0.01–0.04 from one-shot: this is the conv
  right-edge error of frames 12–15 of chunk 0 propagating inward through the 24 layers (each layer's
  depthwise conv pulls the polluted frames 4 further back), not DQL noise.
- Baseline manual-harness whole 2.54/2.31% vs prior sherpa 2.45/2.80%: small differences from
  frontend/TDT/normaliser details (same subset, n=30 other is noisy); harness validated on 3.50 s and
  2.10 s clips (single-chunk transcript matches full reference).
- Timings taken with `heavy_eval.lock` held; some static-DQL runs had OS/other-agent contention spikes
  (noted with *). All numbers threads=2, ORT CPU, arena on.
- No repository files were modified; `heavy_eval.lock` released; no `.onnx` saved to disk.
