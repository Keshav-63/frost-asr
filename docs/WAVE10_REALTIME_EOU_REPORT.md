# Wave-10 P1 — NVIDIA Parakeet-Realtime-EOU-120M-v1 int8 ONNX: trained streaming test

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19 · **Scope:** temp-only research, **no repo edits** · **Artifacts:** `%LOCALAPPDATA%\Temp\opencode\wave10_realtime\` (`REPORT.md`, `components_table.json`, `model_availability.json`, `summary_metrics.json`, `bench_imb_t2.json`, `bench_imb_t1.json`, scripts; models/data cleaned after run, see §8).

**Machine / method:** Intel i3-1115G4 (2 cores / 4 threads), 8 GB RAM, Windows 11, onnxruntime 1.22.0 CPU EP, Python 3.11, **threads=2** main run + **threads=1** comparison, inter-op 1, `ORT_ENABLE_ALL`, shared `heavy_eval.lock` (mkdir + heartbeat) held for every ORT run. 100 ms tick timeline is an **event-time simulation from measured per-chunk ORT time** (same method as wave-9 p110 draft), not a slept real-time run. Host was shared with other agents; raw timing windows were contended (see §3.3) so quiet-subset estimates are reported alongside raw numbers. WER/CER = `frost.wer` (NFKC, lowercased, punctuation stripped, **marks kept, no number normalization**).

---

## 0. Bottom line

1. **It works — and needs no NeMo, sherpa build, or external frontend.** A single self-contained **194.0 MB int8 ONNX** (`imbcmdth/parakeet-realtime-eou-120m-onnx`, sha256 matches card) runs the whole **160 ms step** — 128-bin Slaney log-mel frontend + 17-layer cache-aware FastConformer encoder step + RNNT greedy loop + `<EOU>/<EOB>` state reset — through one ORT `session.run` per 2560 samples while feeding back 8 fixed state tensors. ORT load 0.8–0.9 s; **RSS 314 MB after load / 388 MB peak with threads=1** (402 / 426 MB with threads=2); **chunk median 24–25 ms** (steady 21–27 ms), i.e. **0.15–0.16 RTF feed, 0.16–0.20 RTF including the 1.0 s zero tail** needed to flush final words and EOU. Threads=1 and 2 produced **116/116 identical transcripts** and near-identical speed; threads=1 is preferred (less RSS, no thread-pool spin).
2. **Accuracy is good on LibriSpeech, mid-pack on TV/Monsoon — not a committed alternative.**
   - **Libri 60+30:** clean **3.86 % WER / 1.36 % CER**, other **9.39 % / 4.23 %**, combined **5.78 % / 2.33 %** (44/1141 and 57/607 edits). This sanity-checks NVIDIA's published 160 ms full-set LS **3.61 / 7.79**: clean matches; other is inflated by one bad clip (`libri-other:2425`, 14/20 edits); excluding it other is **7.33 %**.
   - **TV (43.4 s): 20.73 % / 15.29 %**; **Monsoon6: 9.57 % / 5.27 %**; **Monsoon20: 12.46 % / 6.67 %**; **6-clip provisional set: 14.23 % / 9.61 %** (Libri5 **4.54 %**, TV 20.73 %).
   - vs Frost U24 (Libri 2.63/3.13, TV 3.66, Monsoon6 6.38): worse everywhere → **NO as committed text**.
   - vs external streamers: on Libri 60+30 it **beats Kroko** (5.78 vs 6.64 combined WER; clean 3.86 vs 5.35) and on Monsoon6 edges Kroko (9.57 vs 10.64), but is worse on **TV** (20.73 vs 12.80) and **Monsoon20** (12.46 vs 10.48). About **half of TV's 34 edits are digit/number-word formatting** ("9"→"nine", "65"→"sixty five", "64GB DDR4"→"sixty four gb ddr four"), the rest real deletions/substitutions ("the lag", "register", "so if you've ever", "you know what", "loudspeakers"→"lounge speakers"). Output is **lowercase, unpunctuated**.
3. **Latency is the headline: lowest-latency trained stream tested, by a wide margin.** Fixed 160 ms chunks give **intrinsic token lag p50/p95 0.16 / 0.16 s** and **100 ms-tick paced wall lag p50/p95 ≈ 0.20 / 0.27–0.29 s** (sixclips, quiet Libri90, quiet Monsoon20). First visual text: **0.73 s on TV**, **0.86 s mean on sixclips** (0.80–0.84 s Libri90 incl. 0.3–0.5 s Libri leading silence). Compare M8/U8 first visual **2.17 s** / visual lag **1.73 / 2.35 s**, Kroko frontier **0.64 / 1.52 s**, p110 tail draft first **1.34 s** / frontier **0.35 / 0.62 s**. This is the option that can **eliminate the visual 1.92 s lookahead lag** if used as a display-only dim stream.
4. **EOU is real and useful, with caveats.** Token `1024` (`<EOU>`) is emitted inline; the graph then returns `reset=1` with initial state tensors so the next run starts a fresh utterance (reset invariant held on **116/116 clips**). Trailing EOU found in **90/90 Libri90**, **6/6 sixclips**, **14/20 Monsoon20** (6 Monsoon clips are cut conversation fragments with no endpoint within 1 s tail). Token-frame EOU latency after clip end (p50/p90/p95): **285 / 481 / 618 ms** Libri90, **210 / 357 / 384 ms** sixclips, **135 / 410 / 440 ms** Monsoon6, **155 / 498 / 650 ms** Monsoon20 (emit latency adds ~160 ms). Published 160/280/320 ms is on TTS + 3 s silence, so not head-to-head. **Premature EOU on 2/90 Libri90 and 1/20 Monsoon20**; on `libri-clean:774` the mid-EOU after "the golden fleece" coincided with a 2-word omission ("it's"). Use EOU as an endpointing signal alongside U24/VAD, not as a blind hard cut.
5. **Role verdict:**
   - **(a) Committed alternative? NO.** Worse WER than U24 everywhere; lowercase/unpunctuated; TV 20.7 %.
   - **(b) Dim/display provider with much lower latency? YES — latency-first candidate.** A separate 1-thread session can replace M8/U8's dim tail and cut visual lag from ~1.73/2.35 s to ~0.20/0.27 s, at +0.16–0.20 RTF and +~0.31–0.39 GB RSS. Honest trade-off: dim WER on TV is ~2× M8 (10.37 %) and ~1.6× Kroko (12.80 %), and there is no punctuation/case; on Libri it is as good or better than M8/Kroko. Keep **Kroko/U8 as accuracy-first dim options** for TV/number-heavy or styled text. Since dim text is provisional and replaced by U24 commits, this is a strong UX trade (truthful captioning, not evidence text).
   - **(c) EOU endpointing/turn detection? YES, as an auxiliary signal.** 160 ms-class endpointing with usable p50 ~0.2–0.3 s; guard premature endpoints (3/116 clips here: 2/90 Libri90, 1/20 Monsoon20, 0/6 sixclips) and cut-fragment misses; it can drive turn-taking latency without waiting for a VAD silence timer, or flag pauses/collapse candidates.
   - **License:** NVIDIA Open Model License (commercial/non-commercial use permitted; redistribution requires the agreement + "Licensed by NVIDIA Corporation under the NVIDIA Open Model License" notice). Community export includes `LICENSE` + `NOTICE`.
6. **Cost alongside U24 (not co-loaded here — RAM constraint/instructions).** Separate ORT session: measured solo ~0.16–0.20 RTF incl. tail + 314–402 MB RSS; projected **U24 + EOU total enc RTF ≈ 0.31–0.36** (vs **0.348** for U24+M8), **RAM ≈ 2.3–2.8 GB** (U24 2.0–2.36 GB + 0.31–0.40 GB), +0.9 s startup. At 160 ms cadence a 25 ms chunk uses ~15 % of one core; threads=1 leaves the 0.6B encoder's two threads free. A real paced dual-stream run is the next validation step.

---

## 1. Availability — exact repos / files / licences (accessed 2026-12-19)

Full machine-readable list: `model_availability.json`.

| Repo / source | Files (bytes) | License / card | Use here |
|---|---|---|---|
| **`nvidia/parakeet_realtime_eou_120m-v1`** (official, sha `a7e2b462…`, last mod 2025-12-03, gated **false**) | `parakeet_realtime_eou_120m-v1.nemo` **460,062,720** (README 8,514; images) | **NVIDIA Open Model License**; card: FastConformer-RNNT, 120 M, 17 layers att [70,1], 80–160 ms, EOU token, English lowercase no punctuation; commercial/non-commercial OK; NeMo 2.5.3+ Linux GPU | Reference card numbers / export source; **no official ONNX** |
| **`imbcmdth/parakeet-realtime-eou-120m-onnx`** (sha `97411055…`, last mod 2026-10-25, gated false) | **`parakeet_realtime_eou_120m.int8.onnx` 194,020,988** (tested; sha256 `7dbdf3e4…c319fd` ✓); `.fp16.onnx` 251,999,807; `.fp32.onnx` 481,284,058; `vocab.txt` 5,207 (sha256 `8fe6871f…` ✓); `driver.py` 4,090; `STREAMING.md`, `export/` scripts, `LICENSE` 10,378, `NOTICE` | **NVIDIA Open Model License** (LICENSE + NOTICE + export Docker/scripts in repo); base revision `a7e2b462…`; export checked against NeMo 3.0.0 (int8: 2 word diffs vs NeMo on 266-word check) | **TESTED.** Single graph = mel frontend + streaming encoder + RNNT greedy + EOU reset; int8 MatMul/Gemm encoder, fp32 frontend/decoder |
| **`CHRV/parakeet_realtime_eou_120m-v1-onnx`** (sha `e903faf7…`, 2025-11-21) | **`encoder-model.int8.onnx` 131,595,296** (sha256 `e5a8bf8f…` ✓); `decoder_joint-model.int8.onnx` 5,367,249; `vocab.txt` 9,238 (already `symbol id` lines, EOU 1024/EOB 1025/blank 1026); `config.json` 993. **Total 136.97 MB** | **No model card / no license file**; base weights NVIDIA Open Model License | Downloaded + hash-verified, **NOT benchmarked**: split encoder + fused decoder_joint, ONNX metadata has 128 features/chunk_shift 16/pre_encode_cache 9/subsampling 8/caches [17,70,512] & [17,512,8], but needs NeMo-style 128-mel frontend + custom cache/RNNT loop (or splitting decoder/joint); not sherpa-loadable as-is |
| `ysdede/parakeet-realtime-eou-120m-v1-onnx` (sha `6d6be8e9…`, 2026-03-16) | `encoder-model.int8.onnx` 131,479,377; `decoder_joint-model.int8.onnx` 5,368,692; fp16/fp32; vocab 6,233; config 320 | other / NVIDIA Open Model License per base | Same split/fused layout as CHRV (~137 MB int8); not downloaded |
| `altunenes/parakeet-rs` (`realtime_eou_120m-v1-onnx/`) | `encoder.onnx` 461,446,924; `decoder_joint.onnx` 21,379,651; `tokenizer.json` 89,339 | base license | fp32 only (~483 MB), no int8; not used |
| `talatapp/parakeet-realtime-eou-120m-onnx-split` | split encoder/decoder/joint int8 | card claims CC-BY-4.0 (conflicts with base NVIDIA Open Model License); **320 ms** chunks | not used (wrong chunk regime, license conflict) |
| `TonyWu1995/vellum-models` GitHub release `parakeet-eou-120m-v1` | Search index listed encoder 131,595,004; decoder 3,957,143; joiner 1,409,470; tokens 9,238 (sherpa-onnx 2.0.1, featureDim 128, EOU 1024) | unknown | URL + GitHub API now **404**; unverifiable/dead, not used |

**Why we tested imbcmdth (194 MB) instead of CHRV (137 MB):** it is only 57 MB larger, is a single verified graph with the frontend, cache handling and EOU reset already inside, and needed only the documented 8-state feedback loop; CHRV would require re-implementing NeMo mel + cache + fused decoder/joint decoding outside the graph. CHRV remains a future size-optimized backup (and its 137 MB size claim is confirmed).

---

## 2. Architecture, inputs/outputs, state tensors, tokenizer, EOU semantics

**Architecture (card + export docs):** cache-aware streaming **FastConformer-RNNT**, 120 M params; 17 Conformer layers, d_model 512, attention context **[70,1]** (70 left frames, 1 right frame); 1-layer LSTM prediction network hidden 640; joint output 1027 classes = 1026 SentencePiece pieces + blank. Text is English lowercase with apostrophes, no punctuation, digits spelled as words. 8× depthwise-separable causal subsampling; chunk 160 ms → 2 valid 80 ms encoder frames per run.

**Frontend inside the graph:** `audio_cache` 160 samples (10 ms lookback) + 2560 new samples → pre-emphasis 0.97 → 512-point FFT frames every 160 samples with 256-sample zeros each side → frames 1..16 (16 frames, 25 ms symmetric Hann window) → power spectrum → **128 Slaney mel filters** → `log(mel + 2^-24)` (no per-feature normalization). The 9-frame `mel_cache` + 16 new frames = 25 frames into the encoder; last 9 cached; `audio_cache_out` = last 160 samples.

**State / I/O contract (all shapes fixed):**

| Role | Input | Shape | Initial value | Output |
|---|---|---|---|---|
| audio | `audio` | float32 [2560] | — (next 160 ms, [-1,1]) | — |
| audio lookback | `audio_cache` | float32 [160] | zeros | `audio_cache_out` |
| mel lookback | `mel_cache` | float32 [1,128,9] | all `log(2^-24)` = -16.635532 | `mel_cache_out` |
| attention cache | `cache_last_channel` | float32 [1,17,70,512] | zeros | `cache_last_channel_out` |
| conv cache | `cache_last_time` | float32 [1,17,512,8] | zeros | `cache_last_time_out` |
| cache length | `cache_last_channel_len` | int64 [1] | 0 (grows +2/run to 70) | `cache_last_channel_len_out` |
| predictor state | `pred_h`, `pred_c` | float32 [1,640] each | zeros | `pred_h_out`, `pred_c_out` |
| last token | `last_token` | int64 [1] | 1026 (blank) | `last_token_out` |

Outputs each run: `tokens` int64 [20] (valid first `num_tokens`), `token_frames` int64 [20] (0 or 1 = 80 ms frame within the 160 ms run; -1 past num_tokens), `num_tokens` [1], `reset` [1], plus the 8 `_out` states. Token time = `(2*k + token_frames[i]) * 0.08 s` from stream start; token is known when run `k` returns (after `(k+1)*0.16 s` of audio + compute). Greedy RNNT: blank advances frame; token runs 1-layer LSTM predictor; max 10 symbols/frame → ≤20 tokens/run.

**Tokenizer/vocab:** `vocab.txt` 1026 lines, line N = token id N; SentencePiece `▁` (U+2581) starts a word; `<unk>`=0; **`<EOU>`=1024**, **`<EOB>`=1025** (end of backchannel, treated like EOU; never observed), **blank=1026** (never appears in `tokens`; initial `last_token`).

**EOU semantics:** a run emitting `<EOU>`/`<EOB>` returns `reset=1` and **initial values in every state output**, so the next run starts a clean utterance; tokens before EOU belong to ending utterance, any after it in the same run start the next (verified against NeMo's streaming service in export card; in our runs `reset` coincided with EOU/EOB chunks on **116/116 clips**). Without reset the model emits nothing after the first EOU. Output state must always be fed back even when `reset=1` (the graph already wrote initials). **At stream end append ~1 s zeros (6–7 runs)** for final words/EOU; our files use 1.0 s zeros (rounded up to whole 160 ms chunks). All zero-padded tail chunks are excluded from visual-latency metrics but included in total RTF.

**What was custom here:** only the minimal Python driver/cache loop (feed 8 states back, decode pieces, paced event-timeline metrics); the frontend, cache logic, greedy decode and reset all live in the tested ONNX graph. CHRV-like split exports would need that logic custom, which is why we did not use them.

---

## 3. Test setup, definitions, caveats

### 3.1 Data (same caches as wave-9)

| Set | Clips | Audio s | Norm. words | Notes |
|---|---:|---:|---:|---|
| Libri 60+30 | 90 (60 clean + 30 other) | 626.76 | 1748 (1141 + 607) | stride sample, same as wave-9 |
| 6-clip provisional | 6 (5 Libri + TV) | 75.81 | 274 | clean idx 0, 873, 1746; other idx 0, 1469; TV (not a subset of Libri90) |
| TV | 1 | 43.375 | 164 | tech-review clip, reference = sherpa offline text |
| Monsoon6 | 6 | 36.84 | 94 | first 6 sorted Monsoon wavs |
| Monsoon20 | 20 | 134.28 | 353 | same 20 as wave-9 native-endpoint table |

Unpaced CPU evaluation: 4 untimed warm-up chunks, then each clip streamed chunk-by-chunk with 1.0 s zero tail; per-chunk ORT wall time recorded with `perf_counter`; RSS via psutil; load time session build. **t2 run:** 116 clips (90 Libri + 6 sixclips + 20 Monsoon), 836.9 s audio, 0.8 s load, warm-up 18–22 ms; **t1 run:** identical clips, 0.87 s load, warm-up 25–38 ms.

### 3.2 Metric definitions

- **WER/CER:** `frost.wer.wer/cer/corpus_wer/corpus_cer`, marks kept, no number normalization. Text detokenized by splitting at EOU/EOB, applying `▁`→space+word-start per segment, joining non-empty segments with spaces.
- **Intrinsic token lag:** `chunk_ready_audio (=(k+1)*0.16 s) − token_time ((2k+frame)*0.08 s)` → 0.08 or 0.16 s.
- **Wall visual lag (paced):** 100 ms tick simulation: chunk `k` is ready at `(k+1)*0.16 s`; its tick is `ceil((k+1)*2560/1600)*0.1 s`; processing starts at `max(tick, previous_finish)` and ends after measured ORT ms; token wall lag = `paced_end − token_time`. (Unpaced compute-only "wall" times are not audio-aligned and are ignored.)
- **First visual text:** audio-ready time of first chunk emitting a non-special token; wall = its paced event end.
- **Frontier lag (tick-sampled):** at every 100 ms tick after first visual text, `tick − timestamp of newest emitted token`; p50/p95 measure leading-edge staleness including pauses; per-token wall lag is the primary visual-lag number.
- **EOU latency:** trailing EOU = EOU whose token time ≥ clip duration − 0.32 s. Two views: **token latency** `eou_token_time − clip_duration` (comparable to card's 80 ms-frame token-time convention, 160/280/320 ms) and **emit latency** `eou_chunk_ready_audio − clip_duration` (when the app actually sees it, +≤160 ms). **Premature/mid EOU** = EOU token time < clip duration − 0.32 s. Also delay from last word token to trailing EOU.
- **Quiet-subset timing:** clips whose mean chunk ORT ms < 40 ms (all sixclips in t2; 78/90 Libri90 in t1, 70/90 in t2; 17/20 Monsoon20 in t1, 12/20 in t2). All numbers are from one shared 2-core laptop; treat ±20–40% as contention band.

### 3.3 Host contention disclosure

- t2 raw runs were hit by external CPU contention (not lock violations by us): Libri90 chunk mean 38.2 ms / p95 111 ms / max 532 ms (raw enc RTF 0.276), Monsoon20 49.1 ms / max 560 ms (RTF 0.356), sixclips 27.7 ms / max 171 ms (RTF 0.188). t1 raw: Libri90 36.5 ms mean (RTF 0.264), sixclips 43.0 ms (TV was hit: mean 56.9 ms, lag p95 1.60 s), Monsoon20 32.2 ms mean (RTF 0.233).
- **WER/CER is unaffected**: t1 vs t2 transcripts are **identical on 116/116 clips** (determinism check). Quiet windows and per-clip medians show the true speed: **median chunk 24–25 ms** (steady mean 21–27 ms), **quiet-subset enc RTF incl. 1 s tail 0.180–0.197** (Monsoon20 17-clip subset t1 0.1798, Libri90 70-clip subset t2 0.1928, Libri5 sixclips 0.1603, Monsoon6 t1 0.1955). Feed-only RTF is ~0.15–0.16.

---

## 4. Results

### 4.1 Accuracy (`frost.wer`, marks kept)

| Set | Clips | Norm. words | WER % | CER % | Notes |
|---|---:|---:|---:|---:|---|
| Libri clean (subset of 60+30) | 60 | 1141 | **3.86** | **1.36** | 44 edits; excl. worst clip (1032, 4/23) 3.58 % |
| Libri other (subset of 60+30) | 30 | 607 | **9.39** | **4.23** | 57 edits; one bad clip 2425 (14/20 edits); excl. it **7.33 %** |
| **Libri 60+30 combined** | 90 | 1748 | **5.78** | **2.33** | 101 edits |
| 6-clip provisional set | 6 | 274 | **14.23** | **9.61** | 39 edits; Libri5 **4.54** (5/110) / 1.74; clean 3 clips 0.00; TV 20.73 |
| TV | 1 | 164 | **20.73** | **15.29** | 34 edits: ~16 digit/number-word formatting + ~18 real; no PnC |
| Monsoon6 | 6 | 94 | **9.57** | **5.27** | 9 edits; 0 % on clips 0,2,3,5; 15.4 % on clip 4 |
| Monsoon20 | 20 | 353 | **12.46** | **6.67** | 44 edits; 14/20 trailing EOU |

- **Published sanity check:** NVIDIA card at 160 ms reports full-set LS **3.61 / 7.79** (whisper-normalized, full 2620+2620 utts, NeMo). Our 60/30 subset with marks-kept and int8 gives **3.86 clean / 9.39 other** (7.33 excl. one outlier) — consistent with the card; subset/normalizer differences explain the rest. Published OpenASR avg 9.30 not comparable to our sets.
- **TV error anatomy (34 edits):** digit/number/unit formatting accounts for roughly half: `9→nine` (1), `65→sixty five` (2), `50→fifty` (1), `3GB RAM→three gb` (2), `64GB DDR4→sixty four gb ddr four` (4), `700 chipset and numbers aside→seven hundred chips a number of sides` (6 incl. real "numbers aside"→"number of sides"). Real errors: delete "the lag" (2), `loudspeakers→lounge speakers` (2), delete "register" (1), `press the buttons. So if you've ever→press the button` (6), delete "you know what" (3), plus alignment effects. With digit/unit normalization TV would be ~11–12 % class, comparable to Kroko's 12.80 % (which is also inflated by number words), but we report the marks-kept **20.73 %** as measured.
- **Libri error examples:** substitutions/splits like `otherworldly→other worldly`, `Larkspur→Larksburg`, `starts→stood`, `towards→toward`; worst clean clip `john bright…` (4/23 edits); worst other clip 2425 ("the captain behaved perfect who you own its critic coincident…") is a genuine hard-speech failure. No catastrophic repetitions across 116 clips; one mid-EOU clip (`libri-clean:774`) omitted "it's" near the reset.
- **Contractions & formatting:** `test-other:0` is 11.11 % solely because ref "I AM" vs hyp "I'm" (`i am` vs `i m` under marks-kept normalization); the model prefers apostrophized contractions and spelled numbers. This is a normalizer/ITN mismatch, not acoustic confusion.

### 4.2 Streaming latency, speed, RSS (quiet-focused; raw in parentheses)

| Config / set | Raw enc RTF | Chunk ms mean / p50 / p95 | Quiet-subset enc RTF incl. 1 s tail | Intrinsic lag p50/p95 s | 100 ms-tick wall lag p50/p95 s | Frontier (tick) p50/p95 s | First visual audio / wall (mean) |
|---|---:|---|---:|---|---|---|---|
| **t2 sixclips (n=6)** | 0.188 | 27.7 / 24.2 / 54.8 | 0.188 (all <40 ms mean; libri5 0.160) | 0.16 / 0.16 | **0.202 / 0.274** | 0.34 / 0.83 | 0.800 / **0.856 s** |
| t2 TV alone | 0.209 | 32.6 / 27.8 / 75.3 | — (p50 implies ~0.17 incl. tail; steady ~0.15) | 0.16 / 0.16 | **0.205 / 0.289** | 0.34 / 1.16 | 0.640 / **0.728 s** |
| t2 Libri90 quiet 70/90 | raw 0.276 | 38.2 / 27.0 / 111.3 | **0.193** | 0.16 / 0.16 | **0.208 / 0.269** | 0.38 / 0.82 | 0.759 / 0.822 s |
| t2 Monsoon20 quiet 12/20 | raw 0.356 | 49.1 / 33.8 / 113.4 | 0.233 (short clips/tail) | 0.16 / 0.16 | 0.213 / 0.273 | 0.43 / 1.28 | 1.027 / 1.100 s |
| **t1 Monsoon6 (clean window)** | 0.1955 | 26.6 / 24.3 / 36.1 | **0.1955** | 0.16 / 0.16 | **0.204 / 0.269** | 0.40 / 1.17 | 0.853 / 0.892 s |
| t1 Libri90 quiet 78/90 | raw 0.264 | 36.5 / 25.9 / — | **0.197** | 0.16 / 0.16 | **0.209 / 0.268** | 0.38 / 0.84 | 0.738 / 0.803 s |
| t1 Monsoon20 quiet 17/20 | raw 0.233 | 32.2 / 23.9 / — | **0.180** | 0.16 / 0.16 | **0.204 / 0.265** | 0.40 / 1.18 | 0.866 / 0.926 s |

All values are from `summary_metrics.json` and `bench_imb_t{1,2}.json`; "—" in a p95 cell means the raw aggregate is dominated by contention and only the quiet-subset lag p95 is reported. Tick-sampled frontier p95 includes pauses (0.62–1.68 s across sets), so per-token wall lag (0.20/0.27 s) is the primary visual-lag metric.

- **RSS/load:** t2 (threads=2): load **0.80 s**, RSS after load **402.2 MB**, peak **425.8 MB**, end 246.4 MB. t1 (threads=1): load **0.87 s**, RSS after load **314.0 MB**, peak **387.9 MB**, end 241.9 MB. No memory growth across 116 clips. Model file 194 MB on disk (removed after run).
- **Threads 1 vs 2:** identical 116/116 transcripts; median chunk ~24–25 ms both, no speed win for 2 threads; 1 thread saves ~88 MB RSS and, per the export card, avoids ORT's thread-pool spin (card: 1 thread 7.8 % of one core at real time vs 4 threads spinning 69 %). **Paced CPU-share probe was not obtained** — see §4.3.
- **Why RTF incl. tail > steady RTF:** every clip gets 1.0 s zero tail for EOU/final-word flush, so short clips (Libri avg 7 s, Monsoon avg 6.7 s) pay ~14–25 % extra ORT time. Steady-state live streaming without artificial per-clip tail is **~0.15–0.16 RTF** (24–25 ms per 160 ms chunk).

### 4.3 Threads=1 vs 2 and spinning (paced CPU probe: blocked, not measured)

`paced_cpu_probe.py` was written to feed an 8 s TV slice at real time (one 160 ms chunk per 160 ms wall, 50 chunks, warmed session) under lock and measure process CPU time / wall for threads=1, threads=2 default-spinning, and threads=2 `session.intra_op.allow_spinning=0`. It queued on `heavy_eval.lock` for ~17 min behind other wave-10 agents' evaluations without acquiring the lock, so it was killed and **`paced_cpu.json` was not produced**. What we know instead:

| Config | Chunk median (measured) | RSS load / peak (measured) | Real-time CPU share |
|---|---:|---:|---|
| threads=1 | 24.5–25.2 ms | **314 / 388 MB** | **~15–16 % of one core** projected from compute duty (25 ms per 160 ms; no ORT thread pool for intra-op=1, so no spin threads); export card measured 7.8 % of one core at real time on Ryzen 9950X (10.4 ms/run) |
| threads=2, default spinning | 24.2–26.0 ms | 402 / 426 MB | **not measured**; ORT keeps 2 pool threads spinning between runs by default — export card: 4-thread spinning 69 % vs 4-thread spinning-off 22 % CPU at real time, 1-thread 7.8 %; on a 2-core/4-thread laptop this can steal CPU from U24 |
| threads=2, `allow_spinning=0` | not measured | ~402 MB | not measured; card says spinning-off makes runs "several times slower" because pool threads wake for ~2000 nodes (4-thread 9.6→18.9 ms) |

**Recommendation stands on measured RSS + identical speed + documented spinning behavior: use a separate 1-thread ORT session for this 120 M model alongside U24.** If a clean lock window appears, run `python "%LOCALAPPDATA%\Temp\opencode\wave10_realtime\paced_cpu_probe.py"` (~35 s) and store `paced_cpu.json`.

### 4.4 EOU behaviour (t2; t1 identical)

| Set | Trailing EOU clips | EOU tokens total | Premature/mid EOU | EOU token latency after clip end p50 / p90 / p95 ms | Emit latency (ready) p50 / p95 ms | Last word → trailing EOU p50 / p95 s |
|---|---:|---:|---:|---|---|---|
| Libri90 | **90/90** | 92 | 2 (clips 774, 1591) | **285 / 481 / 618** | 445 / 778 | 0.80 / 1.21 |
| sixclips | **6/6** | 6 | 0 | **210 / 357 / 384** | 370 / 544 | 0.60 / 0.80 |
| TV | 1/1 | 1 | 0 | **145** | 305 | 0.16 |
| Monsoon6 | **6/6** | 6 | 0 | **135 / 410 / 440** | 295 / 580 | 0.56 / 0.94 |
| Monsoon20 | **14/20** | 15 | 1 (clip 18) | **155 / 498 / 650** | 315 / 810 | 0.48 / 1.18 |

- **No trailing EOU within 1 s tail (Monsoon20, 6/20):** clips 9 ("thank you bye", 1.74 s), 12 ("no sir i'm not sleeping", 2.46 s), 13 ("most clearly", 1.29 s), 14 (3.06 s), 16 (2.79 s), 17 (12.87 s). Five emitted zero EOU tokens at all; all are cut conversation fragments without an utterance-final pause (clip 18 is a multi-question clip that got a premature EOU after "yes sure" and a second at the end). Longer trailing silence (2–3 s) or VAD turn logic would help; the 1 s tail is per the export's streaming contract and matches our budget.
- **Premature EOU cases:** `libri-clean:1591` "NO SAID THE TREE" → EOU after "no" at 0.72 s, transcript still exact ("no said the tree"); `libri-clean:774` EOU after "the golden fleece" at 1.92 s, final hyp omitted "it's" (2 normalized tokens "it s", 20 % WER); `monsoon20:18` EOU after "yes sure" at 1.12 s, transcript exact. So 3 premature EOUs across the 116 tested clips (2/90 Libri90 + 1/20 Monsoon20 + 0/6 sixclips), 1 with a text omission near the reset. On multi-sentence TV, no mid-clip EOU fired; the single EOU came at 43.52 s (+0.145 s after clip end).
- **Interpretation:** the EOU head is genuinely low latency by token time (p50 ~0.2–0.3 s after clip end on Libri/sixclips), somewhat slower than NVIDIA's TTS+synthetic-silence 160 ms p50, and misses cut-off speech endpoints. It is useful as a soft endpointing signal (e.g., start finalization/cleanup or adjust VAD timers), not as a hard cut that discards audio; guard against early resets by requiring U24 confirmation or a brief silence/energy check.

---

## 5. Comparison table (same data / wave-9 references)

Full structured row set: **`components_table.json`** (10 rows, requested fields). Condensed:

| Component | Size | Streaming config / latency | Libri WER/CER (our sample) | TV / Monsoon | RTF / chunk ms | RSS | Role / verdict | License / URL |
|---|---|---|---|---|---|---|---|---|
| **Frost U24 committed** | 637.6 MB | Q16/A24 1.28/1.92 s, initial 3.20 s; lag 2.25/3.05 s; first 3.41–4.06 s | 60+30 clean 2.63/1.10, other 3.13/1.08; 180 2.46/3.31 | TV 3.66/1.00; Monsoon6 6.38/2.43 | enc 0.156–0.172; 183–201 ms mean | 2.0–2.36 GB | **Committed — keep** | CC-BY-4.0; nvidia/parakeet-tdt-0.6b-v2 |
| Frost M8 (in-engine dim) | 0 | Q16/A8, hide lookahead; first 2.173 s; lag 1.73/2.35 s | 6-clip display 10.58 % (TV 10.37) | not run Monsoon | total 0.348 (+0.139); prov 195 ms; boundary 472/571 ms | shared 2.0–2.36 GB | current default dim; latency superseded | in-engine |
| Frost U8 (in-engine dim) | 0 | Q16/A8 visible; first 2.170 s; lag 1.75/2.48 s | 6-clip display **3.65 %** (TV 4.27); 1/10 long collapse | not run Monsoon | total 0.384 raw / 0.361 normal (+0.14–0.15) | shared | accuracy-first opt-in dim; collapse risk | in-engine |
| **Kroko Zipformer2-EN 2025-08-06** | 71.2 MB | 1.28 s chunk, 5.12 s left, beam 4 pub; first fed 1.5 s; frontier 0.64/1.52 s; recall 89.7 %, exact 32/47 | 60+30 **5.35/9.06** (combined 6.64/3.18) | TV **12.80**; Monsoon6 10.64; Monsoon20 **10.48**; 6-clip 9.85 | 0.049–0.105; ~3–9 ms/100 ms tick | 157–463 MB | best prior external dim; accuracy-balanced, punctuated/cased; CC-BY-SA concern | Kroko CC-BY-SA/or OEM; sherpa export |
| **Parakeet-EOU int8 ONNX (TESTED, t2/t1)** | **194.0 MB** single graph | **160 ms chunks**, 2 frames/run, 8 cache states; intrinsic **0.16/0.16 s**, paced wall **0.20/0.27–0.29 s**; first visual **0.73 s TV / 0.86 s sixclips**; EOU reset; 1 s zero tail | **60+30 clean 3.86/1.36, other 9.39/4.23, all 5.78/2.33** (7.33 other excl. worst); 6-clip 14.23 (Libri5 4.54, TV 20.73) | TV **20.73/15.29**; Monsoon6 **9.57/5.27**; Monsoon20 **12.46/6.67** | t2 raw 0.188–0.356 (contended); quiet est. 0.16–0.20 incl tail (~0.15–0.16 feed); chunk median **24–25 ms**, mean 21–33 ms clean | **load 314/402 MB (t1/t2), peak 388/426 MB** | **dim latency-first candidate + EOU signal; NOT committed** | **NVIDIA Open Model License**; HF `imbcmdth/parakeet-realtime-eou-120m-onnx` |
| parakeet110 whole (offline CTC) | 125.6 MB | whole-file, not streaming | 60+30 3.94/5.27 | TV 16.46; Monsoon6 7.45; Monsoon20 9.07; 6-clip 12.04 | RTF 0.033–0.045 | 183 MB | secondary/quick mode, no stream/EOU | CC-BY-4.0 |
| parakeet110 tail draft | 125.6 MB | 1.28 s cadence, ctx 0.8 s; first 1.337 s; frontier 0.35/0.62 s | visible-line dim WER TV 4.22–4.60, other 9.79–9.85; snapshot 37–41 % | whole TV 16.46; Monsoon6 7.45 | +0.087–0.103 RTF; 97–110 ms/window | +183 MB | no-download fallback dimmer; EOU absent; edge artifacts | CC-BY-4.0 |
| CHRV split int8 (not benchmarked) | 137.0 MB | split encoder + fused decoder_joint; needs custom frontend/cache/RNN-T loop; no card/license file | not measured (same weights; expected similar) | not measured | not measured | not measured | backup size-optimized only; not sherpa-loadable as-is | HF `CHRV/parakeet_realtime_eou_120m-v1-onnx`; base NVIDIA OML |
| NVIDIA published 160 ms (.nemo reference) | 460.1 MB | NeMo cache-aware 160 ms; EOU p50/p90/p95 160/280/320 ms | full LS clean 3.61 / other 7.79 (whisper norm, full sets) | AMI 15.62, Earnings22 15.76, GigaSpeech 13.31, SPGI 3.79, TED-LIUM 5.48, VoxPopuli 9.07 | not published CPU | not published | reference numbers/card; commercial use allowed | NVIDIA Open Model License; nvidia/parakeet_realtime_eou_120m-v1 |

**Read-outs:**
- On **Libri90** our EOU model is **2nd among the external options on WER** (5.78 % vs p110 whole 4.40 % combined, Kroko 6.64 %), while being **~3–6× lower visual lag than Kroko/M8** and lighter than U24. On **sixclips**, TV dominates the word count (164/274) and our 20.73 % TV pulls it to 14.23 %, behind U8 (3.65), Kroko (9.85), M8 (10.58) and p110 whole (12.04). On the 5 Libri clips of sixclips, EOU is **4.54 %** (5/110 edits) vs Kroko 5.45 % (6/110) — so the sixclips gap is **TV-only** (34 vs 21 Kroko edits), about half of it digit/unit formatting. M8/U8 per-clip Libri5 breakdowns were not published separately (M8 long-5 overall 7.55 %, U8 long-5 3.02 %).
- On **TV/Monsoon**, EOU is weaker than Kroko and p110; if the dim provider must look clean on tech reviews with many numbers, Kroko or U8 remain better. If latency and clean/conversational speech dominate, EOU is the best tested choice.

---

## 6. Role assessment for Frost (a)/(b)/(c)

**(a) Committed text / export / evidence:** **No.** Every set is worse than U24 (Libri 5.78 vs 2.80 combined; TV 20.73 vs 3.66; Monsoon6 9.57 vs 6.38); no punctuation/case; no confidence head; premature EOU can affect state. Keep U24 + detector/fallback and final pass as committed path.

**(b) Display-only dim stream (replace M8/U8 target):** **Yes, strong latency-first candidate — with an explicit accuracy caveat.**
- Contract: run separate 1-thread ORT session; 160 ms input blocks (or 100 ms ticks with 2560-sample accumulation); every run's non-special tokens are **append-only within the utterance** except EOU clears/finalizes; render as dim tail after U24's `committed_after` boundary; on U24 commit drop dim tokens overlapping committed frame range; on final clear dim. Unlike M8/U8, frame grids don't share U24's 16-frame grid: map dim text by time (`t=(2k+frame)*0.08 s`) or simply keep dim as "uncommitted tail text after the last bright commit boundary time", replacing the entire dim segment on each refresh; never treat dim tokens as committed. Because output is lowercase/unpunctuated, style it distinctly (dim gray) and optionally apply a lightweight display-only casing/punctuation layer or just leave lowercase.
- Latency win: visual lag **~0.20/0.27 s** vs M8 **1.73/2.35 s** (and intrinsic 0.16 vs 1.21), first visual **~0.86 s** vs 2.17 s; frontier tick-sampled 0.34/0.62–0.83 s vs Kroko 0.64/1.52 s. It eliminates the need to display U24's 1.92 s lookahead frames and lets committed U24 keep full 2-thread ORT.
- Accuracy trade: dim WER ~4.5 % on Libri5 and 5.78 % on Libri90 (better than Kroko overall), but **20.73 % TV** and **12.46 % Monsoon20** (vs M8 10.58 % sixclips, TV 10.37; Kroko 9.85 / 12.80 / 10.48). If product chooses one provider: EOU for latency-first/mostly conversational, Kroko (or U8) for accuracy-first/TV/number-heavy, or expose a profile toggle. The small dim-text error increase is likely an acceptable trade for ~1.5 s less stale display, but should be A/B judged in the real UI with reconcile/edit counts.
- Compute: 1-thread session adds 0.16–0.20 RTF incl. per-clip tail and 0.31–0.39 GB RSS; 160 ms cadence has ~135 ms slack per chunk. Total with U24 projected enc RTF **0.31–0.36** vs **0.348** U24+M8; total RAM ~2.3–2.8 GB. This replaces +0.139 RTF M8 and its 472/571 ms boundary spikes with a separate ~25 ms/chunk session; startup +0.9 s. Needs a real paced dual-stream test (U24 + EOU concurrently) to measure contention/thread priority.

**(c) EOU for endpointing / turn detection / VAD support:** **Yes, as an auxiliary signal, not a blind hard cut.**
- Strengths: inline EOU in the same streaming pass (no extra model), p50 trailing EOU ~0.2–0.3 s after clip end on Libri/sixclips/TV, resets cleanly, works across silence without separate VAD. Could reduce finalization latency for voice-agent/dictation turn taking and signal pause/end to U24 pipeline.
- Caveats: 3/116 clips had premature EOU (one near an omitted "it's"); 6/20 Monsoon fragments had no trailing EOU within 1 s (cut speech); EOU latency after last word is ~0.6–0.8 s p50 on Libri (word decay + silence), not instantaneous; it is trained on single-utterance/voice-agent data. Recommend: require EOU + short energy/silence confirmation or U24 commit agreement before ending a turn; never use EOU to truncate raw audio without fallback; keep CollapseDetector unchanged.

**Availability/licence bottom line:** Official NVIDIA `.nemo` is open/gated-false under NVIDIA Open Model License (commercial OK; redistribution notice). The tested community export is complete, self-contained, verifiable by sha256 and license/NOTICE included; pin the file hash in Frost if integrated. The 137 MB CHRV repo is downloadable but lacks a card/license file and requires more custom code; not worth the 57 MB saving for now.

---

## 7. Concrete next steps (ranked)

1. **Paced dual-stream prototype (U24 + Parakeet-EOU dim, 1 thread, separate ORT session).** Feed 100 ms ticks; priority U24 committed work, EOU runs 160 ms chunks (25 ms) after U24 on ticks; render EOU tokens as dim tail (time-reconciled) and clear/drop on commits/final; record boundary tick ms, U24 committed identity (must stay exact), first dim text, per-token visual lag, visible-line dim WER/chunk edits vs M8/U8/Kroko. Expected: committed unchanged, first dim ~0.6–0.9 s, lag ~0.25 s, total enc RTF ~0.31–0.36, RAM ~2.4–2.8 GB.
2. **Decide dim profile policy:** latency-first default EOU dim vs accuracy-first Kroko for TV/number-heavy; keep U8 as in-engine accuracy reference/fallback. Add a UI toggle or domain heuristic only if dual-stream results confirm TV dim churn is visible (count dim word edits at commits on TV).
3. **EOU guardrail:** add EOU signal to endpointing state machine with a short silence/energy confirm and U24 commit check; measure false-end and turn-end latency on multi-turn audio; keep 1 s zero-tail behavior at stream stop. Test Monsoon-like cut fragments with longer silence (2–3 s) offline to quantify EOU recall vs wait.
4. **Optional small experiments:** (i) test fp32 (481 MB) or CHRV split int8 if fidelity/size matter; fp32 likely slower 2× on CPU, not for live. (ii) Add light display-only number/unit + capitalization layer for dim only (not committed) if TV dim readability matters; never feed into committed text. (iii) If speaker changes/backchannel, handle `<EOB>` like EOU (never observed here). (iv) Re-run clean-window timing and paced CPU probe when host idle to replace quiet estimates with clean raw numbers.
5. **If integrated:** vendor/record LICENSE + NOTICE for NVIDIA Open Model License; pin `imbcmdth/parakeet-realtime-eou-120m-onnx` sha256 `7dbdf3e4…c319fd` and vocab sha256 `8fe6871f…`; keep model download optional/separate from committed U24 distribution.

---

## 8. Artifacts & cleanup

All under `%LOCALAPPDATA%\Temp\opencode\wave10_realtime\` (repo untouched):

| File | Contents |
|---|---|
| `REPORT.md` | this report |
| `components_table.json` | 10-row requested table (component, size, streaming_config_latency, libri_wer_cer, tv_monsoon, rtf_chunk_ms, rss, role_verdict, license_url) |
| `model_availability.json` | repos, exact files/sizes/hashes, licences, card/published numbers |
| `summary_metrics.json` | machine summary of runs, clean estimates, EOU stats, hypothesis identity (`paced_cpu` null because probe was blocked) |
| `bench_imb_t2.json` / `bench_imb_t1.json` | full per-clip rows, hypotheses, token/chunk timelines, EOU events, per-set aggregates (threads 2 / 1) |
| `bench_imb_t2.log` / `bench_imb_t1.log` | run logs |
| `paced_cpu_probe.py` | real-time paced CPU-share probe script (queued on lock ~17 min, not run; `paced_cpu.json` not produced) |
| `bench_peou.py` | minimal streaming ORT state loop + metrics + lock |
| `prep_data.py`, `add_six.py` | eval audio cache builder (Libri90, TV, Monsoon20, sixclips) |
| `dl.py` | resumable HF downloader with expected sizes |
| `smoke_imb.py`, `build_components.py` | smoke test, table/summary builder |

**Cleanup:** downloaded ONNX models (194 MB imb int8 + 137 MB CHRV split = 331 MB) and the 51 MB eval audio cache are deleted after this report; only scripts, JSONs, report, vocab/license/driver text (~0.2 MB) remain. URIs/sha256 are in `model_availability.json` for re-download. Disk free before ~6.6 GB, during download ~6.2 GB, restored at end.

**Caveats:** small subsets (Libri 60+30, 6 clips, TV 1 clip, Monsoon 6/20); marks-kept WER inflates digit/number-word and contraction differences; timing from contended shared 2-core host with quiet-window estimates; 100 ms-tick paced numbers are event-time simulations from measured ORT per-chunk time, not slept real-time smoke; EOU latency measured against clip end (clips cut at speech end, not TTS+3 s silence); 3-premature-EOU sample tiny; dual-stream U24+EOU contention not measured (projected additive); CHRV not benchmarked.
