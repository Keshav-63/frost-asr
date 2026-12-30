# State-cached streaming Parakeet encoder — cross-dataset validation, causal normalization, latency

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Generated 2026-12-17 17:47 from temp scripts/JSONs in `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\stateful_validate` (no repo edits; combined `lookahead_q=16` graph built in memory bytes, never written to disk; one encoder ORT session at a time; shared `heavy_eval.lock` held around every model load/eval with heartbeat; threads=2, arena on; `frost.wer` marks-kept normalizer; incremental greedy TDT).

Configs: **U24** = Q=16, L=32, chunk_full mask, lookahead A=24 frames (1.92 s), lookahead keys visible; **U16** = same with A=16 frames (1.28 s). Mel frontend: `sherpa_logmel(128, normalize='none')` + whole-utterance per-feature population norm (`combined_lib.mel_frontend`), identical to the prior combined_stream sweep unless stated.

## 1. Cross-dataset WER/CER + RTF

### 1a. TV (`testing_video_english_16k.wav`, 43.37 s, 164 ref words; reference = `results/parakeet06b_v2_local.json:testing_video_text`)

| System | WER % | CER % | enc/decode RTF | chunk ms mean / p95 | note |
|---|---|---|---|---|---|
| Sherpa direct whole-file baseline (rerun, same env) | 0.00 | 0.00 | 0.180 | — | OfflineRecognizer, 7.82 s decode; committed ref 0.00/0.00 |
| Matched manual harness whole single-shot (combined graph one-shot) | 1.22 | 1.13 | 0.238 | — | full-utt pop norm + batch TDT; 2 word edits vs ref |
| Masked R16 reference (committed, `results/causal_mask_experiment.json`) | 2.44 | 0.50 | 0.132 | — | sherpa direct on masked encoder; not rerun |
| **U24** stateful streaming (lookahead 24) | 3.66 | 1.00 | 0.361 | 460.0 / 676.3 | 34 chunks, enc 15.64 s, e2e RTF 0.367 |
| **U16** stateful streaming (lookahead 16) | 6.10 | 1.50 | 0.310 | 395.0 / 491.7 | 34 chunks, enc 13.43 s, e2e RTF 0.317 |

TV hypotheses (differences vs ref):
- **U24** (WER 3.66): This one brand is finally fixing the biggest T V problem we all face: the lag. This is called the Lumio Vision 9. It's a 65-inch mini-LED TV with 50 watt loudspeakers, but that's not the crazy part. I'm sure you'll agree, most of the TVs have sluggish UIs and it just takes forever to open an app or even search for something. And this happens with not just affordable TVs, but even the expensive ones. But this is supposed to fix just that. So this has got 3GB RAM, a fast 64GB DDR4 storage, and a fast MediaTech Pentonic 700 chipset. And numbers aside, this literally does not lag at all. The apps open crazy fast. Clicks register the moment you press the buttons. If you've ever used an Apple TV, this comes very close to that. You know what? Drop your biggest TV problems and I'll tell you if this fixes that.
- **U16** (WER 6.10): This one brand is finally fixing the biggest T V problem we all face. The lag. This is called the Lumio Vision 9. It's a 65-inch mini LED TV with 50 watt loudspeakers, but that's not the crazy part. I'm sure you'll agree, most of the TVs have sluggish UIs and it just takes forever to open an app or even search for something. And this happens with not just affordable TVs, but even the expensive ones. But this is supposed to fix just that. So this has got 3 GB RAM of past 64GB DDR4 storage and a fast MediaTech Pentonic 700 chipset. And numbers aside, this literally does not lag at all. The apps open crazy fast. Clicks register the moment you press the buttons. If you've ever used an Apple TV, this comes very close to that. You know what? Drop your biggest TV problems and I'll tell you if this fixes that.
- **manual whole** (1.22): This one brand is finally fixing the biggest TV problem we all face. The lag. This is called the Lumio Vision 9. It's a 65 inch mini LED TV with 50 watt loudspeakers. But that's not the crazy part. I'm sure you'll agree most of the TVs have sluggish UIs and it just takes forever to open an app or even search for something. And this happens with not just affordable TVs, but even the expensive ones. But this is supposed to fix just that. So this has got 3GB RAM, a fast 64GB DDR4 storage and a fast Media Tech Pentonic 700 chipset. And numbers aside, this literally does not lag at all. The apps open crazy fast, clicks just to the moment you press the buttons. If you've ever used an Apple TV, this comes very close to that. You know what? Drop your biggest TV problems and I'll tell you if this fixes that.

### 1b. Monsoon6 (first 6 sorted wavs in `%LOCALAPPDATA%\Temp\opencode\monsoon`, 36.84 s, 6 utts)

| System | WER % | CER % | enc RTF | chunk ms mean / p95 | note |
|---|---|---|---|---|---|
| Sherpa direct whole-file baseline (rerun) | 6.38 | 2.23 | 0.125 | — | committed base JSON 6.38 / 2.23 |
| Matched manual harness whole single-shot | 6.38 | 2.43 | 0.122 | — | — |
| Masked R16 reference (committed) | 6.38 | 2.43 | — | — | sherpa direct on masked encoder; not rerun |
| **U24** stateful streaming | 6.38 | 2.43 | 0.253 | 290.9 / 429.8 | 32 chunks, e2e RTF 0.257 |
| **U16** stateful streaming | 7.45 | 2.84 | 0.186 | 214.6 / 288.7 | 32 chunks, e2e RTF 0.190 |

### 1c. LibriSpeech 180-clip benchmark subset (test-clean 120 stride 21 + test-other 60 stride 48; audio 836.8 s / 372.9 s)

Same 180-clip subset as the committed 180-clip benchmarks (`bench_libri.py` stride sampling; our loader's audio_s 836.8/372.9 s matches `results/libri_bench_direct.json`). **Note:** this is NOT the 60+30 (stride 43/97) 90-clip subset used in the lookahead sweep — only 3 clean clips overlap, so numbers below are not directly comparable to the 90-clip table.

| System | WER % clean / other | CER % clean / other | RTF clean / other | chunk ms mean / p95 (clean / other) | source |
|---|---|---|---|---|---|
| Sherpa direct whole-file (baseline, n=120/60) | 2.59 / 3.12 | 0.71 / 1.17 | 0.117 / 0.121 | — | committed `results/libri_bench_direct.json` |
| Shipped Frost session, wave7 (same 180 subset) | 3.28 / 4.73 | 1.78 / 2.41 | wall 0.507 / 0.497 | — | committed `results/libri_bench_session_wave7.json` (VAD-gated engine, 5120-sample pushes) |
| Shipped Frost session, previous wave (context) | 3.07 / 5.01 | 1.29 / 2.60 | wall 0.444 / 0.433 | — | committed `results/libri_bench_session.json` |
| **U24** stateful streaming (whole-utt pop norm, incremental TDT) | 3.80 / 4.06 | 2.23 / 2.03 | enc 0.237 / 0.237; e2e 0.241 / 0.242 | 279.3/444.6 / 275.1/400.1 | this work (`task1_libri180.json`) |
| **U16** stateful streaming (whole-utt pop norm, incremental TDT) | 5.75 / 3.88 | 4.73 / 2.47 | enc 0.201 / 0.179; e2e 0.205 / 0.183 | 236.6/334.6 / 208.4/271.6 | this work (`task1_libri180.json`) |

Context — prior 90-clip subset (test-clean 60 + test-other 30, stride 43/97; different clips) with the identical harness/configs (committed `eval_sweep_q16.json`):

| System (90-clip subset) | WER clean / other | CER clean / other | enc RTF clean / other |
|---|---|---|---|
| U24 committed sweep | 2.63 / 2.97 | 1.10 / 0.98 | 0.213 / 0.222 |
| U16 committed sweep | 3.77 / 3.29 | 1.46 / 1.28 | 0.183 / 0.187 |

#### Long-utterance failures on the 180-clip set (truncation / span loss)

| Config | Set | utt idx | dur s | chunks | ref words | hyp words | word edits | utt WER % | effect on set WER |
|---|---|---|---|---|---|---|---|---|---|
| U24 | test-clean | 1008 | 15.06 | 12 | 43 | 12 | 31 | 72.1 | +1.34 pp |
| **U24 test-clean summary** | | | | | | | 31 | | set WER 3.80 → **2.51** excluding 1 truncated utt(s) |
| U16 | test-clean | 1533 | 10.25 | 9 | 24 | 2 | 22 | 91.7 | +0.95 pp |
| U16 | test-clean | 1701 | 10.89 | 9 | 30 | 10 | 20 | 66.7 | +0.86 pp |
| **U16 test-clean summary** | | | | | | | 42 | | set WER 5.75 → **4.03** excluding 2 truncated utt(s) |

Error rate by clip duration (180-clip set, clean+other combined):

| Duration bucket | n utts | ref words | U24 WER % / CER % | U16 WER % / CER % |
|---|---|---|---|---|
| < 5 s | 86 | 838 | 1.79 / 0.80 | 2.03 / 1.01 |
| 5–10 s | 62 | 1304 | 3.76 / 1.62 | 3.37 / 1.74 |
| 10–15 s | 23 | 760 | 2.50 / 1.09 | 10.00 / 9.59 |
| ≥ 15 s | 9 | 470 | 10.21 / 7.49 | 7.87 / 5.91 |

Diagnosis (`diag_trunc.json`, 10 config×utt cases: clean idx 1008, 1533, 1701, 567, 1029): incremental greedy TDT == batch greedy TDT on the same streamed encoder frames in **10/10** cases (parity True), while the matched manual **whole single-shot** encoder+TDT recovers the full transcript on those clips (e.g. U24 idx 1008: streaming emits 0 tokens in chunks 4–11 → 23 tokens vs whole 43+ words; U16 idx 1533: streaming emits 5 tokens total vs whole full sentence). So the truncation is a streaming-encoder failure (long blank run / duration jumps driven by chunk-boundary errors), not an incremental-decoder bug. Note Libri refs spell numbers (e.g. 'EIGHTEEN THIRTY SEVEN') while the model outputs digits ('1837'), which inflates CER more than WER.

## 2. Causal normalization test (LibriSpeech 60+30, TV, Monsoon6)

Raw log-mel (`sherpa_logmel(128, normalize='none')`) is computed from raw audio; per-feature normalization is then applied chunk-by-chunk (chunk = 128 mel frames = 1.28 s at Q=16; tail = remainder) by the selected normalizer, and the SAME U24/U16 stateful streamer consumes the resulting mel. `whole` is the non-causal reference (whole-utterance per-feature mean/std). Modes: `cum` = Welford running stats over blocks seen so far, each block normalized with stats up to and including that block (block 0 uses its own stats); `cum_floor` = cum with std floored at 0.05; `cum_prior` = cum starting from the calibration stats as 128 pseudo-frames; `fixed_calib` = fixed per-feature mean/std constants from 30 held-out clean Libri clips; `fixed_tv` = fixed constants from TV audio; `fixed_first` = stats of the first 1.28 s block frozen; `ema` = EMA (alpha=0.25 per block) of per-block mean/var. U24 was run on Libri with `whole, cum, cum_prior, fixed_calib, fixed_first, ema` (cum_floor/fixed_tv were only run on TV/Monsoon6 for U24); U16 was run with all 8 modes. TV is 164 words (1 word = 0.61 pp), Monsoon6 94 words (1 word ≈ 1.06 pp), Libri 60+30 1748 words (1 word ≈ 0.06 pp).

### 2a. U24 — LibriSpeech 60+30 (primary)

| Normalizer mode | WER % clean / other | CER % clean / other | ΔWER clean / other (pp vs whole) | ΔCER clean / other (pp) | enc RTF clean / other |
|---|---|---|---|---|---|
| whole (reference) | 2.63 / 2.97 | 1.10 / 0.98 | +0.00 / +0.00 | +0.00 / +0.00 | 0.220 / 0.215 |
| cum | 2.63 / 2.97 | 1.15 / 0.95 | +0.00 / +0.00 | +0.05 / -0.03 | 0.219 / 0.212 |
| cum_prior | 2.28 / 3.62 | 0.70 / 1.34 | -0.35 / +0.65 | -0.40 / +0.36 | 0.228 / 0.226 |
| fixed_calib | 2.72 / 3.95 | 1.13 / 1.34 | +0.09 / +0.98 | +0.03 / +0.36 | 0.219 / 0.207 |
| fixed_first | 2.72 / 3.13 | 1.15 / 1.05 | +0.09 / +0.16 | +0.05 / +0.07 | 0.211 / 0.211 |
| ema | 2.72 / 3.13 | 1.08 / 1.02 | +0.09 / +0.16 | -0.02 / +0.04 | 0.216 / 0.212 |

Sanity check: in-harness `whole` U24 = 2.63/2.97 WER, 1.10/0.98 CER vs committed `eval_sweep_q16.json` 2.63/2.97 WER, 1.10/0.98 CER.

### U24 — TV and Monsoon6 quick check

| Normalizer mode | TV WER / CER % | TV ΔWER pp | TV hyp == whole hyp? | Monsoon6 WER / CER % | Mons ΔWER pp |
|---|---|---|---|---|---|
| whole (reference) | 3.66 / 1.00 | +0.00 | yes | 6.38 / 2.43 | +0.00 |
| cum | 4.88 / 2.01 | +1.22 | NO | 6.38 / 2.43 | +0.00 |
| cum_floor | 4.88 / 2.01 | +1.22 | NO | 6.38 / 2.43 | +0.00 |
| cum_prior | 3.66 / 1.88 | +0.00 | NO | 6.38 / 2.64 | +0.00 |
| fixed_calib | 12.20 / 7.27 | +8.54 | NO | 7.45 / 3.04 | +1.07 |
| fixed_tv | 3.66 / 1.00 | +0.00 | yes | 39.36 / 34.48 | +32.98 |
| fixed_first | 7.32 / 4.01 | +3.66 | NO | 6.38 / 2.64 | +0.00 |
| ema | 4.88 / 2.01 | +1.22 | NO | 6.38 / 2.43 | +0.00 |

### 2b. U16 — LibriSpeech 60+30 (secondary)

| Normalizer mode | WER % clean / other | CER % clean / other | ΔWER clean / other (pp vs whole) | ΔCER clean / other (pp) | enc RTF clean / other |
|---|---|---|---|---|---|
| whole (reference) | 3.77 / 3.29 | 1.46 / 1.28 | +0.00 / +0.00 | +0.00 / +0.00 | 0.242 / 0.190 |
| cum | 4.12 / 3.29 | 2.01 / 1.18 | +0.35 / +0.00 | +0.55 / -0.10 | 0.193 / 0.187 |
| cum_floor | 4.12 / 3.29 | 2.01 / 1.18 | +0.35 / +0.00 | +0.55 / -0.10 | 0.196 / 0.193 |
| cum_prior | 3.77 / 3.62 | 1.46 / 1.34 | +0.00 / +0.33 | +0.00 / +0.06 | 0.203 / 0.254 |
| fixed_calib | 4.21 / 5.11 | 1.96 / 1.64 | +0.44 / +1.82 | +0.50 / +0.36 | 0.207 / 0.208 |
| fixed_tv | 13.85 / 25.04 | 10.32 / 19.61 | +10.08 / +21.75 | +8.86 / +18.33 | 0.189 / 0.186 |
| fixed_first | 3.77 / 3.46 | 1.46 / 1.31 | +0.00 / +0.17 | +0.00 / +0.03 | 0.187 / 0.188 |
| ema | 3.86 / 3.62 | 1.48 / 1.31 | +0.09 / +0.33 | +0.02 / +0.03 | 0.190 / 0.184 |

Sanity check: in-harness `whole` U16 = 3.77/3.29 WER, 1.46/1.28 CER vs committed `eval_sweep_q16.json` 3.77/3.29 WER, 1.46/1.28 CER.

### U16 — TV and Monsoon6 quick check

| Normalizer mode | TV WER / CER % | TV ΔWER pp | TV hyp == whole hyp? | Monsoon6 WER / CER % | Mons ΔWER pp |
|---|---|---|---|---|---|
| whole (reference) | 6.10 / 1.50 | +0.00 | yes | 7.45 / 2.84 | +0.00 |
| cum | 6.71 / 1.63 | +0.61 | NO | 6.38 / 2.43 | -1.07 |
| cum_floor | 6.71 / 1.63 | +0.61 | NO | 6.38 / 2.43 | -1.07 |
| cum_prior | 5.49 / 1.50 | -0.61 | NO | 7.45 / 2.84 | +0.00 |
| fixed_calib | 12.80 / 7.02 | +6.70 | NO | 8.51 / 3.04 | +1.06 |
| fixed_tv | 6.10 / 1.50 | +0.00 | yes | 34.04 / 29.61 | +26.59 |
| fixed_first | 7.93 / 2.63 | +1.83 | NO | 6.38 / 2.43 | -1.07 |
| ema | 6.71 / 1.63 | +0.61 | NO | 7.45 / 2.84 | +0.00 |

## 3. Streaming latency (real-time pacing simulation)

Timed runner = copy of `combined_lib.CombinedStreamer.run_lookahead` with wall-clock + per-token trace capture (verified identical transcript to the original on first Libri utt and TV). Arrival model: audio arrives in bursts every 1.28 s (128 mel frames), burst k at wall t=1.28·k; call j needs audio through `window_end_mel` and becomes ready at 1.28·ceil(window_end_mel/128); processing is sequential: finish = max(ready, prev_finish) + measured chunk wall time. Token frame t covers audio [0.08·t, 0.08·(t+1)]. Lag definitions: `window` = window_end_audio_time − frame_end (intrinsic lookahead only); `burst wall` = finish_wall − frame_end (includes arrival-grid quantization + processing); `burst avail` = audio time available at emission (burst grid) − frame_end; `cont` = continuous-1× arrival finish − frame_end.

### U24 latency

| Utterance | dur s | chunks | enc ms mean / p95 | e2e RTF | token lag window p50 / p95 (s) | token lag burst-wall p50 / p95 (s) | token lag burst-avail p50 / p95 (s) | continuous-wall p50 / p95 (s) | max backlog s | first-token wall s burst / continuous |
|---|---|---|---|---|---|---|---|---|---|---|
| test-other[97] | 2.31 | 2 | 191.3 / 231.6 | 0.170 | 1.08 / 1.80 | 1.56 / 2.28 | 1.07 / 1.79 | 1.32 / 2.04 | 0.39 | 2.80 / 2.56 |
| test-clean[774] | 5.09 | 4 | 229.9 / 279.6 | 0.185 | 2.14 / 2.89 | 2.90 / 3.82 | 2.56 / 3.53 | 2.37 / 3.18 | 0.66 | 4.13 / 3.49 |
| test-clean[1161] | 7.83 | 7 | 234.6 / 304.2 | 0.215 | 2.24 / 3.04 | 3.29 / 4.00 | 2.88 / 3.68 | 2.55 / 3.35 | 0.52 | 4.09 / 3.45 |
| test-clean[1247] | 12.75 | 10 | 275.9 / 327.3 | 0.221 | 2.36 / 3.04 | 3.27 / 4.01 | 2.96 / 3.68 | 2.67 / 3.37 | 0.73 | 4.13 / 3.49 |
| test-other[1455] | 22.77 | 18 | 298.8 / 360.6 | 0.241 | 2.48 / 3.06 | 3.43 / 4.04 | 3.12 / 3.68 | 2.79 / 3.40 | 0.89 | 4.07 / 3.43 |
| tv[0] | 43.38 | 34 | 399.4 / 572.0 | 0.318 | 2.48 / 3.12 | 3.54 / 4.18 | 3.12 / 3.76 | 2.90 / 3.54 | 1.27 | 4.06 / 3.42 |
| tv_segment[0] | 10.00 | 8 | 264.3 / 331.1 | 0.216 | 2.32 / 3.04 | 3.29 / 3.96 | 2.96 / 3.66 | 2.65 / 3.32 | 0.73 | 4.09 / 3.45 |
| **Libri selected agg (5 utts)** | 50.76 | 41 | 270.3 / 354.9 | 0.223 | 2.32 / 3.04 | 3.29 / 4.01 | 2.96 / 3.68 | 2.65 / 3.37 | — | — |

- **U24 first-token latency (mid-utterance TV segment 20–30 s, fresh stream)**: 4.09 s on the 1.28 s burst grid (3.20 s lookahead window + 0.89 s grid/processing) / 3.45 s under continuous arrival; first token piece '▁just'.
- **U24 full TV**: first token emitted at 4.06 s burst / 3.42 s continuous; TV chunk enc ms mean/p95 399.4/572.0, e2e RTF 0.318 (long 543-frame sequence: attention scores span full T_total).
- Token lag arithmetic: U24 lookahead window ends 1.92 s past the last emitted core frame (window lag 1.92–3.12 s across the 16 frames of a chunk); the 1.28 s burst grid adds up to 0.64 s for U24 (3.2 s initial window → ready at 3.84 s) while U16's 2.56 s window lands exactly on a burst boundary, so U16 `burst-avail` equals `window`; `burst-wall` further adds measured chunk wall time incl. decoder (enc ~0.19–0.30 s/chunk, dec ~0.006 s/chunk). The sequential runner never accumulates backlog (max backlog < one burst interval), so e2e RTF ≈ enc+dec RTF and lag is dominated by algorithmic lookahead, not compute.

### U16 latency

| Utterance | dur s | chunks | enc ms mean / p95 | e2e RTF | token lag window p50 / p95 (s) | token lag burst-wall p50 / p95 (s) | token lag burst-avail p50 / p95 (s) | continuous-wall p50 / p95 (s) | max backlog s | first-token wall s burst / continuous |
|---|---|---|---|---|---|---|---|---|---|---|
| test-other[97] | 2.31 | 2 | 202.6 / 230.1 | 0.180 | 1.08 / 1.80 | 1.57 / 2.28 | 1.07 / 1.79 | 1.33 / 2.04 | 0.42 | 2.80 / 2.56 |
| test-clean[774] | 5.09 | 4 | 192.8 / 223.4 | 0.155 | 1.66 / 2.38 | 1.90 / 2.61 | 1.66 / 2.38 | 1.88 / 2.61 | 0.36 | 2.76 / 2.76 |
| test-clean[1161] | 7.83 | 7 | 224.6 / 279.2 | 0.207 | 1.76 / 2.41 | 2.06 / 2.70 | 1.76 / 2.41 | 2.02 / 2.70 | 0.34 | 2.76 / 2.76 |
| test-clean[1247] | 12.75 | 10 | 245.3 / 287.2 | 0.197 | 1.76 / 2.45 | 2.03 / 2.70 | 1.76 / 2.45 | 2.03 / 2.70 | 0.49 | 2.79 / 2.79 |
| test-other[1455] | 22.77 | 18 | 303.1 / 415.6 | 0.246 | 1.84 / 2.40 | 2.16 / 2.75 | 1.84 / 2.40 | 2.15 / 2.73 | 0.71 | 2.79 / 2.79 |
| tv[0] | 43.38 | 34 | 361.2 / 451.3 | 0.289 | 1.84 / 2.48 | 2.21 / 2.83 | 1.84 / 2.48 | 2.21 / 2.83 | 0.69 | 2.88 / 2.88 |
| tv_segment[0] | 10.00 | 8 | 233.9 / 271.3 | 0.192 | 1.68 / 2.40 | 2.00 / 2.65 | 1.68 / 2.40 | 1.95 / 2.65 | 0.43 | 2.80 / 2.80 |
| **Libri selected agg (5 utts)** | 50.76 | 41 | 259.9 / 394.5 | 0.216 | 1.76 / 2.40 | 2.07 / 2.72 | 1.76 / 2.40 | 2.04 / 2.71 | — | — |

- **U16 first-token latency (mid-utterance TV segment 20–30 s, fresh stream)**: 2.80 s on the 1.28 s burst grid (2.56 s lookahead window + 0.24 s grid/processing) / 2.80 s under continuous arrival; first token piece '▁N'.
- **U16 full TV**: first token emitted at 2.88 s burst / 2.88 s continuous; TV chunk enc ms mean/p95 361.2/451.3, e2e RTF 0.289 (long 543-frame sequence: attention scores span full T_total).
- Token lag arithmetic: U24 lookahead window ends 1.92 s past the last emitted core frame (window lag 1.92–3.12 s across the 16 frames of a chunk); the 1.28 s burst grid adds up to 0.64 s for U24 (3.2 s initial window → ready at 3.84 s) while U16's 2.56 s window lands exactly on a burst boundary, so U16 `burst-avail` equals `window`; `burst-wall` further adds measured chunk wall time incl. decoder (enc ~0.19–0.30 s/chunk, dec ~0.006 s/chunk). The sequential runner never accumulates backlog (max backlog < one burst interval), so e2e RTF ≈ enc+dec RTF and lag is dominated by algorithmic lookahead, not compute.

## 4. Verdict & caveats

### Causal normalization verdict

- **U24 Libri 60+30, cumulative Welford (`cum`)**: WER 2.63/2.97 vs whole 2.63/2.97 (Δ +0.00/+0.00 pp clean/other); CER 1.15/0.95 vs 1.10/0.98 (Δ +0.05/-0.03 pp).
  Per-utterance movement (`cum` vs `whole`): test-clean: 12/60 hyps changed, net +0 word edits; test-other: 6/30 hyps changed, net +0 word edits → differences are scattered per-clip noise, not a systematic shift.
- **U24 TV / Monsoon6, `cum`**: TV 4.88/2.01 vs whole 3.66/1.00 (Δ +1.22 pp WER); Monsoon6 6.38/2.43 vs whole 6.38/2.43 (Δ +0.00 pp WER).
- **U16 Libri 60+30, cumulative Welford (`cum`)**: WER 4.12/3.29 vs whole 3.77/3.29 (Δ +0.35/+0.00 pp clean/other); CER 2.01/1.18 vs 1.46/1.28 (Δ +0.55/-0.10 pp).
  Per-utterance movement (`cum` vs `whole`): test-clean: 11/60 hyps changed, net +4 word edits; test-other: 5/30 hyps changed, net +0 word edits → differences are scattered per-clip noise, not a systematic shift.
- **U16 TV / Monsoon6, `cum`**: TV 6.71/1.63 vs whole 6.10/1.50 (Δ +0.61 pp WER); Monsoon6 6.38/2.43 vs whole 7.45/2.84 (Δ -1.07 pp WER).
- **TV/Monsoon6 movement under `cum`**: U24 TV 6→8 word edits (drops the phrase 'the lag.'; 1 word = 0.61 pp); U16 TV 10→11 edits ('700'→'70'); U16 Monsoon6 improves 7.45→6.38% (same 1 word edit). `cum_floor` (std floor 0.05) gives identical WER/CER to `cum` on TV/Monsoon6 for both configs. `cum_prior`, `fixed_first` and `ema` move TV/Monsoon by 0–3 word edits; `fixed_first` and `fixed_calib` degrade TV the most among adaptive/plausible options.
- **Verdict:** cumulative running (Welford) normalization over 1.28 s chunks — computed causally with stats up to and including the current chunk — is essentially free on U24 (0.00/0.00 pp WER; CER ±0.05 pp) and costs at most +0.35 pp clean WER / +0.55 pp clean CER on U16 (0.00 pp on other), with small mixed changes on TV/Monsoon6 consistent with a few word edits (TV 1 word = 0.61 pp). Fixed global per-feature constants are NOT safe across domains: clean-Libri-calibrated `fixed_calib` costs +0.98 pp (U24) / +1.82 pp (U16) other-set WER on Libri and +8.5 / +6.7 pp TV WER (U24/U16); TV-calibrated `fixed_tv` is identical to whole on TV but catastrophic on Monsoon6 (39.4% / 34.0% WER). Per-utt first-block stats (`fixed_first`) and EMA are better than cross-domain fixed constants but still slightly worse than cumulative Welford on Libri (+0.1–0.3 pp). The calibration prior variant (`cum_prior`) helps clean on U24 but hurts other (+0.65 pp) and is mixed on U16 (+0.33 pp other). Recommendation: use plain cumulative Welford (with an optional tiny std floor for silence-heavy audio, e.g. `cum_floor` 0.05 which was identical to `cum` on these sets) instead of whole-utterance normalization.

### Caveats

- **Sample noise (small n).** TV is one 43.4 s file with 164 reference words → 1 word edit = 0.61 pp WER; Monsoon6 is 6 clips / 36.8 s / 94 ref words (1 word ≈ 1.06 pp); Libri 60+30 is 90 clips (1748 ref words) and its stride-43/97 subset differs from the 180-clip stride-21/48 subset (3372 ref words; only 3 clean clips overlap). Do not compare 90-clip and 180-clip numbers directly.
- **Long-utterance streaming failures on 180 clips.** On the 180-clip set U24 clean WER is inflated by one truncated clip (idx 1008, 15.1 s; +1.34 pp of the 3.80%); U16 clean suffers idx 1533/1701 truncations plus span loss on idx 567/1029; other set has no hard truncations. Incremental == batch TDT on the same streamed frames, and whole single-shot recovers the full transcript, so this is a streaming-encoder/TDT blank-run failure at chunk boundaries, not an incremental-decoder bug. It was not visible at this severity on the 90-clip subset (which has no such long clips) — this is the main honesty caveat for U24/U16 accuracy parity.
- **Harness differences.** Direct baselines use sherpa `OfflineRecognizer` whole-file (internal knf frontend/TDT); our streaming runs use manual `sherpa_logmel(128)` + numpy population norm + greedy TDT (`IncrementalTDT`). Matched manual whole single-shot differs slightly from sherpa (TV 1.22% vs 0.0%; Monsoon6 CER 2.43 vs 2.23; Libri 60+30 prior 2.54/2.31 vs 2.45/2.80). Shipped session wave7 numbers (3.28/4.73) come from the Frost VAD-gated engine fed 5120-sample pushes with commit policy and wall RTF covering the whole engine — a different pipeline from raw encoder chunking; they are quoted from `results/libri_bench_session_wave7.json`, not rerun. Masked R16 references are quoted from `results/causal_mask_experiment.json` (sherpa direct on the masked encoder), not rerun (would need a 600 MB on-disk model, skipped under disk constraint).
- **Non-causal reference.** All Task-1 numbers (and the `whole` column of Task 2) use whole-utterance per-feature mean/std, which is two-pass (uses future audio). Task 2 quantifies the streaming-causal replacement; encoder latency excludes the mel frontend (frontend cost is ~ms per clip, and normalization itself measured ≤ ~20 ms per utterance in numpy).
- **Timings noisy / host slower than prior sweep.** Measured enc RTF (U24 ~0.24 on Libri 180, 0.22–0.24 on 60+30; TV 0.32–0.36 across runs) is higher than the committed sweep (0.213–0.222) and build/session times were 8.6–14.7 s / 3–6.8 s vs 4.0 / 2.8 s earlier, indicating host contention/frequency variation (TV U24 was 0.361 in task1 during the slowest build, 0.290–0.318 in task2/task3). Chunk cost grows with utterance length because attention scores are still computed over the full cached T_total (masked keys are not sliced from the KV tensor), so long TV (543 frames) chunks cost ~400–460 ms (U24) vs ~250–280 ms on short Libri clips.
- **Causal norm chunking subtlety.** Normalization blocks are 128 raw-mel frames (1.28 s) aligned with core frame chunks; the U24 lookahead window of a call reads up to 1.5 blocks ahead (A=24 frames = 1.92 s), so lookahead keys use stats through their own 1.28 s block (up to 0.64 s more audio than the encoder call's actual window); emitted core frames only ever use stats up to their own block. `cum` uses no prior/floor; on Libri 60+30 no first-block bin std was < 0.05 (min 0.093), on Monsoon6 silent bins reached 0.003 where `cum_floor` (std floor 0.05) guarded against blow-up and gave identical WER.
- **Lock/disk.** Shared `heavy_eval.lock` (os.makedirs + heartbeat, 15 min stale timeout) was held for every model load/eval and released; one encoder ORT session at a time; model built as in-memory bytes only — no `.onnx` written to disk; no repository files modified.

## 5. Artifacts (temp dir)

- Scripts: `sv_lib.py`, `run_task1_tv_monsoon.py`, `run_task1_libri180.py`, `run_task2.py`, `run_task3.py`, `diag_trunc.py`, `make_report.py`, `summarize_task2.py`
- JSONs: `task1_tv_monsoon.json`, `task1_libri180.json`, `task2_causal_norm.json`, `task3_latency.json`, `diag_trunc.json`, `calib_norm.json`, `libri180_indices.json`, `summary.json`
- Logs: `task1_tv_monsoon.log`, `task1_libri180.log`, `task2_causal_norm.log`, `task3_latency.log`, `diag_trunc.log`
