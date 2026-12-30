# Frost-ASR stateful streaming engine — honest benchmark & SOTA comparison (Wave 9)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-18 · **Repo state:** `C:\Users\Keshav suthar\Desktop\frost-asr` @ `4f3f4e4` (post graph-opt integration `4517c89`, latest commit `4f3f4e4` adds display-only provisional + structural view)  
**Scope:** temp-only; no repo edits. Artifacts in `%LOCALAPPDATA%\Temp\opencode\wave9_bench\` (`REPORT.md`, `accuracy.csv`, `performance.csv`, `sota.csv`, `provisional.csv`, `results.json`, `build_tables.py`, `tv_sanity.json/.log`).  
**Engine under test:** `frost.stream.stateful_encoder.StatefulParakeetSession` — fixed **U24** (Q=16 core frames = 1.28 s cadence, A=24 lookahead frames = 1.92 s, L=128 chunk_full left window, W=128 bounded KV slice), default exact graph opts (`linpos_cache + dw_exact + nomask`), incremental greedy TDT, collapse detector + whole-utterance fallback, optional display-only provisional stream (M8 default / U8 opt-in), derived formatting/structural views.  
**Test box:** Intel i3-1115G4 (2 physical / 4 logical cores, AVX-512 VNNI), 8 GB RAM, Windows 11, Python 3.11, onnxruntime 1.22.0 CPU EP, onnx 1.23.2, sherpa-onnx 2.0.4, **threads=2 / inter=1**, shared `heavy_eval.lock`, one encoder session at a time, model built in memory (no 600 MB ONNX on disk).  
**Normalizer:** `frost.wer` (NFKC + lowercase, punctuation→space, **combining marks kept**; no number normalization, no filler removal) unless a row is explicitly external.

Provenance tags: **[C]** committed in repo (`docs/` or `results/`); **[T]** temp artifact under `%LOCALAPPDATA%\Temp\opencode\` (produced by the committed wave and referenced by its committed report); **[W]** external web publication (URL + access date in §7). “n/m” = not measured in committed results.

---

## 0. TL;DR

1. **One exact streaming configuration exists: U24 (+ graph opts).** Bit-exact graph rewrite gives SHA-256-identical outputs on 74/74 tensors across 15/15 chunk geometries; transcripts are **90/90 identical** on Libri 60+30 and **27/27 identical** on the long-27 set vs the pre-optimization U24 reference; WER/CER are unchanged by construction. No other tested latency variant (U16, Q16-A20, Q16-A22, Q12-A24, Q8-A24, Q8-A20) is transcript-identical, and every alternative trades accuracy and/or robustness: Q16-A20 (no new collapses, rescues `1790`) costs +0.26/+0.82 pp WER; Q16-A22 adds a collapse (`known:1533`); Q12-A24 drifts +0.26/+0.66 pp and degrades `1790`; Q8-A24 / Q8-A20 add 3 / 4 new collapses; U16 is unreliable.
2. **Accuracy vs its own offline model (frozen Parakeet-TDT-0.6B-v2 int8, whole-file):** U24 streaming is within **+0.09 / +0.82 pp WER** of the matched manual single-shot harness on Libri 60+30 (2.63/3.13 vs 2.54/2.31) and within **+0.18 / +0.33 pp** of sherpa direct offline (2.45/2.80). On Libri 180 it is **−0.13 / +0.19 pp** vs sherpa direct offline (2.46/3.31 vs 2.59/3.12). On Monsoon6 it **ties** both offline baselines at 6.38% WER. On the single TV clip it **lags** (3.66% vs 1.22% matched manual whole / 0.00% sherpa direct; 6 word edits vs 2). Raw U24 still collapses on ~2.5% (1/40, 95% CI 0.4–12.9%) of out-of-set long clips; detector + whole-file fallback mitigates this (long-40 4.09→2.81%, known-7 13.48→2.25%) for +0.0036 RTF overall (1.24% of streaming compute).
3. **Speed is now CPU-credible:** current U24 encoder RTF **0.172** (0.156 in the quiet window), e2e RTF **0.180** (0.165 quiet), encoder chunk **200.6 ms mean / 284.0 ms p95** (183/247 quiet) at 1.28 s cadence on 2 threads of a 2-core laptop CPU — **−25% to −35%** vs pre-graph-opt U24. Startup **6.5–8.0 s** quiet, RSS **~2.0 GB** after load / **2.36 GB** with full LinPos cache, transient peak ~2.55 GB. Python-side overhead is ~1–2% of chunk wall.
4. **Latency is dominated by the 3.20 s initial window / 1.92 s lookahead, not compute:** intrinsic token lag (window) **p50 2.25 s / p95 3.05 s**; continuous-arrival wall lag **2.48 / 3.28 s**; 1.28 s burst-grid wall lag **3.16 / 3.93 s**; first committed token **mean 3.26 s / p50 3.41 s / p95 3.47 s** (continuous) and **3.91 / 4.06 / 4.12 s** (burst). The optional display-only **M8** provisional stream cuts first visual text on clips >3.2 s from ~3.56 s to **~2.17 s (−1.39 s)** and visual lag p50/p95 from 2.77/3.52 s to **1.73/2.35 s**, at **+0.139 encoder RTF** (total 0.348) and **10.58% provisional WER**; U8 display is much more accurate (3.65% WER) but collapsed on 1/10 long clips.
5. **External SOTA (full LibriSpeech test sets, not our subsets; see §4):** offline Parakeet-TDT-0.6B-v2 reports **1.69 / 3.19** (whisper-normalizer, A100, RTFx ~3380); streaming-trained cache-aware systems at 40–1120 ms lookahead report roughly **2.2–2.8 test-clean / 4.8–6.4 test-other** (NeMo cache-aware FastConformer-Hybrid 114M RNNT; Nemotron-Speech-Streaming-En-0.6B; icefall streaming Zipformer 320/640 ms), while Zipformer2 1.28 s streaming reports 3.94/9.17 and streaming Whisper large-v2 1 s Simul-Whisper 3.89/8.89. These are GPU-class or larger-lookahead systems on different data/normalizers. They show Frost **lags the streaming SOTA frontier on latency (2.25–3.05 s window lag vs 40–1120 ms lookahead/chunk)**; on accuracy, full-set streaming SOTA sits at ~2.2–2.8 test-clean / 4.8–6.4 test-other on full LibriSpeech, while Frost’s 2.63/3.13 (60+30) and 2.46/3.31 (180) are subset numbers that cannot be placed on the same axis (for scale: the same family’s offline full-set number is 1.69/3.19, and Frost’s subset gap vs its own offline reference is +0.09/+0.82 pp on 60+30). Frost **leads on CPU-only deployment efficiency with zero retraining and exact parity to its own offline model**.
6. **Biggest honesty caveats:** tiny evaluation subsets (60/30, 120/60, one 43 s TV clip, six Monsoon clips, 27/40 long clips), marks-kept normalizer that does not normalize number words (inflates CER against spelled-number Libri refs), whole-utterance (non-causal) normalization in all primary accuracy numbers, heavily contended timing windows (±20–40%), and provisional numbers that are prototype/display-only and not re-measured after integration.

---

## 1. Evaluation sets (what exactly was measured)

| Set | Composition | Clips | Audio s | Normalized ref words (clean / other) | Notes |
|---|---|---:|---:|---:|---|
| **Libri 60+30** | LibriSpeech test-clean n=60 + test-other n=30, stride sample (43 / 97); used by lookahead sweep, validation, fix, latency sweep, graph-opt integration | 90 (60 + 30) | 626.76 (417.71 + 209.05) | 1748 (1141 / 607) | 536 chunks under U24; 1 word ≈ 0.06 pp |
| **Libri 180** | LibriSpeech test-clean n=120 + test-other n=60, stride sample (21 / 48); matches committed `libri_bench_direct.json` | 180 (120 + 60) | 1209.65 (836.76 + 372.89) | 3372 (2314 / 1058) | Different clips from 60+30 (only 3 clean clips overlap); 1030 chunks |
| **TV** | `testing_video_english_16k.wav`, 43.37 s tech-review clip; reference = `results/parakeet06b_v2_local.json:testing_video_text` (sherpa offline decode) | 1 | 43.375 | 164 | 34 chunks; 1 word = 0.61 pp |
| **Monsoon6** | First 6 sorted wavs in `%LOCALAPPDATA%\Temp\opencode\monsoon` (in-the-wild Indian-English accented speech) | 6 | 36.84 | 94 | 32 chunks; 1 word ≈ 1.06 pp |
| **Long-27** | known-7 probes {258,567,1008,1029,1455,1533,1701} + 10 out-of-set clean + 10 out-of-set other (≥9 s), excluding subset clips | 27 | 421.74 | — | 341 chunks; used by latency sweep + graph-opt integration |
| **Long-40** | Out-of-set long clips ≥9 s: 20 clean + 20 other (excludes 180-set and 60+30 subsets), incl. `test-clean_long:1790` | 40 | 588.52 | — | Collapse/fallback probe |
| **Known-7** | Failure-enriched special clips above (incl. 1455) | 7 | 104.32 | — | Collapse/fallback probe |
| **Sample30 / short16 / synth** | 30-clip 60+30 sample (212.92 s); 16 out-of-set short 1.5–4.5 s clips (54.26 s); 2 silence-padded speech (36.45 s); 6 silent/noise clips (60 s) | 54 | 363.63 | — | Detector/fallback negatives |
| **Provisional 6-clip** | 5 Libri (clean 0, 873, 1746; other 0, 1469) + TV; 75.81 s, 274 words | 6 | 75.81 | 274 | Prototype display measurements only |
| **Monsoon×20** | First 20 sorted Monsoon wavs (legacy native-endpoint comparison) | 20 | — | — | Only used for legacy external-endpoint rows |

Sources: [C] `docs/STATEFUL_VALIDATION_REPORT.md`, `docs/COMBINED_STREAMING_SWEEP_REPORT.md`, `docs/STATEFUL_HARDEN_REPORT.md`, `results/stateful_fix_summary.json`, `results/stateful_harden_summary.json`, `results/stateful_validate_summary.json`, `docs/PROVISIONAL_DISPLAY_REPORT.md`; word counts computed from committed/temp refs with `frost.wer.normalize` [T `stateful_fix/fixed_eval_l128.json`].

---

## 2. Accuracy

### 2.1 Main table — Frost stack on our exact subsets (WER % / CER %, `frost.wer` marks kept)

#### LibriSpeech 60+30 (test-clean n=60 / test-other n=30; 626.76 s; 1748 ref words)

| System | WER clean / other | CER clean / other | Enc RTF clean / other | Provenance |
|---|---|---|---|---|
| Frozen Parakeet-TDT-0.6B-v2 int8, sherpa `OfflineRecognizer` whole-file | **2.45 / 2.80** | 0.86 / 0.92 | n/m (180-set: 0.117 / 0.121) | [C] `docs/COMBINED_STREAMING_SWEEP_REPORT.md` prior numbers |
| Matched manual harness, whole single-shot (utterance pop-norm + batch TDT) | 2.54 / 2.31 | 0.96 / 0.75 | 0.0896 / 0.1045 | [C] `results/combined_stream_eval_baseline.json` |
| One-shot block-chunk mask Q16 L32 (no streaming boundary) | 3.33 / 5.44 | 1.49 / 2.85 | 0.0885 / 0.0858 | [C] `docs/COMBINED_STREAMING_SWEEP_REPORT.md` |
| U24 pre-fix (Q16 A24 **L=32** unbounded KV) — superseded | 2.63 / 2.97 | 1.10 / 0.98 | 0.2130 / 0.2220 | [C] `results/combined_stream_eval_sweep_q16.json` |
| **U24 fixed (L=128, W=128 slice, A=24), pre-graph-opt** | **2.63 / 3.13** | 1.10 / 1.08 | 0.241–0.302 (2 windows) | [C] `results/stateful_fix_summary.json` P3; [T] `graph_opt/integration_verify_libri90.json` baseline |
| **U24 fixed + graph opts (CURRENT, default `linpos_cache+dw_exact+nomask`)** | **2.63 / 3.13** | **1.10 / 1.08** | **0.1736 / 0.1675** (all 0.1716; e2e 0.1823 / 0.1752, all 0.1799) | [C] `docs/GRAPH_OPT_INTEGRATION_REPORT.md`; [T] `graph_opt/integration_verify_libri90.json`; 90/90 transcripts identical to fixed U24 |
| U16 legacy (Q16 A16), sweep L=32 — rejected/unreliable | 3.77 / 3.29 | 1.46 / 1.28 | 0.1831 / 0.1873 | [C] `results/combined_stream_eval_sweep_q16.json`; `docs/STATEFUL_FIX_REPORT.md` |

- The pre-fix L=32 → fixed L=128 change moved **other** WER 2.97→3.13 and CER 0.98→1.08 while clean was unchanged; the graph-opt rewrite moved no token at all (0 diffs, 0 token-count diffs).
- Quiet-window graph-opt eval (commit `228c837` doc): enc RTF **0.1563**, e2e **0.1648**, same 2.63/3.13 WER/CER [C `docs/GRAPH_OPTIMIZATION_REPORT.md`, T `graph_opt/table.json`].

#### LibriSpeech 180 (test-clean n=120 / test-other n=60; 1209.65 s; 3372 ref words)

| System | WER clean / other | CER clean / other | Enc RTF clean / other | Provenance |
|---|---|---|---|---|
| Frozen Parakeet int8, sherpa direct whole-file | **2.59 / 3.12** | 0.71 / 1.17 | 0.117 / 0.121 | [C] `results/libri_bench_direct.json`; `results/stateful_validate_summary.json` |
| Matched manual harness whole single-shot | n/m | n/m | n/m | not measured in committed 180-set results |
| Shipped Frost VAD session, wave7 (5120-sample pushes) | 3.28 / 4.73 | 1.78 / 2.41 | wall RTF 0.507 / 0.497; lag p50 2.04 / 1.64 s, p95 7.36 / 6.88 s | [C] `results/libri_bench_session_wave7.json` |
| U24 pre-fix (L=32) — superseded | 3.80 / 4.06 | 2.23 / 2.03 | 0.2366 / 0.2368 | [C] `results/stateful_validate_summary.json`; clean inflated +1.34 pp by 1 truncation (`test-clean:1008`, WER 72.1%) |
| **U24 fixed (L=128, W=128, A=24), pre-graph-opt** | **2.46 / 3.31** | 0.96 / 1.54 | 0.2424 / 0.2472 (e2e 0.2472 / 0.2521) | [C] `results/stateful_fix_summary.json` P4 |
| **U24 fixed + graph opts (CURRENT)** | **2.46 / 3.31** (carried over; same tokens by bit-exactness) | 0.96 / 1.54 | **not re-run on 180** post-graph-opt (see caveat) | [C] fix numbers + [C] bit-exact parity `GRAPH_OPT_INTEGRATION_REPORT.md` |
| U16 legacy (pre-fix) — rejected | 5.75 / 3.88 | 4.73 / 2.47 | 0.2005 / 0.1794 | [C] `results/stateful_validate_summary.json` |

- Pre-fix U24 clean 3.80% was inflated by one truncated clip (`test-clean:1008`, 15.1 s, 31 word edits, +1.34 pp); fixed L=128 makes it 2.33% WER (31 → 1 word edits) and the 180-set clean becomes 2.46%.

#### TV (1 clip, 43.375 s, 164 ref words)

| System | WER % | CER % | Enc RTF | Chunk ms mean / p95 | Provenance |
|---|---:|---:|---|---|---|
| Frozen Parakeet int8, sherpa direct whole-file (rerun) | **0.00** | 0.00 | 0.180 (decode 7.82 s) | — | [C] `results/stateful_validate_summary.json` (ref text = this decode) |
| Matched manual harness whole single-shot | 1.22 | 1.13 | 0.238 (e2e 0.244) | — | [C] `results/stateful_validate_summary.json` |
| Masked R16 reference (sherpa direct on masked encoder, not rerun) | 2.44 | 0.50 | 0.132 | — | [C] `results/stateful_validate_summary.json`, `results/causal_mask_experiment.json` |
| U24 pre-fix (L=32) and fixed (L=128), pre-graph-opt | **3.66** | 1.00 | 0.239–0.298 (2-rep means); 0.2711 fixed eval | 305–380 / 358–612 (L128); 460 / 676 (pre-fix contended run) | [C] `results/stateful_validate_summary.json`, `results/stateful_fix_summary.json` P2 + timing_compare |
| **U24 fixed + graph opts (CURRENT) — sanity re-run this wave** | **3.66** | **1.00** | 0.5209 (host-contended; NOT usable as perf) | p50 373.5 ms, p95 2268.6, max 3130 (contended) | [T] `wave9_bench/tv_sanity.json`; text **identical** to committed fixed-L128 TV hyp; 314 tokens, 34 chunks, 0 flags |
| U16 legacy — rejected | 6.10 | 1.50 | 0.310 | 395 / 492 | [C] `results/stateful_validate_summary.json` |

- TV hypothesis differences vs ref (normalized words): U24 makes 6 word edits (3.66%) — `tv`→`t v` (2 edits), `media tech`→`mediatech` (2 edits), deletion of `to` ("clicks register to the moment") and deletion of `so` ("buttons so if you've ever"); matched manual whole makes 2 edits (1.22%); sherpa direct equals the ref by definition (0.00%). 1 word = 0.61 pp — single-clip result is high-variance.
- Post-fix vs pre-fix TV: token count 318→314, WER/CER identical 3.66/1.00.

#### Monsoon6 (6 utts, 36.84 s, 94 ref words)

| System | WER % | CER % | Enc RTF | Chunk ms mean / p95 | Provenance |
|---|---:|---:|---|---|---|
| Frozen Parakeet int8, sherpa direct whole-file (rerun) | **6.38** | 2.23 | 0.125 (decode 4.61 s) | — | [C] `results/stateful_validate_summary.json`; committed base 6.38 / 2.23 |
| Matched manual harness whole single-shot | 6.38 | 2.43 | 0.122 (e2e 0.125) | — | [C] `results/stateful_validate_summary.json` |
| Masked R16 reference (committed) | 6.38 | 2.43 | — | — | [C] `results/stateful_validate_summary.json` |
| U24 pre-fix (L=32) | **6.38** | 2.43 | 0.2527 (e2e 0.257) | 290.9 / 429.8 | [C] `results/stateful_validate_summary.json` |
| U24 fixed (L=128), pre-graph-opt | 6.38 | 2.43 | 0.207–0.243 (2-rep); 0.2975 fixed eval | 238–280 / 329–517 | [C] `results/stateful_fix_summary.json` P2 + timing_compare |
| **U24 fixed + graph opts (CURRENT)** | **6.38** (carried over; bit-exact) | 2.43 | not re-run post-graph-opt | — | [C] fix numbers + bit-exact parity; no post-graph-opt Monsoon6 eval committed |
| U16 legacy — rejected | 7.45 | 2.84 | 0.186 | 215 / 289 | [C] `results/stateful_validate_summary.json` |

- Monsoon6 U24 = 1 word edit out of 94; ties both offline baselines on WER, CER 2.43 vs sherpa 2.23.

### 2.2 Long-clip robustness, collapse detector, fallback (fixed U24 + detector/fallback; utterance-normalized harness)

| Group | Clips | Audio s | Flagged / rate | Raw U24 WER / CER % | Whole single-shot WER / CER % | **With detector+fallback WER / CER %** | Fallback extra compute | Provenance |
|---|---:|---:|---|---:|---:|---:|---|---|
| Out-of-set long-40 (≥9 s; 20 clean + 20 other) | 40 | 588.52 | 1 (2.5%; `test-clean_long:1790`) | 4.09 / 2.13 | 2.32 / 0.53 | **2.81 / 0.80** | 1.52 s; 0.0026 RTF over all audio; 0.87% of stream compute | [C] `results/stateful_harden_summary.json`, `docs/STATEFUL_HARDEN_REPORT.md` |
| Known-7 (failure-enriched) | 7 | 104.32 | 1 (14.3%; `known:1455`) | 13.48 / 11.99 | 2.62 / 0.83 | **2.25 / 0.76** | 2.04 s; 0.0195 RTF; 5.67% | same |
| 60+30 sample (30 clips) | 30 | 212.92 | 0 (0%) | 2.95 / 1.04 | 2.30 / 1.07 | 2.95 / 1.04 | 0 | same |
| Short 1.5–4.5 s | 16 | 54.26 | 0 | 5.76 / 2.02 | 5.76 / 2.02 | 5.76 / 2.02 | 0 | same |
| Synthetic silence-padded speech | 2 | 36.45 | 0 | 1.16 / 1.30 | 1.16 / 1.30 | 1.16 / 1.30 | 0 | same |
| Synthetic silent / noise | 6 | 60.00 | 0 | — | — | — | 0 | same |
| **All 95 speech clips** | 95 | 996.47 | **2 (2.1%)** | — | — | — | **3.56 s = 0.0036 RTF (1.24% of stream compute)** | same |
| Long-27 raw streaming (no fallback), current graph | 27 | 421.74 | (2 raw collapses) | 6.94 / 5.27 | — | n/m combined (see groups) | — | [T] `graph_opt/integration_verify_long.json`; baseline & optimized identical |

- **Collapse rate (raw fixed U24):** 1/40 = **2.5%** (95% Wilson CI 0.4–12.9%; clean 1/20, other 0/20); with known probes 2/47 = **4.3%** (CI 1.2–14.3%); 0/30 sample, 0/16 short, 0/2 synth speech, 0/6 silent/noise.
- **Detector (Z_K2: speech-active chunk `raw_mel_max > −12.0` + cum_tokens ≥ 3 + K=2 consecutive zero-token chunks; optional finish belt W=4, speech ≥ 2.0 s, tokens/speech-s < 0.3):** TPR **2/2**, FPR **0/93** good speech clips, **0/6** silent/noise. Flags at chunk 6 (8.96 s) for `1790` (13.93 s clip) and chunk 8 (11.52 s) for `1455` (21.25 s) = **2.56 s after collapse start**. Blank-confidence-only rules had 15/93 false positives.
- Fallback = whole single-shot encoder + batch greedy TDT on the buffered utterance at `finish()` (~0.10 RTF; 1.52 s extra for 13.9 s clip, 2.04 s extra for 21.3 s clip). Alternative re-stream configs are per-clip inconsistent (A28/L32 rescue 1790 but A32/L64 fail it; A32/L64 rescue 1455 but A28 only 14.3%) and slower.
- **Live-running-normalizer caveat:** in the integration live-server smoke (`frost_integration/live_smoke.json`), neither `1790` nor `1455` collapsed under the live running-Welford stream, so fallback was skipped (“fallback candidate clips did not collapse under live running-normalized stream”). Detector thresholds were calibrated on the utterance pop-norm harness; fallback is unit-tested in the module, not observed end-to-end on a live collapse.

### 2.3 Provisional display stream (M8 / U8) — DISPLAY-ONLY, not committed text

Prototype simulation on **6 clips (5 Libri + TV; 75.81 s, 274 words)**, realtime-paced 100 ms ticks, committed-first priority, shared encoder session; committed stream = fixed U24 (L=128, W=128, A=24, running causal Welford) [C `docs/PROVISIONAL_DISPLAY_REPORT.md`, `results/provisional_display_provisional_display_summary.json`]. Integrated in `4f3f4e4` (M8 default, U8 opt-in; disabled for non-causal utterance normalizer).

| Scenario | First visual text (mean; 5 long clips) | Visual lag p50 / p95 wall (s) | Committed lag p50 / p95 (s) | Provisional WER / CER % | Committed WER % | Enc RTF total | Chunk enc ms mean / p95; boundary work mean / p95 / max |
|---|---|---|---|---|---|---:|---|
| Committed-only U24 baseline | 3.367 s (3.560 on 5 long) | 2.770 / 3.517 | 2.770 / 3.517 | — | **3.28** | 0.235 raw (~0.217 normal est.) | 287.7 / 364.1; boundary 341.4 / 390.7 / 1712.8 (spike) |
| **U24 + M8** (default display) | **2.225 s (2.173)**; prov appears 5/6 clips (empty on 2.10 s clip) | **1.726 / 2.349** | 2.759 / 3.444 | **10.58 / 6.55** (long-5 7.55 / 3.75) | **3.28** (identical to baseline) | **0.348** = 0.210 commit + **0.139 prov** | commit 256.3 / 320.2 + prov 194.7 / 224.3; boundary **471.6 / 570.5 / 604.1** (0/54 > 1.28 s) |
| **U24 + U8** (opt-in display) | **2.174 s (2.170)**; prov appears 5/6 | **1.749 / 2.479** (max 4.294 from one contention spike) | 2.790 / 3.536 | **3.65 / 1.60** (long-5 3.02 / 1.28; TV 4.27) | **3.28** (identical) | 0.384 raw (~0.361 normal est.) = 0.232 commit + 0.153 prov raw | normal est. commit 266.5 / 334.7 + prov 200.1 / 235.3; boundary normal 486.5 / 596.2 / 660.4 |
| M4 (rejected) | n/m | — | — | 16.06 / 11.14 | 3.28 | — | empty on 2.10 s clip; too poor |
| A0 (rejected) | n/m | — | — | 51.82 / 46.83 | 3.28 | ~0.130 | 4/6 flagged online `zero_run_2`; hallucinates |

- Intrinsic lag (audio-ready − token time) pooled 6 clips: baseline committed mean/p50/p95 2.283 / 2.406 / 3.126 s; M8/U8 provisional **1.198 / 1.206 / 1.766 s** and 1.185 / 1.206 / 1.766 s (−1.09 / −1.10 s mean, −1.20 s p50).
- Reconciliation: committed text/tokens/chunk grid 6/6 exact vs baseline for M8 and U8; 0 invariant violations. Visible line word edits at commits: M8 81 edits on 43/62 commits (69.4%), U8 83 on 48/62 (77.4%); dim token lifetime p50 1.066 s (M8) / 1.054 s (U8); 6 nonempty tail chunks go straight to bright final. Cosmetic splice: bright `…fin` + dim `ly…` until commit (committed text unaffected).
- Quality/long-stability (unpaced, 10 clips incl. 4 extra 8.9–13.7 s): U24 0 flags; **M8 0 flags but empty on 2.10 s clip** (not flagged because detector needs ≥3 prior tokens), WER all-6 10.58% driven by that clip + TV errors (`finely/finally`, `T V`, number words); **U8 1 flag/collapse** (`test-clean:1744`, 12.45 s, 3 zero-token speech chunks, 49 vs 72 tokens, WER 33.3%, alert chunk 5 @7.68 s). On the earlier 90-utt sweep (pre-fix L=32) M8 was better than U8: 5.00/5.77 vs 7.54/7.41 WER.
- Integration status (`4f3f4e4`): CLI smoke committed signature identical across default / M8 / U8+structure / structure-only / no-provisional; live-server smoke verifies prov-before-commit, commit-before-same-tick-prov, frame-boundary dim retention, final clears dim, exports, fallback contract, 400 rejection of bad configs (`U16`, provisional `M4`, etc.) [T `frost_integration/cli_smoke.json`, `live_smoke.json`]. **No committed WER/lag/RTF table exists for the integrated provisional path** — the table above is prototype measurement.

### 2.4 Latency/accuracy Pareto alternatives (pre-graph-opt L=128 sweep) — why U24 only

[C `docs/LATENCY_SWEEP_REPORT.md`, `results/latency_sweep_latency_sweep_summary.json`] Libri 60+30 (same 90 clips) and long-27; threads=2; utterance pop-norm.

| Config | Q / A / E | clean WER / CER | other WER / CER | Long-27 collapses (new vs U24) | enc RTF (raw) | chunk mean / p95 ms | window lag p50 / p95 s | first token p50 cont / burst s | Verdict |
|---|---|---:|---:|---|---:|---|---|---|---|
| **U24 baseline** | 16 / 24 / 40 | **2.63 / 1.10** | **3.13 / 1.08** | 2 total, 0 new | 0.2028 | 237.1 / 322.2 | 2.25 / 3.05 | 3.46 / 4.10 | exact; keep |
| Q16 A20 | 16 / 20 / 36 | 2.89 / 1.20 | 3.95 / 1.74 | 1 total, 0 new (rescues 1790) | 0.2334 (trim 0.2263) | 272.9 / 402.0 | 1.99 / 2.73 | 3.16 / 4.12 | only non-regressing latency cut; +0.26/+0.82 pp WER (borderline); 180-set 2.72/3.97 vs 2.46/3.31; not adopted |
| Q16 A22 | 16 / 22 / 38 | 2.63 / 1.11 | 3.30 / 1.18 | 1 total, **1 new** (known:1533) | 0.2890 | 338.0 / 640.1 | 2.09 / 2.89 | 3.33 / 4.14 | reject (new collapse) |
| Q12 A24 | 12 / 24 / 36 | 2.89 / 1.16 | 3.79 / 1.41 | 1 total, 0 new but 1790 degraded 28.1% | 0.3154 | 282.8 / 430.4 | 2.17 / 2.73 | 3.16 / 3.16 | reject (accuracy + compute) |
| Q8 A24 | 8 / 24 / 32 | 2.80 / 0.83 | 3.79 / 1.51 | 5 total, **3 new** | 0.4278 | 260.9 / 468.3 | 2.09 / 2.49 | 2.80 / 2.80 | reject |
| Q8 A20 | 8 / 20 / 28 | 6.22 / 5.18 | 4.94 / 2.72 | 5 total, **4 new** | 0.3977 | 242.5 / 402.6 | 1.77 / 2.17 | 2.45 / 2.77 | reject |

Pre-fix sweep also had M8 5.00/5.77, M12 3.86/6.26, M16 3.68/6.43, M24 3.86/6.75, U8 7.54/7.41, U16 3.77/3.29, Q8U8 12.36/11.20 WER — masked lookahead saturates early and is not competitive; Q8 is dominated (≈1.5× encoder RTF, 3–4× WER). U16 after the fix requires A≥20 and is rejected by the live server.

---

## 3. Speed, latency, memory (Frost)

### 3.1 Headline performance — current U24 (fixed L=128/W=128/A=24 + default graph opts)

| Set / run | Enc RTF | E2e RTF | Chunk enc ms mean / p50 / p95 / max | Dec ms mean | Py ms mean | Build s | Provenance |
|---|---:|---:|---|---:|---:|---:|---|
| **Libri 60+30 (current, integration verification run)** | **0.1716** | **0.1799** | **200.6 / 212.6 / 284.0 / 400.3** | 5.78 | 3.94 | 10.07 (contended window) | [C] `GRAPH_OPT_INTEGRATION_REPORT.md`; [T] `graph_opt/integration_verify_libri90.json` |
| Libri 60+30 (current, quiet eval window, `combo_exact`) | 0.1563 | 0.1648 | 182.8 / 196.2 / 247.0 / 378.6 | — | 4.75 | ~8 | [C] `GRAPH_OPTIMIZATION_REPORT.md` §0; [T] `graph_opt/table.json` |
| Libri 60+30 baseline in same window (`graph_opts=None`, fixed U24) | 0.2547 | 0.2650 | 297.9 / 305.3 / 452.3 / 1524.2 | 6.50 | 5.49 | 7.55 | [T] `graph_opt/integration_verify_libri90.json` baseline |
| **Long-27 (current, integration verification run)** | **0.1842** | **0.1933** | **227.8 / 231.5 / 280.0 / 382.8** | 5.32 | 5.85 | 8.57 | [T] `graph_opt/integration_verify_long.json` |
| Long-27 baseline (`graph_opts=None`) | 0.2472 | 0.2577 | 305.7 / 314.2 / 385.5 / 474.4 | 5.51 | 7.46 | 7.30 | same |
| Long-27 quiet eval window (`combo_exact`) | 0.1678 | 0.1780 | 207.6 / 210.2 / 254.2 / 292.0 | — | 7.41 | — | [T] `graph_opt/table.json` |
| Steady chunk A/B (E=40, past=128, T_total=168, n=15, warm cache) | — | — | **224.2 mean / 236.6 med / 255.0 p95** vs baseline 346.2 / 356.4 / 396.1 ms (−35.2%, 1.54×) | — | — | 6.51 vs 5.08 | [T] `graph_opt/integration_timing_mem.json`; [C] `GRAPH_OPT_INTEGRATION_REPORT.md` |
| Variant bench avg (seq/final) | — | — | baseline 324.4 / 339.6 ms → combo **224.2 / 240.1 ms** (−29…−31%) | — | — | — | [C] `GRAPH_OPTIMIZATION_REPORT.md` §0 |
| Libri 60+30 pre-graph-opt fixed U24 (fix eval, noisy) | 0.3021 / 0.2408 | 0.3085 / 0.2455 | 351.5 / 818.3 (clean, spike); 284.4 / 409.2 (other) | — | — | — | [C] `results/stateful_fix_summary.json` P3 |
| Libri 180 pre-graph-opt fixed U24 | 0.2424 / 0.2472 | 0.2472 / 0.2521 | 286.1 / 414.6; 287.1 / 419.9 | — | — | — | [C] `results/stateful_fix_summary.json` P4 |
| TV pre-graph-opt fixed U24 | 0.239–0.298 (2-rep); 0.2711 (fix eval) | 0.245–0.304 | 305–380 / 358–612 | — | — | — | [C] `results/stateful_fix_summary.json` P2 + timing_compare |
| Monsoon6 pre-graph-opt fixed U24 | 0.207–0.243 (2-rep); 0.2975 (fix eval) | 0.212–0.248 | 238–280 / 329–517 | — | — | — | same |
| TV current (graph opts) — sanity run this wave | 0.5209 (contended) | 0.5317 | 664.5 / 373.5 / 2268.6 / 3130.1 | 13.8 (dec mean) | — | 28.7 | [T] `wave9_bench/tv_sanity.json` — host was under heavy load; **do not use for perf** |
| Older shipped Frost VAD session, Libri 180 (wave7) | — | wall RTF 0.507 / 0.497 | — | — | — | — | [C] `results/libri_bench_session_wave7.json` |

- **Current U24 honest ranges:** enc RTF **0.156–0.172**, e2e RTF **0.165–0.180**, chunk mean **183–201 ms**, p95 **247–284 ms** across quiet vs slightly loaded windows (vs pre-graph-opt fixed U24 0.24–0.30 and original 77-node graph 0.25–0.30). Do not quote one decimal-place-finer number than the window it came from.
- **Why the speedup is free:** graph opts (`linpos_cache` + exact-integer-semantics depthwise `dw_exact` + `nomask`) produce **SHA-256-identical 74/74 outputs on 15/15 geometries**, 18 s single-shot bit-exact vs `graph_opts=None`, 90/90 and 27/27 transcripts identical, 99 tests pass at integration `4517c89` [C `docs/GRAPH_OPT_INTEGRATION_REPORT.md`]. Bounded-KV output is bit-exact but +10–14 ms slower in ORT and is not enabled.
- **Breakdown:** ORT `session.run` = ~94.8% of chunk wall; TDT decode ~1.6%; Python ~3.6% (KV slice+copy ~6 ms/chunk, 25.17 MB full W=128 copy; KV output 33.03 MB/chunk steady). In the graph-opt session, LinPos prefix misses add 3.53 s over 536 Libri chunks (6.6 ms/chunk amortized, included in `enc_s`); prefix first-use 33–51 ms at T=168; cache 216.8 MB (Libri-90) / 240.4 MB (long-27). Profile now dominated by blocking FFN `DynamicQuantizeMatMul` [C `docs/LATENCY_SWEEP_REPORT.md` §8, `docs/GRAPH_OPT_INTEGRATION_REPORT.md`].
- **ORT runtime settings:** baseline (CPU EP, intra=2, inter=1, sequential, ORT_ENABLE_ALL, arena on, mem_pattern on, default spinning) is the fastest exact config; all variants tested (threads 1/2/3/4, arena off, BASIC/EXTENDED/DISABLED, ORT_PARALLEL, spin off, IOBinding, HIGH priority, affinity) are bit-identical; IOBinding was −7–8% in one quiet window, unconfirmed in noisy windows; HIGH priority helps under contention [C `docs/INFERENCE_ENG_REPORT.md` §0, §7].

### 3.2 Startup and memory (current default graph)

| Item | Value | Provenance |
|---|---|---|
| Encoder session build (quiet) | **6.5–8.0 s** (baseline `graph_opts=None` 5.1–6.5 s; under host load both 8–12 s); includes prefix session build ~0.44 s | [C] `GRAPH_OPT_INTEGRATION_REPORT.md` §Startup |
| Integration verification run builds | 10.07 s (Libri-90 run), 8.57 s (long-27 run); baseline 7.55 / 7.30 s | [T] `integration_verify_*.json` |
| Live server ready | 8.2–8.7 s log (quiet); 11.4 s in integration smoke | [C] integration report; [T] `frost_integration/live_smoke.json` |
| RSS after session creation | **1976–2014 MB** (live server 2038 MB after load) | [C] `GRAPH_OPT_INTEGRATION_REPORT.md`; [T] `integration_timing_mem.json`, `live_smoke.json` |
| RSS after filling cache + streaming | **2350–2361 MB** (cache ~237 MB: pinned 183 MB + tail LRU(2); prefix ORT session ~70–100 MB) | same |
| Transient peak working set | 2550 MB during `m.SerializeToString()` (report; psutil `peak_wset` 2747 MB in `integration_timing_mem.json`) | [C] report §Startup; [T] `integration_timing_mem.json` |
| Serialized optimized graph | 586.7 MB (was 652.2 MB; 101 inputs / 74 outputs, 5579 nodes) | [C] `GRAPH_OPT_INTEGRATION_REPORT.md` |
| Model files on disk | encoder.int8.onnx 652,282,309 B; decoder 7.26 MB; joiner 1.74 MB | [C] `INFERENCE_ENG_REPORT.md` §1 |

### 3.3 Latency metrics (current U24 + graph opts)

| Metric | Libri 60+30 (current) | Long-27 (current) | How measured / note | Provenance |
|---|---|---|---|---|
| Cadence / lookahead / initial window | 1.28 s / 1.92 s / 3.20 s | same | Q=16, A=24; window ends 1.92 s past last emitted core frame → intrinsic token lag range 1.92–3.12 s | [C] |
| Token lag, window intrinsic (audio_ready − t_token) p50 / p95 | **2.246 / 3.046 s** (mean 2.092) | 2.406 / 3.126 s (mean 2.348) | algorithmic lookahead only; same in baseline and optimized | [T] `integration_verify_libri90.json`, `integration_verify_long.json` |
| Token lag, continuous 1× arrival wall p50 / p95 | **2.478 / 3.279 s** (mean 2.357) | 2.662 / 3.343 s (mean 2.611) | + processing | same |
| Token lag, 1.28 s burst arrival wall p50 / p95 | **3.159 / 3.927 s** (mean 3.040) | 3.311 / 3.986 s (mean 3.260) | + arrival grid (3.2 s window spans 3 bursts = 3.84 s) | same |
| First committed token, continuous mean / p50 / p95 | **3.259 / 3.413 / 3.468 s** | 3.430 / 3.432 / 3.461 s | per-utterance first token | same |
| First committed token, burst mean / p50 / p95 | **3.908 / 4.057 / 4.121 s** | 4.070 / 4.072 / 4.101 s | per-utterance | same |
| Max burst backlog | 1.00 s | 0.74 s | no backlog accumulation in sequential pacing; e2e RTF ≈ enc+dec | same |
| Pre-graph-opt / validation reference (U24) | window lag p50/p95 2.25/3.05; paced cont 2.52/3.33 (mean 2.40); burst 3.21/3.98; first token p50 3.46 cont / 4.10 burst; TV full 4.06 burst / 3.42 continuous (pre-fix) | — | validation task3 was pre-fix L=32 with slower chunks; intrinsic window lag unchanged | [C] `LATENCY_SWEEP_REPORT.md` §5, `STATEFUL_VALIDATION_REPORT.md` §3 |
| TV mid-utterance segment first token (20–30 s, fresh stream) | 4.09 s burst / 3.45 s continuous | — | pre-fix | [C] `STATEFUL_VALIDATION_REPORT.md` §3 |
| First visual text (provisional M8 display, 5 long clips) | **2.173 s** (vs 3.560 s committed-only; −1.39 s) | — | prototype 100 ms-tick paced; first provisional chunk intrinsic audio-ready 1.926 s vs committed 3.206 s | [C] `PROVISIONAL_DISPLAY_REPORT.md` §3 |
| Visual lag (M8 dim) wall p50 / p95 | **1.726 / 2.349 s** (intrinsic 1.206 / 1.766 s) | — | vs committed-only 2.770 / 3.517 s | same |

---

## 4. External SOTA comparison

**Read this first.** External numbers are on the **full LibriSpeech test-clean / test-other (2620 utterances each)** and mostly with **Whisper-style normalization** (number normalization, filler removal) on **GPU hardware**. Frost’s numbers are on **small stride subsets** (60/30, 120/60) with `frost.wer` (marks kept, no number normalization) on a **2-core CPU**. Absolute WER columns are therefore contextual, not head-to-head. The informative comparisons are (a) each model’s streaming-vs-offline gap, (b) lookahead/latency regime, (c) hardware class.

### 4.1 Offline SOTA context

| Model (params, type) | Hardware / speed | LS test-clean WER % | LS test-other WER % | Other published metrics | Source |
|---|---|---:|---:|---|---|
| **NVIDIA Parakeet-TDT-0.6B-v2** (600M, FastConformer-TDT, offline full attention, English) | NVIDIA A100-SXM4-80GB; RTFx 3380–3390 on OpenASR (bs 64–128) | **1.69** | **3.19** | OpenASR avg WER **6.05**; best TDT, 10th overall | [W] HF card (release 05/01/2025), arXiv 2510.06961 Table 3 |
| NVIDIA Parakeet-TDT-0.6B-v3 (600M, multilingual, offline) | A100; RTFx 3330 (English OpenASR), 1720 (multilingual) | n/a in paper table | n/a | OpenASR avg **6.32**; multilingual avg **4.81**; tech report arXiv 2509.14128 | [W] arXiv 2510.06961 Tables 3–4; HF card (08/14/2025) |
| NVIDIA Canary-Qwen-2.5B (FastConformer + Qwen LLM decoder) | A100; RTFx 418 | n/a | n/a | OpenASR avg **5.63** (best open avg in paper’s 86-system table) | [W] arXiv 2510.06961 Table 3 |
| NVIDIA Canary-1B-v2 (25 langs) | A100; RTFx 749 | n/a | n/a | OpenASR avg 7.15; multilingual avg 4.60 | [W] arXiv 2510.06961 Tables 3–4 |
| icefall Zipformer-M / L (ICLR 2024, offline/pruned transducer) | NVIDIA V100 (batch 30×30 s); no CPU RTF | 2.21 (M, 65.6M) / 2.06 (L, 148.4M) | 4.79 / 4.63 | Zipformer-S 2.42/5.73; best L* 2.00/4.38; not streaming | [W] arXiv 2310.11230 Table 2 |
| Whisper large-v2 (offline, Simul-Whisper eval protocol) | GPU PyTorch | 3.79 | 7.38 | Whisper large, 1.55B class; number differs from leaderboard due to their eval/normalizer | [W] arXiv 2406.10052 Table 1 |
| **Frost offline reference: Parakeet int8, sherpa direct (our data)** | CPU i3-1115G4, 2 threads | **our 60/30 subset: 2.45; our 180 subset: 2.59** | **our 60/30: 2.80; our 180: 3.12** | RTF 0.117–0.121 (180); TV 0.00, Monsoon6 6.38; int8 weights | [C] `COMBINED_STREAMING_SWEEP_REPORT.md`, `libri_bench_direct.json`, `stateful_validate_summary.json` |

### 4.2 Streaming external models (published)

| Model (params, architecture) | Streaming config / lookahead | Hardware; speed if published | LS test-clean WER % | LS test-other WER % | Notes | Source |
|---|---|---|---:|---:|---|---|
| **NVIDIA NeMo cache-aware FastConformer-Hybrid large streaming multi** (114M per HF card; RNNT + CTC) | RNNT, chunk-aware single-lookahead: **40 ms** · **240 ms** · **520 ms** | NVIDIA GPU (NeMo; cache-aware, zero recomputation); no CPU RTF published | 2.6 (40 ms) · 2.5 (240 ms) · 2.2 (520 ms) | 6.4 (40 ms) · 5.9 (240 ms) · 5.4 (520 ms) | Paper Table 3 (multi-domain NeMo ASRSET 3.0, single-lookahead; param count not restated in paper — HF collection is 114M); multi-lookahead RNNT test-other 6.2/5.5/5.2; buffered 2000 ms 9.4/4.8; offline 5.0 test-other. HF multi-lookahead card lists LS test-other 7.0 (0 ms) / 6.4 (80 ms) / 5.7 (480 ms) / 5.4 (1040 ms). Offline transducer-large 1.8 / 3.8 | [W] arXiv 2312.17279 Table 3; HF card `stt_en_fastconformer_hybrid_large_streaming_multi`; HF card `stt_en_fastconformer_transducer_large` |
| **NVIDIA Nemotron-Speech-Streaming-En-0.6B** (600M, cache-aware FastConformer-RNNT, released Mar 2026) | Chunk = 1+right frames @80 ms: **1.12 s**: 2.32 / 4.84 (avg 6.93) · **0.56 s**: 2.46 / 5.07 (7.07) · **0.16 s**: 2.56 / 5.57 (7.67) · **0.08 s**: 2.80 / 6.01 (8.43) | Test hardware V100/A100/A6000/DGX Spark, NeMo 25.11 / Riva 2.25; **no CPU RTF published** | 2.32 / 2.46 / 2.56 / 2.80 | 4.84 / 5.07 / 5.57 / 6.01 | WER on HF OpenASR datasets with whisper-normalizer; 8-dataset averages 6.93 / 7.07 / 7.67 / 8.43; 250k+ h training; w/o PnC | [W] HF card `nvidia/nemotron-speech-streaming-en-0.6b` (accessed 2026-12-18) |
| sherpa/icefall **streaming Zipformer** (multi-dataset Libri+GigaSpeech, one head, ~65M class) | **320 ms chunk**, greedy, simulated streaming: 2.43 / 6.00; chunk-wise 2.47 / 6.13 · **640 ms** greedy: 2.26 / 5.58; chunk-wise 2.33 / 5.76 | CPU-deployable (sherpa-onnx); RTF not stated in PR; sibling sherpa streaming-zipformer-en-2023-06-26 int8: RTF 0.062 on 7 s wav, 1 thread | 2.43 / 2.26 | 6.00 / 5.58 | Modified beam 320 ms 2.40/5.96; 640 ms 2.22/5.50. Left context not stated in PR. | [W] icefall PR #984 (github); [W] sherpa-onnx docs |
| icefall **streaming Zipformer** baseline (Zipformer-M class, LibriSpeech 960 h only) | 128 left-context frames, chunk 32 frames (≈5.12 s left / 1.28 s chunk at 40 ms encoder frames), **no right context** → 3.33 / 8.90; with 32 RC frames 2.80 / 7.10 (RC-trained variant) | icefall streaming decoding; no RTF in paper | 3.33 (RC=0) | 8.90 (RC=0) | Right-context-trained model at RC=0: 4.43/9.50; non-streaming LibriNS 2.38/5.72; 960 h Libri, 30 epochs | [W] arXiv 2506.14434 (ACL 2025 Industry) Table 2 |
| **Kroko streaming Zipformer2** (Banafo; icefall Zipformer2 medium, 65.7M, int8 ONNX for sherpa-onnx) | **1.28 s chunk**, 5.12 s left context per stack (Fig. 1), beam 4 | sherpa-onnx PC reference: LS 3.94/9.17; ESP32-P4 2×400 MHz RISC-V, 2/4-bit port: 0.90 s per 1.28 s chunk (incl. beam 4), words final ~2 s after spoken, WER 4.34/10.26 | 3.94 (greedy ~4.0) | 9.17 | 65.7M params; whole test sets; released model via sherpa-onnx vs 2/4-bit ESP32 port | [W] arXiv 2610.38739 (2026) |
| **Simul-Whisper** (Whisper large-v2, 1 s chunk, attention-guided stop + truncation detection) | 1.0 s chunk; no fine-tuning; large-v2 1.55B class | GPU PyTorch (Whisper); no CPU RTF | **3.89** (offline in same setup 3.79) | **8.89** (offline 7.38) | LocalAgreement baseline large-v2: 7.91 / 11.47. Medium: offline 3.80/8.50 → Simul 3.90/8.12; Small 4.18/8.89 → 5.15/11.39. Avg absolute degradation 1.46% at 1 s chunk | [W] arXiv 2406.10052 Table 1 (Jun 2024) |
| Whisper-Streaming (LocalAgreement, Macháček et al.) | local agreement, self-adaptive latency; no fixed lookahead | GPU-class Whisper | n/m (not in abstract) | n/m | **3.3 s latency** on unsegmented long-form test set; conference live transcription demo | [W] arXiv 2307.14743 (2023) |
| **Frost CURRENT U24 (Parakeet-TDT-0.6B-v2 int8, stateful KV+conv cache, frozen weights)** | Q=16 (1.28 s), A=24 (1.92 s), L=W=128; window lag p50/p95 2.25/3.05 s; first token 3.41 cont / 4.06 burst | **CPU i3-1115G4, 2 threads: enc RTF 0.156–0.172, e2e 0.165–0.180, chunk 183–201 ms mean; ~2.0–2.36 GB RSS; 6.5–8 s load** | **our subsets**: 60/30 clean 2.63; 180 clean 2.46 (not full set) | **our subsets**: 60/30 other 3.13; 180 other 3.31 (not full set) | TV 3.66 (1 clip), Monsoon6 6.38; raw long-40 4.09→fallback 2.81; optional M8 dim display first text ~2.17 s, visual lag 1.73/2.35 s, display WER 10.58% | [C] this report §2–3 |

### 4.3 Same-data legacy endpoint comparison (Monsoon×20, 20 clips; NOT Libri; older engine comparison)

These are native sherpa streaming endpoints run earlier in the repo on 20 Monsoon clips (results/native_*.json; [C] `docs/SWARM_RESULTS.md` §1.1, §26). They are different, smaller models but show external off-the-shelf CPU streaming endpoints on our in-the-wild audio:

| Endpoint (native streaming, no Frost shell) | WER % | RTF | First fed token median s | Peak RSS MB | Source |
|---|---:|---:|---:|---:|---|
| NeMo FastConformer transducer-480 int8, native streaming | 17.85 | 0.154 | 1.28 | 278 | [C] `results/native_nemotrans480_monsoon20.json` |
| Zipformer-EN69 transducer, native streaming | 34.56 | 0.081 | 1.44 | 166 | [C] `results/native_zipformer69_monsoon20.json` |
| Zipformer-small CTC25, native streaming | 35.69 | 0.0517 | 0.80 | 137 | [C] `results/native_smallctc25_monsoon20.json` |
| (context) Parakeet-TDT-0.6B-v2 offline whole-file, Monsoon×20 | 6.80 | — | — | — | [C] `results/parakeet06b_v2_local.json` (4 threads) |
| (context) Shipped Frost EN-VAD session, Parakeet-0.6B-v2, gated6 LA3, Monsoon×20 | 6.23 | — | — | — | [C] `results/parakeet06b_session_monsoon.json` |

Monsoon×20 is not the same as Monsoon6; included only to document that legacy native streaming endpoints lag the Parakeet-based routes badly on this domain.

---

## 5. Where Frost leads / ties / lags, and remaining gaps

### Leads
- **Exact streaming parity with its own offline model without retraining.** U24 + exact graph opts is the only configuration that preserves committed transcripts 90/90 (Libri 60+30) and 27/27 (long-27), and it matches or beats sherpa direct offline on Libri 180 clean (2.46 vs 2.59) and equals it on Monsoon6 WER (6.38). Offline Parakeet itself is top-tier on OpenASR (avg 6.05, RTFx ~3380 on A100); Frost brings that accuracy to a 2-thread CPU stream.
- **CPU-only real-time efficiency.** Enc RTF 0.156–0.172 / e2e 0.165–0.180 on i3-1115G4 2 threads with ~1 s headroom per 1.28 s chunk; graph opts cut chunk time 25–35% bit-exactly. No external streaming model in §4.2 publishes comparable CPU-only real-time numbers for a 0.6B-class model (most are evaluated on A100/V100; small CPU Zipformers are 65M class with WER 3.3–3.9 / 6–9 on full Libri or 17.9–35.7% on our Monsoon×20).
- **Perceived latency via display-only provisional.** M8 dim stream brings first visible text to ~2.17 s and p50/p95 visual lag to 1.73/2.35 s while committed text stays bit-identical, at +0.139 RTF (total 0.348, still 2.9× faster than real time).
- **Cheap robustness safety net.** Detector + fallback recovers the rare long-clip collapses (long-40 4.09→2.81, known-7 13.48→2.25) with 1.24% extra compute over 996 s and 0 false positives on the 93-speech + 6-nonspeech probe.

### Ties
- **Monsoon6:** 6.38% WER = sherpa direct = manual whole; CER 2.43 = manual whole (sherpa 2.23).
- **Libri 60+30 clean:** 2.63 vs 2.54 manual whole / 2.45 sherpa direct — within 1–2 word edits on 1141 words (noise).
- **Libri 180 clean:** 2.46 vs 2.59 sherpa direct (nominally better, small n).
- **Q16-A20** reduces window lag by ~0.26–0.32 s with zero new collapses and rescues `1790`, but costs +0.26/+0.82 pp WER and is not transcript-identical — not adopted.

### Lags
- **TV (single clip):** 3.66% vs 1.22% matched manual whole / 0.00% sherpa direct; 6 word edits vs 2. The streaming gap here is real but measured on one clip (1 word = 0.61 pp).
- **Libri other subsets / CER:** 60+30 other 3.13 vs 2.31 manual whole (+0.82 pp); 180 other 3.31 vs 3.12 sherpa direct (+0.19 pp). CER is consistently higher than sherpa direct (1.10/1.08 vs 0.86/0.92; 0.96/1.54 vs 0.71/1.17) — partly because Libri refs spell numbers while Parakeet emits digits, partly streaming tokenization.
- **Latency regime vs modern streaming SOTA:** intrinsic lag 2.25/3.05 s (window 1.92–3.12 s), wall burst 3.16/3.93 s, first committed token 3.41–4.06 s, initial audio wait 3.20 s. Cache-aware streaming models publish 40–1120 ms lookahead/chunk with lower algorithmic latency (NeMo 114M 40–520 ms; Nemotron 0.6B 0.08–1.12 s; icefall 320–640 ms; Kroko 1.28 s chunk + ~2 s word-final; Whisper-Streaming 3.3 s). Absolute accuracy vs those systems is not decidable from committed data: they report 2.2–2.8 test-clean / 4.8–6.4 test-other on full 2620-utterance test sets with whisper normalization (GPU), while Frost is measured on 60/30 and 120/60 stride subsets with marks-kept normalization on CPU; note that Frost’s gap to its own offline reference (+0.09/+0.82 pp WER on 60+30) is no larger than the streaming-vs-offline gap published for Nemotron-0.6B vs Parakeet-TDT-0.6B-v2 (+0.63/+1.65 pp, different sets), so Frost’s accuracy is competitive for a frozen-model streaming wrapper — its latency, not its WER, is the clear lag.
- **Long-tail robustness:** raw U24 still collapses at ~2.5% (1/40; 4.3% incl. known) on ≥9 s out-of-set clips. Fallback mitigates accuracy at finish but does not fix the root encoder-boundary fragility, and adds end-of-utterance latency (+0.10 × duration, ~1.5–2.0 s on 14–21 s clips) when triggered.
- **Footprint:** ~2.0–2.36 GB RSS and 6.5–8 s startup vs 137–278 MB / ~1–2 s for the small sherpa native endpoints — heavy for 8 GB boxes and unsuitable for mobile/edge.

### Remaining gaps
1. **No full-set evaluation** of the stateful engine: no full LibriSpeech (2620+2620), no OpenASR long-form sets (AMI, Earnings22, GigaSpeech, SPGI, TEDLIUM, VoxPopuli); all external WER comparisons are contextual only. Monsoon/TV evidence is 6 clips + 1 clip.
2. **No committed post-graph-opt re-evaluation on TV, Monsoon6, or Libri 180** — WER carried by bit-exact graph identity; TV confirmed by our sanity re-run (identical text, 3.66/1.00); 180/Monsoon6 not re-run. Post-graph-opt TV/Monsoon6 timing is unmeasured (our TV run was under heavy contention).
3. **Running causal normalization (the live default) was validated only pre-fix with L=32:** U24 `cum` Libri 60+30 2.63/2.97 (Δ +0.00 pp WER vs whole; CER +0.05/−0.03), TV 4.88 vs 3.66 (+1.22 pp), Monsoon6 6.38 identical; not re-measured on the final L128 + graph-opt session. Only utterance pop-norm numbers are fully re-verified.
4. **Provisional stream has no integrated WER/lag/RTF measurement**; prototype M8 display WER is 10.58% (empty on a 2.1 s clip), U8 3.65% but 1/10 collapse. Display guard exists in integration but quality on the 90-utt set under fixed L=128 is unmeasured.
5. **Collapse detector/fallback calibrated on 2 positives / 99 negatives**; latencies 2.56 s after collapse start; late collapses in the last 1–2 chunks may be missed; running-normalizer live smoke did not trigger collapses on the two known clips, so the live fallback path is verified only by unit tests.
6. **Latency floor:** reducing A to 20/22 or Q to 8/12 loses exactness/collapses; getting to sub-1 s final text needs a different encoder/lookahead (streaming-trained model) or acceptance of provisional text as the perceived output. A 30-min soak and thread/power-thermal behavior under sustained live use are not covered.
7. **Normalizer fairness:** `frost.wer` keeps combining marks and does not normalize number words or fillers; external leaderboards use Whisper normalization. This inflates our CER vs Libri refs and makes WER numbers not strictly comparable to OpenASR tables.
8. **Timing certainty:** single 8 GB laptop, shared `heavy_eval.lock` but host contention from other agents (spikes to 1–4 s; load 28.7 s in our sanity run); absolute timings vary ±20–40% across windows. Quiet-window numbers are the low end (enc RTF 0.156); integration-run numbers the conservative end (0.172).

---

## 6. Provenance / sources (local)

| Artifact | What it establishes |
|---|---|
| `docs/COMBINED_STREAMING_SWEEP_REPORT.md` | Lookahead sweep; U24/U16/M8/U8/M12/… WER/CER/RTF; direct sherpa prior numbers (2.45/0.86, 2.80/0.92) |
| `results/combined_stream_eval_sweep_q16.json`, `results/combined_stream_eval_baseline.json` | Raw per-utt sweep data (U24 pre-fix L=32 2.63/2.97) and whole single-shot baseline (2.54/2.31) |
| `docs/STATEFUL_VALIDATION_REPORT.md`, `results/stateful_validate_summary.json` | TV/Monsoon6/Libri180 pre-fix WER/CER/RTF; causal normalization; latency task |
| `docs/STATEFUL_FIX_REPORT.md`, `results/stateful_fix_summary.json` | Root cause (L=32 too short); fixed L=128/W=128/A=24 numbers: Libri90 2.63/3.13, Libri180 2.46/3.31, TV 3.66/1.00, Monsoon6 6.38/2.43, timing_compare |
| `docs/STATEFUL_HARDEN_REPORT.md`, `results/stateful_harden_summary.json` | Collapse rate, detector Z_K2, fallback WER/overhead, 95-clip totals |
| `docs/LATENCY_SWEEP_REPORT.md`, `results/latency_sweep_latency_sweep_summary.json`, `results/latency_sweep_libri180_results.json` | Pareto variants; U24 baseline timing/lag; profile breakdown; KV copy costs |
| `docs/INFERENCE_ENG_REPORT.md`, `results/inference_eng_summary.json` | ORT runtime config matrix, thread scaling, IOBinding/HIGH priority, hardware/providers inventory |
| `docs/GRAPH_OPTIMIZATION_REPORT.md`, `docs/GRAPH_OPT_INTEGRATION_REPORT.md`, `results/graph_opt_table.json` | Bit-exact graph opts, quiet-window eval (enc RTF 0.1563), SHA-256 parity, steady chunk A/B, startup/RSS |
| `docs/PROVISIONAL_DISPLAY_REPORT.md`, `results/provisional_display_provisional_display_summary.json` | M8/U8 display-only first text, lag, WER, RTF, reconciliation, long-stability |
| `docs/STRUCTURAL_LAYOUT_REPORT.md`, `docs/FORMATTING_VIEW_REPORT.md` | Derived views: sub-ms/chunk Python (65–388 µs structure; 55–109 µs formatting) and JS (8–80 / 15–28 µs); raw WER unchanged |
| `results/libri_bench_direct.json`, `results/libri_bench_session_wave7.json`, `results/libri_bench_session.json` | Offline sherpa direct 180 numbers; old VAD session 180 numbers |
| `results/parakeet06b_v2_local.json`, `results/parakeet06b_session_monsoon.json`, `results/native_*_monsoon20.json` | TV reference text, Monsoon×20 offline/VAD/native endpoints |
| [T] `graph_opt/integration_verify_libri90.json`, `integration_verify_long.json`, `integration_timing_mem.json`, `integration_verify_parity.json` | Current-engine integration eval (90/90, 27/27), build/RSS/cache, parity hashes |
| [T] `frost_integration/cli_smoke.json`, `live_smoke.json`, `pytest*.log` | Post-4f3f4e4 integration checks (provisional/structure/fallback contracts) |
| [T] `wave9_bench/tv_sanity.json/.log` | This wave: CLI TV sanity re-run (text identical to fixed U24, 3.66/1.00; timing contended) |

---

## 7. External sources (accessed 2026-12-18)

| Ref | URL | Notes / date |
|---|---|---|
| Open ASR Leaderboard space | https://huggingface.co/spaces/hf-audio/open_asr_leaderboard | Live leaderboard; paper snapshot below |
| ASR Leaderboard paper | https://arxiv.org/html/2510.06961v4 (arXiv:2510.06961) | 86 systems as of 27 Mar 2026; Table 3 English short-form (Parakeet TDT 0.6B v2 6.05 / RTFx 3390; v3 6.32 / 3330; Canary-Qwen-2.5B 5.63 / 418; Canary-1B-v2 7.15 / 749); Table 4 multilingual (v3 4.81 / 1720); A100-SXM4-80GB eval |
| Parakeet-TDT-0.6B-v2 card | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 | Released 05/01/2025; 600M; LS test-clean 1.69 / test-other 3.19; avg 6.05; RTFx 3380 (bs 128) |
| Parakeet-TDT-0.6B-v3 card / report | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 · https://arxiv.org/abs/2509.14128 | Released 08/14/2025; 600M; 25 languages; multilingual avg 9.7% vs Whisper large-v3 9.9%; OpenASR avg 6.32, RTFx 3332.74 |
| NeMo streaming multi (114M) card | https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi | ~114M; multi-lookahead 0/80/480/1040 ms; RNNT LS test-other 7.0 / 6.4 / 5.7 / 5.4; CTC 8.4 / 7.8 / 6.7 / 6.2 |
| NeMo offline FastConformer-Transducer Large card | https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large | ~114M offline; LS test-other 3.8, test-clean 1.8 |
| Cache-aware FastConformer paper | https://arxiv.org/abs/2312.17279 (v3, May 2024; ICASSP 2024) | Table 3 (multi-domain NeMo ASRSET 3.0, single-lookahead): cache-aware RNNT 40/240/520 ms LS test-clean 2.6/2.5/2.2, test-other 6.4/5.9/5.4; multi-lookahead 6.2/5.5/5.2 test-other. Earlier LibriSpeech-only tables: chunk-aware hybrid RNNT test-other 9.5 (0 ms) / 9.0 (40 ms) / 7.8 (240 ms) / 7.5 (520 ms) / 6.3 (1360 ms) vs offline 5.0 |
| Nemotron-Speech-Streaming-En-0.6B card | https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b | 600M cache-aware FastConformer-RNNT; updated checkpoint Mar 12 2026; WER tables 1.12/0.56/0.16/0.08 s chunks; whisper-normalizer 0.1.12; test hardware V100/A100/A6000/DGX Spark |
| icefall PR #984 | https://github.com/k2-fsa/icefall/pull/984 | Streaming Zipformer multi-dataset; greedy 320 ms 2.43/6.00; 640 ms 2.26/5.58; simulated streaming rows |
| Unifying streaming/non-streaming Zipformer | https://arxiv.org/html/2506.14434v1 (ACL 2025 Industry) | Table 2: LibriBaseline 128 left frames, chunk 32 frames, RC 0 → 3.33/8.90; LibriNS 2.38/5.72 |
| Zipformer (ICLR 2024) | https://arxiv.org/abs/2310.11230 | Table 2 offline WER/params (Zipformer-M 65.6M 2.21/4.79; L 148.4M 2.06/4.63) |
| Kroko / ESP32-P4 streaming Zipformer2 | https://arxiv.org/html/2610.38739 | 65.7M Zipformer2 medium streaming transducer; released model via sherpa-onnx LS 3.94/9.17 (beam 4); 1.28 s chunk, 5.12 s left context; on-chip 0.90 s/chunk, word final ~2 s |
| Simul-Whisper | https://arxiv.org/html/2406.10052v1 | Table 1: 1 s chunk; large-v2 3.79/7.38 offline → 3.89/8.89 Simul-Whisper (LocalAgreement 7.91/11.47); medium 3.90/8.12; small 5.15/11.39 |
| Whisper-Streaming | https://arxiv.org/abs/2307.14743 | Local agreement, self-adaptive latency, 3.3 s latency on unsegmented long-form |
| sherpa-onnx streaming Zipformer docs | https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html | en-2023-06-26 int8 RTF 0.062, fp32 0.077 on 7 s test wav, 1 thread (RTF only, no WER table) |

---

## 8. Caveats (explicit)

1. **Small subsets:** Libri 60+30 = 90 clips (1748 words), Libri 180 = 180 clips (3372 words; only 3 clean clips overlap with 60+30), TV = one 43.4 s clip (164 words, 1 word = 0.61 pp), Monsoon6 = 6 clips (94 words), long-27/40 = 27/40 clips. Binomial 95% CI at these word counts is roughly ±0.9 pp clean / ±1.4 pp other on Libri 60+30, ±0.6 / ±1.1 pp on Libri 180, and ±2.9 pp on TV; paired-bootstrap CIs for variants were computed in `LATENCY_SWEEP_REPORT.md`.
2. **Normalizer:** all Frost numbers use `frost.wer` (NFKC, lowercase, punctuation→space, combining marks kept, no number/filler normalization). External numbers use Whisper-style normalization on full test sets. Number-word spellings in Libri refs vs Parakeet digit outputs inflate Frost CER. Never compare Frost marks-kept WER directly against OpenASR table WER without adjusting for this.
3. **Non-causal normalization in main numbers:** all primary accuracy tables use whole-utterance per-feature mean/std (two-pass, uses future audio), matching the validation/fix/latency/graph-opt harness. The live default is causal running Welford, validated pre-fix only (U24 Libri 60+30 unchanged WER; TV +1.22 pp; Monsoon6 unchanged) and not re-tested on the final L128/graph-opt build.
4. **Provisional numbers are display-only/prototype:** 6 clips (75.81 s), realtime-paced simulation (100 ms ticks), not committed transcripts; integrated path (4f3f4e4) verified only for contract/identity in smoke, with no committed WER/lag/RTF table. M8 display WER 10.58% on the 6-clip set (empty on a 2.1 s clip, not flagged); U8 3.65% but collapsed on 1/10 long clips. Provisional path is disabled for utterance normalization.
5. **Contention timings:** 8 GB i3-1115G4 shared with other agents under `heavy_eval.lock`; spikes to 1–4 s occurred; load/build times varied 5–29 s; absolute RTF/chunk ms move ±20–40% between windows. Quiet vs integration windows are labelled separately. Our TV sanity run was under heavy load (enc RTF 0.52, load 28.7 s) and is reported only for text identity.
6. **Post-graph-opt coverage:** committed post-graph-opt evals cover Libri 60+30 and long-27 (plus 3 s/3.1 s smoke). Libri 180 and Monsoon6 WER/RTF are carried from fixed pre-graph-opt U24 by bit-exactness; TV WER confirmed by our re-run. Post-graph-opt TV/Monsoon6 timing is unmeasured.
7. **Long-clip tail risk:** collapse rate 1/40 (95% CI 0.4–12.9%) on ≥9 s out-of-set clips, 2/47 with known probes; detector calibrated on 2 collapse positives; fallback verified in harness/unit tests; running-normalizer live smoke did not reproduce collapses on known clips. Residual late/short collapses may be missed. 30-min soak not run.
8. **Hardware/runtime:** CPU-only ORT 1.22.0; no GPU, OpenVINO, or oneDNN EP tested (not installed; disk/RAM constraints). External GPU RTFx numbers are not comparable to our CPU RTF. 2.0–2.36 GB RSS steady, 2.55–2.75 GB transient, 6.5–8 s load — heavy for 8 GB or smaller machines.
9. **Reference transcripts:** TV reference is the frozen sherpa offline decode (not human-corrected), so sherpa direct scores 0.00 by construction; TV U24 hypothesis makes 6 word edits. Libri/Monsoon refs are dataset transcripts.
10. **SOTA table dates:** external model cards/leaderboards evolve; numbers captured 2026-12-18 from the URLs above. Some external rows use the same family but different normalizers/eval protocols (e.g. Simul-Whisper’s offline large-v2 test-other 7.38 differs from leaderboard values).

---

*Generated by Wave-9 research agent; all temp artifacts under `%LOCALAPPDATA%\Temp\opencode\wave9_bench\`; no repository files modified.*
