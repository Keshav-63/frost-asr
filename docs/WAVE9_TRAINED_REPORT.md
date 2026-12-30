# Wave-9 trained-component / hybrid streaming research (temp report)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Scope:** can pretrained *trained-streaming* components, fast offline models, or a hybrid/cascade give Frost lower display latency and/or better accuracy/speed while the **final committed path stays the Frost U24 conversion**?
**Temp-only research (no repo edits).** Artifacts: `%LOCALAPPDATA%\Temp\opencode\wave9_trained\` (`REPORT.md`, `components_table.json`, `bench_native.json`, `native_6clips.json`, `bench_p110_whole.json`, `sim_p110_draft*.json`, `sim_p110_visible_eval.json`, `cascade_analysis.json`, scripts). Downloaded models (469 MB) and the audio cache were **deleted after benchmarking** (disk hit 0.07 GB free on the shared laptop); URLs/sizes are in `components_table.json` so they can be re-fetched (~1 MB/s here).
**Machine / method:** Intel i3-1115G4 (2 cores / 4 threads), 8 GB RAM, Windows 11, onnxruntime 1.22.0, sherpa-onnx 2.0.4, **threads=2**, 100 ms ticks, greedy decoding, shared `heavy_eval.lock` (mkdir + heartbeat) held for every timed run. Multi-agent host with 5+ concurrent wave-9 agents → timings ±20–40 %.
**Data:** LibriSpeech stride subset 60 test-clean + 30 test-other (626.8 s), TV `testing_video_english_16k.wav` (43.37 s), Monsoon first 6 (36.84 s) and first 20 (134.3 s; 44.1→16 kHz), and the exact 6-clip provisional-display set (Libri clean 0/873/1746, other 0/1469, TV; 75.81 s, 274 words). WER = `frost.wer` (marks kept, no number normalization). Published numbers use whisper-normalization on full test sets and are **not** head-to-head comparable.

---

## 0. Bottom line

1. **Committed path: keep Frost U24.** No pretrained streaming component comes close to U24's accuracy/speed on our data: best external streaming model (Kroko 71 MB) is 5.35/9.06 on Libri 60+30, 12.80 on TV, 10.48 on Monsoon×20 vs U24's 2.63/3.13, 3.66, 6.38. Parakeet-110M whole-file is 3.94/5.27 Libri, 7.45/9.07 Monsoon but **16.46 % on TV**. Nothing here justifies changing committed text.
2. **Latency is a display problem, and two external components beat the in-engine M8/U8 provisional stream for it:**
   - **Kroko streaming Zipformer2-EN 2025-08-06** (`kroko2025`, 71.2 MB, sherpa `OnlineRecognizer.from_transducer`): true streaming, **punctuated/cased**, comp RTF **0.049 clean / 0.072 other / 0.055 TV / 0.105 Monsoon20**, first text at fed 1.5 s (wall ~0.06–0.2 s). As a dim provider on the 6-clip set: **frontier lag p50/p95 0.64/1.52 s**, partial word precision 0.83, word recall at U24 commit **89.7 %**, chunk exact **32/47 (68 %)**. Independent 70 MB session, so U24's encoder keeps its 0.16–0.17 enc RTF (projected total enc RTF ≈ **0.22–0.27** vs **0.348** for U24+M8). Output is clean readable sentences (`This one brand is finally fixing the biggest TV problem we all face.`); TV errors are mostly number-word style ("nine" vs "9", "sixty-five" vs "65") plus a few real ones ("vot"→watt, "teams"→TVs).
   - **Parakeet-110M tail-window re-decode** (`parakeet110`, 125.6 MB, **already local**, no download): whole-file RTF **0.033–0.045**, RSS 183 MB. Re-decoding only the uncommitted tail `[committed_after − ctx, now]` at 1.28 s cadence gives **first dim text at 0.90–1.34 s** and **frontier lag p50/p95 0.35/0.62 s** at **+0.087–0.103 RTF** (+0.17–0.21 at 0.64 s cadence, which starts dim text at ~0.68 s on some clips). Quality: visible-line dim WER **4.2–4.6 % (TV) / 9.9 % (other:1469)**; tail-region snapshot WER ~37 % from boundary-edge churn (re-decoded windows split/duplicate boundary words) plus real errors (TV whole-file 16.5 %). Best as a no-download fallback/secondary dimmer, or consensus partner — not as clean as Kroko.
3. **Cascade / consensus verdict:** cross-model agreement is high-precision but low-coverage. At the moment U24 commits a chunk, even the best native model (Kroko) has 90 % of the chunk's words and the exact chunk only **68 %** of the time (Kroko alone); pooled native+p110 consensus chunks across 5 native models are U24-correct **21/22** but cover only **6–13 %** of chunks. **Speculative early commits from native/p110 text would be wrong on ~1/3 of chunks** — consistent with the sibling `wave9_spec` report (M8==U8 agreement: only 13 % of chunks identical to U24; immutable gate WER 3.28→7.66 %). Use external text for **dim display only** (optionally style-confidence via consensus); never for bright/committed/export text.
4. **Trained component inside Frost's converted encoder without retraining the 0.6B? No.** No public plug-in weights exist for Parakeet-TDT-0.6B-v2 (lookahead predictor, layer adapter, confidence head). Running a trained external streaming model *beside* U24 is the feasible route; modifying U24's graph needs training. Training (even LoRA/adapter) is **infeasible on this laptop** (no GPU, 8 GB RAM, 0.5 GB free disk, no torch/NeMo, no labeled adaptation corpus) and is not needed for the latency win above.
5. **Genuinely novel (searched, not found in this exact form):** (a) exact-parity state-cached streaming **U24** of frozen offline Parakeet-TDT-0.6B-v2 (incremental re-decode of one offline forward pass with visible lookahead keys, bounded KV+conv state, bit-identical commits) — closest published work is *Decode Early, Verify Late* (arXiv 2611.20064, Nov 2026: turn-end draft verification for offline ASR, not chunk-immutable streaming commits); (b) the **two-stream contract** (100 %-identical bright commits + reconciled dim tail) with an **independent** 70 MB trained streaming model or a **tail-window offline-CTC drafter** as the dim provider; (c) the measured head-to-head + latency/cost numbers on this hardware. **Not novel:** cache-aware streaming training (NeMo 2312.17279), unified streaming/offline transducers (2604.19079), speculative/verify-late drafts, LocalAgreement, ROVER, early-exit adapters, contextual biasing.

---

## 1. Survey — pretrained streaming components & sizes/licenses

Full 19-row table with URLs, sizes, published/measured WER, RTF, feasibility, role, verdict: **`components_table.json`**. Condensed view:

| Component | Size | Access | Published streaming WER | Measured here (frost.wer) | Feasibility | Role / verdict |
|---|---|---|---|---|---|---|
| **Frost U24** (Parakeet-TDT-0.6B-v2 int8, converted) | 637.6 MB | local `models-native/parakeet06b-v2`; HF `nvidia/parakeet-tdt-0.6b-v2` | offline v2 LS 1.69/3.19 full-set | **Libri 60+30 2.63/3.13; 180 2.46/3.31; TV 3.66; Monsoon6 6.38**; enc RTF 0.156–0.172; lag p50/p95 2.25/3.05 s | shipped | **committed path — keep** |
| Frost M8 / U8 dim streams (same 0.6B encoder) | 0 | in-engine prototype | — | display-only prov WER 10.58 % (M8) / 3.65 % (U8, 1 collapse); first visual 2.17–2.23 s; visual lag 1.73/2.35 s; extra RTF +0.139 (total 0.348) | feasible (prototype) | current dim design; **superseded as target** by external dim providers |
| **Kroko streaming Zipformer2-EN 2025-08-06** | **71.2 MB** (enc 70.1 fp32) | `csukuangfj/sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06`; licence `Banafo/Kroko-ASR` (CC-BY-SA community / commercial OEM) | LS full sets 3.94/9.17 beam-4 (arXiv 2610.38739; 1.28 s chunk, 5.12 s left ctx) | **5.35/9.06; TV 12.80; Monsoon20 10.48**; RTF 0.049–0.105; first fed 1.5 s; frontier lag 0.64/1.52 s; 6-clip 9.85 % | **feasible, tested** | **BEST dim provider (native streaming)** |
| sherpa streaming Zipformer-EN 2023-06-21 int8 (Libri+GigaSpeech) | 188.6 MB | `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-21` (Apache-2.0) | icefall PR #984: 320 ms 2.43/6.00; 640 ms 2.26/5.58 full sets | **2.37/4.78; TV 20.12; Monsoon20 14.73**; RTF 0.089–0.131; first 1.1 s; frontier 0.62/1.82 s; ALL-CAPS unpunctuated | feasible, tested | clean-speech-only dim alternative; weak on TV/Monsoon |
| sherpa streaming Zipformer-EN 2023-06-26 l128 int8 (Libri only) | 72.7 MB | `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26` (Apache-2.0) | icefall Libri streaming ~3.3–8.9 class | **2.98/8.07; TV 37.8; Monsoon20 33.43**; RTF 0.089–0.131 | feasible, tested | **reject** (dominated by 06-21) |
| local `zipformer-en-20m` (2023-02-17 int8) | 41.6 MB | local `models-native/zipformer-en-20m` (Apache-2.0) | card greedy 3.94/9.79 | **22.96/29.82; TV 50.0; Monsoon20 52.12**; RTF 0.039–0.049 | feasible, tested | **reject** (greedy/index export gives garbage) |
| **NeMo cache-aware FastConformer-Transducer 80 ms int8** (sherpa export, 114M, att [70,1]) | 137.7 MB | `csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8`; upstream `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi` (CC-BY-4.0) | upstream RNNT LS test-other 7.0/6.4/5.7/5.4 @ 0/80/480/1040 ms; paper 2312.17279 40/240/520 ms: 2.6/2.5/2.2 clean, 6.4/5.9/5.4 other | 6-clip set **24.82 %** (same as 0626); **RTF 0.387** (80 ms step ⇒ 12.5 encoder calls/s); first fed 1.1 s (wall 0.25 s); frontier 0.52/2.08 s; chunk exact 23/47; recall 80.8 % | feasible, tested (6 clips) | **reject for live dim** (3–7× slower than Kroko, unpunctuated, weak on TV) |
| NeMo FC 480 ms transducer int8 (prior repo) | ~130 MB | earlier VM model | — | Monsoon20 **17.85 %**, RTF 0.154, first token 1.28 s (repo `native_nemotrans480_monsoon20.json`) | measured earlier | reject (slower + weaker than Kroko) |
| NeMo FC-CTC 80/480/1040 ms int8 | 132 MB | `csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-ctc-en-{80ms,480ms,1040ms}-int8` | LS test-other 8.4/7.8/6.7/6.2 | not tested (CTC sibling, lower WER) | feasible, untested | skip |
| NeMo FC-Hybrid **Medium** streaming 80 ms (32M) `.nemo` | 127.2 MB | `nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms` (CC-BY-4.0) | LS test 4.59, RTFx ~1600 (GPU); Europarl 12.7, VoxPopuli 8.1, MLS 11.2; no PnC | not run (needs NeMo/torch; no ONNX export found) | requires NeMo | **watch** (if int8 ONNX appears) |
| NeMo FC-Hybrid Large streaming multi `.nemo` (114M) | 459.7 MB | `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi` (CC-BY-4.0) | RNNT LS test-other 7.0/6.4/5.7/5.4; CTC 8.4/7.8/6.7/6.2; paper single-lookahead clean 2.6/2.5/2.2, other 6.4/5.9/5.4 (40/240/520 ms) | only its 80 ms ONNX export ran (above) | requires NeMo as `.nemo`; ONNX tested | reference ceiling only |
| **NVIDIA Parakeet-Realtime-EOU-120M-v1** (cache-aware streaming FastConformer RNNT + EOU, 17 layers, [70,1], 80–160 ms) | 460 MB `.nemo`; **137 MB community ONNX int8** | `nvidia/parakeet_realtime_eou_120m-v1` (NVIDIA Open Model License); ONNX `CHRV/parakeet_realtime_eou_120m-v1-onnx`, `ysdede/…-onnx`, `AIsley/…-streaming-fp16` (meta.json has cache IO: pre_cache[70], cache_last_channel[17,70,512]…) | 160 ms streaming: OpenASR avg **9.30**; **LS clean 3.61 / other 7.79**; AMI 15.62, Earnings22 15.76, GigaSpeech 13.31, SPGI 3.79, TED-LIUM 5.48, VoxPopuli 9.07; EOU latency p50 160 / p90 280 / p95 320 ms | **not tested** (needs custom streaming ORT cache loop; sherpa 2.0.4 cannot load it; disk headroom) | feasible-local-untested | **promising next test**: true streaming Parakeet + EOU; expect NeMo-class RTF 0.2–0.4, no PnC |
| Parakeet-TDT-0.6B-v2 / v3 `.nemo` | 2.47 / 2.51 GB | `nvidia/parakeet-tdt-0.6b-v2` / `-v3` (CC-BY-4.0) | v2 offline LS 1.69/3.19, avg 6.05; v3 offline avg 6.32 (25 European langs, no Hindi) | **no cache-aware streaming config exists** for v2/v3 (HF discussion asks; cards/NeMo list none) | 2.5 GB + NeMo | no trained streaming shortcut; **Frost U24 is the streaming version** |
| Parakeet-Unified-EN-0.6B `.nemo` (unified offline+chunked streaming) | 2.47 GB | `nvidia/parakeet-unified-en-0.6b` (NVIDIA Open Model License) | OpenASR avg: offline 5.91; 2.08 s 6.14; 1.12 s 6.29; 0.56 s 6.52; 0.32 s 6.92; 0.16 s 8.44; 0.08 s 15.63 (arXiv 2604.19079) | not tested (size/runtime; no ONNX) | infeasible local | watch / reference |
| Nemotron-Speech-Streaming-EN-0.6B (int8 sherpa export) | 662.7 MB | `nvidia/nemotron-speech-streaming-en-0.6b`; `csukuangfj/sherpa-onnx-nemotron-speech-streaming-en-0.6b-int8-2026-01-14` | LS clean/other: 1.12 s 2.32/4.84; 0.56 s 2.46/5.07; 0.16 s 2.56/5.57; 0.08 s 2.80/6.01; OpenASR avg 6.93→8.43 | prior repo VM: compute-infeasible (RTF 26–32 on 1-core/842 MB VM); not re-tested here (653 MB > disk headroom) | infeasible local | **no role on this laptop** (GPU-class, 650 MB) |
| Nemotron-3.5-ASR-Streaming-0.6B | 2.55 GB / 742 MB q8 | `nvidia/nemotron-3.5-asr-streaming-0.6b` (OpenMDW-1.1) | FLEURS multilingual; att [56,{0,1,3,6,13}] | not tested | infeasible local | no role |
| Multitalker-Parakeet-Streaming-0.6B-v1 | 2.49 GB | `nvidia/multitalker-parakeet-streaming-0.6b-v1` | SOTA overlapped multi-speaker streaming (needs diarizer, 1 instance/speaker) | not tested | infeasible local | no role (single-speaker engine) |
| **parakeet110** (TDT-CTC 110M int8, sherpa `nemo_ctc`, local) | 125.6 MB | local `models-native/parakeet110`; `nvidia/parakeet-tdt_ctc-110m` (CC-BY-4.0) | offline LS 2.4/5.2, AMI 15.88, Earnings22 12.42, GigaSpeech 10.52, SPGI 2.54, TED-LIUM 4.16 | **3.94/5.27; TV 16.46; Monsoon6 7.45; Monsoon20 9.07**; RTF 0.033–0.045; 6-clip whole-file 12.04 % (Libri5 5.45 %, TV 16.46 %) | **feasible, tested** | **dim tail drafter / consensus partner / fallback** |
| Hindi/Hinglish trained streaming (for coverage): Henil indic-lekhan 640 ms 28 MB | 28 MB | docs/MODEL_RANKING.md #1 | — | smoke-hi 20.26 %, MUCS 53.18 % (Indic-only BPE), RTF 0.032 | measured earlier | pure-Hindi only; CandB en-IN zipformer 23.51 % Monsoon20 → both irrelevant to EN U24 |

Notes: the 80 ms NeMo ONNX export's provenance is inferred from the sherpa export name + architecture (114M, [70,1]); its card has no README. Kroko's sherpa export is fp32 `encoder.onnx` (no int8 offered). Licences: Apache-2.0 for icefall zipformers, CC-BY-4.0 for NVIDIA NeMo/Parakeet-110M/v2/v3, NVIDIA Open Model License for Parakeet-Realtime-EOU / unified / Nemotron / multitalker, CC-BY-SA-or-commercial for Kroko.

---

## 2. Measured locally

### 2.1 Native streaming components (2 threads, 100 ms ticks, greedy, `bench_native.json`)

| Model | Libri clean (60) WER | Libri other (30) WER | TV WER | Monsoon×20 WER | comp RTF clean / other / TV / M20 | first fed text median (s) | 6-clip WER | RSS (MB) | load (s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **kroko2025** (71 MB) | **5.35** | **9.06** | **12.80** | **10.48** | **0.049 / 0.072 / 0.055 / 0.105** | 1.5 | **9.85** | 157–463 | 5.3 |
| zipformer-en-2023-06-21 int8 | **2.37** | **4.78** | 20.12 | 14.73 | 0.114 / 0.131 / 0.089 / 0.091 | 1.1 | 14.23 | 210–548 | 2.5 |
| zipformer-en-2023-06-26 l128 int8 | 2.98 | 8.07 | 37.80 | 33.43 | 0.131 / 0.089 / 0.119 / 0.098 | 1.2 | 24.82 | 217–453 | 2.9 |
| zipformer-en-20m local | 22.96 | 29.82 | 50.00 | 52.12 | 0.043 / 0.049 / 0.039 / 0.039 | 1.55–1.7 | 37.96 | 159–401 | 0.9 |
| nemo-fc-td-80ms int8 | *(only 6-clip run)* | — | — | — | 0.387 on 6-clip set | 1.1 (wall 0.25) | 24.82 | 525 | 1.5 |
| *reference:* Frost U24 | *2.63* | *3.13* | *3.66* | *(6.38 on Monsoon6; Monsoon20 offline 6.80)* | enc 0.156–0.172 | *(3.2–3.5 committed)* | *3.28* | 2000–2360 | 6.5–8 |
| *reference:* Frost M8/U8 prov (in-engine) | — | — | — | — | +0.139 / +0.143–0.149 | 2.17–2.23 visual | prov 10.58 / 3.65 | (shared) | — |

- **Kroko** is the only tested native model that is simultaneously fast, accurate on our domains, and readable (PnC). On TV its 12.8 % is inflated by formatting differences vs the marks-kept normaliser ("nine"/"9", "sixty-five"/"65", "fifty"/"50"); real errors: "The lag"→"This is", "vot"→watt, "teams"→TVs, "Lumo"→Lumio. On Monsoon×20, 10.48 % vs zipformer-06-21 14.73 and legacy NeMo-480 17.85 / zipformer-69 34.56.
- **zipformer-06-21** is a Libri specialist: 2.37 % clean even beats U24 (2.63); TV 20.1 % / Monsoon 14.7 % and ALL-CAPS unpunctuated output make it second choice.
- **nemo 80 ms** reproduces the earlier 480 ms finding: this FastConformer export is slow on CPU (RTF 0.39 at 80 ms steps; 19.1 s for the 43 s TV clip) and weak on TV/Monsoon; only its Libri sentences are clean lowercase.
- **6-clip WER** of Kroko (9.85 %) is close to M8's dim WER (10.58 %) and whole-file p110 (12.04 %), with U8's dim WER (3.65 %) still the most accurate "final text" on those 6 clips — but U8 collapsed on 1/10 long clips and costs +0.14 RTF on the shared encoder.

### 2.2 parakeet110 whole-file (2 threads, `bench_p110_whole.json`, 6-clip part from `sim_p110_draft_v2.json`)

| Set | WER % | RTF | mean wall / clip |
|---|---:|---:|---:|
| Libri clean 60 | 3.94 | 0.0363 | 252 ms |
| Libri other 30 | 5.27 | 0.0425 | 296 ms |
| TV (43.4 s) | **16.46** | 0.0447 | 1940 ms |
| Monsoon6 | 7.45 | 0.0332 | 204 ms |
| Monsoon20 (prior repo 8.50 % @ 4 thr) | 9.07 | 0.0350 | 235 ms |
| 6-clip set (5 Libri + TV, 274 words) | 12.04 (Libri5 5.45, TV 16.46) | 0.0465 | — |

RSS 183 MB after load (343 MB in earlier repo run at 4 threads); load 4.4–4.9 s. It has `tokens`, `timestamps` (0.08 s grid) and `words`, which makes tail-window dimming possible without frame IDs.

### 2.3 parakeet110 tail-window dim draft — event-time simulation (6 clips, `sim_p110_draft_v2.json`, `sim_p110_visible_eval.json`)

At cadence `cad`, on each 0.1 s tick: committed chunks = those whose U24 commit tick ≤ tick; boundary = committed_after·0.08 s; decode `audio[boundary − ctx : t]` with p110; dim tokens = tokens with abs timestamp ≥ boundary. Event time = tick + (committed enc+dec if a commit fires that tick, committed-first) + measured p110 decode time. (U24 commit timeline = baseline events in `provisional_display/main_raw.json`.)

| Config (cad / ctx) | first dim text mean (range) | frontier lag p50 / p95 (s) | draft RTF | mean decode ms (max p95) | mean win s | per-chunk exact vs U24 | visible-line dim WER TV / other:1469 | tail-region snapshot WER TV |
|---|---|---:|---:|---:|---:|---|---|---|
| 1.28 / 0.48 | 1.340 (1.334–1.347) | 0.349 / 0.626 | 0.0985 | 104 (189) | 2.48 | 7/47 | 4.60 / 9.85 | 41.3 % |
| **1.28 / 0.80** | 1.337 (1.330–1.344) | **0.352 / 0.618** | 0.1028 | 110 (213) | 2.66 | 7/47 | **4.22 / 9.85** | 37.3 % |
| 1.28 / 0.16 | 1.338 (1.331–1.347) | 0.347 / 0.585 | **0.0866** | 97 (152) | 2.31 | 7/47 | 4.56 / 9.85 | 40.3 % |
| 0.64 / 0.16 | **0.902 (0.677–1.349)** | 0.363 / 0.777 | 0.1727 | 97 (179) | 2.22 | 9/47 | 4.43 / 10.11 | 37.4 % |
| 0.64 / 0.48 | 0.906 (0.679–1.367) | 0.417 / 0.771 | 0.2054 | 120 (322) | 2.36 | 6/47 | 4.47 / 9.79 | 38.3 % |

Definitions/why quality looks mixed:
- **frontier lag** = event time − timestamp of the newest dim token shown (the word at the leading edge). It is ~0.35 s (cad 1.28) / 0.36–0.42 s (cad 0.64) — **~1.3–2.0 s better than M8's 1.73/2.35 s wall visual lag** (different metric: M8 lag is per token including old ones; frontier-style is more comparable to "how far behind speech is the newest dim word").
- **visible-line dim WER** (user-visible line = U24 words already committed at that tick + p110 dim snapshot, vs U24 feed words due by that tick; pooled over snapshots, clips with ≥20 feed words: TV, other:1469) ≈ **4.2–4.6 % (TV)**, **~9.9 % (other:1469)**. This is diluted by the exact committed prefix; it is the honest "how wrong is what's on screen" number.
- **tail-region snapshot WER** (only the dim window's own words, expected = U24 words whose token time falls in `(boundary, t]`) is **37–41 %** on TV — about 3–4 edits per snapshot. Inspection shows most are boundary-edge artifacts of re-decoding a window that starts mid-word (e.g., window starts in "inch" → "ch mini LED TV with fifty wd loudspeakers" vs due "mini led tv with 50 watt"), not pure recognition errors; the endpoint words and timestamp jitter cause the rest.
- **Naive frozen-per-chunk concatenation** (`per_chunk dim_text` + final tail) gives 34–39 % WER because split words duplicate across re-decoded drafts ("fin finally", "T TV", "most , most"). A real integration must **replace the whole dim tail each refresh** (never freeze slices) and reconcile at commits by `committed_after`.
- Cost: at cad 1.28 s, one ~2.3–2.7 s window decode takes ~100–110 ms mean (p95 ≤ 213 ms) → +0.087–0.103 RTF, bounded by U24's lag (~2.0–3.3 s tail), **O(1) per chunk** (does not grow with utterance length, unlike prefix re-decode). At cad 0.64 s cost doubles (+0.17–0.21 RTF) and draft calls coincide with every other committed chunk.

### 2.4 Chunk-level cascade / consensus analysis (6 clips, 47 non-empty U24 feed chunks + 1 blank; `cascade_analysis.json`)

U24 feed words reconstructed from the continuous token stream (split words like "fin"+"ally" assigned to the chunk of their last token); for each candidate partial at the tick when U24 commits chunk c: alignment vs the full U24 word list → word recall, chunk exact (region words == U24 chunk words), strict lead (earliest partial fed time at which all chunk words were matched; commit_event − that time), frontier lag (event fed time − newest matched U24 word time), consensus with p110 dim chunk text (`p110_tail_cad1.28_ctx0.8`).

| Candidate | word recall at commit | chunk exact at commit | strict lead p50 / p95 s (n) | frontier lag p50 / p95 s | partial word precision | consensus chunks (native==p110) | of which U24 agrees |
|---|---:|---:|---|---:|---:|---:|---:|
| **kroko2025** | **0.897** | **32/47 (68.1 %)** | **0.83 / 2.12** (33) | 0.64 / 1.52 | 0.83 | 6/47 | **6/6** |
| zipformer-06-21 | 0.850 | 25/47 (53.2 %) | 1.85 / 2.20 (26) | 0.62 / 1.82 | 0.785 | 5/47 | 5/5 |
| nemo-fc-td-80ms | 0.808 | 23/47 (48.9 %) | 2.07 / 2.35 (24) | 0.52 / 2.08 | 0.694 | 4/47 | 4/4 |
| zipformer-06-26 l128 | 0.742 | 17/47 (36.2 %) | 1.79 / 2.10 (17) | 0.70 / 2.22 | 0.638 | 5/47 | 4/5 |
| zipformer-20m | 0.610 | 11/47 (23.4 %) | 1.83 / 1.89 (12) | 0.58 / 2.16 | 0.542 | 2/47 | 2/2 |
| p110 dim chunk alone | — | 6/47 (ctx 0.8; 4–7/47 across configs) | — | 0.35 / 0.62 (draft event) | — | — | — |

Interpretation:
- Native models are **ahead of U24 by ~0.8–2.1 s** (strict lead p50 0.83 s for Kroko: all chunk words already present in its partial) and carry ~90 % (Kroko) of the words U24 will commit, but exact chunk agreement is only 68 % (Kroko) because of real errors (TV/Monsoon/Libri-other) — **not enough for immutable early commits**. This matches `wave9_spec`'s M8==U8 gate result (immutable-gate WER 3.28→7.66 %) from the correlated same-encoder streams; independent models are better but still fail 1 chunk in 3.
- **Consensus (native region text == p110 chunk text)** is very precise when it happens (pooled **21/22** U24-correct across 22 consensus chunks of 5 models) but covers only **6–13 % of chunks**, is tiny-sample, and depends on my p110 chunk extraction that has boundary artifacts. Useful as a *dim confidence hint*, not as an early-commit gate. Speculative commits would need a rollback/revision mechanism (which breaks "immutable bright commits") and would save at most the 0.8–2.1 s lead on a minority of chunks.

### 2.5 Resource / contention assessment on the 2-core laptop

| Option | Extra encoder work vs committed-only | Expected total enc compute | Peak RSS addition | Boundary work per 1.28 s tick | Notes |
|---|---|---|---|---|---|
| Current U24 + M8 (in-engine) | +0.139 enc RTF (measured) | **0.348** (measured) | shared 0.6B session | mean 472 ms / p95 571 ms / max 604 ms (measured, clean window) | 2 sequential calls on one ORT session per chunk tick |
| **U24 + Kroko dim (separate 70 MB session)** | +0.05–0.10 RTF (measured solo: 0.049 clean, 0.072 other, 0.055 TV, 0.105 Monsoon20) | **≈0.21–0.27** | +0.16–0.46 GB (measured 157–463 MB) | ~10 ms per 100 ms tick (kroko enc ~3–9 ms/tick at RTF 0.05–0.10); committed chunk untouched at 183–201 ms mean | best compute profile; commit path keeps full ORT=2 threads; run Kroko with 1–2 threads |
| U24 + p110 tail draft (1.28 s cadence, separate session) | +0.087–0.103 RTF | ≈0.25–0.27 | +0.18 GB (measured 183 MB) | on ticks with both: 200–280 ms commit + 100–210 ms draft ≈ 320–490 ms (still < 1.28 s; close to M8 dual) | bursty 100–210 ms draft calls; on 0.64 s cadence +0.17–0.21 RTF and risk of 0.5–0.6 s ticks under contention |
| U24 + p110 whole-file prefix re-decode (not simulated) | grows O(T²): 43 s clip ≈ +0.6–1.0 RTF at 0.64 s cadence | ≫1 | +0.18 GB | unbounded | rejected for long-form |
| 3-stream U24+M8+U8 (per `wave9_spec`) | +~0.28 | ≈0.49 | shared | boundary ~0.67–0.78 s | worse than external dim providers on every axis |

Caveats: my extra-RTF numbers are from separate solo runs; a paced dual-stream test is needed to measure contention on the 2-core CPU (U24 ORT uses 2 intra-op threads; Kroko/p110 also ORT). With 4 logical CPUs (2 physical), running the dim provider with 1 thread is likely the best compromise. Total memory (U24 ~2.0–2.36 GB + dim 0.2–0.5 GB) fits 8 GB but leaves little room; 2.5 GB transient during U24 graph serialization remains the peak.

---

## 3. Trained components inside Frost's converted encoder? Training feasibility (no GPU) vs training-free

- **Inside U24's ONNX graph without retraining the 0.6B model:** none of the surveyed artifacts is a drop-in module. What would be needed: a lookahead predictor (predict future core features/keys from causal frames), a layer adapter/LoRA, or an emission-confidence head trained on Parakeet features/logits. No such pretrained adapters exist publicly for Parakeet-TDT-0.6B-v2 (search: only adapter-fine-tuning papers/notes, no weights), and plugging an external encoder's weights into the 0.6B graph is architecturally invalid. External trained streaming models can only run **beside** U24 (cascade/display), which is exactly what §2 tests.
- **Post-processing:** Kroko and p110 already output cased/punctuated text; no external punctuation/ITN model is needed for dim text. Frost's committed text already has PnC + formatting views.
- **Training feasibility on this hardware:** no GPU (Intel i3-1115G4), 8 GB RAM, ~0.5 GB free disk now (0.07 GB at worst during this session), PyTorch/NeMo not installed (NeMo/torch would need GBs of disk). Full fine-tune of a 0.6B encoder is impossible (AdamW states ~5 GB); even LoRA/adapter training needs a torch install + cached features + training loop — infeasible here, and any such model would have to beat U24's **+0.09/+0.82 pp** gap to its own offline reference without hurting exactness. Verdict: **not on this laptop**; the known route if a GPU ever appears is cache-aware fine-tuning / unified transducer training (arXiv 2312.17279, 2604.19079) or distillation.
- **What the literature says (context):** NeMo cache-aware FastConformer (2312.17279) shows trained-streaming 114M RNNT reaches 5.4–6.4 test-other at 40–1040 ms lookahead (LS full sets, GPU) — far above what any CPU-small model achieves here; Parakeet-Unified-0.6B (2604.19079) closes offline→streaming to 5.91→6.52 at 0.56 s on OpenASR; Nemotron streaming 0.6B reaches 2.56/5.57 at 160 ms; Kroko (2610.38739) shows a 65.7M zipformer running on an ESP32 at 0.9 s per 1.28 s chunk; **Decode Early, Verify Late** (2611.20064, Nov 2026) is the closest published "draft early + verify late" framework (turn-end finals byte-identical to offline on 5 recognizers, GPU serving) — it validates the draft-then-verify idea but does not provide chunk-immutable streaming commits from a frozen encoder like Frost U24.
- **Training-free routes actually measured here:** external dim provider (Kroko), tail-window offline-CTC draft (p110), fast offline refiner (whole-file p110 — worse than U24 everywhere except it is faster, so not useful as final), consensus confidence (high precision, low coverage). No training-free route increased committed accuracy: ROVER/oracle-style selection among U24, p110 and Kroko cannot help because U24 is best on every set (Libri, TV, Monsoon).

---

## 4. What is genuinely novel ("internet doesn't have")

Checked at abstract/snippet level (search, not legal novelty):
1. **Exact-parity state-cached streaming conversion of frozen offline Parakeet-TDT-0.6B-v2 (U24)**: incremental chunked re-decode of the single offline forward pass with visible lookahead keys (A=24), bounded KV (W=128) + conv/subsampling caches, and **bit-identical** committed tokens to the pre-optimisation U24 (90/90 + 27/27 transcripts). Closest: *Decode Early, Verify Late* (arXiv 2611.20064) — drafts + turn-end verification of offline models; not chunk-immutable streaming commits with lookahead-key attention and state caches. LocalAgreement / Whisper-Streaming / Simul-Whisper are different mechanisms.
2. **Two-stream display contract (immutable bright commits + reconciled dim tail) driven by an independent trained streaming model or an offline-CTC tail drafter**, with 0 invariant violations and committed output unchanged — not found published in this combination. Existing work uses the same model's cheaper lookahead (our M8/U8) or agreement gates.
3. **The measured head-to-head on the same 2-core laptop and data** between a 638 MB frozen-offline conversion and 42–190 MB trained streaming models + a 126 MB offline CTC used as tail drafter (Libri 60+30, TV, Monsoon 6/20, chunk-level lead/recall/consensus). No public table has these numbers.
Not novel: cache-aware streaming training, unified streaming/offline transducers, speculative or verify-late decoding, LocalAgreement, confidence/entropy gates, early-exit adapters, contextual biasing, ROVER.

---

## 5. Concrete next steps (ranked)

1. **Integrate Kroko-2025 as an optional external dim provider (display-only).** `sherpa_onnx.OnlineRecognizer.from_transducer(num_threads=1, decoding_method="greedy_search")` on the 70 MB encoder + tokens; 100 ms ticks; render its cumulative partial as the dim tail (replace whole dim tail per refresh; keep committed tokens authoritative; on final/commit clear dim as today). Measure in a real paced dual-stream run on the 6-clip set + long-27 (U24 + Kroko simultaneously): committed identity, boundary tick latency, first dim text, visual lag, extra CPU/RSS. Check Kroko CC-BY-SA vs commercial licence before shipping. Expected: first dim text ~1.6 s, frontier lag ~0.6 s, total enc RTF ~0.22–0.27 (vs 0.348).
2. **Add p110 tail-window as a no-download fallback dimmer (or A/B alternate).** At 1.28 s cadence, `ctx=0.8 s`, decode `audio[boundary−ctx : now]` with the existing local 125.6 MB p110 `OfflineRecognizer.from_nemo_ctc` (threads=1 or 2), keep tokens with `timestamp ≥ boundary`; replace whole dim tail each refresh; never freeze per-chunk slices. Expected first dim ~1.34 s, frontier lag ~0.35–0.62 s, +0.09–0.10 RTF, RSS +0.18 GB. Test real paced dual-stream + 0.64 s cadence only if ticks stay < 1.28 s.
3. **Test NVIDIA Parakeet-Realtime-EOU-120M-v1 int8 ONNX** (137 MB, `CHRV/parakeet_realtime_eou_120m-v1-onnx` or `ysdede` export with fp32/int8): port the custom streaming cache loop (128-mel NeMo frontend; pre_cache[70], cache_last_channel[17,70,512] per `AIsley/.../streaming_encoder.meta.json`); bench on Libri90/TV/Monsoon20 vs Kroko. It is the only true streaming Parakeet (LS 3.61/7.79 @160 ms) with EOU; if its CPU RTF ≤ ~0.15 it could replace both dim provider and VAD/EOU logic. Free disk first (currently ~0.55 GB; delete analysis copies or use a smaller int8 encoder).
4. **Consensus for confidence styling only:** when Kroko (or other native) and p110 chunk text agree, render dim slightly stronger (or show a subtle "preview" marker); never promote to committed/bright/export. With 21/22 observed U24 agreement on 6–13 % of chunks it is a precision signal, not a commit gate. Do not implement speculative committed tokens.
5. **Committed accuracy:** no change. p110/Kroko/NeMo-80ms are all worse than U24 on our sets; p110 whole-file is faster (RTF 0.035) and could be offered as a "quick mode" only if the user accepts 12 % 6-clip / 16.5 % TV WER — not recommended for the main path.
6. **Training (deferred):** only with a GPU; cache-aware fine-tune of Parakeet-0.6B (att [70,1] 80 ms lookahead) or adopting NVIDIA's unified recipe/checkpoint after an ONNX export. Not actionable on this laptop.

---

## 6. Caveats

- Small data (Libri 60+30, 1 TV clip, 6/20 Monsoon clips, 6-clip provisional set); marks-kept normaliser treats number words vs digits as errors (inflates TV WER for Kroko/p110/U24); published numbers use whisper-norm on full test sets.
- Timings from a heavily shared 2-core host (other agents ran 1–2.2 GB Python ORT jobs concurrently); solo RTF values are optimistic vs a live dual-stream; my p110 draft sim is **event-time**, with decode times measured per window but without running the 0.6B encoder concurrently.
- Kroko was decoded greedy, not beam 4 (published 3.94/9.17 uses beam 4; greedy here 5.35/9.06 on subsets).
- NeMo 80 ms export was evaluated only on the 6-clip set (not Libri90/TV-alone/Monsoon20) due to lock time; 480 ms sibling prior numbers cited from repo.
- p110 tail-window dim quality metrics are sensitive to window-boundary/timestamp alignment; the "visible-line dim WER" (4–10 %) dilutes dim errors with exact committed prefix, while "tail-region snapshot WER" (37–41 % on TV) is inflated by edge artifacts. The truth for user experience is in between; real paced dual-stream captures are the next step.
- Parakeet-Realtime-EOU-120M-v1 ONNX was **not** executed (custom cache loop required); its row is survey-only.
- Downloaded models (Kroko, zipformer-0621, -0626, NeMo-80ms int8) were removed after benchmarking to restore disk (0.07→0.55 GB free); re-download URLs and exact filenames are in `components_table.json` and `dl_models.py` (~8 min at ~1 MB/s).

---

## 7. Artifact index (all under `%LOCALAPPDATA%\Temp\opencode\wave9_trained\`)

| File | Contents |
|---|---|
| `REPORT.md` | this report |
| `components_table.json` | 19-row survey + measured table (component, size, access/URL, licence, published WER, measured WER, latency/RTF, feasibility, role, verdict) |
| `bench_native.json` | E1 native streaming runs: per-clip partials/timings, WER/RTF/RSS (kroko2025, zipformer0621, zipformer0626_l128, zipformer20m; 4 sets) |
| `native_6clips.json` | same models + nemo_fc_td_80ms on the exact 6 provisional clips (partials, walls) |
| `bench_p110_whole.json` | p110 whole-file WER/RTF on Libri90, TV, Monsoon6/20 + 6-clip |
| `sim_p110_draft.json` / `_v2.json` | p110 tail-window draft simulation (5 configs) with per-chunk/drafts; v2 = full-tail metrics |
| `sim_p110_visible_eval.json`, `sim_p110_snapshot_eval.json` | visible-line dim WER and tail-snapshot WER per config/clip |
| `cascade_analysis.json` | chunk-level recall/exact/lead/frontier/consensus tables per native model (rows per chunk) |
| scripts | `dl_models.py`, `data_prep.py`, `bench_native.py`, `bench_native_6.py`, `bench_p110_whole.py`, `sim_p110_draft.py`, `recompute_sim.py`, `eval_p110_visible.py`, `eval_p110_snapshots.py`, `analyze_cascade.py`, `sim_lock.py`, `build_table.py`, `smoke_*.py` |
