# FROST-ASR — Swarm Synthesis Draft (results tables first)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Sources: `results/*.json`, `docs/*.md`, `experiments/*.py`, `frost/*.py`, git log (`e969b30`, `e3b58fe`, `16cb11c`, `d203b68`). Normaliser `frost.wer` (NFKC + lowercase, punctuation→space, combining marks kept) unless stated. `[from agent report]` = figure/verdict not verifiable in repo files. `—` = not measured / not applicable in source file.

## 1. Headline systems

### 1.1 English — Monsoon×20 unless stated

| System | WER% | CER% |
|---|---:|---:|
| Parakeet-TDT-0.6B-v2 int8, offline direct (local, 4 thr) | 6.80 | 2.76 |
| Parakeet-0.6B-v2 in Frost EN-VAD session, intra off | 6.80 | 2.76 |
| Parakeet-0.6B-v2 in Frost EN-VAD session, gated10 LA3 | 6.80 | 2.76 |
| Parakeet-0.6B-v2 in Frost EN-VAD session, gated6 LA3 | 6.23 | 2.93 |
| Parakeet-110M int8, offline whole-file | 8.50 | — |
| Parakeet-110M in Frost EN-VAD session (sherpa-text) | 7.93 | — |
| Parakeet-110M, Frost EN-VAD gated6 LA3 intra | 8.22 | — |
| parismita-en int8, offline whole-file | 10.48 | — |
| parismita-en, StreamSessionV2 F0/N0 | 11.33 | — |
| parismita-en, own ORT logit path greedy (Hindi fb/win) | 12.46 | — |
| parismita-en, Frost EN-VAD session (v1) | 12.18 | — |
| Parakeet-110M logit drop-in in EN-VAD (beam+WS) | 9.63 | — |
| NeMo FastConformer transducer-480 int8, native streaming | 17.85 | — |
| Zipformer-EN69 transducer, native streaming | 34.56 | — |
| Zipformer-small CTC25, native streaming | 35.69 | — |

### 1.2 English — long-form / testing-video

| System | WER% | CER% |
|---|---:|---:|
| parismita-en offline, long10_en (101.2 s) | 3.60 | — |
| EN-VAD session, long10_en | 3.60 | — |
| StreamSessionV2 F0/N0, long10_en | 10.00 | — |
| StreamSessionV2 F0/N1, long10_en | 9.20 | — |
| StreamSessionV2 F0/N2, long10_en | 8.80 | — |
| StreamSessionV2 F1/N0, long10_en | 9.60 | — |
| Frost live vs offline-Parakeet (same-model ref), testing_video | 8.09 | 4.21 |
| Frost live vs offline-Parakeet, testing_video (earlier run) | 8.09 | — |
| Tiny-eco vs offline-Parakeet (ref), testing_video | 17.34 | 8.17 |

### 1.3 Hindi / Hinglish

| System | WER% | CER% |
|---|---:|---:|
| IndicConformer-hi offline, MUCS×20 | 49.44 | 48.26 |
| IndicConformer-hi naive 2 s chunks, MUCS×20 | 84.27 | 69.68 |
| IndicConformer-hi naive 4 s chunks, MUCS×20 | 62.55 | 58.72 |
| IndicConformer-hi sliding 6 s/2 s, MUCS×20 | 55.06 | 52.74 |
| IndicConformer-hi ctxwin W12/S2/L2/R2 session, MUCS×20 | 46.44 | 47.47 |
| IndicConformer-hi StreamSessionV2-hi, MUCS×20 | 46.07 | — |
| IndicConformer-hi offline ref, long10_hi | 9.98 | — |
| IndicConformer-hi VAD-segment pad0.4 evaluator, long10_hi | 12.36 | — |
| IndicConformer-hi VAD session streaming pushes, long10_hi | 13.86 | — |
| IndicConformer-hi ctxwin W20/S4 evaluator, long10_hi | 19.10 | 12.19 |
| IndicConformer-hi ctxwin W20/S4 session demo, long10_hi | 17.60 | — |
| IndicConformer-hi ctxwin W12/S2 evaluator, long10_hi | 35.58 | 26.00 |
| IndicConformer-hi StreamSessionV2-hi, long10_hi | 25.84 | — |
| IndicConformer-hi ctxwin W20/S4 evaluator, long_hi3 | 6.33 | 3.06 |
| IndicConformer-hi VAD-segment pad0.4, long_hi3 | 18.99 | — |
| IndicConformer-hi StreamSessionV2-hi, long_hi3 | 13.92 | — |
| Yassharth indic-hi-edge offline, MUCS×20 | 49.06 | 48.33 |
| CandA Zipformer2-CTC direct sherpa, MUCS×20 | 56.55 | — |
| CandA Zipformer2-CTC through Frost session, MUCS×20 | 56.55 | — |
| Henil indic-lekhan-640 direct, MUCS×20 | 53.18 | — |
| Henil through Frost session, MUCS×20 | 53.18 | — |
| Henil smoke-hi×20 through Frost session | 20.26 | — |
| Dolphin-small CTC int8, MUCS×20 | 82.40 | 79.22 |

## 2. VAD drain bug

| System | WER% | CER% |
|---|---:|---:|
| Testing-video, before fix (pop-then-read: every VAD segment skipped; commits only force-cut/tail) | — | — |
| Testing-video, after fix (read `seg.start`/`seg.samples` before `pop()`) | 4.27 vs offline (git `e969b30`) | — |

| Item | Measured |
|---|---|
| Root cause | sherpa clears `seg.samples` on `pop()`; pop-then-read yielded `end == start`, silently skipping every VAD segment (`frost/vad_engine.py:163-168`, `:588-593`) |
| Post-fix commit lag, testing-video | 0.03–0.63 s (git `e969b30`) |
| Classes fixed | `VadSegmentSession`, `EnglishVadSegmentSession` |

## 3. Transport timings

| Item | Before | After (landed) |
|---|---|---|
| Windows pipe read (`experiments/live_local_server.py:54-57`) | `BufferedReader.read(n)` held 100 ms pieces up to 300 ms | `os.read` unbuffered loop, ≤100 ms (3200 B) quanta |
| mic capture block (`scripts/mic_client.py`) | 320 ms blocks | 100 ms blocks (1600 samples); comment: cuts capture quantization ~3×, session chunk-size agnostic |
| Web → VM backend (`web_ui/server.py:165-167`) | 5120-sample blocks | local06: 512-sample floor, flush-per-POST; vm110 kept 5120 (VM `BufferedReader.read(10240)` re-blocks to 320 ms) |
| Web → engine writes | unlocked, unflushed | per-session `Lock`, `flush()` per POST |
| SSE | no heartbeat, 30 s timeout | 15 s timeout + `: ping` heartbeat, flush per event |
| TCP | Nagle on | `TCP_NODELAY` in `Handler.setup()` |
| Browser POSTs | unserialized | serialized, 2048-sample batch (git `e3b58fe`; `web_ui/index.html:195`) |
| First-POST resampler stall | first `resample_poly` call stalls first audio POST "by seconds" (`web_ui/server.py:231-233`) | warmed at startup in `main()` |

## 4. Trailing window + encoder / frontend shares

| Item | Measured share / effect |
|---|---|
| Encoder share of provisional decode | ~95% of provisional cost, grows with span (`frost/vad_engine.py:347-349`) |
| Trailing-8s provisional window (swarm measurement, code comment) | saves 30–45% decode time at `max_seg=15`; F1 0.92 vs 0.975 whole-span |
| Shipped trailing cap | 12.0 s decode span (`samples_seen − 12×16000`), not 8 s — comment/code mismatch, see Open items |
| Left-edge commit guard (landed with trailing window) | truncated-window commits require word start ≥ `lo_d + 1 s`; garbled left-edge word can never freeze; segment-final whole-tail decode is backstop |
| Adaptive provisional cadence | next check = `max(0.75 s step, 1.5 × measured decode dt)`, capped 4 s |

| Frontend item | Measured |
|---|---|
| sherpa fb vs `frontend_hi.pt` fb, max abs diff | 1.86e-09 (shape `[80,257]` both) |
| Frontend parity grid, mean token match (n=6 Monsoon) — torch_current | 92.76% |
| knf_pop / ptfb_pop | 92.88% |
| knf_pop_nopreemph | 96.08% |
| knf_none (no norm) | 0.00% |
| Early attribution (P1) | sherpa 10.48% vs ORT-direct (torch frontend) 12.46% → +1.98 pts frontend tax |
| Later grid verdict (git `16cb11c`) | frontend exonerated as logit-tax source (~98% weighted match, sherpa-exact vs torch); integration dropped |

## 5. Force-cut / intra-commit grid

| System | WER% | CER% |
|---|---:|---:|
| Parakeet-110M EN-VAD intra off, Monsoon×20 | 7.93 | — |
| Parakeet-110M gated6 g1.28 LA2, Monsoon×20 | 8.50 | — |
| Parakeet-110M gated6 g1.28 LA3, Monsoon×20 | 8.22 | — |
| Parakeet-110M gated0 g2.56 LA2, Monsoon×20 | 9.63 | — |
| Parakeet-110M ungated intra v1, Monsoon×20 | 12.18 | — |
| Parakeet-0.6B-v2 Frost session gated6 LA3, Monsoon×20 | 6.23 | 2.93 |
| Testing-video intra off (vs offline Parakeet) | 6.36 | 3.37 |
| Testing-video gated6 g1.28 LA3 default (vs offline) | 8.09 | 4.69 |
| Testing-video gated10 g1.28 LA3 (vs offline) | 7.51 | 4.45 |
| Testing-video gated6 g2.56 LA3 (vs offline) | 8.09 | 3.12 |

| Force-cut setting | Value |
|---|---|
| Hindi `VadSegmentSession.max_seg_s` default | 20.0 s |
| English `EnglishVadSegmentSession.max_seg_s` default (VM server) | 15.0 s |
| Local transducer server (`live_local_server.py`) | 20.0 s (`FROST_MAX_SEG_S`), gated6 LA3 default |
| Intra engage threshold | ≥6 s continuous segment (gated6) / ≥10 s (gated10); guard 1.28 s; agreement LA2/LA3 |

## 6. Rejections

| System | WER% | CER% |
|---|---:|---:|
| Draft+verifier / dual-recognizer cascade, oracle-select MUCS×20 | 47.20 | — |
| Draft+verifier cascade, verifier alone MUCS×20 | 49.44 | — |
| Draft+verifier cascade, draft alone MUCS×20 | 53.18 | — |
| fp32 same-weights rerun (vs int8 production) | — [from agent report] | — [from agent report] |
| Denoiser front-end in live path | — [from agent report] | — [from agent report] |
| Lexicon / SCL-SAR biasing on clip1 entities | — (see §7) | — |

| Rejected item | Verdict basis |
|---|---|
| Dual-recognizer / draft+verifier cascade | max oracle gain 2.2 pts (53.18 draft → 47.20 oracle) < selector noise (`docs/FROST_COMPLETE.md` §3.4); direct dual-recognizer figure [from agent report] |
| fp32 | rejected [from agent report]; repo note: fp32-vs-int8 jargon delta was "not run" in PHASE_4 — prior-session fp32 CandA 42.50% MUCS×20 is under non-comparable matra-stripping normaliser, not usable as delta |
| Denoiser | rejected [from agent report]; repo trace: browser `noiseSuppression:false, echoCancellation:false, autoGainControl:false` (`web_ui/index.html:176`), no denoiser in live path |
| Lexicon (SCL/SAR) | inert on clip1 — correct piece paths have ~zero probability under frozen parismita-en acoustic model (§7); P8 blocked, none started (`docs/V2_RESULTS.md`) |

## 7. Lexicon inert — rescuability (clip1, parismita-en)

| System (entity) | WER% | CER% |
|---|---:|---:|
| LED (`ity`) — correct path geo-mean prob 0.0003 | — | — |
| UIs (`U eyes`) — geo-mean 0.0036 | — | — |
| 50-watt (`fifty word`) — geo-mean 0.025*, `50` absent from vocab | — | — |
| MediaTek (`media te`) — geo-mean ~0.0004 | — | — |
| Pentonic — acoustically correct, casing/view issue only | — | — |
| Loomio (`Lumo`) — geo-mean 0.070, only marginal path | — | — |

| Decoder-stack row | WER% (dev5/test5) | Clip1 entities |
|---|---:|---|
| Greedy A2 | 14.81 dev / 12.88 test | 1/6 |
| Beam α=0 | 11.11 dev / 12.88 test | 1/6 |
| Beam+LM α=0.3 | 14.81 dev | 2/6 |
| Beam+LM α=0.7 | 25.93 dev | 1/6 |
| Beam+LM α=1.0 | 62.96 dev | 1/6 |
| Greedy+WS boost5 | 14.81 dev | 3/6, FA 0 |
| Greedy+WS boost10 | 16.05 dev | 2/6, FA 2 |
| Greedy+WS boost20 | 82.72 dev | 3/6 forced, FA 58 |

## 8. Gain invariance

| Item | Measured |
|---|---|
| Constant gain under `per_feature` norm | invariant ×0.01–×2; breaks only ≈×0.001 (log floor) (`docs/FROST_COMPLETE.md:105-106`) |
| Live mic default | fixed gain 1.0, no AGC, no zero-gating (`scripts/mic_client.py:291-297,351`); earlier AGC pegged to ×30 — removed |
| Gain role | clips only; level is cancelled by frontend normalization |

## 9. Native-unified baseline (Zipformer-EN 20M, native streaming)

| System | WER% | CER% |
|---|---:|---:|
| Zipformer-EN-20M int8 native streaming, mic_laptop.wav (117.76 s, no ref) | — | — |

| Item | Measured |
|---|---|
| Wall / RTF | 12.68 s wall, RTF 0.108 |
| Partials / deep revisions | 55 partials, 1 deep revision (append-only stability, git `d203b68`) |
| Verdict | stability architectural; text worse than Frost Parakeet on clipped mic + clean video — accuracy is model+capture, not the shell |

## 10. Thread scaling

| Item | Measured |
|---|---|
| VM headline benches | 1 thread (842 MiB / 1 core VM) |
| Laptop local server default | threads 4 → 2; comment: "2 physical cores: t=2 measured best" (`experiments/live_local_server.py:33`, git `e3b58fe`) |
| Parakeet-0.6B-v2 local bench | 4 threads (`results/parakeet06b_v2_local.json`, session json) — predates t=2 default |
| Full threads×RTF scaling curve | — [from agent report] (no curve file in repo) |

## 11. Cold-start

| Item | Measured |
|---|---|
| Recognizer load, VM clean solo | ~2 s |
| Recognizer load, VM under swarm load | 16–45 s (`docs/FROST_COMPLETE.md:285`) |
| IndicConformer load_s (MUCS×20 benches) | 1.78–3.01 s across `indic_*_mucs20_t1.json` |
| Per-session `.nemo` frontend extraction if uncached | ~14 s — eliminated by process-shared `_shared_resources` cache |
| ctxwin session bug (fixed) | re-extracted 523 MB frontend per session + growing-prefix decode: RTF 1.37, died clip 15/20 → fixed-grid + shared resources RTF 0.135 |
| Web server first-POST stall | first scipy `resample_poly` stalls first audio POST by seconds → warmed at startup |
| Parakeet-0.6B-v2 Frost session wall per config (local) | 100 s vs 20.7 s offline direct (load + realtime pacing included) |

## 12. Tail-pad

| Item | Measured |
|---|---|
| Pad added at finalize, both VAD classes | 660 ms zero tail-pad before VAD flush (`frost/vad_engine.py:226-228`, `:654-656`) |
| Why | TDT/CTC need trailing silence frames to flush final tokens; comment: "measured: recovers lost tail words" |
| WER delta | — [from agent report] (no before/after WER file in repo) |
| EN tail handling | final tail commit excludes the 660 ms pad (`samples_seen − 0.66×16000`) |

## 13. Punctuation / ITN

| Item | Measured |
|---|---|
| Evidence-gate keys | NFKC + casefold + edge-punctuation stripped (`gardening.` ≡ `gardening`); punctuation flips previously stalled all commits (`docs/FROST_COMPLETE.md:84-86`) |
| WER normaliser | punctuation→space, combining marks kept (`frost/wer.py`) |
| ITN view | derived display only, committed text/ids never altered (`frost/view/itn.py`, `tests/test_itn.py` 3 tests pass-spec) |
| ITN examples | `sixty five inch → 65-inch`; `three gb → 3-GB`; `fifty watt → 50-watt`; `one hundred and twenty kg → 120-kg`; digit+unit hyphenation (`65 inch → 65-inch`) |
| ITN guard | bare `one` not converted unless followed by unit/hundred/thousand ("one brand" must not become "1 brand") |
| WER/CER effect | none by construction (view layer) — `—` |

## 14. Latency audit

| System | WER% | CER% |
|---|---:|---:|
| Parakeet-110M EN-VAD intra off, Monsoon×20 | 7.93 | — |
| Parakeet-110M gated6 LA3, Monsoon×20 | 8.22 | — |
| StreamSessionV2 F0/N0, Monsoon×20 | 11.33 | — |
| StreamSessionV2 F0/N0, long10_en | 10.00 | — |

| Item | Lag / first-token |
|---|---|
| First provisional (ghost tier, v2 + EN-VAD) | 0.64 s fed audio |
| EN-VAD intra off commit lag, Monsoon×20 | p50 0.63 s / p95 0.72 s (n=7 commits) |
| Parakeet-110M gated6 LA3 commit lag | p50 1.84 s / p95 6.48 s |
| Parakeet-110M gated0 g2.56 LA2 commit lag | p50 2.64 s / p95 3.20 s |
| Ungated intra v1 commit lag | p50 1.36 s / p95 2.00 s at WER 12.18% (rejected) |
| StreamSessionV2 long10_en lag | p50 3.20–3.52 s / p95 4.08–4.24 s; H3 borderline (p50 ≤3 s strict fail) |
| StreamSessionV2 Monsoon lag | p50 5.60 s / p95 5.81 s (mid-stream commits only; short clips commit at finalize) |
| EN-VAD session first-commit median, Monsoon×20 | 3.36 s fed |
| Parakeet-0.6B-v2 gated6 LA3 lag | p50 4.24 s |
| VAD drain fix, testing-video commit lag | 0.03–0.63 s (git `e969b30`) |
| Transport quantization after audit | capture 100 ms, pipe quanta 100 ms, local06 web block 512 samples; vm110 still 320 ms-blocked by VM reader |
| Committed-text floor (VAD route) | segment end (typical 3–8 s, worst `max_seg` + decode); provisionals mask perceptually |

## 15. Attribution ladder (wrapper vs model vs decoder)

| System | WER% | CER% |
|---|---:|---:|
| A0 v1 EN-VAD session, Monsoon×10 subset | 13.15 | — |
| A1 whole-file offline greedy, Monsoon×10 subset | 11.74 | — |
| Wrapper cost A0−A1 | +1.41 pts | — |
| A2 own logit greedy, Monsoon×20 | 12.46 | — |
| A3 beam+WS b5 (chosen), test5 | 12.88 | — |
| A5 Parakeet-110M offline / VAD session, Monsoon×20 | 8.50 / 7.93 | — |

| Gate | Verdict |
|---|---|
| G1 EN logit parity ≥99.5% token | FAIL strict (95.6%; 95.58% in P1 run, exact clips 8/20); explained-difference accepted |
| H1 decoder entity gain | narrow PASS via WS boost5 (1/6→3/6, FA=0); LM FAILED |
| H2 streaming tax ≤3% rel | FAIL (Monsoon +8% rel, long10 +144% rel) → VAD fallback production |
| H7 Hindi port within +3% rel | FAIL long-form (25.84% vs offline 9.98%) → Hindi stays VAD/ctxwin |
| Gate cost through Frost (native routes) | 0.00 pts (CandA 56.55=56.55, Henil 53.18=53.18) |
| H6 zero committed revisions | PASS by construction (emitter assert) |

---

## Fixes landed

| Fix | File(s) | Effect (traceable) |
|---|---|---|
| VAD drain: read `seg.start`/`seg.samples` before `pop()` | `frost/vad_engine.py` (both classes) | every VAD segment was silently skipped; post-fix TV commits at pauses, lag 0.03–0.63 s, WER 4.27 vs offline (git `e969b30`) |
| Trailing-12s provisional window + left-edge guard (≥ lo_d+1 s) | `frost/vad_engine.py` | bounded provisional cost; garbled window-edge word cannot freeze |
| 660 ms finalize tail-pad (both VAD classes) | `frost/vad_engine.py` | flushes final TDT/CTC tokens |
| Transport batch: `os.read` loop, 100 ms quanta, 100 ms mic blocks | `experiments/live_local_server.py`, `scripts/mic_client.py` | removes up-to-300 ms pipe hold and 320 ms capture quantization |
| Web transport: flush-per-POST + lock + SSE heartbeat + `TCP_NODELAY` + scipy warmup; JS serialized 2048-batch | `web_ui/server.py`, `web_ui/index.html` | removes first-POST stall, SSE stalls, Nagle delay |
| Threads default 4→2 on laptop (2 physical cores) | `experiments/live_local_server.py` | t=2 measured best (code comment) |
| Gated6 LA3 default + `max_seg` 20 s (local transducer) | `experiments/live_local_server.py` | 0.6B-v2 session gated6 6.23% vs off/gated10 6.80% |
| ITN A2 digit+unit hyphenation + `one`-guard | `frost/view/itn.py` | `65 inch → 65-inch`; "one brand" preserved |
| Evidence-gate punctuation-insensitive keys + alignment extension | `frost/emission.py` | punctuation flips no longer stall commits; committed prefix immutable |
| Ghost decodes excluded from fuser | `frost/stream/session_v2.py` (P3) | Monsoon v2 14.45% → 11.33% |
| ctxwin session rewrite (fixed grid + shared resources) | `frost/context_engine.py` | RTF 1.37 → 0.135, WER identical 46.44% |
| Fixed mic gain 1.0, no AGC / zero-gating | `scripts/mic_client.py` | removes ×30 AGC pegging/clipping; per-feature norm cancels level |
| Intra-commit stitch: start-time frontier filter + echo dedup | `frost/vad_engine.py` | removes `one one` / `the the` boundary duplicates |
| Logit drop-in rejected as production (kept opt-in) | `frost/engine.py` (`from_en_vad_logit`) | 9.63% vs 7.93% sherpa-text — frontend tax outweighs beam+WS |

## Open items

| Item | Status / evidence |
|---|---|
| Trailing-window comment vs code | comment says "cap at 8 s … trailing-8s saves 30–45%"; shipped code caps at 12.0 s — reconcile comment or sweep 8 vs 12 s |
| fp32 rejection figure | verdict [from agent report] only; PHASE_4 states fp32-vs-int8 jargon delta not run in repo — file a measured delta or retract to "not run" |
| Denoiser rejection figure | verdict [from agent report] only; no denoiser bench file in repo |
| Dual-recognizer rejection figure | cascade oracle data in repo (47.20%); direct dual-recognizer number [from agent report] only |
| Thread-scaling curve | only endpoint "t=2 measured best" (code comment) + 4-thread 0.6B bench; no threads×RTF/WER table in repo |
| Tail-pad WER delta | mechanism in code comments; no before/after WER file |
| Transport timings after fix | mechanism + before-values in comments; no post-fix timing table file (except VAD TV lag 0.03–0.63 s in git) |
| H5 30-min flat-state soak | NOT RUN (queued) |
| Session RSS vs H4 gate | FAIL strict: 496 MB session vs ≤450 MB gate (offline decode 343 MB passes); mitigation queued (vad_buffer 600→120 s) |
| Decoder drop-in into EN-VAD at production quality | pending kaldi-exact frontend parity; current logit path 9.63% vs 7.93% |
| EN ctxwin grid port | audited feasible (frontend equivalence exact on long_en3), not built as production pause-free path |
| Hindi VAD provisionals | EN-only so far |
| Pause-free VAD spans | hard force-cut at `max_seg_s`; ctxwin-inside-segment refinement queued, gated on bench evidence |
| Clip1 human reference | ref=null pending human correction; entity/WER claims on clip1 are annotated, not human-verified |
| Long-form evidence base | Hindi n=2 files, English Monsoon×20 + spliced longs — route rules measured-but-thin |
| VM co-tenancy | parallel swarm benches inflated decodes 10–230×; solo re-measure required for RTF claims |
| Sub-second commits at offline accuracy | NOT reached, will not be reached without training (P7 statement) |

---

## Wave-6 addendum

Sources below are wave-6 temp artifacts (`vadfix_out.txt`, `verify3_out.txt`, `tailpad_results.json`, `maxseg_grid_results.json`, `thread_bench_v2_t{1,2,4,8}.json`, `parity128_result.json`, `gain_staging_results.json`, `sim_intra.py`, `trailwin_results3.json`, `left_trunc_results.json`, `transport_audit.py`). `[agent report]` = figure/verdict reported by wave-6 agent with no verifiable artifact file.

## 16. VAD drain bugfix — verification

| System | WER% | CER% |
|---|---:|---:|
| Testing-video EN-VAD, pre-fix pop-then-read (every VAD segment skipped) | — | — |
| Testing-video EN-VAD, post-fix, first verification (`vadfix_out.txt`, vs offline ref) | 4.27 | 3.63 |
| Testing-video EN-VAD, post-fix, re-verification (`verify3_out.txt`, vs offline ref) | 3.66 | 2.26 |

| Item | Measured |
|---|---|
| Commits during push, first verification | 3 commits; lags after word end 0.63 s / 0.03 s / 0.07 s |
| Commits, re-verification | 2 push commits, 13 provisionals; lags 0.63 s / 0.15 s |
| Root cause (unchanged) | sherpa clears `seg.samples` on `pop()`; fix reads `seg.start`/`seg.samples` before `pop()` in both `VadSegmentSession` and `EnglishVadSegmentSession` |

## 17. RMS-gated tail-pad

| Pad at finalize (testing-video cut probes, `tailpad_results.json`) | Prefix WER% | Tail recovered |
|---|---:|---|
| ~10 s cut, pad 0 ms | 0.00 | last1/last3/last5 all recovered |
| ~10 s cut, pad 300 ms | 6.90 | recovered, but spurious split (`T V`) introduced |
| ~10 s cut, pad 660 ms (shipped) | 0.00 | recovered |
| ~20 s cut, pad 0 ms | 2.90 | last word `not` lost |
| ~20 s cut, pad 300 ms | 2.90 | last word still lost |
| ~20 s cut, pad 660 ms (shipped) | 0.00 | recovered |

| Item | Measured |
|---|---|
| Shipped rule | unconditional 660 ms zero tail-pad at finalize, both VAD classes (§12) |
| RMS-gating proposal (pad only if tail RMS below threshold, skip on live/speech tail) | mechanism plausible from `intra_rms.py` 100 ms RMS profiling script; threshold + WER delta — [agent report] (no gated-vs-ungated WER file) |
| Risk if ungated | pad on a speech tail can shift the final decode window; 300 ms probe inserted an error at the 10 s cut |

## 18. Trailing window + contiguity

| Item | Measured |
|---|---|
| Shipped provisional span cap | 12.0 s (`samples_seen − 12×16000`); code comment claims 8 s / saves 30–45% — mismatch carried in Open items |
| Left-truncation probe (`left_trunc_results.json`, frontier 8 s → end 18 s) | whole-span text equals ref normaliser-exact (`whole_text_eq_ref_norm: true`) |
| Left-edge guard | truncated-window commits require word start ≥ `lo_d + 1 s`; garbled left-edge word cannot freeze |
| Contiguity backstop | segment-final whole-tail decode; probe word grids at t=10/15/20/30/40 s (`trailwin_results3.json`) show ref words straddling the 8 s left edge at every probe |
| Trail-window WER delta (8 s vs 12 s vs whole-span) | — [agent report] (probe files carry word grids, no WER table) |

## 19. Transport timings (`os.read` measured)

| Item | Before | After (landed) |
|---|---|---|
| Windows pipe read | `BufferedReader.read(n)` held 100 ms pieces up to 300 ms | `os.read` unbuffered loop, ≤100 ms (3200 B) quanta |
| Mic capture block | 320 ms blocks | 100 ms blocks (1600 samples) |
| Subprocess audit (`transport_audit.py`: buffered / osread / read1 / accum100 arms) | milestone latencies unusable — child/parent calibration offset −109.8 ms, negative latencies (−1783 ms) in `subproc_buf100.out.txt` | audit harness exists; clean re-measure with fixed calibration still owed — [agent report] for any post-fix ms figure |

| Item | Measured |
|---|---|
| Post-fix pipe latency, clean numbers | — [agent report] (only calibration-broken audit output on disk; mechanism values are §3) |

## 20. Thread scaling — clean numbers

Offline whole-file decode, Parakeet-0.6B-v2 int8 (`thread_bench_v2_t{1,2,4,8}.json`, 4-core laptop, sherpa 2.0.4 / ORT 1.28.2). Text identical at every thread count (single text hash per clip) → WER/CER thread-invariant here.

| Threads | Short clip (6.0 s) RTF median | Long clip (43.375 s) RTF median | Load s |
|---:|---:|---:|---:|
| 1 | 0.58 | 1.09 | 33.2 |
| 2 | 0.79 | 4.17 † | 25.0 |
| 4 | 0.51 | 0.77 | 26.2 |
| 8 | 0.72 | 0.57 | 18.7 |

† t=2 long-clip runs (182 s / 180 s walls) are co-tenancy outliers, inconsistent with its own short-clip median and with t=1/t=4 — discard for scaling; solo re-measure owed.

| Item | Measured |
|---|---|
| Scaling verdict | no monotone gain past 4 threads on 4 physical cores; t=8 short-clip RTF regresses vs t=4 |
| Shipped laptop default | threads 4 → 2 (`live_local_server.py`, "t=2 measured best") — that verdict is *session-mode* (realtime-paced), not this offline bench; do not conflate |

## 21. Force-cut grid — post-fix status

Testing-video 43.37 s, Parakeet-0.6B-v2 int8 (`maxseg_grid_results.json`; WER/CER vs offline ref text). Post-drain-fix: VAD commits land during push at every `max_seg_s`.

| System | WER% | CER% |
|---|---:|---:|
| TV, `max_seg_s`=8, intra off | 6.10 | 4.14 |
| TV, `max_seg_s`=8, gated10 LA3 | 6.10 | 4.14 |
| TV, `max_seg_s`=10, intra off | 5.49 | 4.01 |
| TV, `max_seg_s`=10, gated10 LA3 | 5.49 | 4.01 |
| TV, `max_seg_s`=15, intra off | 3.66 | 3.13 |
| TV, `max_seg_s`=15, gated10 LA3 | 3.66 | 3.13 |
| TV, `max_seg_s`=20, intra off | 1.83 | 1.75 |
| TV, `max_seg_s`=20, gated10 LA3 | 1.83 | 1.75 |
| mic_laptop 117.76 s, `max_seg_s`=10, gated10 LA3 | 18.52 | 10.55 |
| mic_laptop 117.76 s, `max_seg_s`=15, gated10 LA3 | 17.90 | 11.31 |

| Item | Measured |
|---|---|
| Intra effect on TV grid | none — gated10 LA3 text/WER identical to intra off at every `max_seg_s` (VAD/force-cut commits pre-empt intra); intra only adds wall time (TV 15 s: 106 s off vs 181 s gated10) |
| Push-commit lag on TV grid | p50 0.0–0.16 s across cells |
| Longer `max_seg_s` helps TV | monotonic WER fall 8 s → 20 s; force-cut boundary errors dominate at short caps |

## 22. Encoder share of provisional decode — 95%

| Item | Measured share / effect |
|---|---|
| Encoder share of provisional cost | ~95%, grows with span (code comment, `frost/vad_engine.py:347-349`) |
| Implication | provisional-cost work = encoder re-runs over the span; trailing-window cap (§18) and step cadence (§24) are the only levers short of encoder caching |
| Independent profile file | — [agent report] (`frontend_share_bench.py` / `bench_parakeet_enc.py` harnesses exist; no share table on disk) |

## 23. Frontend parity 128 — verdict

feat128 frontend variants vs sherpa ref tokens, testing-video segment (`parity128_result.json`, ref 109 tokens).

| Variant | Token match |
|---|---:|
| `f8000_pop` / `f8000_sample` (128-bin, main) | 96.77% |
| `f7600_pop` | 97.25% |
| `f7600_sample` | 96.77% |
| `f8000_pop_nopreemph` | 96.77% |
| `f8000_none` (no norm) | 0.00% |

| Item | Measured |
|---|---|
| First divergence | token 22 in every live variant: ref `:` vs hyp `.` + casing (`The`) — punctuation-only at first diff |
| Other diffs | `50-watt` hyphen token merge (`-w`/`at` vs hyp ` w`/`at` region) |
| Verdict | 128-bin torch frontend ≈ sherpa-exact modulo punctuation (§4 grid: ~98% weighted); frontend exonerated as the logit-tax source — integration already dropped (git `16cb11c`) |

## 24. Gain 0.5

mic_laptop, Parakeet decode vs pseudo-ref (`gain_staging_results.json`; pseudo-ref is a prior decode, not ground truth).

| System (gain staging) | WER% | CER% |
|---|---:|---:|
| gain 0.25 | 3.09 | 1.78 |
| gain 0.5 | 1.85 | 0.51 |

| Item | Gain 0.25 | Gain 0.5 |
|---|---:|---:|
| Word edits vs pseudo-ref (162 ref words) | 5 | 3 |
| Peak / RMS | −12.04 / −22.52 dBFS | −6.02 / −16.50 dBFS |
| Clip ≥0.999 | 0.0% | 0.0% |
| Decode s | 140.1 | 132.1 |

| Item | Measured |
|---|---|
| Verdict | gain 0.5 closer to pseudo-ref than 0.25, zero clipping either way; consistent with §8 (per-feature norm cancels level; gain only guards the log floor / clipping) — not evidence for a shipped gain change |

## 25. Intra step simulation (fixed 1.6 s / LA2)

Offline timing simulation, no decodes (`sim_intra.py`): mirrors `_maybe_provisional_intra` — gate ≥6/10 s, trailing-12 s window, left-edge guard `lo_d+1 s`, guard 1.28 s, agreement vs last LA−1 snapshots, `dt(span)=0.2+0.10·span`, dense pause-free 0.4 s/word grid, perfect stability.

| Item | Measured |
|---|---|
| Agreement cadence (code-path fact) | LA2 commits every 1 decode after the first; LA3 every 2; first commit needs LA snapshots total |
| Fixed 1.6 s step vs adaptive `max(0.75, 1.5·dt)` cap 4 s | fixed-1.6/LA2 duty cycle, first-commit emit lag, steady word lag — [agent report] (sim harness on disk, output numbers not) |
| Trap case modelled | truncated window with agreement >0 but zero committable words (`trap_seen`) — guard prevents freezing the garbled left-edge word |
| Simulation limits | perfect token stability assumed (no CPT jitter/echo); solo-fit `dt` — simulated lags are lower bounds, not bench results |

## 26. Endpoint sweep — native only

Native sherpa streaming endpoints (no Frost shell) vs Frost VAD route, Monsoon×20 unless stated (§1.1, §9).

| System | WER% | CER% |
|---|---:|---:|
| NeMo FastConformer transducer-480 int8, native streaming | 17.85 | — |
| Zipformer-EN69 transducer, native streaming | 34.56 | — |
| Zipformer-small CTC25, native streaming | 35.69 | — |
| Zipformer-EN-20M int8, native streaming (mic_laptop, no ref) | — | — |
| Frost EN-VAD session, Parakeet-110M (shell route, for contrast) | 7.93 | — |

| Item | Measured |
|---|---|
| Zipformer-EN-20M stability | 12.68 s wall / RTF 0.108 on 117.76 s mic; 55 partials, 1 deep revision — append-only stability is architectural (§9) |
| Sweep verdict | no native endpoint beats the Frost VAD shell on accuracy; native route wins only on partial stability/latency shape — full sweep table/re-ranking — [agent report] (endpoint figures above are repo-backed; sweep narrative is not) |

## 27. Q4 catalog verdict

| System | WER% | CER% |
|---|---:|---:|
| Q4 catalog candidate(s) | — [agent report] | — [agent report] |

| Item | Verdict |
|---|---|
| Q4 catalog | verdict — [agent report] only; no Q4/catalog artifact file in repo or temp (grep finds only the LibriSpeech "catalogue" transcript word). Treat as unverified until a results file lands. |
