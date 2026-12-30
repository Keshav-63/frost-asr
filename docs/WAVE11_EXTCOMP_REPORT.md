# Wave-11 Extra-Components Research — usable external components / cross-model integration for Frost

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19 (session 12:20–13:40) · **Scope:** temp-only, **no repo edits**. All artifacts under `%LOCALAPPDATA%\Temp\opencode\wave11_extcomp\` (this REPORT.md, `components_table.json`, `report.json`, `turn_endpoint_replay.json`, `eou_vad_analysis.json`, `crossmodel_analysis.json`, `final_pass_router_sweep.json`, `local_agreement_analysis.json`, `smartturn_probe.json`, `mv_eval_summary.json`, `vad_timing.json`, `vad_segment_stats.json`, scripts + unit tests).

**Host / method:** Intel i3-1115G4 (2C/4T), 8 GB RAM, Windows 11, onnxruntime 1.22.0, sherpa-onnx 2.0.4, Python 3.11. Shared host: other wave-11 agents kept `heavy_eval.lock` busy for the whole session (heartbeat updated continuously), so **no U24 / EOU-194MB model was re-run here**; all new measurements use small models (≤ 150 MB: Moonshine runtime tiny/small, Silero 2.2 MB, TEN VAD 0.32 MB, Smart-Turn 8.7 MB) or **re-use of stored wave-9/10 per-clip traces** (EOU tokens, U24 stream/whole hypotheses, p110/Kroko/EOU transcripts, p110 tail drafts). Timings are from a contended 2-core host → treat as ±20–40 %; WER/CER = `frost.wer` (NFKC, lowercase, punctuation stripped, marks kept, no number normalization; same convention as wave-9/10).

**Data:** same eval sets as wave-9/10 — LibriSpeech stride subset 60 test-clean + 30 test-other (626.8 s), TV `testing_video_english_16k.wav` (43.4 s), Monsoon first 6 (36.8 s) / first 20 (134.3 s), 6-clip provisional set (75.8 s: libri-clean 0/873/1746, other 0/1469, TV). Eval audio cache was rebuilt from the local Libri parquet + monsoon wavs (51.5 MB) and deleted after use.

---

## 0. Bottom line

**Nothing changes the committed path: Frost U24 stays the committed engine, and no external component beats it or safely replaces any committed token.** What wave-11 adds is three **auxiliary** integrations (turn-taking/display, final-pass scheduling, display stabilization) plus one **rejected** 2026 model family (Moonshine Streaming) and one watch item (Smart-Turn):

| # | Integration (category) | Measured impact | Feasibility / status |
|---|---|---|---|
| **1** | **EOU + VAD turn-end state machine** (`turn_endpoint.py`): Parakeet-Realtime-EOU-120M signal + VAD guard at EOU time + 0.16 s confirmation hold + VAD backstop. **Auxiliary turn-taking/display only.** | Replay on 111 wave-10 clips (831 s): EOU-only missed endpoints on 6 clips (all Monsoon cut fragments) and cut 2/3 mid-pause EOUs; with guard+confirm **2/3 mid-EOUs rejected** (incl. `libri-clean:774`, the only one with a 2-word omission) and only 1/111 early cut; adding **TEN VAD** backstop 0.8 s → **0/111 clips without endpoint**, latency after clip end **p50 0.485 / p90 0.655 / p95 0.685 / max 0.818 s** (68 EOU-confirmed + 49 VAD-backstop), early cuts 6/111 (libri-clean 0/60, TV 0/1). All 10 unit tests pass. | Ready to integrate as optional module (pure Python state machine + EOU session + VAD). Needs a paced co-loaded U24+EOU run. |
| **2** | **p110-disagreement final-pass router** (`final_pass_router.py`): run local parakeet-110M whole-file (CC-BY-4.0, 125.6 MB, RTF 0.033–0.045) and only invoke the existing whole-file Parakeet-TDT refine where normalized word disagreement > τ. **Auxiliary scheduler for existing refine (does not edit committed text; only decides where refine runs).** | Libri90 (90 utts, stored hyps): U24 stream **2.803 %** → always refine **2.460 %** (7 utts help, 2 hurt). Disagreement vs U24 stream predicts "refine helps": **AUC 0.898** (duration 0.811). τ=0.05 → refine **26/90 (29 %)** → **2.460 %** (equals always-refine at 29 % refine compute); τ 0.03–0.08 all 2.460 % (38–22 % refine); top-25 % → 2.403 % (sample-lucky: includes 7/7 helps, 1/2 hurts). TV: rate **0.182 ≫ τ** → refine selected (TV stream 3.66 → whole 1.22, helps). | Offline-validated on stored Libri90 + TV; **must be re-validated on Libri180/OASR and wired per segment for long files** before enabling. |
| **3** | **LocalAgreement-2 holdback for fast dim drafts** (`local_agreement_analysis.py`): only if the optional no-download parakeet110 tail drafter runs at 0.64 s refresh. **Display-only.** | Stored p110 tail drafts (6 clips): at 0.64 s cadence raw drafts retract **174–183 words per 1000 word-showings**; LA-2 commits 368–370 stable words with only **6–10 later contradictions (1.6–2.7 %)**. At 1.28 s cadence raw churn is already only 8–27/1000 → no benefit. | Optional; trivial client-side logic. |
| **4** | **Smart-Turn v3.2 CPU ONNX** (8.68 MB, BSD-2): semantic turn-completion classifier on VAD pauses. **Auxiliary turn-taking.** | Feasibility probe (17 windows, own Whisper-mel frontend): **55–76 ms/call**; plausible probabilities (TV end 0.960; Libri ends 0.989/0.949/0.855/0.214; 774 pause 0.980; random mid-points 0.006–0.982). **Not** a full evaluation; official-feature parity not verified. | WATCH / P1: cheap and licensed permissively, but must be validated with official `WhisperFeatureExtractor` + labeled pause data before shipping. |
| **5** | **Moonshine Streaming tiny / small / medium (official `moonshine-voice` 0.1.6 runtime, MIT)** — tested, **REJECT**. | **Tiny** (45.4 MB): Libri90 **6.22/16.15** (combined 9.67), sixclips 21.53 (Libri5 14.54, TV 26.22), Monsoon20 20.68; RTF 0.281 Libri90, **TV 1.145** because per-pass time grows with clip length (mean 561 ms, p95 1982, max 4478 ms — O(T²) tensor growth in the official runtime). **Small** (142.8 MB): sixclips 11.68 (Libri5 5.46, TV 15.85), **RTF 1.43–1.52**, pass max 7.6 s. Medium 264.9 MB not run (same runtime; expected slower). | Rejected for live dim/quick mode: worse WER than EOU/Kroko on TV/Monsoon and CPU-slower than real time for small; p110 offline (RTF 0.04) dominates small as quick mode. Models deleted. |

**Categories explicitly stated:** everything feasible in wave-11 is **auxiliary / display / turn-taking / scheduler for the existing refine**. No component demonstrated a safe improvement to committed U24 text; the cross-model ensemble also fails (medoid/ROVER-style selection among U24-stream, U24-whole, Kroko, p110, EOU gives 2.63–2.92 % on Libri90 vs U24 whole 2.46 %; 5-candidate oracle 1.60 % is only an upper bound, not reachable without references).

---

## 1. What was newly tested in wave-11

### 1.1 Moonshine Streaming (Nov 2026 family; official runtime; MIT)

Sources: PyPI `moonshine-voice==0.1.6` (win_amd64 wheel 16.6 MB, bundles `moonshine.dll` + `onnxruntime.dll`; deps numpy/sounddevice/requests/tqdm/filelock/platformdirs/google-crc32c) installs to a temp `--target` dir; official models from `download.moonshine.ai/model/{tiny,small}-streaming-en/quantized_26_11_02` (tiny 45.4 MB = encoder.ort 7.68 + decoder_kv.ort 32.75 + adapter 1.32 + cross_kv 1.29 + frontend 2.12 + tokenizer 0.25; small 142.8 MB; medium 264.9 MB). Also checked: `anira-project/moonshine-streaming` mirrors official `.ort` graphs + offers fixed-size fp32 ONNX (tiny 177 MB, small 562 MB) to avoid tensor growth; `Workmind/moonshine-streaming-small-ONNX` q8 batch 166 MB; `Mazino0` int8 split 341 MB — none needed once the official runtime measured slow/O(T²).

**Method (`smoke_mv.py`):** deterministic stream, 100 ms audio feeds, explicit `update_transcription()` every 0.5 s (manual refresh; `update_interval=100` to disable auto), 1.0 s zero tail, 2 threads (runtime default), greedy; per-pass wall ms recorded, final text = `stop()` output (stop never changed the last-pass text on any clip).

| Model | Set | n | dur s | WER % | CER % | proc RTF | pass ms mean / p50 / p95 / max | first text feed p50 | RSS load → peak (MB) |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Moonshine tiny | Libri clean 60 | 60 | 417.7 | **6.22** | 2.42 | 0.227 | 101 / 86 / 231 / 760 | 1.0 s | 169 → 309 |
| Moonshine tiny | Libri other 30 | 30 | 209.1 | **16.15** | 8.36 | 0.388 | 174 / 122 / 535 / 1642 | 1.0 s | 169 → 309 |
| Moonshine tiny | Libri90 (stride) | 90 | 626.8 | **9.67** | 4.42 | 0.281 | 125 / 95 / 346 / 1642 | 1.0 s | 169 → 309 |
| Moonshine tiny | sixclips | 6 | 75.8 | **21.53** | 11.58 | 0.870 | 396 / 194 / 1508 / 4478 | 1.0 s | 169 → 309 |
| Moonshine tiny | TV | 1 | 43.4 | **26.22** | 15.54 | **1.145** | 561 / 279 / 1982 / 4478 | 0.5 s | 169 → 309 |
| Moonshine tiny | Monsoon20 / 6 | 20 / 6 | 134.3 / 36.8 | **20.68 / 28.72** | 11.79 / 18.86 | 0.395 / 0.484 | 175 / 131 / 469 / 1073 | 0.5 s | 169 → 309 |
| Moonshine small | sixclips | 6 | 75.8 | **11.68** | 6.92 | **1.430** | 671 / 535 / 1606 / 7615 | 1.0 s | 286 → 429 |
| Moonshine small | Libri5 / TV | 5 / 1 | 32.4 / 43.4 | 5.46 / **15.85** | 3.30 / 9.52 | 1.516 / 1.366 | Libri5 mean 670, p50 475, p95 1689, max 7615; TV mean 672, p50 570, p95 1532, max 1875 | 1.0 s | 286 → 429 |

(WER/CER/corpus groups recomputed in `fix_mv.py`; `mv_eval_summary.json` holds the exact groups.) The evaluated stride subset is harder than full LibriSpeech (wave-10 EOU: our 3.86/9.39 vs card 3.61/7.79), but the gap here is large and the TV/Monsoon numbers are domain-valid.

**Interpretation**
- Accuracy is below the already-tested external streamers on our domains: tiny TV 26.22 / Monsoon20 20.68 vs EOU 20.73 / 12.46 and Kroko 12.80 / 10.48; small sixclips 11.68 (TV 15.85, Libri5 5.46) vs Kroko 9.85 and EOU 14.23; small is only better than EOU on Libri (5.46 vs 4.54? no — EOU Libri5 4.54 is better; small better on TV 15.85 vs 20.73, still worse than Kroko 12.80).
- Speed is fatal on this laptop: small needs RTF 1.43–1.52 at 0.5 s refresh (671 ms mean per pass > 500 ms cadence; 7.6 s worst pass), i.e. it cannot keep up even solo; tiny starts at ~0.15–0.25 RTF on clean windows (smoke 62 ms/pass on first clips) but its per-pass cost grows with clip length (official runtime grows tensors every call: TV pass max 4.48 s → TV RTF 1.15). The fixed-size anira ONNX graphs would remove the growth, but tiny's accuracy is already uncompetitive and small's fixed graphs are fp32 562 MB (too big for budget and likely still ~0.5 RTF at best).
- Output is nicely cased/punctuated (MIT); that is its only advantage over EOU/Kroko and does not compensate.
- Medium (264.9 MB, card OASR avg 6.65, LS 2.08/5.00) was not run: same runtime, expected slower than small; only worth revisiting on GPU/NPU or with fixed-size exports.

**Verdict:** REJECT for dim/final; keep `mv_eval_summary.json` as evidence. Optional technique note: the official runtime's adaptive update floor (`needed = min(max(interval, last_pass), 10*interval)`) is a sound idea for falling behind gracefully, but on a 2-core CPU the answer is "don't run a seq2seq decoder refresh at 2 Hz".

### 1.2 Parakeet-EOU + VAD: guard, confirmation hold, and VAD backstop

Re-used wave-10 traces (`wave10_realtime/bench_imb_t1.json`, 116 clips: per-chunk tokens, EOU token_times, ready_audio, reset) and ran **Silero VAD v5** (local `models-native/silero_vad_v5.onnx`, ONNX input[1,512], state[2,1,128], sr; 32 ms hop) and **TEN VAD** (`ten-vad.onnx` 0.32 MB, hop 256 = 16 ms via PyPI `ten-vad` 1.0.6.10 DLL; also available in sherpa-onnx) on the same clips **with 2 s zero padding** after clip end (so trailing silence is real, like live audio). `vad_probs.pkl` (uint8 probs, 0.2 MB) + `vad_run.py`.

**VAD cost / footprint** (`vad_timing.json`, unoptimized per-frame Python loops; 831 s audio + 2 s padding per clip): Silero RTF **0.012**, TEN RTF **0.023**, RAM +~6 MB; model files 2.21 MB / 0.315 MB. Licences: Silero **MIT** (already local and used by `frost/vad_engine.py`); TEN **Apache-2.0 + additional conditions** (may not deploy in a way competing with Agora offerings / enabling third parties to develop apps → legal review needed for an open-source app).

**VAD behaviour difference on TV** (important): Silero labels **TV 4.38–6.66 s as silence (2.27 s gap; 5 speech segments, TV silence fraction 22.2 %)**; TEN labels **no ≥0.25 s silence in TV (1 segment 0–43.2 s, 2.4 % silence)**. Speech/silence fractions & segment counts (`vad_segment_stats.json`):

| Set | Silero silence frac / segs per clip / seg dur med | TEN silence frac / segs per clip / seg dur med |
|---|---|---|
| libri-clean (60) | 0.203 / 1.98 / 2.30 s | 0.152 / 1.80 / 2.75 s |
| libri-other (30) | 0.247 / 2.27 / 1.85 s | 0.202 / 2.10 / 1.76 s |
| tv (1) | 0.222 / 5.0 / 4.19 s | 0.024 / 1.0 / 43.22 s |
| monsoon20 (20) | 0.221 / 2.15 / 1.95 s | 0.180 / 2.15 / 2.16 s |

**EOU events** (wave-10 rows with VAD): **108 EOU tokens** across 111 matched clips (105 rows with ≥1 EOU) → 105 trailing/near-end (within 0.5 s of clip end or after) and **3 true mid-utterance EOUs**: `libri-clean:774` (pause at 1.92 s, 0.48 s VAD silence at EOU ready; the only one with a text omission — missing "it's"), `libri-clean:1591` (0.72 s, VAD prob 0.98 → speech ongoing), `monsoon20:18` (1.12 s after "yes sure", 1.06 s pause before the next question; transcript still exact).

**Guard test** (`eou_vad_analysis.json`, zero-padded tails): requiring trailing VAD silence ≥ 0.16 s at EOU ready time (or mean prob over last 0.32 s < 0.5) passes **105/105 trailing/near-end EOUs** and rejects `1591` (speech active). It cannot reject `774` or `monsoon20:18` because those are real pauses.

**Confirmation hold** (new, in `turn_endpoint.py`): after EOU passes the guard, wait `confirm_s` = 0.16 s of *continued* VAD silence; speech resuming inside the hold cancels the EOU. In `774` speech resumes at ~2.10 s, 0.02 s after EOU ready (ready 2.08 s) → **cancelled** (both VADs). `monsoon20:18` speech resumes only at 2.34 s → still ends (semantically a plausible turn end). Trailing EOUs all stay silent → accepted at +0.16 s.

**VAD-only endpointing** (fires when a silence run reaches G; pre-end fires = silence spans ending before clip end − 0.5 s):

| G (s) | Silero pre-end fire clips /116 (clean/other/TV/Monsoon) | Silero lat p50 / p95 | TEN pre-end fire clips /116 (clean/other/TV/Monsoon) | TEN lat p50 / p95 |
|---:|---|---|---|---|
| 0.5 | 65 (32/20/1/12) | 0.205 / 0.492 | 33 (17/10/0/6) | 0.209 / 0.525 |
| 0.6 | 42 (20/12/1/9) | 0.305 / 0.592 | 16 (7/4/0/5) | 0.309 / 0.625 |
| **0.8** | **15 (4/4/1/6)** | 0.505 / 0.792 | **6 (0/3/0/3)** | 0.509 / 0.825 |
| 1.0 | 5 (0/1/1/3) | 0.705 / 0.992 | 3 (0/1/0/2) | 0.709 / 1.025 |
| 1.2 | 4 (0/1/1/2) | 0.905 / 1.192 | 2 (0/1/0/1) | 0.909 / 1.225 |

**State-machine replay** (`turn_endpoint.py`, 111/116 wave-10 rows matched to saved VAD probs: all Libri90 + TV + Monsoon20; 3 unique sixclips extras were keyed differently in wave-10 and not replayed):

| VAD | Policy | clips | early cuts (< clip end − 0.5 s) | clips w/o endpoint | endpoint lat after clip end p50 / p90 / p95 / max | rejected EOUs |
|---|---|---:|---:|---:|---|---|
| – | EOU only (wave-10) | 111 | 2 (774, monsoon18) | 6 | 0.445 / 0.78 / 1.085 / 9.0 s | – |
| both | EOU guard only (0.16 s silence) | 111 | 2 | 6 | 0.445 / 0.78 / 1.085 / 9.0 | 1591 |
| both | EOU guard + confirm 0.16 s | 111 | **1** (monsoon18) | 6 | 0.605 / 0.94 / 1.245 / 9.0 | **1591, 774** |
| **TEN** | **full: guard + confirm + backstop 0.8 s** | 111 | **6** (1 EOU + 5 VAD) | **0** | **0.485 / 0.655 / 0.685 / 0.818** | 1591, 774 |
| Silero | full: guard + confirm + backstop 0.8 s | 111 | 15 (incl. TV) | 0 | 0.479 / 0.655 / 0.695 / 0.810 | 1591, 774 |

Per-set for the recommended TEN full policy: libri-clean early **0/60**, no-end 0, lat p50/p95 0.505/0.695; libri-other 3/30 early, 0.490/0.670; TV 0/1 early, 0.465; monsoon20 3/20 early (incl. the monsoon18 EOU pause), 0.442/0.590. Turn ends: 68 EOU-confirmed + 49 VAD-backstop (TEN backstop covers the 6 no-EOU Monsoon clips and low-latency silence ends; EOU covers fast cleanup where it fires).

**Verdict:** integrate `TurnEndpointTracker` with EOU as primary + **TEN VAD** backstop 0.8 s (best precision, TV-safe; clear Agora-license question) or **Silero** as MIT-safe guard (+ backstop only with longer G/tuning). **Never truncate audio** on EOU/backstop; use the event to finalize/refine segments. Full integration contract in `turn_endpoint.py` docstring. All 10 synthetic/saved-trace unit tests pass (`test_turn_endpoint.py`).

### 1.3 Cross-model analysis (stored hypotheses, no ORT): ensemble, error prediction, final-pass routing

Data: Libri90 with U24 streaming + whole-refine hypotheses (`results/wave9_acc_b3_refine_libri90.json`), Kroko (`wave9_trained/bench_native.json`), parakeet110 whole (`wave9_trained/bench_p110_whole.json`), Parakeet-EOU (`wave10_realtime/bench_imb_t1.json`). 90/90 clips matched. Script `crossmodel_analysis.py`, `router_details.py`; outputs `crossmodel_analysis.json`, `final_pass_router_sweep.json`.

Base: U24 stream **2.803 %** (49 edits / 1748 words; 27 utts with ≥1 error); whole refine **2.460 %** (43 edits; 7 utts improve, 2 worsen).

**Does external disagreement / external WER predict U24 errors and refine benefit?**

| Signal | AUC U24 wrong | AUC U24 ≥2 edits | **AUC refine helps** | Spearman w/ U24 edit count |
|---|---:|---:|---:|---:|
| p110 vs U24 disagreement | 0.742 | 0.816 | **0.898** | 0.462 |
| p110 own WER | **0.838** | 0.745 | 0.684 | **0.568** |
| EOU vs U24 disagreement | 0.684 | 0.796 | 0.835 | 0.358 |
| EOU own WER | 0.792 | 0.796 | 0.762 | 0.498 |
| Kroko vs U24 disagreement | 0.711 | 0.627 | 0.709 | 0.340 |
| Kroko own WER | 0.788 | 0.772 | 0.772 | 0.481 |
| duration (baseline gate) | 0.695 | 0.735 | 0.811 | 0.324 |

p110 disagreement is the best predictor of *where refine helps* (0.898). All 7 refine-help clips and both hurt clips have p110 disagreement > 0.06.

**Router gate** (apply whole refine if disagreement > τ; unresolved = keep U24 stream):

| τ (p110 disagreement) | refined | Libri90 WER % | helps caught | hurts included | note |
|---:|---:|---:|---|---|---|
| never | 0/90 | 2.803 | – | – | stream baseline |
| 0.03 | 34 (38 %) | 2.460 | 7/7 | 2/2 | = always-refine |
| **0.05** | **26 (29 %)** | **2.460** | **7/7** | **2/2** | **recommended default** |
| 0.06 | 23 (26 %) | 2.460 | 7/7 | 2/2 | = always-refine |
| 0.08 | 20 (22 %) | 2.460 | 6/7 | 1/2 | = always-refine |
| 0.10 | 13 (14 %) | 2.689 | 3/7 | 1/2 | too aggressive |
| top-25 % (22 utts) | 22 (24 %) | 2.403 | 7/7 | 1/2 | below always-refine (sample-lucky: excludes hurt clip 1455) |
| always refine | 90/100 % | 2.460 | 7/7 | 2/2 | existing "Always" mode |

Alternative gates: Kroko disagreement τ>0.02 → 49/90 → 2.460 %; EOU disagreement τ>0.05 → 30/90 → 2.460 %; p110 own-WER never beats 2.574 %. TV check: U24 stream 3.66 % vs whole 1.22 %; p110 TV 16.46 % → rate **0.1824** → refine selected (uncertainty 0.73). Cost of the router: p110 whole-file at stop, RTF 0.033–0.045 (TV 43.4 s → 1.9 s wall), RSS 183 MB (lazy, sequential with U24), CC-BY-4.0, already local.

**Consensus / ensemble (medoid = candidate minimizing normalized distance to other candidates):**

| Pool | Medoid WER % | Picks | Oracle (upper bound) WER % |
|---|---:|---|---:|
| u24 stream + u24 whole | 2.803 | u24s 90 | 2.346 |
| u24s + u24w + Kroko + p110 + EOU | 2.632 | u24s 78, Kroko 5, u24w 3, p110 2, EOU 2 | 1.602 |
| u24s + Kroko + p110 + EOU | 2.689 | u24s 77, Kroko 8, EOU 3, p110 2 | 1.831 |
| u24s + p110 | 2.918 | u24s 89, p110 1 | 2.288 |
| u24s + Kroko | 4.291 | u24s 75, Kroko 15 | 2.460 |
| u24s + EOU | 3.432 | u24s 85, EOU 5 | 2.174 |

No ensemble beats U24 stream (2.803) except the router-gated refine; external models alone are much worse (Kroko 6.64, p110 4.41, EOU 5.78). External models are exact when U24 is wrong on only 2/27 utts. **Verdict: no ROVER/medoid; use p110 only as an uncertainty router/confidence hint.**

### 1.4 LocalAgreement-2 on revises-each-refresh draft streams

`local_agreement_analysis.py` on stored parakeet110 tail drafts (`wave9_trained/sim_p110_draft_v2.json`, 6 clips, drafts grouped by unchanged `boundary_time`):

| Config | raw word-showings | raw retracted words (per 1000) | LA-2 stable words | LA-2 later contradictions |
|---|---:|---:|---:|---:|
| cad 0.64 s, ctx 0.48 | 1163 | 213 (**183.1**) | 368 | **10 (2.7 %)** |
| cad 0.64 s, ctx 0.16 | 1139 | 198 (**173.8**) | 370 | **6 (1.6 %)** |
| cad 1.28 s, ctx 0.8 | 594 | 16 (26.9) | 502 | 0 |
| cad 1.28 s, ctx 0.48 | 604 | 5 (8.3) | 522 | 0 |

Takeaway: at fast refresh the dim tail visibly rewrites ~18 % of word-showings; committing `LCP(prev_draft, cur_draft)` as the stable dim prefix and rendering the remainder as lighter ghost cuts contradictions to 1.6–2.7 % at zero ASR cost. At the recommended 1.28 s cadence raw churn is already negligible, so LA-2 is optional. (Applying the same prefix-index heuristic to Moonshine snapshots was unstable because whole-snapshot seq2seq revisions shift word positions; not recommended there.)

### 1.5 Smart-Turn v3.2 probe (semantic turn completion)

`pipecat-ai/smart-turn-v3` → `smart-turn-v3.2-cpu.onnx` **8.68 MB**, 8 M params (Whisper-tiny encoder + attention-pool head), **BSD-2-Clause**; ONNX I/O `input_features [B,80,800]` → `logits [B,1]` (values already in 0..1 in this CPU export). Input = Whisper log-mel of the last 8 s of 16 kHz audio, zero-padded at front. Implemented the Whisper 80-mel frontend in numpy (librosa.filters blocked by numba/numpy-2.4 mismatch) and probed 17 windows (`smartturn_probe.json`):

- Latency **55–76 ms per call** (2 threads, contended) for an 8 s window.
- Clip ends: libri-clean:0 **0.989**, libri-clean:43 **0.214** (reference is comma-ending → correctly "incomplete"), libri-other:0 0.949, libri-other:1469 0.855, TV 0.960, monsoon20:0 0.765, monsoon20:9 ("thank you bye" fragment) 0.007.
- EOU pause points: `libri-clean:774 @2.08 s` **0.980** (it sees a sentence boundary — agrees with EOU; would *not* prevent the 774 split), `libri-clean:1591 @0.8 s` 0.597, `monsoon20:18 @1.28 s` 0.878 (turn-end plausible).
- Random 50 % mid-clip points: 0.490, 0.588, 0.982, 0.008, 0.015, 0.006.

**Verdict:** promising, tiny, cheap, permissively licensed semantic pause filter for voice-agent turn taking; **not yet validated** (own feature extractor, no labels, no head-to-head against EOU guard+confirm). Next step: verify feature parity with official `WhisperFeatureExtractor(chunk_length=8)` (install transformers or port exact code), then evaluate on pause candidates (VAD silence ≥ 200 ms) with human/EOU labels.

---

## 2. Component table (condensed; full 15-row version with contracts in `components_table.json`)

| Component | Source / size / license | Role | Measured impact (wave-11 or cited wave) | Feasibility | Verdict |
|---|---|---|---|---|---|
| **Frost U24** | local 637.6 MB; CC-BY-4.0 | committed engine | Libri 60+30 2.63/3.13; Libri90 stream 2.803→whole 2.460; TV 3.66→1.22; enc RTF 0.156–0.172; lag 2.25/3.05 s | shipped | **KEEP committed** |
| **Parakeet-Realtime-EOU-120M int8 ONNX** | HF `imbcmdth/parakeet-realtime-eou-120m-onnx` 194.0 MB; NVIDIA OML | latency-first dim + EOU/turn signal (auxiliary) | dim WER Libri90 5.78, TV 20.73, M6 9.57; RTF 0.16–0.20; 24–25 ms/160 ms chunk; RSS 314–388 MB; first visual 0.73–0.86 s; lag 0.20/0.27; **new turn-end replay: 2/3 mid-EOUs rejected with guard+confirm, 0/111 no-end with backstop, lat p50/p95 0.485/0.685 s** | tested (wave10+replay); co-load run pending | **INTEGRATE optional** (turn-taking + dim) |
| **TEN VAD** | `ten-vad.onnx` 0.315 MB (PyPI 1.0.6.10); Apache-2.0 + Agora conditions | VAD backstop / segmentation | RTF 0.023 (Python loop); 0.8 s backstop: 6/116 pre-end clips (0 clean, 0 TV, 3 other, 3 monsoon), lat p50/p95 0.509/0.825 s; TV 1 segment, 2.4 % silence | tested | **USE as backstop** if license cleared |
| **Silero VAD v5** | local 2.21 MB; MIT | EOU guard, clean segmentation | RTF 0.012; guard passes 105/105 trailing/near-end EOUs, rejects 1591; 0.8 s backstop 15/116 pre-end clips (TV 1/1, 2.27 s TV "silence") | tested, already local | **USE as guard**; not raw 0.8 s backstop on TV |
| **Smart-Turn v3.2 CPU ONNX** | `pipecat-ai/smart-turn-v3` 8.68 MB; BSD-2 | semantic turn filter on pauses | probe: 55–76 ms/call; plausible probs (0.989 ends, 0.214 comma-end, 0.007 fragment, 0.980 at 774 pause) | probe only; feature parity + labels needed | **WATCH / P1** |
| **parakeet110 whole as router** | local 125.6 MB; CC-BY-4.0 | final-pass scheduler + confidence hint | AUC(refine helps) 0.898; τ=0.05: 29 % refine → 2.460 % (= always 2.460 %, base 2.803 %); TV rate 0.182 → refine (3.66→1.22) | offline-validated Libri90+TV; more sets needed | **INTEGRATE optional Auto router** |
| **p110 tail draft + LA-2** | local p110; technique | no-download dim fallback; display stability | first dim 1.34 s, frontier 0.35/0.62 s, +0.087–0.103 RTF; LA-2 at 0.64 s: 174–183 raw retractions/1000 → 6–10 contradictions on 368–370 stable words | tested (sim + replay) | **OPTIONAL fallback; LA-2 only at fast cadence** |
| **Moonshine Streaming Tiny** | official 45.4 MB; MIT; runtime wheel 16.6 MB | dim/streaming candidate | Libri90 6.22/16.15 (9.67); TV 26.22; M20 20.68; TV RTF **1.145** (O(T²) pass growth); RSS 169→309 MB | tested, models deleted | **REJECT** |
| **Moonshine Streaming Small** | official 142.8 MB; MIT | dim / quick mode | sixclips 11.68 (Libri5 5.46, TV 15.85); RTF **1.43–1.52**; pass max 7.6 s; RSS 286→429 MB | tested, deleted | **REJECT live dim** (p110 offline dominates) |
| **Moonshine Streaming Medium** | 264.9 MB; MIT | survey | not run (same runtime; expected slower than small) | download feasible, CPU infeasible | **REJECT on this hardware** |
| **Earlybird-29M** | HF 16.8 MB 4-bit; MIT; needs torch+transformers≥5 | ultra-low-latency dim / technique | published LS-c 3.7 (4-bit), OASR 12.6; −90 ms median word latency; 39 ms/80 ms step on Xeon; no ONNX/GGUF | infeasible locally (no torch) | **WATCH** |
| **Punctuation / ITN models** | sherpa OnlinePunctuation 7.5 MB etc. | display post-processing | prior `FORMATTING_VIEW_REPORT`: native Parakeet PnC best; OnlinePunctuation rewrites 28/158 TV words → rejected | rejected previously | **REJECT committed; SKIP dim** |
| **GTCRN denoiser** | 0.54 MB ONNX (MIT) | noisy-input front-end | not retested (prior rejected; silence-skip front-end cost 3.05 % WER for 50 % compute saving on mic) | cheap to probe later | **NO CHANGE** |
| **Nemotron-Streaming 0.6B / Parakeet-Unified 0.6B / Kyutai / Qwen3-ASR** | GGUF/.nemo/CoreML/MLX; 0.6–2.6 B; no runnable ONNX here | stronger streaming ASR | not runnable on this laptop (disk 2.4 GB free, 8 GB RAM, no GPU, no transcribe.cpp binary) | infeasible locally | **REJECT locally** |

---

## 3. Reusable techniques / code delivered (temp prototypes)

1. **`turn_endpoint.py`** — pure-Python `TurnEndpointTracker` (+ `replay()`): guard at EOU time (`guard_silence_s` or prob-window mode), confirmation hold (`confirm_s`) that cancels pending EOU on resumed speech, VAD backstop (`backstop_s`), new-turn reset, event log (`turn_end`, `eou_rejected`, `turn_start`). `test_turn_endpoint.py`: 10/10 OK. `turn_endpoint_replay.json`: full replay table.
2. **`final_pass_router.py`** — `disagreement_rate`, `route_final_pass(u24_text, p110_text, tau=0.05)` → `RoutingDecision(rate, refine, uncertainty, reason)`; `word_level_mismatch_spans(...)` long-form helper (prototype, unbenchmarked); `_selftest()` reproduces Libri90 table and TV decision. Tests included in `test_turn_endpoint.py` (4 router tests).
3. **`local_agreement_analysis.py`** — LCP-based stable-prefix commit for any refresh-revising dim draft; measured table above; reuse `eval_stream(seqs, times)` logic for dim rendering.
4. **`vad_run.py`, `eou_vad_analysis.py`, `crossmodel_analysis.py`, `router_details.py`, `smartturn_probe.py`, `smoke_mv.py`, `analyze_moonshine.py`, `add_six.py`, `prep_data.py`, `dl_moonshine.py`** — reproducible pipelines (scripts expect the temp dir layout; `smoke_mv.py` needs `pip install --no-deps --target pylibs_mv moonshine-voice==0.1.6` + `dl_moonshine.py <tiny|small|medium>`; `vad_run.py` needs `pylibs_ten` + `data/eval_audio.pkl` rebuilt via `prep_data.py`+`add_six.py`).
5. **Rejected techniques:** punctuation rewriting of native output (prior report); model-medoid/ROVER consensus (worse than U24); unconditional VAD-only endpointing at G≤0.6 (too many pre-end fires); Silero raw 0.8 s backstop on TV (misclassified 2.27 s); VAD silence-frame skipping for encoder compute (prior 3.05 % WER cost).

---

## 4. Integration contracts (exact)

### 4.1 Turn-taking: `TurnEndpointTracker` (recommended, optional module)
- **Dependencies / sizes / licences:** Parakeet-Realtime-EOU int8 ONNX 194.0 MB (NVIDIA Open Model License; vendor LICENSE+NOTICE, pin sha256 `7dbdf3e4…c319fd`, vocab sha `8fe6871f…`), TEN VAD 0.315 MB (Apache-2.0 + Agora conditions → legal review; fallback Silero v5 2.21 MB MIT already local). Pure-Python tracker (~0 bytes).
- **API:** `tracker = TurnEndpointTracker(hop_s=0.016, vad_thr=0.5, guard_silence_s=0.16, confirm_s=0.16, backstop_s=0.8, guard_mode="silence")`; feed VAD frames `tracker.feed_vad(t_end, prob)`; on EOU token call `tracker.feed_eou(t_token, t_ready)`; call `tracker.advance_to(t)` when clock advances. Consume `EndpointEvent(kind='turn_end', t, reason in {'eou_confirmed','vad_backstop'})` → finalize turn / trigger optional refine; `eou_rejected` for diagnostics/UI.
- **CPU / RAM impact:** EOU separate 1-thread ORT session (160 ms chunks, 8-state feedback, 1 s zero tail; ~25 ms/chunk; RSS 314–388 MB; 0.9 s load; 0.16–0.20 RTF incl tail) + VAD ~0.01–0.03 RTF (+~6 MB). Must be validated in a real paced dual-stream U24+EOU run (not done in wave-11; lock was held all session).
- **Rule compliance:** committed U24 text untouched; EOU/backstop only schedule turn finalize/refine; raw audio never truncated. If EOU drives the dim stream, text is display-only and replaced by U24 commits.
- **Expected effect:** turn-end latency after speech end ~0.45–0.8 s with 0/111 missed endpoints; removes 2/3 known mid-EOU cuts; enables VAD/EOU-gated finalization instead of fixed silence timers.

### 4.2 Final-pass router: `route_final_pass` (optional Auto mode)
- **Dependencies / sizes / licences:** local `models-native/parakeet110` (125.6 MB int8, CC-BY-4.0), already shipped; no new download. Run lazily at stop, sequentially after streaming (RSS 183 MB, RTF 0.033–0.045, 4.4–4.9 s load), release after. No co-load with U24 if free RAM < ~0.3 GB.
- **API:** at stop (per utterance or per VAD/EOU segment): `d = route_final_pass(u24_stream_text, p110_text, tau=0.05)`; if `d.refine` → run existing whole-file Parakeet-TDT refine for that segment and replace exported text with provenance badge; else keep U24 streaming text. `d.uncertainty` = display-only hint (`min(1, rate/0.25)`); never auto-edit committed tokens from p110 text. Long-form: `word_level_mismatch_spans(u24_word_times, p110_word_times)` returns audio-time windows to refine (prototype).
- **Expected effect:** equal accuracy to "Always refine" on Libri90 at ~29 % of refine compute (2.803 → 2.460 %), TV correctly routed to refine (3.66 → 1.22 %); extra stop-time cost p110 RTF 0.04 + refine on ~29 % segments.
- **Gates before enabling:** re-validate on Libri180 / TV / Monsoon stored or fresh U24 whole-vs-stream pairs (Libri180 numbers exist only in aggregate in wave-9 docs) + long-form segment router; if only libri90 evidence, ship behind an experimental toggle with provenance.

### 4.3 Display: LA-2 holdback (optional)
- Only if fast p110 tail drafts (0.64 s cadence, +0.17–0.21 RTF) are enabled for dim text: keep `stable = LCP(prev_draft, cur_draft)` and render tail as lighter ghost. At 1.28 s cadence skip.

### 4.4 Smart-Turn v3.2 (watch)
- Contract if validated: 8.68 MB ONNX (BSD-2), 2 threads, ~60 ms per pause, input last 8 s Whisper log-mel [1,80,800], output p(turn complete); run only at VAD pause candidates. Needs official-feature parity + labeled evaluation vs EOU guard+confirm.

---

## 5. Caveats

- **Small samples:** Libri90 stride subset (90 utts), one TV clip, 6/20 Monsoon clips; router/consensus results use stored Libri90 hypotheses (no fresh U24 run); TV only one clip (routing check); the top-25 % router result (2.403 %) is within one-clip luck (hurt clip at rank 23) — use τ=0.05–0.06 (2.460 %, 23–26 utts).
- **Shared host / lock:** other agents held heavy lock continuously; no U24/EOU-194MB re-run here; Moonshine and VAD/Smart-Turn timings are from contended windows (Moonshine tiny clean first passes ~62 ms vs full-run mean 102–129 ms; small still >1 RTF even optimistically: mean 671 ms/pass at 500 ms cadence with 7.6 s tail passes).
- **Replay key mismatch:** turn-end replay covers 111/116 wave-10 rows (3 unique sixclips extras keyed `test-clean:...` in wave-10 were excluded); per-set counts (60 clean, 30 other, 1 TV, 20 Monsoon) are exact for that subset.
- **EOU/confirmation:** confirmation hold evaluated on 3 mid-EOUs only; the pause-based `monsoon20:18` EOU is not rejected (1.06 s pause; semantically plausible turn end). VAD cannot distinguish a real 0.3–0.5 s sentence pause from a turn end; never drop audio on EOU.
- **Smart-Turn probe:** our own numpy Whisper-mel (no transformers/torch installed), 17 windows, no labeled EOU set; probabilities are sanity-consistent but not official-parity verified.
- **Moonshine:** our subset/harness is harsher than full LibriSpeech; even so, small's RTF 1.43–1.52 and tiny's O(T²) growth rule them out on this hardware regardless of ~1–2 pp WER differences. Medium untested.
- **Licences:** TEN VAD has Agora-specific deployment restrictions; Smart-Turn is BSD-2; Moonshine/Earlybird MIT; Parakeet-EOU NVIDIA OML (notice + pin).

---

## 6. Artifacts & cleanup

All under `%LOCALAPPDATA%\Temp\opencode\wave11_extcomp\` (~1.5 MB after cleanup; repo untouched):
- Reports/data: `REPORT.md`, `components_table.json` (15 rows with full contracts), `report.json`, `turn_endpoint_replay.json`, `eou_vad_analysis.json`, `crossmodel_analysis.json`, `crossmodel_rows.json`, `final_pass_router_sweep.json`, `local_agreement_analysis.json`, `smartturn_probe.json`, `mv_eval_summary.json`, `mv_tiny_cad0.5.json`, `mv_small_six_cad0.5.json`, `vad_timing.json`, `vad_segment_stats.json`, `vad_probs.pkl` (0.2 MB), `tests.log`.
- Scripts: `turn_endpoint.py`, `test_turn_endpoint.py`, `final_pass_router.py`, `local_agreement_analysis.py`, `vad_run.py`, `eou_vad_analysis.py`, `crossmodel_analysis.py`, `router_details.py`, `smartturn_probe.py`, `smoke_mv.py`, `analyze_moonshine.py`, `prep_data.py`, `add_six.py`, `dl_moonshine.py`, `build_report.py`, helpers (`hf_search.py`, `hf_tree.py`, `pypi_info.py`).
- Assets kept: `models/vad/ten-vad.onnx` (+LICENSE), `pylibs_ten/` (2.0 MB, for `vad_run.py`), `research/` (streaming_config/LICENSE snapshots ~22 KB).
- Deleted after use: Moonshine tiny/small models (182 MB), `pylibs_mv` (32 MB), Smart-Turn ONNX (8.7 MB), eval audio cache (51.5 MB). Disk free after cleanup 2.35 GB (other agents consumed ~0.65 GB during the session); `wave11_extcomp` itself ≈ 1.5 MB.

## 7. Next steps (ranked)
1. **P0 — wire `TurnEndpointTracker` into a real paced dual-stream run (U24 + EOU 1 thread + TEN/Silero VAD)** and measure committed identity, turn-end latency wall-clock, CPU/RSS contention (expected +314–388 MB, +0.16–0.20 RTF dim/turn session; total with U24 ≈ 0.31–0.36 enc RTF vs 0.348 for U24+M8).
2. **P0 — extend p110-router validation** to Libri180/TV/Monsoon stored pairs or a small fresh U24 run; if τ=0.05 holds, make "Auto (p110-routed)" the default final-pass mode with provenance badge; implement segment-level `word_level_mismatch_spans` on TV/long audio.
3. **P1 — Smart-Turn v3.2 parity + labeled pause eval** (needs official Whisper mel; compare against EOU guard+confirm on pause candidates).
4. **P1 — legal decision on TEN VAD** (Agora conditions) vs tuning Silero backstop (e.g., raise G to 1.0–1.2 s or tune threshold on TV) for the MIT-only path.
5. **P2 — re-run Moonshine Medium only on non-target hardware**, or test anira fixed-size tiny ONNX only if someone needs a seq2seq drafter; not on this laptop.
6. **P2 — keep watching Earlybird-29M for an ONNX/GGUF export** (predictive words + calibrated word confidence could improve dim styling and voice-agent latency).
