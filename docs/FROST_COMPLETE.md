# FROST-ASR — Complete Architecture & Working Document

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

*Self-contained verification document. Every number below is either measured on the
project VM (noted) or explicitly labelled published/external. Repo root:
`C:\Users\Keshav suthar\Desktop\frost-asr` (local Windows), VM mirror `~/frost-asr`.*

---

## 1. What FrostASR is (aim and constraints)

**Aim:** convert *frozen, offline* speech-to-text models into *streaming* inference
with accuracy as close to offline as possible and low compute — **without any
training/fine-tuning**. User requirements accumulated over the project:

- No training for the main path (explicit user rejection of a training pivot).
- Real streaming: bounded lag independent of session length, incremental commits,
  live-token experience (LLM-chat style: instant provisional tokens, immutable commits).
- Best accuracy + fastest achievable under the above, on a tiny VM.
- English live test via microphone must go through the Frost conversion path
  (offline model → Frost session), **not** a ready-made native streaming model
  as the deliverable (native models are baselines only).

**Hardware (measured VM, `keshav-dev-vm`):** Azure, 1 physical core / 2 HT
(AMD EPYC 7763, AVX2), **842 MiB RAM**, 29 GB disk (~2.1 GB free at last check).
Local PC: Windows 11, i3-1115G4, 7.8 GB RAM, Python 3.11.
`sherpa-onnx 2.0.4`, onnxruntime 1.32 on VM.

**Hard physical limits established by measurement:**
- A frozen offline encoder's right-edge frames are unreliable: truncating right
  context costs +26% (attnR8) to +74% (attnR0) rel WER on IndicConformer (replica).
- Zero-shot cache-aware mask transfer (offline checkpoint + streaming masks)
  collapses accuracy in literature: 5.1% → 29.5% @1280 ms chunks → 92.7% @320 ms
  (DCTX-Conformer, arXiv:2306.08175). True encode-once streaming therefore
  requires streaming-*trained* weights; Frost's contribution is bounded-lag
  buffered conversion instead.

## 2. Architecture overview

```
                        ┌─────────────────────────────────────────────┐
  mic / wav (local PC)  │  scripts/mic_client.py                      │
  ────────────────────► │  sounddevice capture (auto-select by name+ │
                        │  hostapi+sr triple, fixed gain, NO gating) │
                        │  ── SSH stdin pipe: int16 PCM 16kHz ──►   │
                        └──────────────────┬──────────────────────────┘
                                           │ 320 ms chunks over SSH stdin
                        ┌──────────────────▼──────────────────────────┐
                        │  VM live server (experiments/live_*_server)│
                        │  FrostASR session (push_audio → events)    │
                        └──────────────────┬──────────────────────────┘
                                           │ COMMIT / PROV lines (stdout)
                        ┌──────────────────▼──────────────────────────┐
                        │  mic_client reader_thread:                 │
                        │  • COMMIT → permanent line (append-only)   │
                        │  • PROV   → one in-place live line,        │
                        │    token-by-token drip, revisions          │
                        │    overwrite same line (tail view)         │
                        │  • FINAL  → committed transcript           │
                        └─────────────────────────────────────────────┘

FrostASR engine (frost/engine.py) — session factories:
  from_sherpa_transducer / from_sherpa_zipformer2_ctc   → _NativeSession (baseline only)
  from_sherpa_indic                                     → _WindowedSession (prefix re-decode)
  from_indic_context_window                             → ContextWindowSession (Hindi)
  from_indic_vad                                        → VadSegmentSession (Hindi, frame-level)
  from_en_vad                                           → EnglishVadSegmentSession (EN, text-level)
```

### 2.1 Session types (the conversion mechanisms)

| Session | Mechanism | Lag bound | Cost | Status |
|---|---|---|---|---|
| `_NativeSession` | sherpa `OnlineRecognizer` incremental decode (model is streaming-trained) | chunk size | ~1× | Baseline only (not a Frost conversion) |
| `_WindowedSession` | Buffer whole prefix, re-decode growing prefix every step, gate commits | **Unbounded** — O(N²/step) work, lag snowball measured ~30 s @80 s | grows ∝N | Deprecated for live use; kept as baseline |
| `ContextWindowSession` (Hindi) | Fixed grid windows (W12/S2), decode window on step grid, commit encoder frames with L/R context guards (evaluator semantics), per-window `per_feature` norm, Hindi 257-class logit slice | commit lag ≈ R+S+decode(W); first commit waits for first full window | replay ≈ W/S | Shipped, session RTF fixed (see §7) |
| `VadSegmentSession` (Hindi) | Silero VAD server-side; decode each segment **once, whole**, via ORT frame graph + torch mel; commit at segment end; force-cut at 20 s; pad 0.4 s | segment length + decode | ~1.1× | Shipped; best Hindi long-form |
| `EnglishVadSegmentSession` | Same skeleton, text-level: sherpa `OfflineRecognizer` (parismita-en) decode per completed segment; pruned deque ring buffer (≤~1 MB audio state); pad clamped at watermark; **segment-local provisionals** every ~0.75 s (bounded by max_seg 15 s) | commit = segment end; provisional ≈0.6 s audio + decode | ~1.1× + provisionals | **Shipped default for live EN demo** |

### 2.2 Evidence gate (`frost/emission.py`)

- Committed words are **immutable** for session life (strict-prefix invariant).
- A word commits only if it lies in the agreed prefix of consecutive hypotheses
  (≥ `min_agree_words=3`) minus held-back tail (`hold_words`, default 2).
- All comparisons use **keys**: NFKC + casefold + edge-punctuation stripped
  (`gardening.` ≡ `gardening`), display tokens kept original. (Swarm audit fix;
  punctuation flips previously stalled all commits.)
- Alignment path: if a hyp diverges inside the committed region (spelling flip)
  but its suffix aligns with committed's end (≥ len − max(1, len//8) matched),
  only new tail words after the aligned end are appended; committed bytes never
  rewritten. Insert/delete-safe extension count: `ext = max(0, commit_upto − h_end)`.
- Provisional = tail after aligned/committed end when alignment succeeds;
  full hyp only on genuine divergence. Empty hyps never poison prev-state.
- VAD routes do **not** use the gate (disjoint segment texts would stall it);
  they use `append_segment_text` (same immutability, zero holdback).

### 2.3 Frontend facts (measured)

- Hindi IndicConformer replica (`frost/nemo_conformer.py`) validated vs sherpa
  ONNX: per-layer corr ≥0.994, argmax agree ~98% (residual = int8 noise).
  Key exactness fixes: pre-encode (time,freq) layout, √512 input scale,
  layer order FF1→Attn→Conv→FF2, signed-distance rel-pos `((q+u)·k+(q+v)·R[−d])/√d`.
- EN parismita-en graph: inputs `audio_signal[80,T]` log-mel (sherpa computes
  fbank internally: 80 mel, 25 ms window, 10 ms hop, Povey, pre-emph 0.97,
  `normalize_type=per_feature` from ONNX metadata), output logprobs `[T/8, 1025]`
  (subsampling ×8 → 80 ms/frame, blank=1024). Constant gain is cancelled by
  per_feature norm (measured invariant ×0.01–×2); breaks only ≈×0.001 (log floor).
- EN ctxwin feasibility (audited, not yet built): EN graph is I/O-compatible
  with Hindi; manual mel with **Hindi fb/window tensors** fed to EN graph
  reproduced sherpa transcript *exactly* on long_en3.wav. Blockers are only
  hardcoded Hindi params (logit slice 1536–1791+[5632], blank 256, ×4 grid
  640 samples/frame vs EN ×8/1280, `.nemo` frontend load). Plan in swarm report:
  parameterize offset/blank/subsampling/frontend-artifact; ~4–8 h + bench.

## 3. Measured results (all on VM, 1 thread, `frost.wer` normaliser = NFKC+lower,
punctuation→space, combining marks KEPT — prior-session matra-stripping numbers
are NOT comparable and are flagged wherever they appear in old docs)

### 3.1 Hindi — IndicConformer (offline sherpa int8, parismita hi)

| Method | Dataset | WER | RTF | Notes |
|---|---|---|---|---|
| Offline whole utterance | MUCS×20 | 49.44% | 0.093 | reference |
| Naive 2 s chunks | MUCS×20 | 84.27% | 0.091 | first streaming attempt: collapse |
| Naive 4 s chunks | MUCS×20 | 62.55% | 0.091 | |
| Sliding 6 s/2 s agreement | MUCS×20 | 55.06% | 0.163 | |
| ctxwin W12/S2/L2/R2 session | MUCS×20 | **46.44%** | **0.135** | fixed-grid session; ≈offline by construction (clips ≤ window) |
| ctxwin W20/S4/L2/R4 (evaluator) | long10_hi 121.7 s | 19.1% | 0.52 | offline ref 9.98% |
| ctxwin W20/S4 session (demo) | long10_hi | 17.60% | 0.56 wall | per-window mel slicing differs slightly |
| ctxwin W12/S2 evaluator | long10_hi | 35.6% | 0.53 | |
| **VAD-segment pad 0.4** | long10_hi | **12.36%** | **0.092** | 13 segs, median 6.9 s |
| VAD session (streaming pushes) | long10_hi | 13.86% | 0.17 wall | first commit 9.3 s fed, RSS 550 MB |
| ctxwin W20/S4 evaluator | long_hi3 36.8 s | **6.33%** | 0.58 | short-file regime: window ≈ whole file |
| VAD-segment pad 0.4 | long_hi3 | 18.99% | 0.092 | short-segment junk (1.76 s fragment) — route complementarity |

Route guidance (measured): ≲40 s or pause-free dense → ctxwin; long-form with
natural pauses → VAD-segment.

### 3.2 English — parismita-en offline FastConformer CTC (sherpa int8, 167 MB)

| Method | Dataset | WER | RTF | RSS | First token/commit |
|---|---|---|---|---|---|
| Offline whole file | Monsoon×20 (134 s) | 10.48% | 0.035 | 383 MB | — |
| Offline | long_en3 (21.3 s) | 3.77% | 0.037 | ≤432 MB | — |
| Offline | long10_en (101.2 s) | 3.60% | 0.035 compute (≥40 s decodes RAM-thrash on 842 MiB: keep segments ≤20 s) | 608 MB @101 s | — |
| **Frost EN VAD session** | Monsoon×20 | **12.18%** | **0.159 wall solo** | 527 MB | first-commit median 3.36 s fed |
| Windowed prefix session (old live demo) | Monsoon clip 14.1 s | ≈ offline on clean wav | lag snowball on long sessions (measured ~30 s @80 s) | — | first decode ≥3 s audio |

Decode-time fit (clean, solo): `decode_s ≈ 0.035 × audio_s`, flat to 40 s;
≥40 s single decodes blow up from working-set RAM growth (432 MB @20 s → 608 MB @101 s),
not FLOPs. Cap segment/window ≤20 s.

### 3.3 Native streaming baselines (NOT Frost conversions — reference ceilings)

| Model | WER (Monsoon×20) | RTF | RSS | First fed |
|---|---|---|---|---|
| NeMo FastConformer transducer 480 ms int8 (130 MB) | 17.85% | 0.154 | 278 MB | 1.28 s |
| Zipformer-EN 2023-06-26 transducer (69 MB) | 34.56% | 0.081 | 166 MB | 1.44 s |
| Icefall Zipformer-small CTC (25 MB) | 35.69% | 0.052 | 137 MB | 0.8 s |
| CandB Zipformer transducer EN-IN (~70 MB) | 23.51% | 0.034 | 209 MB | sherpa first token ~1.5 s |
| Henil indic-lekhan 640 ms (28 MB, Hindi) | smoke-hi×20 **20.26%**, MUCS×20 53.18% | 0.032 | 126 MB | ~0.8 s |
| CandA Zipformer2-CTC (Hindi/Hinglish) | MUCS×20 56.55% | 0.059 | 169 MB | — |
| Salesken FastConformer streaming (166 MB, Hindi-only vocab) | MUCS×20 56.55% | 0.055 | 268 MB | 1.3 s |

Gate cost through Frost sessions (native routes, same-normaliser isolation):
**0.00 WER pts** — direct sherpa == through-Frost (CandA 56.55=56.55, Henil 53.18=53.18).

### 3.4 Falsified / dead ends (measured in-repo)

| Direction | Result |
|---|---|
| Stale-state repair (freeze far-field, refresh tail) | Density 100% >5% at layer 16; stale WER +20% rel even @4 s horizon (Indic); Whisper tail-freeze +32% rel @H=100 despite exact @H=∞ |
| Per-layer truncation surgery | Conv causal/trunc/DCC16/32 → WER 90–100% any layer range; attnR8 shallow +42% rel, deep-only +9.7% rel (MUCS×5, base 34.4%) |
| Mel pooling ×2 / ×3 pre-encoder | pool2 34.4%→53.3% (+55% rel) for ~4× encoder speedup; pool3 94.4% collapse |
| Frame-level VAD hybrid (±context, commit core frames) | Dominated both files (hi3 11.4% vs 6.33% ctxwin; long10 19.5% vs 12.36% VAD); segment-norm variant 36.7% |
| Draft+verifier cascade | Oracle headroom on MUCS×20: draft 53.2 / verifier 49.4 / oracle-select 47.2 — max gain 2.2 pts < selector noise |
| Confidence/stability gating (trace diagnostic) | long10 AUCs ≤0.61, stability precision 0.21 — too weak to gate commits |
| Dolphin-small CTC multilingual int8 | MUCS×20 WER 82.4% @ RTF 1.08 — dead |
| Zero-shot cache-aware mask transfer (literature) | 5.1% → 29.5/58.2/92.7% @1280/640/320 ms chunks (DCTX-Conformer) |
| Segment merging (short VAD segments) | No change on hi3 (18.99% @ merge4 and merge7) |

### 3.5 Model fit verdicts for this VM (842 MiB / 1 core / ~2 GB disk)

- **Fits + measured:** Henil (28 MB), CandB (~70 MB), Zipformer-EN69 (69 MB, RSS 166 MB),
  Zipformer-small CTC (25 MB, RSS 137 MB), NeMo transducer-480 (130 MB, RSS 278 MB measured),
  parismita-en offline (167 MB, segment decodes ≤20 s), parismita-hi (188 MB),
  Oriserve Hinglish-Swift sherpa (153 MB, Latin output; translit-approx CER 14–28%, RTF 0.18).
- **Excluded:** Nemotron-3.5 0.6B sherpa (RTF 26–32 measured here), SraVaani sherpa online
  (628 MB, ~1.5 GB peak claimed), Oriserve Apex sherpa (988 MB weights > RAM),
  Vaani-FastConformer `.nemo` (1.67 GB) + GGUF (both gated), Qwen3/Whisper-Hinglish sherpa
  (937 MB–1.7 GB, peak RSS 2–3.6 GB claimed), SenseVoice/Moonshine (no Hindi).

## 4. Live demo pipeline (current, working)

```
PC:  python scripts\mic_client.py [--device N | --device-name substr] [--gain G]
                                  [--record-out file.wav] [--seconds S]
     auto-selects mic: explicit name > explicit index > WASAPI headset 16kHz
     > WASAPI headset > MME headset > system default (triple-resolved at open)
     fixed gain (default x4, NO AGC pumping, NO zero-gating), sends all audio
VM:  experiments/live_envad_server.py  (default)  — EnglishVadSegmentSession
     experiments/live_windowed_server.py (legacy) — _WindowedSession
     stdin int16 PCM 320ms chunks → session.push_audio
     stdout: COMMIT\t<delta> | PROV\t<segment snapshot> | FINAL\t<committed>
PC reader: COMMIT = permanent line; PROV = single in-place live line,
     token-by-token drip (50 ms/word), tail view when > terminal width;
     mic level meter → stderr (never breaks the live line)
```

Verified end-to-end (wav file mode, realtime pacing): provisionals from
~0.6 s audio, commits at segment pauses, FINAL == offline-quality text.
Mic-mode caveat: far-field room capture + reverb×noise is the measured
WER cliff (0.16→0.84+); close-talk headset mic required. Recorded
`--record-out` wav is exactly what the server received (post-gain).

Commands:
```powershell
# live mic (auto-selects pTron WASAPI 16kHz, EN VAD server default)
python scripts\mic_client.py --record-out mic_ptrons.wav
# file test through same live pipeline (realtime pacing)
python scripts\mic_client.py --wav <audio.wav> --realtime
# demo routes (file mode)
python scripts/run_demo.py --route vad --onnx <en-or-hi int8> --nemo <hi .nemo> \
  --tokens <tokens> --vad-model <silero.onnx> --wav <wav>
python scripts/run_demo.py --route ctxwin --onnx <hi int8> --nemo <hi .nemo> \
  --tokens <tokens> --window-s 20 --step-s 4 --left-s 2 --right-s 4 --wav <wav>
```

## 5. File map (repo `Desktop\frost-asr`)

```
frost/
  engine.py            FrostASR factories + _NativeSession/_WindowedSession, adaptive_step_s
  context_engine.py    ContextWindowSession (Hindi grid windows) + _shared_resources cache
  vad_engine.py        VadSegmentSession (Hindi frame-level) + EnglishVadSegmentSession
                       (sherpa text-level, deque buffer, provisionals) + append_segment_text
  emission.py          EvidenceGate (keys, alignment, immutability)
  nemo_conformer.py    validated IndicConformer replica (mel frontend, truncation knobs)
  wer.py               dependency-free WER/CER (marks kept) — THE normaliser for all numbers above
  types.py             TokenEvent/StreamMetrics/FinalResult contracts
experiments/           benches & probes (engine_bench, engine_envad_bench, bench_native_en,
                       indic_context_commit, ctx_trace, vad_hybrid, indic_layer_trunc,
                       indic_melpool_probe, live_*_server, decode_en_wav, profile_ctxwin)
scripts/
  mic_client.py        local mic capture + SSH pipe + chat-style live renderer
  run_demo.py          file-mode demo (indic/transducer/zipformer2/ctxwin/vad)
  analyze_mic_wav.py, mic_rate_probe.py, list_mic_devices.py, analyze_trace.py,
  translit_score.py, oracle_cascade.py, score_ctxwin_long10.py
docs/                  CONTEXT_WINDOW, MODEL_RANKING, ARCHITECTURE_GAP,
                       PHASE1_FALSIFICATION, PHASE3_TAIL_RECOMPUTE, ENGINE_V1,
                       ENVIRONMENT_AUDIT, FROST_COMPLETE (this file)
results/               every measured number above (JSON), historical_baselines.csv
tests/                 36 unit tests (gate, vad append, engine helpers, wer, ctxwin collapse)
artifacts/             model_inventory.json (VM audit snapshot)
```

VM assets (not in repo): `~/stt-research/models/` — parismita hi/en int8, indic-nemo
`.nemo` (523 MB, sha256 in docs), henil-640, streaming-hi-hinglish (CandA),
streaming-en-indian (CandB), zipformer-en69, zipformer-small-ctc25,
nemo-transducer480, silero_vad_v5.onnx; datasets `~/stt-research/data/bench/{mucs,monsoon,smoke/hi,...}`.
VM venv: `~/stt-research/venv/bin/python`. SSH:
`ssh -i "$env:USERPROFILE\.ssh\keshav-dev-vm_key.pem" keshav@20.2.88.156`.

## 6. Known limitations & open items (honest)

1. **Committed-token latency floor:** VAD commits wait for segment end
   (typical 3–8 s, worst = max_seg 15 s + decode). Provisionals mask this
   perceptually. Sub-second commits at offline accuracy are impossible
   without streaming-trained weights (measured, §3.4).
2. **EN ctxwin frame port not built** — plan exists, frontend equivalence
   proven; expected benefit: bounded ~2–4 s commits during pause-free speech.
   Hindi VAD session has no provisionals yet (EN-only phase-2 so far).
3. **Pause-free spans in VAD route** force-cut at max_seg (hard split);
   ctxwin-inside-segment is the queued refinement (gated on bench evidence).
4. **Short-segment junk** in VAD route on fragmented audio (hi3: 18.99%);
   ctxwin covers that regime — route by content/length, no auto-switch yet.
5. **Mic acoustics dominate live accuracy:** far-field + reverb×noise cliff
   measured (WER 0.16→0.84+); close-talk headset required. HFP Bluetooth
   mics add narrowband/DSP degradation (research: CVSD vs mSBC, stacked
   suppression/AGC) — levels on pTron measured healthy, content varies.
6. **Long-form evidence base is small:** Hindi long-form n=2 files
   (long10_hi, long_hi3), English Monsoon×20 + spliced longs. Treat
   route-selection rules as measured-but-thin.
7. **VM co-tenancy:** swarm agents sharing the 1-core VM inflated decodes
   10–230× during parallel benches; solo numbers are marked solo above.
   Always re-measure RTF solo (16–45 s recognizer load under load vs ~2 s clean).

## 7. How to verify (for an external reviewer / frontier model)

1. **Unit tests (local, no deps):** `python -m unittest discover -s tests` → 36 tests.
2. **Reproduce headline benches (VM):**
   - EN VAD session: `experiments/engine_envad_bench.py --wav-dir ~/stt-research/data/bench/monsoon --refs .../monsoon_refs.json --limit 20`
   - Native baselines: `experiments/bench_native_en.py --kind transducer|zipformer2ctc ...` (paths in `docs/MODEL_RANKING.md`)
   - Hindi ctxwin/VAD frontier: `experiments/indic_context_commit.py`, `experiments/vad_hybrid.py`
3. **Check the falsifications:** results/indic_trunc5.json (per-layer surgery),
   results/indic_melpool5.json (pooling), results/dolphin_small_mucs20.json,
   scripts/oracle_cascade.py output (cascade), docs/PHASE1_FALSIFICATION.md §6–8.
4. **Check the gate claims:** tests/test_emission.py (punctuation-flip, alignment,
   last-token flip), docs/CONTEXT_WINDOW.md §With-Frost (0.00-pt isolation).
5. **Check live pipeline:** run mic_client file mode on any English wav with
   `--realtime`; COMMIT/PROV/FINAL lines must match whole-file offline decode
   (`experiments/decode_en_wab.py` → `decode_en_wav.py`) within segment-boundary noise.

---
*Evidence status: MEASURED-LOCAL (VM) unless labelled published/external or APPROXIMATE
(transliteration scoring). Normaliser for all WERs: frost.wer (marks kept).*
