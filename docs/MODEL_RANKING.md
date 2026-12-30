# Model Ranking for THIS VM (1-core / 842 MiB / 2.7 GB disk free)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Systematic hunt (HF API index + monid web search, Dec 2026) ranked by:
fits-this-VM first (download ≤ ~1 GB, peak RSS ≤ ~750 MB, 1-thread RTF ≤ 1),
then measured WER here (same clips, `frost.wer` normaliser — marks kept),
then published WER (labelled, different eval sets — not comparable).

## Measured on this VM (same normaliser unless noted)

| # | Model | Mode | Size | Bench | WER | RTF | RSS | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Henil indic-lekhan 640 ms int8 transducer | true streaming | 28 MB | smoke-hi×20 (pure Hindi) | **20.26%** | 0.032 | 126 MB | **Best pure-Hindi true streaming.** First commit (gate) 3.5 s fed; sherpa first token ~0.8 s |
| 1b | Henil (same) | true streaming | 28 MB | MUCS×20 (Hinglish) | 53.18% | 0.032 | 126 MB | Indic-only BPE (no Latin tokens) — loses on Hinglish |
| 2 | IndicConformer hi sherpa int8 + ctxwin (W12/S2) | buffered window | 188 MB | MUCS×20 | **46.44%** | 0.094 | — | **Best accuracy route, no training.** ≈ offline (49.44% whole-utt) by construction on short clips |
| 2b | IndicConformer + ctxwin W20/S4 | buffered window | 188 MB | long10_hi 121.7 s | 19.1% | 0.52 | bounded | Streams long-form to completion (offline ref 9.98%; old prefix engine died >60 s) |
| 2c | IndicConformer + ctxwin W20/S4 | buffered window | 188 MB | long_hi3 36.8 s | **6.33%** | 0.58 | bounded | **Best on ≤40 s files** (window ≈ whole file). VAD-segment gets 18.99% here — route by length (see CONTEXT_WINDOW §Route selection) |
| 2d | IndicConformer + VAD-segment (pad 0.4) | segment decode | 188 MB | long10_hi 121.7 s | **12.36%** | 0.09 | 416 MB | **Best long-form**: beats ctxwin 19.1% @ 0.52; session route 13.86% streaming (`frost/vad_engine.py`) |
| 3 | Yassharth indicconformer-hi-edge int8 | offline | 177 MB | MUCS×20 | 49.06% | 0.083 | — | Drop-in offline alternative, no streaming gain |
| 4 | CandB zipformer transducer (en-IN) | true streaming | ~70 MB | Monsoon×20 | 23.51% | 0.034 | 209 MB | English only |
| 4b | **Frost EN VAD-segment session** (parismita-en offline via `EnglishVadSegmentSession`) | Frost buffered streaming | 167 MB | Monsoon×20 | **12.18%** | 0.159 wall solo (offline ref 10.48%, RTF₀ 0.035); first-commit median 3.36 s | 527 MB | **Best English measured here — beats every native streaming model below.** Session route shipped (`live_envad_server.py`) |
| 4c | NeMo FastConformer transducer 480ms int8 (csukuangfj) | native streaming | 130 MB | Monsoon×20 | 17.85% | 0.154 | 278 MB | Best native-streaming baseline; first token 1.28 s. Not a Frost conversion — reference ceiling |
| 4d | Zipformer-EN 2023-06-26 transducer int8 (69 MB) | native streaming | 69 MB | Monsoon×20 | 34.56% | 0.081 | 166 MB | Weak on Indian English despite LibriSpeech 7.81% |
| 4e | Icefall Zipformer-small CTC int8 (25 MB) | native streaming | 25 MB | Monsoon×20 | 35.69% | 0.052 | 137 MB | Smallest; first token 0.8 s; accuracy poor on accents |
| 4f | **Parakeet TDT-CTC 110M int8** (sherpa `nemo_ctc` export, 100 MB tar) | offline CTC (logit-compatible) | ~100 MB | Monsoon×20 **8.50%**, clip1 entities LED/UIs/DDR/Pentonic ✓ | 0.038 | 343 MB | **Best EN acoustic model measured here** (vs parismita-en 10.48%). Same ONNX contract (logprobs [T,1025], ×8, per_feature) |
| 4g | **Frost EN VAD session + Parakeet-110M** | Frost buffered streaming | 100 MB | Monsoon×20 **7.93%** | 0.163 wall | 496 MB | **Best live EN route measured.** Now live-server default (env override to parismita-en) |
| 5 | Salesken FastConformer streaming sherpa int8 | true streaming | 166 MB | MUCS×20 | 56.55% | 0.055 | 268 MB | Fits + fast, but Hindi-only vocab (4 Latin tokens); weak MUCS |
| 6 | CandA zipformer2-CTC P3 int8 | true streaming | ~120 MB* | MUCS×20 | 56.55% | 0.059 | 169 MB | Fits; weak MUCS. Gate cost via Frost = 0.00 pts (isolated) |

\* sherpa int8 export dir total incl. fp32 torch checkpoint is 848 MB on disk; int8 onnx alone is far smaller.

## Hunt results — new candidates (browser HF-API index + monid search)

| # | Model (HF id) | Mode / output script | Size | Published WER (source) | Fits VM? | Status |
|---|---|---|---|---|---|---|
| 7 | `csukuangfj/sherpa-onnx-dolphin-small-ctc-multi-lang-int8-2025-04-02` | offline CTC, multi-lang | 238 MB | — (card minimal) | Yes | **Measured dead**: MUCS×20 WER **82.4%**, RTF 1.08, RSS 407 MB (`results/dolphin_small_mucs20.json`). Hyps fragmentary/empty on tutorial speech; smoke-hi partial clips were coherent but RTF ~1 kills it vs Henil. (First clips' wall times inflated by an orphan bench competing for CPU — hyp content unaffected.) |
| 8 | `parismitaglobalsolutions/.../hi-hinglish-swift` (Oriserve Whisper-base FT) | offline Whisper, **romanized Latin Hinglish** | 153 MB | FLEURS-H 35.1% · CV 38.7% · IndicVoices 65.2% (parismita card) | Yes | **Measured**: MUCS×20 WER 88.8% vs Devanagari refs (**script mismatch**, not quality); transliterated-ref approx (`scripts/translit_score.py`, scheme-limited): WER ~62.9% / CER 27.8%. CS-FLEURS×20: 77.4% raw, translit ~57.4% / CER 14.2%. RTF 0.17–0.18, RSS 482–528 MB. Sample hyps are coherent romanized Hinglish. Best Latin-output option that fits; comparable only in Latin space. |
| 9 | `.../hi-hinglish-apex` = `daxpatel235/sherpa-onnx-whisper-hindi2hinglish-apex-int8` (Oriserve Whisper-Large-V3-Turbo FT) | offline Whisper, romanized Latin | 988 MB | FLEURS-H 29.8% · CV 36.0% · IV 47.6% (parismita card) | **No — RAM**: int8 weights alone 1.04 GB > 842 MiB | Excluded on this VM; revisit only on bigger hardware |
| 10 | `ARTPARK-IISc/Vaani-FastConformer-Hindi` (.nemo) | NeMo CTC (offline) | 1673 MB | FLEURS-hi 10.3% (fp32) | **No — gated + oversized**; sherpa online export (628 MB) claims ~1.5 GB peak RSS | Excluded: gated download + RAM |
| 11 | `schamp007/vaani-fastconformer-hindi-gguf` Q5_K_M | transcribe.cpp GGUF | 365 MB | FLEURS-hi 35 clips: 10.9% | **No — gated** (manual approval) | Excluded unless access granted |
| 12 | `ARTPARK-IISc/whisper-small-vaani-hindi` | transformers fp32 | 923 MB | — | No (needs ONNX/CT2 export work) | Deferred; parismita `whisper-multilingual-swift` (stock whisper-small, 357 MB) is the ready-made equivalent if wanted |
| 13 | `Vengadanathan/hindi-hinglish-zipformer-ctc-streaming` | icefall torch | 494 MB | — | n/a | = CandA source weights (`model_p3_epoch15_avg8.pt`); sherpa int8 already on VM (#6) |
| 14 | `salesken/Hindi-FastConformer-Streaming-ASR` (.nemo) | NeMo streaming | — | — | n/a |betterflow sherpa export already measured (#5) |
| 15 | Nemotron-3.5 0.6B sherpa int8 (on VM) | true streaming RNNT | — | strong externally | **No — compute**: RTF 26–32 measured here | Excluded on this VM |
| 16 | SenseVoice sherpa / Moonshine v2 | streaming-capable | small | — | Yes size-wise | **No Hindi** support — excluded by language |

## Ranking for this VM (after hunt benches land)

1. **Pure-Hindi dictation (true streaming): Henil** — 20.26% smoke-hi, RTF 0.032, 126 MB RSS. Nothing else measured is close on pure Hindi.
2. **Best accuracy incl. long-form (buffered): IndicConformer + ctxwin** — 46.44% MUCS / 19.1% long-form, no training. VAD hybrid (queued) targets the long-form gap vs offline 9.98%.
3. **Latin-Hinglish dictation: Swift** — measured: fits (153 MB, RSS ~0.5 GB, RTF 0.18), romanized output coherent (translit CER 14% on CS-FLEURS, scheme-limited). Apex is the more accurate sibling (published FLEURS-H 29.8%) but RAM-infeasible here.
4. ~~Dolphin-small~~ — measured 82.4% MUCS @ RTF 1.08. Dead.
5. Backups: Yassharth (offline), CandB (English). Weak: CandA/Salesken (56.55% MUCS).

Dead on this hardware (measured or by fit): Nemotron (RTF), Apex + Vaani sherpa (RAM), Vaani GGUF (gated), SenseVoice/Moonshine (no Hindi).
