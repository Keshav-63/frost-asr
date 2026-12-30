# External Ranking & Positioning Assessments (User-provided chat, imported 2026-12-19)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **Provenance:** This document records three external AI-agent assessments pasted by the
> user on 2026-12-19 from a separate chat comparing Frost-ASR (U24) to the global
> streaming STT landscape. They are **external opinions/secondary claims**, not our own
> measurements. Public model numbers in these tables are quoted from model cards,
> leaderboards and papers as the external agents reported them and have **not** been
> independently re-verified in this repo. Frost numbers cited in the tables match our
> committed results (`docs/WAVE9_BENCHMARK_REPORT.md`, `docs/WAVE9_SOTA_REPORT.md`,
> `docs/WAVE9_SYNTHESIS.md`). This file is a record for planning and honesty — it is
> **not** a Frost leaderboard submission.

## 0. Bottom line of the three external opinions

| External agent | Headline verdict on Frost U24 |
|---|---|
| **A (global top-50 landscape)** | Frost U24 sits among open-weights streaming models: accuracy near top tier (~2.5/3.2% on subsets), CPU efficiency strong (enc RTF 0.17, 2 threads), but **lookahead/emission latency (1.92 s lookahead / 2.25–3.05 s lag / 3.41 s first token) is the main gap** vs 160–1120 ms lookahead 2026 natives. Not directly comparable to commercial APIs (different benchmarks/metrics). Needs full LibriSpeech + Whisper normalizer + multi-domain evaluation. |
| **B (stripped of cheerleading)** | **"Right now, Frost U24 is not a top-10 global streaming STT model."** It is a **CPU-efficient, buffered near-real-time transcription pipeline** (~2.25–3.3 s trailing lag) from frozen offline weights. Strong systems engineering; not a latency leader. Needs full-set/Whisper-normalizer benchmarks, harder domains (AMI, Earnings-22, GigaSpeech, CommonVoice), memory/startup reduction, and root-cause collapse fixes. |
| **C (honest assessment)** | **"Promising research prototype — not globally benchmarked. Unranked."** Accuracy promising (needs full-set verification), CPU inference strong, latency weak, memory/startup need work, benchmark credibility incomplete. Do not publish a global ranking until full LibriSpeech + Whisper/Frost normalizers + same-audio comparisons are done. Notes OASR leaderboard current version v1.20.0 (Dec 18 2026) uses a 9-set English short-form eval. |

**Consensus:** Frost's CPU efficiency + preserved Parakeet accuracy are genuinely strong
engineering; the latency (lookahead/lag), absence of full-set/Whisper-normalized benchmarks,
memory/startup, and long-clip collapse rate prevent any honest global top-10/top-50 rank
claim today. The immediate credibility gate is **full LibriSpeech test-clean/test-other with
both `frost.wer` and Whisper `EnglishTextNormalizer`**, then same-audio baselines and
multi-domain sets.

---

## 1. External Agent A — "Global top 50 streaming STT landscape vs Frost U24"

### 1.1 How the landscape splits (as claimed)

1. **Open-weights & on-device streaming models (16):** benchmarked on LibriSpeech
   `test-clean`/`test-other` and HF Open ASR Leaderboard (OASR) 8-set using **Whisper
   `EnglishTextNormalizer`**; report right-lookahead/chunk size, RTF, parameter/RAM
   footprint. Frost's dataset/metric plan maps to this group.
2. **Commercial & cloud hosted streaming APIs (34):** benchmarked on conversational /
   voice-agent suites (Coval 3,500-sample, Cekura 1,000-turn, Artificial Analysis AA-WER
   Streaming); report **end-of-speech TTFS** and WER — almost never LibriSpeech, CER, or
   lookahead windows.

### 1.2 Claimed Top 16 open-weights/local streaming models (direct LibriSpeech/OASR peers)

| Rank | Model | Params / Size | LibriSpeech clean / other WER % | OASR / multi avg % | Lookahead / chunk | Latency / speed |
|---|---|---|---|---|---|---|
| 1 | Moonshine Streaming Medium (usefulsensors) | ~245M | 1.67 / 4.60 | ~7.3 | ~300 ms holdback | edge CPU/NPU |
| 2 | Kyutai STT 2.6B | 2.6B | 1.70 / 4.32 | ~6.4–7.9 | 2.50 s delay | GPU streaming |
| 3 | Parakeet-Unified-en-0.6B (NVIDIA, trained streaming) | 0.6B | 1.78 / 3.54 | 5.91 offline ref | 1.12 s lookahead | GPU streaming |
| 4 | Kyutai STT 1B | 1.0B | 1.93 / 4.44 | bilingual EN/FR | 0.50 s delay | on-device/RPi-class |
| 5 | Moonshine Streaming Small | ~123M | 2.07 / 6.37 | ~8.5 | ~300 ms holdback | edge CPU |
| 6 | Nemotron-Speech-Streaming EN 0.6B | 0.6B | 2.32/4.84 @1.12 s; 2.46/5.07 @0.56 s; 2.56/5.57 @0.16 s; 2.80/6.01 @0.08 s | multi/single-speaker streaming | 0.08–1.12 s | GPU streaming |
| — | **Frost U24 (ours — subsets only*)** | **0.6B** (587 MB graph; 2.36 GB RSS) | **2.46 / 3.31*** (180-clip); **2.63 / 3.13*** (60+30); CER 0.96–1.10 / 1.08–1.54 | not yet run | **1.92 s lookahead; 1.28 s chunk** | i3-1115G4, 2T CPU: enc RTF 0.17, e2e 0.18, lag p50/p95 2.25/3.05 s, 1st token 3.41 s |
| 7 | Qwen3-ASR-1.7B (Alibaba, streaming toolkit) | 1.7B | ~2.4–3.0 streaming | 5.76 | chunked | GPU (37 ms TTFS on H100) |
| 8 | Voxtral Mini 4B Realtime (Mistral) | 4.0B | matches Whisper-v3 @480 ms; beats @960 ms | 13 langs | 80 ms multiples | GPU vLLM |
| 9 | Qwen3-ASR-0.6B | 0.6B | ~2.6–3.5 | 52 langs | chunked | batch throughput on H100 |
| 10 | Zipformer Streaming 70M (icefall/sherpa) | 70M | 2.97/7.50 @0.64 s; 3.15/8.09 @0.32 s | EN/ZH | 0.32–0.64 s | CPU RTF <0.05 ONNX |
| 11 | SimulStreaming / Whisper-Streaming (large-v3/turbo) | 809M–1.55B | ~2.1–2.8 / ~4.5–5.5 | ~7.4–7.75 offline base | 1–2 s LocalAgreement | GPU only |
| 12 | SenseVoice-Small / Paraformer-Streaming | 234M | ~3.5–4.5 clean | multilingual | 0.48–0.60 s | CPU RTF ~0.03–0.06 |
| 13 | Moonshine Streaming Tiny | 34M | 3.98 / 11.54 | ~12–14.4 | ~300 ms holdback | ultra-light edge |
| 14 | FastConformer-Hybrid-Large Streaming (NVIDIA NeMo) | 114M | test-other 5.4/5.7/6.4/7.0 | EN multi-lookahead | 1.04/0.48/0.08/0 s | CPU/GPU streaming |
| 15 | Earlybird-29M (Nov 2026) | 29M | ~4.0–4.4 clean | 11.7 FP32 / 12.7 4-bit | 0 ms holdback | −90 ms median word latency |
| 16 | Parakeet-TDT-0.6B-v2 frozen native streaming mode | 0.6B | collapses without cache fix | 7.99 @2.08 s; 22.8 @1.12 s; 69.6 @0.56 s | 0.56–2.08 s | same weights as Frost |

### 1.3 Claimed commercial/cloud streaming APIs (34; Coval/Cekura/AA-WER)

These do not publish LibriSpeech full-set WER, CER or CPU RTF; they compete on
conversational/agent WER and end-of-speech TTFS. Claimed ranking as reported by Agent A:

| Rank | Model | Provider | Benchmark WER (%) | Median TTFS | Notes |
|---|---|---|---|---|---|
| 17 | Scribe Pro v2.1 | Zoom | 1.2 (Coval) | 109 ms | enterprise meetings/agents |
| 18 | STT 3.7 Realtime-Agent | AssemblyAI | 1.4 (Coval) / 2.41 (Cekura) | 60–95 ms | #1 Coval 31-model board; semantic turn-holding |
| 19 | Live-1 | AirCaps AI | 1.5 / 1.96 | 15 ms | ultra-low TTFS |
| 20 | Zoom Scribe (Standard) | Zoom | 1.5 | 49 ms | sub-50 ms |
| 21 | Universal-3.6 Pro | AssemblyAI | 1.5–2.2 | 94–121 ms | 32-lang code-switch |
| 22 | Saidwire EN 2026-10-30 | Saidwire | 1.6 | 5 ms | lowest TTFS claimed |
| 23 | Realtime Global | Reson8 | 1.7–2.7 | 28–163 ms | multilingual |
| 24 | Universal-3.5 Pro | AssemblyAI | 1.7–3.3 | 90–138 ms | far-field |
| 25 | Scribe v3 Live | ElevenLabs | 1.89 / 2.8 | 71–82 ms | 90+ langs |
| 26 | Dialog Owl 1.0 | PolyAI | 1.9 | 69 ms | contact-center telephony |
| 27 | Qwen3-ASR Fast (Hosted) | Nari Labs | 2.0–2.6 | 49 ms | custom inference engine |
| 28 | Scribe v2 Realtime | ElevenLabs | 2.2 (AA) / 3.5–4.3 (Coval) | 71–120 ms | prior AA-WER #1 |
| 29 | resonant-1 | Reson8 | 2.3–2.6 | 146–244 ms | high-accuracy endpoint |
| 30 | MAI-Transcribe-1.5/2 | Microsoft | 2.3–2.4 (AA) | ~130 ms | 43 langs |
| 31 | Inworld STT 1.5 | Inworld AI | 2.5 | 54 ms | game/agent |
| 32 | GPT Realtime Whisper | OpenAI | 2.63 / 4.0–4.6 | 557–561 ms | accent/reverb robust |
| 33 | Chirp 3 | Google Cloud | 2.76 / 3.2–3.3 | 664–766 ms | 85+ langs |
| 34 | Amazon Transcribe Turbo | AWS | 2.87 | cloud | 100+ langs |
| 35 | Chorus | Deepdub | 2.9 | 30 ms | media/dubbing |
| 36 | Linden 1 | Speechmatics | 2.97 / 3.5–3.9 | 216–272 ms | on-prem option |
| 37 | STT RT v5/v6 | Soniox | 3.02 / 3.3 | 44–263 ms | 60+ langs |
| 38 | Gemini 3.5 Transcribe Live | Google | 3.0–3.1 | 259–361 ms | multimodal native audio |
| 39 | Ink 2 | Cartesia | 3.4 | 135–150 ms | paired TTS stack |
| 40 | Nova-3 | Deepgram | 3.78 / 5.2–5.4 | 86–119 ms | ~100 langs |
| 41 | Solaria 3 | Gladia | 3.8 | 84 ms | 100+ langs |
| 42 | Chirp 2 | Google Cloud | 3.9–4.0 | 796–892 ms | legacy USM |
| 43 | Realtime STT Agents v1 | Krisp | 4.1 | 62 ms | noise/background suppression |
| 44 | Grok STT / Voice Transcribe 2.0 | xAI | 2.5–4.3 | 104–184 ms | low-latency voice stack |
| 45 | Pulse | Smallest AI | 4.5–4.6 | 118–204 ms | compact voice-agent |
| 46 | Daytona STT | Guava | 4.9 | 336–396 ms | long-tail Coval |
| 47 | Default STT | Gradium | 5.7 | 190 ms | paired TTS |
| 48 | Solaria 1 | Gladia | 6.0 | 193 ms | earlier generation |
| 49 | Universal-Streaming | AssemblyAI | 6.4 | ~150 ms | base streaming tier |
| 50 | Flux | Deepgram | 6.6 | 108–121 ms | neural EndOfTurn |
| — | Voxtral Realtime Transcribe 3 | Mistral | not on Coval English table | sub-500 ms tier | 35+ langs, streaming diarization/context |

### 1.4 Agent A's dataset/metric audit matrix (claimed)

| Dimension | Frost framework | Global top 50 actual | Verdict |
|---|---|---|---|
| Primary dataset | LibriSpeech test-clean/test-other (full sets) | 14/16 open-weights use LibriSpeech; 0/34 commercial APIs | Exact match for open-weights SOTA; do not compare LibriSpeech WER to Coval/Cekura API numbers |
| Multi-domain | OASR 8-set (GigaSpeech, TEDLIUM, Earnings-22, AMI, CommonVoice, MLS) | NeMo, Moonshine v2, Kyutai, Qwen3, Earlybird; AA uses AgentTalk/VoxPopuli/Earnings-22 | Strong; running AMI+Earnings-22+GigaSpeech puts you on Moonshine/AA axis |
| Normalizer | frost.wer (digits/marks kept) + Whisper `EnglishTextNormalizer` | 100% of open-weights boards use Whisper `EnglishTextNormalizer`; Coval/Cekura custom | Mandatory dual-reporting; digit-kept WER differs on number-heavy sets |
| WER vs CER | Both | Only ~8% report English CER (mostly multilingual FLEURS) | Keep CER in technical report; rank on WER |
| Latency | lookahead 1.92 s, chunk 1.28 s, audio-clock lag p50/p95 2.25/3.05 s, first token 3.41 s | Open-weights: algorithmic lookahead + median word latency; commercial: end-of-speech TTFS | Critical distinction: our 2.25 s is continuous audio-clock emission lag, commercial 60–120 ms TTFS is post-utterance trailing silence after VAD/EOT — label separately |
| Speed/compute | enc RTF 0.17 / e2e 0.18 on i3-1115G4 2 CPU threads | Open-weights RTFx on H100/A100 or edge CPU RTF | Huge differentiator: 0.6B Conformer-TDT at 0.17 RTF on 2 CPU threads is competitive with edge runtimes |
| Robustness/collapse | ~2.5% raw collapse (1/40 long clips), fallback | Few papers quantify long-form collapse | Publish this (2.5%→0% with fallback) — answers frozen-weight streaming failure mode |

### 1.5 Agent A's positioning points (claimed)

1. NVIDIA's own frozen Parakeet-TDT-0.6B-v2 streaming mode degrades to 7.99% OASR avg @
   2.08 s, 22.8% @ 1.12 s; Frost U24 holds 2.46/3.31% WER (180-clip subset) at 1.92 s
   lookahead — virtually matching offline Parakeet-v2 and beating Nemotron-Speech-Streaming
   0.6B (2.32/4.84 @1.12 s) and Kyutai STT 2.6B (1.70/4.32 @2.50 s) on noisy/accented
   speech (subset caveat).
2. Accuracy sits in claimed global top ~7 of open-weights streaming models; CPU footprint
   beats GPU-bound models in that tier; sole remaining gap vs Parakeet-Unified-0.6B
   (1.12 s) and Nemotron-0.6B (0.56–1.12 s) is lookahead/emission lag.
3. #1 gate: full LibriSpeech (5,559 utterances, ~10.5 h) with Whisper `EnglishTextNormalizer`
   to lock an indisputable top-10 open-weights row, then Earnings-22/AMI-IHM for multi-domain
   and long-clip fallback validity.

---

## 2. External Agent B — "Stripped of all cheerleading"

**Claim:** "Right now, Frost U24 is not a top-10 global streaming STT model." Frost is a
CPU-efficient, buffered near-real-time transcription pipeline (~2.25–3.3 s trailing lag)
built via an inference-time workaround on frozen offline weights.

### 2.1 Latency
- 1.92 s lookahead, 2.25/3.05 s audio-clock lag p50/p95, 2.48/3.28 s wall lag, 3.41 s
  first-token latency does not qualify as low-latency streaming by 2026 standards.
- Voice agents: disqualified (human turn gaps ~200–500 ms; production budgets 80–480 ms).
- Same ~0.6B peers: Nemotron-Speech-Streaming EN 0.6B at 160 ms (2.56/5.57%) and 560 ms
  (2.46/5.07%) — 3.4–12× lower lookahead; Parakeet-Unified 0.6B 2.37% clean @320 ms
  ([70,2,2]) and 1.78/3.54% full-set @1.12 s; Moonshine Streaming Medium 245M
  1.67/4.60 @~300 ms holdback edge CPU.
- Where it fits: live lecture/meeting captions, call monitoring, local dictation notes
  where 2–3 s trailing delay is acceptable.

### 2.2 Accuracy evidence gaps
- No publishable benchmark numbers yet: 180 utterances / 3,372 words is ~3.2% of full
  LibriSpeech test-clean+other (~105,000 words); hyperparameter tuning on 60+30/180 subsets
  = leakage risk; normalizer `frost.wer` differs from Whisper `EnglishTextNormalizer`.
- Only non-LibriSpeech tests: 1 TV clip (164 words) and Monsoon6 (94 words; 6 errors =
  6.38%) — statistically noise. No measurements on AMI, GigaSpeech, CommonVoice,
  Earnings-22.

### 2.3 Architectural ceiling (as argued)
- Parakeet-TDT-0.6B-v2 trained with full-utterance bidirectional context; streaming
  without retraining uses 1.92 s future window.
- Ablation: U24 1.92 s (2.63/3.13); Q16A20 1.60 s (2.89/3.95); U16 1.28 s (3.77/3.29).
- Claim: below ~640–1000 ms lookahead, accuracy unravels because attention never learned
  without ~1.5–2.0 s right context; inference-time windowing unlikely to beat natively
  causal/multi-context models (Parakeet-Unified, Nemotron-0.6B, Zipformer) below 1.0 s.

### 2.4 Footprint & stability
- Genuinely strong: 0.6B Conformer-TDT at 0.17 enc RTF / 0.18 e2e RTF on dual-core
  i3-1115G4 with 2 CPU threads and no GPU (compare NVIDIA NeMo-Speech.cpp Q8_0
  ~0.05–0.18 RTF on 8-thread i7-11700K).
- Hurts production: 2.36 GB RSS + 6.5–8 s startup for 587 MB graph (vs sherpa-onnx
  Zipformer 70M ~200 MB RAM, <0.5 s startup, <0.05 RTF; quantized Nemotron-0.6B/
  Moonshine <600 MB RAM); 2.5% raw collapse (1 in 40 long clips) is a band-aid state-drift
  fix causing latency spikes; M8 provisional display (2.17 s first visual text, 5–10% WER)
  is slow/noisy.

### 2.5 Agent B scorecard

| Category / use case | Where Frost U24 stands | Verdict |
|---|---|---|
| Conversational voice agents (<500 ms budget) | Not viable; 3.41 s first token / 2.25–3.28 s lag breaks turn-taking | Outclassed by Nemotron-0.6B, Moonshine, Zipformer, cloud APIs |
| Resource-constrained edge streaming (<500 MB RAM) | Too heavy; 2.36 GB RSS, ~7 s cold start | Outclassed by Moonshine (34–245M), Zipformer (70M) |
| Local CPU live meeting/dictation (~2–3 s lag OK) | Potentially Top ~10–15 open-weights only if full LibriSpeech holds ~2.5/3.4% | Actual sweet spot |
| Frozen-checkpoint inference craft | Top-tier: beats NVIDIA's frozen Parakeet-v2 streaming mode (7.99% OASR @2.08 s) without touching weights | Strong engineering, needs honest full-set numbers |

### 2.6 Agent B's recommended next steps
1. Run all 5,559 LibriSpeech test-clean+other utterances plus Earnings-22 (or AMI-IHM)
   scored with Whisper `EnglishTextNormalizer` immediately.
2. Pick one lane:
   - true low latency (<500 ms): move CPU runtime work onto Nemotron-Speech-Streaming-0.6B
     or Parakeet-Unified-0.6B, or causal-mask LoRA distillation;
   - local CPU live-meeting/dictation (~2 s lag niche): quantize encoder graph to cut RSS
     below ~800 MB, fix collapse at cache/state root, publish honest full-set Pareto table.

---

## 3. External Agent C — "Honest assessment: Frost U24"

**Verdict:** **Promising research prototype — not globally benchmarked (Unranked).**

### 3.1 Context table (as reported)

| Model | LibriSpeech clean | other | Streaming config |
|---|---|---|---|
| Parakeet TDT v2 (offline) | 1.69% | 3.19% | offline |
| Parakeet-Unified (streaming) | 1.78% | 3.54% | 1.12 s |
| NVIDIA Nemotron Streaming | 2.32% | 4.84% | 1.12 s |
| NVIDIA Nemotron Streaming | 2.56% | 5.57% | 160 ms |
| Confucius4-R2T2 | 1.91% | 4.12% | 160 ms |
| **Frost U24** | **2.46%** | **3.31%** | 180-clip subset; 1.92 s lookahead |

Important caveat: context table, not valid leaderboard ranking; Frost is subset vs
full-set results; protocols/normalizers differ.

### 3.2 Most interesting competitor: Confucius4-R2T2 (netease-youdao, Nov 2026)
- Focuses on permanently committed streaming text; 160 ms chunk configuration.
- Reports LibriSpeech clean 1.91%, other 4.12%; 5.76% aggregate recognition error across
  13 EN/ZH eval sets (quality-priority streaming config).
- Reports retrospective stable-token emission lag excluding execution/queueing/network/
  rendering time — direct comparison with Frost wall-clock lag invalid.
- Links: https://huggingface.co/netease-youdao/Confucius4-R2T2

### 3.3 Latency vs RTF
- End-to-end RTF 0.18 (5.56× real time), first token 3.41 s continuous, token lag p50
  2.25 s / p95 3.05 s. RTF is not streaming latency: machine processes faster than audio
  arrives but waits for future context before committing words.
- 1.92 s lookahead + 1.28 s chunk => technically streaming, not competitive for low-latency
  voice-agent applications vs Nemotron 80/160/320/560/1120 ms and Confucius 160 ms.
- Assessment: reasonably fast buffered-streaming implementation, not a demonstrated
  low-latency streaming leader.

### 3.4 Where Frost genuinely has an advantage (Agent C table)

| Area | Assessment |
|---|---|
| Recognition accuracy | Promising, needs full-set verification |
| CPU inference | Strong (0.17 enc RTF / ~0.18 e2e RTF on i3-1115G4, 2 threads) |
| Memory footprint | Heavy (2.0–2.36 GB RSS, 587 MB graph) |
| Startup time | 6.5–8 s high |
| First-token latency | Needs improvement |
| Stable committed output | Valuable capability |
| Long-clip robustness | Needs more evidence (1 collapse/40 long clips warning; fallback useful) |
| Multidomain generalization | Not established |

### 3.5 Open ASR Leaderboard update (Agent C, as of Dec 18 2026)
- Latest observed version: **v1.20.0 (December 18, 2026)**. English short-form average uses
  **9 datasets**: AMI-Cleaned, Earnings22-Cleaned-AA-chunked, Gigaspeech-Cleaned,
  SPGISpeech, URGENT24, Voice Arena Monsoon, Voxpopuli-AA-Cleaned, Private scripted,
  Private conversational. (Different from older 8-public-dataset comparison; also has
  multilingual and long-form tracks.)
- Resources:
  - https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
  - https://github.com/huggingface/open_asr_leaderboard
  - https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
  - https://huggingface.co/netease-youdao/Confucius4-R2T2

### 3.6 Agent C priority experiments before claiming a global position

| Priority | Experiment | Why |
|---|---|---|
| 1 | Full LibriSpeech test-clean + test-other | Trustworthy accuracy |
| 2 | Both Whisper and Frost normalizers | Remove normalization ambiguity |
| 3 | Same-audio comparison vs Parakeet, Nemotron, R2T2 | Actual competitive comparison |
| 4 | WER vs 80/160/320/560/1120 ms operating points | Accuracy-latency trade-off |
| 5 | Stable-token emission lag | Real streaming responsiveness |
| 6 | AMI, GigaSpeech, Earnings22, TEDLIUM | Domain generalization |
| 7 | Official leaderboard evaluation | Externally reproducible position |

### 3.7 Agent C final verdict table

| Dimension | Evaluation |
|---|---|
| Accuracy | Promising |
| Streaming latency | Weak relative to leading systems |
| CPU efficiency | Strong |
| Memory efficiency | Needs work |
| Benchmark credibility | Incomplete |
| Research competitiveness | Not established |

> "You have demonstrated something interesting about making a strong ASR model run in a
> streaming pipeline on ordinary CPU hardware. You have not yet demonstrated that you have
> built one of the world's most accurate or lowest-latency streaming ASR models."

---

## 4. Repo cross-check against our own committed evidence

| External claim | Our repo evidence | Status |
|---|---|---|
| Frost U24 60+30 2.63/3.13; 180 2.46/3.31; TV 3.66; Monsoon6 6.38; CER 0.96–1.10/1.08–1.54 | `docs/WAVE9_BENCHMARK_REPORT.md`, `docs/STATEFUL_VALIDATION_REPORT.md` | Matches committed subsets (small n caveat) |
| 1.92 s lookahead, 1.28 s chunk, lag p50/p95 2.25/3.05 s, first token 3.41 s | `docs/WAVE9_BENCHMARK_REPORT.md` (continuous first token mean 3.259/p50 3.413; burst 3.91/4.06) | Matches (precision varies by run) |
| enc RTF 0.17 (quiet 0.156), 2 threads, i3-1115G4; e2e 0.18 | `docs/WAVE9_BENCHMARK_REPORT.md`, `docs/GRAPH_OPT_INTEGRATION_REPORT.md` | Matches; graph-opts integration measured 0.172 / quiet 0.156 |
| RSS 2.36 GB; startup 6.5–8 s | `docs/GRAPH_OPT_INTEGRATION_REPORT.md` | Matches (2.0 GB after load → 2.36 GB full cache; transient peak ~2.55 GB) |
| Raw collapse 1/40 long clips (2.5%, CI 0.4–12.9%), 2/47 incl known; detector TPR 2/2 FP 0/93+0/6; fallback overhead 0.0036 RTF | `docs/STATE*_HARDEN_REPORT.md`, `docs/WAVE9_BENCHMARK_REPORT.md` | Matches |
| M8 provisional first visual text 2.17 s vs 3.56 s committed; display WER ~5–10% | `docs/PROVISIONAL_DISPLAY_REPORT.md` | Matches (prototype 6 clips; post-integration live timing not yet in benchmark report) |
| Frozen Parakeet-v2 streaming degradation 7.99/22.8/69.6 and trained streaming peers | `docs/WAVE9_SOTA_REPORT.md` (61 sources) | Consistent; external table adds more models/claims not independently verified here |
| "No official cache-aware streaming config for Parakeet-TDT-0.6B-v2/v3" | `docs/WAVE9_TRAINED_REPORT.md` | Our check agrees; Parakeet-Unified/Realtime are separate models |
| Ablation U24 2.63/3.13; A20 2.89/3.95; U16 3.77/3.29 | `docs/LATENCY_SWEEP_REPORT.md`, `docs/COMBINED_STREAMING_SWEEP_REPORT.md` | Matches (U16/A16 noted unstable on long clips) |
| Latency metrics are not comparable to commercial TTFS / leaderboards | `docs/WAVE9_BENCHMARK_REPORT.md` caveats | We agree; always label audio-clock lag vs post-VAD TTFS |
| Full-set/Whisper-normalizer evaluation missing | `docs/WAVE9_SYNTHESIS.md` P2 | Confirmed gap; this is the #1 credibility gate |

## 5. Action items marked for the repo roadmap (added after importing these assessments)

| Priority | Item | Notes |
|---|---|---|
| P0 (credibility) | Full LibriSpeech `test-clean` + `test-other` (5,559 utts) with **both** `frost.wer` and Whisper `EnglishTextNormalizer`; same-audio offline Parakeet baseline | ~1.1 h compute on laptop estimated; gives first publishable row |
| P0 | Re-run full-set using the *post*-wave-10 P0 config (graph opts + final pass options) so benchmark matches shipped engine | tie to wave-10 P0 integration commit |
| P1 | Multi-domain: Earnings-22 (numeric/financial + ITN normalizer), AMI-IHM (spontaneous/overlap), GigaSpeech, TEDLIUM; OASR v1.20.0 9-set note | Watch normalizer conventions; report per-dataset + macro average |
| P1 | Same-audio comparisons vs Nemotron-Speech-Streaming-0.6B / Parakeet-Unified-0.6B / Confucius4-R2T2 if downloadable; report operating points at 80/160/320/560/1120 ms lookahead (our Q/A sweeps partially cover 640/1280/1600/1920 ms) | Keep Frost subset vs full-set labels explicit |
| P1 | Latency metrics: always report (a) algorithmic lookahead, (b) chunk cadence, (c) audio-clock emission lag p50/p95, (d) first-token continuous/burst, (e) optional post-VAD TTFS separately | Prevents invalid comparisons with commercial TTFS |
| P1 | Memory/startup reduction: encoder graph/RSS 2.36 GB, 6.5–8 s startup → target <~800 MB if possible; investigate evicting/quantizing weights cache or streamed loading; report RSS honestly | External peers Moonshine/Zipformer <500 MB RAM |
| P2 | Root-cause long-clip collapse rather than only detector/fallback; expand collapse-rate sample beyond 40 clips | 2.5% CI wide (0.4–12.9%) |
| P2 | Consider true low-latency lane (native streaming model on same CPU runtime / causal-mask adapter) if <500 ms latency is a product goal; keep Frost U24 as local CPU live-meeting/dictation engine | Strategic decision, not a Frost regression |

*External numbers in sections 1–3 are reported claims from the user-provided chat; verify
each primary source before citing in a paper or leaderboard submission.*
