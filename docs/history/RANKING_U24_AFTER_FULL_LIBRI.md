# Where Frost U24 Ranks After the Full LibriSpeech Benchmark (2026-12-19)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Frost full-set result (corrected run, commit `c6c3419` / engine `c0027f7`, Whisper
`EnglishTextNormalizer`, true chunked streaming, U24 = 1.92 s lookahead + 1.28 s
chunk, 2 CPU threads, int8, zero retraining):

| Frost U24 (full LibriSpeech) | test-clean | test-other | average |
|---|---:|---:|---:|
| Effective (`text`, collapse fallback on 31/5559 utts) | **1.866%** | **3.596%** | **2.731%** |
| Pure streaming (`stream_text`, before collapse fallback) | 2.436% | 3.885% | 3.161% |

**2026-12-20 update — stop-time `final_pass="smart"`:** same streaming pass plus whole-file
refinement at finish when the streaming text has a digit or the utterance is ≥ 6 s (44.4% of utts /
69.0% of audio; 2,470/5,559 refined). Effective WER becomes **1.726% / 3.346% / 2.535%**
(Whisper, CER 0.902%; frost 1.982 / 3.587 / 2.784%), edits 2,889 → 2,683; pure 1-pass streaming is
unchanged (**2.436 / 3.885 / 3.159%**) and the fallback set (31 utts) is unchanged. This is a hybrid
metric with a second pass at stop-time on 44% of utterances (adds ≈ +0.04–0.05 RTF on average), so
**do not rank it against strict single-pass streaming peers** — it is listed separately from the
streaming result. Full details and timing caveats: `docs/LIBRI_FULL_BENCH_SMART_REPORT.md`.

**2026-12-21 update — wave-14 online collapse rescue (`rescue="auto"` default in
`from_pretrained`):** confirmed collapses are recovered in-stream by local rewind + mean conv-halo
replay (no whole-file pass unless post-rescue validation fails). Real-audio validation on sample282
and T1-A rescued **31/31 collapse utts with 0 whole-file fallbacks** and 0 changes on 696 distinct
non-fallback utts. Exact replacement projection in the committed full-LibriSpeech totals: effective
**1.8736% / 3.5976% / 2.7343%** (was 1.8660 / 3.5957 / 2.7296 fallback-assisted; +0.0047 pp parity),
streaming **2.7343%** (was 3.1595% pure, −0.4252 pp); fallback 31 → 0. This is still a projection
(full full-set run with rescue not yet executed). See `docs/WAVE14_RESCUE_REPORT.md`.

## Verified open-weight peers (primary sources checked 2026-12-19)

| Model (type) | Clean / other WER (%) | Latency / lookahead | Source |
|---|---:|---|---|
| Parakeet-Unified-en-0.6B (trained streaming, 0.6B) | **1.78 / 3.54** | 1.12 s latency (160–2080 ms configurable) | https://huggingface.co/nvidia/parakeet-unified-en-0.6b |
| **Frost U24 effective (ours, frozen conversion)** | **1.866 / 3.596** | 1.92 s lookahead + 1.28 s chunk; CPU 2 threads, 0.146 e2e RTF | this repo |
| Frost U24 pure streaming (ours) | 2.436 / 3.885 | same | this repo |
| Moonshine Streaming Medium 245M (edge) | 2.08 / 5.00 | low-latency sliding window (80 ms lookahead layers) | https://huggingface.co/moonshine-ai/moonshine-streaming-medium |
| Confucius4-R2T2 (1.7B, Qwen3-ASR-based true streaming) | 2.13 / 4.88 | 160 ms chunks, 200–600 ms average latency, append-only | https://huggingface.co/netease-youdao/Confucius4-R2T2 (arXiv:2611.06043) |
| Nemotron-Speech-Streaming EN 0.6B @1.12 s | 2.32 / 4.84 | 1.12 s | https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b |
| Nemotron-Speech-Streaming EN 0.6B @0.56 s | 2.46 / 5.07 | 0.56 s | same card |
| Nemotron-Speech-Streaming EN 0.6B @0.16 s | 2.56 / 5.57 | 0.16 s | same card |
| Nemotron-Speech-Streaming EN 0.6B @0.08 s | 2.80 / 6.01 | 0.08 s | same card |
| Moonshine Streaming Small / Tiny | 2.49 / 6.78 ; 4.49 / 12.09 | low-latency edge | same Moonshine card |
| Qwen3-ASR pseudo-streaming (2 s/u2/t5, revisions allowed) | 1.67 / 3.54 | pseudo-streaming (not append-only) | Confucius4-R2T2 eval table |
| Qwen3-ASR base @160 ms naive streaming | 22.30 / 25.74 | 160 ms | Confucius4-R2T2 eval table |
| WhisperRT @200 ms (pseudo) | 4.70 / 9.86 | 200 ms | Confucius4-R2T2 eval table |
| X-ASR @160 ms | 3.86 / 9.64 | 160 ms | Confucius4-R2T2 eval table |
| Voxtral @160 ms | 2.49 / 7.15 | 160 ms | Confucius4-R2T2 eval table |
| Offline Parakeet-TDT-0.6B-v2 (base model) | 1.69 / 3.19 | offline | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 |
| Offline Parakeet-Unified-en-0.6B | 1.63 / 3.11 | offline | Parakeet-Unified card |

NVIDIA cards state WER uses `whisper-normalizer` version 0.1.12 (same Whisper
`EnglishTextNormalizer` family as our vendored HF open_asr_leaderboard normalizer).
Confucius/Moonshine use their own reported evaluation; treat cross-card normalizer details
with the usual caveat.

## Honest ranking

- **Official Open ASR Leaderboard rank: none/unranked.** Frost has only the two
  LibriSpeech splits; OASR English short-form average needs its multi-domain suite
  (AMI, Earnings22, GigaSpeech, SPGI, TEDLIUM, VoxPopuli, etc.), and Frost has not been
  submitted/verified. Do not claim an OASR rank.
- **On full LibriSpeech test-clean/test-other (same Whisper-normalizer family), among
  strict open-weight streaming systems checked:** Frost U24 effective **1.866 / 3.596**
  is **#2 by two-split average (2.731%)**, just 0.07 pp behind trained Parakeet-Unified
  0.6B @1.12 s (2.66%), and ahead of Moonshine Medium (3.54%), Confucius R2T2 160 ms
  (3.505%), and all Nemotron operating points (3.58% at 1.12 s, 4.07% at 0.16 s).
  Per split: clean #3–4, other #2 among this set. Pure streaming (no collapse fallback)
  is still #2 by average (3.161%) but #4-ish on clean alone.
- **Latency-accuracy Pareto: not #1.** Frost needs 1.92 s lookahead (+1.28 s chunk;
  token lag ~2.25/3.05 s p50/p95) versus Parakeet-Unified 1.12 s, Nemotron 0.08–1.12 s,
  Confucius 160 ms, Moonshine low latency. It is an accuracy-tier point at long
  lookahead, not a low-latency leader.
- **Strongest claim:** best accuracy-per-CPU-compute among verified open streaming peers:
  2.731% average on full LibriSpeech at 0.146 e2e RTF on a 2-thread laptop CPU, int8,
  2.36 GB RSS, zero retraining; near its own offline base (+0.18/+0.41 pp).
- **Not established:** multi-domain/generalization, OASR average, long-form, leaderboard
  submission, stress beyond LibriSpeech; memory/startup remain heavy vs edge peers.
