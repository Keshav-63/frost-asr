# Earnings22-Cleaned-AA-chunked Benchmark — Frost U24 Streaming

Date: 2026-12-19. Dataset: `ArtificialAnalysis/Earnings22-Cleaned-AA-chunked` (test; 341 chunks,
6 parent earnings calls, 1.917 h / 115.0 min audio, Apache-2.0). Harness:
`experiments/earnings22_aa_bench.py`; results: `results/earnings22_aa_bench.json`;
per-chunk checkpoint: `results/regression/earnings22_aa_v1/chunks.jsonl.gz`.

## Method (per Artificial Analysis methodology)

- Each of the 341 chunk WAVs (2.3–30 s, mean 20.2 s) is streamed independently through the
  default engine: **U24** (Q=16, A=24 = 1.92 s lookahead, L=128, W=128), block-causal running
  Welford normalizer, incremental greedy TDT, `final_pass=off`, collapse Z1 fallback + zero-output
  guard active, threads=2, i3-1115G4 CPU, int8.
- Chunk transcripts are concatenated back into their parent call (by `chunk_index`), scored
  against the parent cleaned transcript, and **audio-duration-weighted across the 6 parent calls**
  (AA method). Text normalization: Whisper `EnglishTextNormalizer` (HF open_asr_leaderboard
  code). AA's official AA-WER v2.2 applies an additional custom normalizer on top of Whisper
  (symbols/codes/hyphenation variants), so this is a **Whisper-normalized proxy**, not an
  officially submitted AA-WER number.

## Results

| Parent call | Chunks | Parent dur (s) | Effective WER | Effective CER | Pure streaming WER | Edits / ref words | Fallback chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4468919_trimmed | 51 | 985 | 7.24% | 2.73% | 6.95% | 154 / 2128 | 5 |
| 4471586 | 62 | 1259 | 8.12% | 4.80% | 8.53% | 215 / 2648 | 12 |
| 4474955 | 44 | 875 | 8.84% | 4.48% | 10.18% | 152 / 1719 | 11 |
| 4475604 | 61 | 1245 | **2.64%** | 0.68% | 5.83% | 76 / 2881 | 13 |
| 4482968 | 66 | 1344 | 9.66% | 5.01% | 9.48% | 322 / 3332 | 8 |
| 4483046 | 57 | 1187 | 11.98% | 6.51% | 12.43% | 322 / 2688 | 15 |

| Aggregate | Effective (with fallback) | Pure 1-pass streaming |
|---|---:|---:|
| **AA-method duration-weighted WER** | **8.061%** | **8.885%** |
| **Pooled corpus WER** (1241 / 15,396 words) | **8.061%** | — |

## Timing

| Metric | Value |
|---|---:|
| Audio / wall | 115.0 min / 17.9 min (1073.5 s) |
| e2e RTF / enc RTF / dec RTF | **0.1560** / 0.1330 / 0.0030 |
| Chunks (encoder) | 5,564 |
| Chunk ms mean / p50 / p95 / max | 164.4 / 166.1 / 208.8 / 833.6 |
| Fallback chunks / elapsed | **64 / 341 (18.8%)**, 94.6 s |

## Findings / caveats

- **Weighted WER effective 8.06%**, pure 1-pass streaming **8.89%** on the AA-chunked Earn-22
  test set under Whisper normalizer.
- **Collapse fallback fired on 64/341 chunks (18.8%; 25.4 min of 115 min audio)** — all with
  `zero_speech_tail_cancelled`, mean duration 23.8 s; **57 of the 64 are chunks ≥ 15 s**
  (242/341 chunks are ≥ 15 s). This is the same structural zero-pad conv/attention collapse
  identified in wave 11 — long chunks are much more exposed. It inflates the effective score
  relative to strict 1-pass streaming and confirms that the **wave-11 halo / tail-4-mask
  root-cause fix should be integrated before official AA / OASR submission** (expected to move
  1-pass toward/below effective and remove fallback).
- The 6 parent transcripts differ a lot (2.64% to 11.98%); earnings calls are noisy, technical,
  multi-speaker — the harder domain behaves as expected vs LibriSpeech.
- AA's official normalizer is stricter/customized beyond Whisper; numbers here are directly
  comparable to our other Whisper-normalized evaluations, not to the official AA-WER leaderboard
  until run with their normalizer.
