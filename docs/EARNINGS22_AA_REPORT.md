# Earnings22-Cleaned-AA-chunked Benchmark — Frost U24 Streaming

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-19 (baseline) · updated 2026-12-21 (wave-14 rescue full run + official OASR/AA-methodology scoring). Dataset: `ArtificialAnalysis/Earnings22-Cleaned-AA-chunked` (test; 341 chunks, 6 parent earnings calls, 1.917 h / 115.0 min audio, Apache-2.0). Harness: `experiments/earnings22_aa_bench.py`; results: `results/earnings22_aa_bench.json`; per-chunk checkpoint: `results/regression/earnings22_aa_v1/chunks.jsonl.gz`.

## 2026-12-21 update — wave-14 rescue full run + official OASR / AA-methodology scoring

- **Full run:** `python experiments/earnings22_aa_bench.py --threads 2 --rescue auto` (fresh checkpoint
  `%LOCALAPPDATA%\Temp\opencode\earnings22_aa_rescue_v1_ckpt`, summary
  `results/earnings22_aa_rescue_v1.json`; same 341 chunks / 6 parents / 115.0 min audio, running
  normalizer, `final_pass=off`).
- **Official scorer:** `experiments/score_earnings22_official.py` → `results/earnings22_aa_rescue_official.json`.
  The vendored normalizer package (`experiments/whisper_normalizer/normalizer/`) is now the complete
  official `huggingface/open_asr_leaderboard@fc2f8dd5a42b` copy (`normalizer.py`,
  `english_abbreviations.py`, `data_utils.py`, `eval_utils.py`, `__init__.py` + armenian/chinese/urdu
  normalizer files; kaldialign + num2words + datasets installed). Scoring uses OASR's own
  `merge_chunked_manifest` (concatenate chunk predictions per `parent_id` by `chunk_index` against
  the AA cleaned parent transcript) and `align_manifests` / `_align_pair` (`EnglishTextNormalizer` +
  `kaldialign.edit_distance(..., merge_compounds=True)`). OASR officially registers
  `artificialanalysis/earnings22-cleaned-aa-chunked` as a chunked dataset with parent
  `ArtificialAnalysis/Earnings22-Cleaned-AA`. We report **OASR pooled** (total edits / total ref
  words) and **AA-method duration-weighted** (Σ parent_duration × parent_wer / Σ duration) WER.
- **AA-WER v2.2 caveat:** Artificial Analysis publishes the cleaned corpus and the normalizer rules
  (methodology page, version history) but not the custom normalizer code. These numbers are the
  exact official OASR normalizer/alignment on AA's cleaned corpus with AA's chunking and
  duration-weighted aggregation; they are **not** a verified/submitted AA-WER v2.2 number.

| Full Earnings22 run (341 chunks, 15,396 ref words) | OASR pooled WER | OASR dur-weighted WER | Legacy Whisper proxy pooled / dw | Edits (I/D/S) | Fallback chunks |
|---|---:|---:|---:|---:|---:|
| U24 baseline (`rescue=off`, fallback 64) | **7.645%** | **7.663%** | 8.061% / 8.064% | 1177 (159/323/695) | 64 |
| U24 baseline pure streaming (`stream_text`) | 8.496% | 8.519% | 8.879% / 8.888% | 1308 (162/443/703) | — |
| U24 wave-14 rescue (`rescue=auto`) | 7.762% | 7.792% | 8.164% / 8.180% | 1195 (166/317/712) | **20** |
| Same-model offline per-chunk (whole-file, utterance norm) | **7.281%** | **7.294%** | 7.573% / 7.583% | 1121 (121/388/612) | 0 |
| U20H old run (tail-gated halo preset) | 7.924% | 7.947% | 8.249% / 8.262% | 1220 (152/364/704) | 65 |
| U22H old run (tail-gated halo preset) | 7.872% | 7.892% | 8.249% / 8.257% | 1212 (145/360/707) | 63 |

Per-parent OASR WER (pooled per parent; duration weighting uses these × parent durations):

| Parent call | Duration (s) | Baseline effective | Wave-14 rescue | Offline per-chunk |
|---|---:|---:|---:|---:|
| 4468919_trimmed | 985.0 | 6.955% | 7.049% | 5.968% |
| 4471586 | 1259.6 | 7.779% | 7.817% | 8.157% |
| 4474955 | 874.7 | 8.726% | **9.424%** | 7.853% |
| 4475604 | 1244.6 | 1.805% | 1.874% | 1.527% |
| 4482968 | 1343.9 | 8.974% | 8.914% | 8.703% |
| 4483046 | 1193.0 | 11.979% | 12.091% | 11.496% |

**What happened on the full Earnings22 run**
- Rescue triggered on exactly the 64 baseline collapse chunks; **0 false triggers** on the other 277
  chunks. **44 accepted rescues** (41 one-stage, 3 two-stage escalation; 1110.7 s audio) and
  **20 rescue failures** (12 one-stage, 8 two-stage) that fell back whole-file after post-rescue
  validation (`rescue_failed:trailing_zero_run_2` ×14, `_4` ×3, `_3` ×1, `_6` ×1, `_7` ×1; 413.0 s).
  Final fallbacks dropped **64 → 20**; the 20 fallback outputs are word-identical to the offline
  whole-file chunk decode (0 edits).
- **Pure streaming improves strongly:** baseline pure 8.496% → rescue-run effective 7.762% pooled OASR
  (−0.734 pp; legacy 8.879% → 8.164%), with 44 chunk outputs changed and 20 fallbacks instead of 64.
- **Effective WER regresses slightly vs the fallback baseline:** OASR pooled 7.645% → 7.762%
  (**+0.117 pp**), duration-weighted 7.663% → 7.792% (+0.129 pp), legacy 8.061% → 8.164% (+0.103 pp).
  The 44 accepted rescue chunks differ from the offline whole-file decode by 153 word edits in total
  (streaming-quality vs whole-file-quality on hard 20–30 s earnings chunks); the regression is
  concentrated in parent `4474955` (OASR 8.726 → 9.424%, +12 legacy edits) with small mixed changes
  elsewhere. This is a real domain limitation of local streaming rescue, not a scoring artifact.
- Timing (host-contended run): 115.0 min audio / 19.8 min wall, e2e RTF 0.1726, enc RTF 0.1468,
  chunk mean/p50/p95/max 180.2/171.7/247.0/457.7 ms, 5,622 encoder chunks, fallback elapsed 25.1 s.

**Recommendation for OASR / AA-style reporting on Earnings22**
- Use the committed **U24 baseline `rescue=off` (fallback safety net)**: OASR official pooled
  **7.645%**, AA-method duration-weighted **7.663%** (legacy Whisper proxy 8.061%). This is the best
  effective result of the current engine on this set.
- Use `rescue=auto` only when the requirement is fallback-free streaming / fewer whole-file passes:
  it cuts fallbacks 64 → 20 and improves streaming error (8.496% → 7.762% OASR pooled), but costs
  +0.12 pp effective WER vs the fallback baseline. A future variant could gate rescue vs fallback
  by a reference-free quality signal, or allow more rescue attempts on the 20 failed chunks, before
  rescue is promoted for Earnings22 effective accuracy.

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

## Apples-to-apples offline baseline (same frozen Parakeet-TDT-0.6B-v2 int8, same 341 AA chunks)

Script `experiments/earnings22_aa_offline_baseline.py`, results
`results/earnings22_aa_bench_offline.json`, checkpoint
`results/regression/earnings22_aa_offline_v1/chunks.jsonl.gz`. Each chunk is decoded
whole-file (single-shot encoder + batch greedy TDT, utterance mel normalization)
independently, then concatenated per parent and scored exactly like the streaming run.

| Parent call | Offline per-chunk WER | Streaming effective WER | Streaming pure 1-pass WER | Eff − offline | Pure − offline | Fallback chunks |
|---|---:|---:|---:|---:|---:|---:|
| 4468919_trimmed | 6.16% | 7.24% | 6.95% | +1.08 pp | +0.80 pp | 5 |
| 4471586 | 8.31% | 8.12% | 8.53% | −0.19 pp | +0.23 pp | 12 |
| 4474955 | 8.20% | 8.84% | 10.18% | +0.64 pp | +1.98 pp | 11 |
| 4475604 | 2.22% | 2.64% | 5.83% | +0.42 pp | +3.61 pp | 13 |
| 4482968 | 9.00% | 9.66% | 9.48% | +0.66 pp | +0.48 pp | 8 |
| 4483046 | 11.53% | 11.98% | 12.43% | +0.45 pp | +0.89 pp | 15 |

| Aggregate | Offline per-chunk | Streaming effective | Streaming pure 1-pass |
|---|---:|---:|---:|
| Duration-weighted WER | **7.579%** | 8.061% (+0.48 pp) | 8.885% (+1.31 pp) |
| Pooled WER (edits / 15,396 words) | 7.573% (1,166) | 8.061% (1,241) | 8.879% (1,367) |
| Wall time / e2e RTF | 8.0 min / **0.0692** | 17.9 min / 0.1560 | — |

- **Frost streaming does NOT beat its own offline model on this data.** Same manifest,
  same int8 weights: offline 7.58%, Frost effective 8.06% (+0.48 pp, +75 parent-level
  edits), pure 1-pass 8.89% (+1.31 pp).
- **The 11.15% → 7.58% drop is the cleaned references + AA chunking, not our streaming.**
  11.15% is NVIDIA/OASR offline on the original Earnings22 test references; on AA's
  cleaned chunked manifest the *same offline model* scores 7.58%.
- Chunk-level, effective streaming text is word-identical to offline on 158/341 chunks
  (46.3%); on all 64 fallback chunks the fallback output is exactly the offline chunk
  decode (0/3,009 chunk-level edits). The whole +0.48 pp gap comes from the 277
  non-fallback streaming chunks (state-cache/lookahead/running-normalizer effects).
- `4475604` shows the collapse effect most clearly: pure streaming 5.83% → effective
  2.64% after 13 fallbacks; offline is 2.22%.

## Collapse-fix A/B (wave-10/11 conv halo, opt-in presets; default stays U24)

Full-set runs of the tail-gated window-mean conv-halo presets on the same 341 chunks (cached audio,
`--config U20H` / `--config U22H`, fresh checkpoints, `final_pass=off`, running normalizer, collapse
fallback and zero-output guard active). Results: `results/earnings22_aa_bench_u20h.json`,
`results/earnings22_aa_bench_u22h.json`; checkpoints `results/regression/earnings22_aa_{u20h,u22h}_v1/`.

| Config | Effective WER | Pure 1-pass streaming WER | Pooled eff WER | e2e RTF | enc RTF | wall | chunk mean / p95 | Fallback chunks |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| U24 baseline | **8.061%** | 8.885% | 8.061% | 0.1556 | 0.1326 | 17.9 min | 164.4 / 208.8 ms | 64 |
| U20H (A=20 + tailgate halo) | 8.258% | 8.570% | 8.249% | 0.1508 | 0.1271 | 17.3 min | 157.7 / 220.3 ms | 65 |
| U22H (A=22 + tailgate halo) | 8.253% | **8.353%** | 8.249% | **0.1405** | **0.1187** | **16.2 min** | **147.2 / 194.7 ms** | 63 |

- Both halo presets improve **pure streaming WER** (−0.32 / −0.53 pp) and speed (RTF −3.1% / −9.7%),
  but **effective WER is 0.19–0.20 pp worse** than U24 baseline: much of the streaming gain lands on
  long chunks that fallback replaces anyway (54 of 64 fallback chunks shared with identical fallback
  text), while halo drift on the remaining ~280 chunks nets +29 word edits on hard earnings audio.
- Parent effective WER (baseline → U22H): 4468919 7.24→7.42, 4471586 8.12→8.04, 4474955 8.84→9.37,
  4475604 2.64→2.64, 4482968 9.66→9.78, 4483046 11.98→12.50.
- Verdict: **do not promote halo to default on Earnings22 evidence**; U24 remains default. Halo
  presets stay opt-in (`U20H`/`U22H`/`U24H`; graph option `conv_halo`, runner modes
  `none|mean|mean_tailgate`). Full LibriSpeech after-halo run is still pending (not run).
- Harness checkpoints are now protected by `run_signature.json` (config, conv_halo, graph_opts,
  lookahead/cache) and refuse to mix rows from a different config or an unsigned older checkpoint.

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
