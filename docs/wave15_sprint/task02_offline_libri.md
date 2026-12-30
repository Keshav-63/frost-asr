# Task 0.2 — Full LibriSpeech offline int8 anchor (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source: `experiments/offline_libri_bench.py` → `results/libri_full_offline_int8.json`
(full checkpoint: `%LOCALAPPDATA%\Temp\opencode\wave15\libri_offline_ckpt`, 5,559/5,559 rows,
verified by `wave15/task02_verify.json`; git `a47ad26` + untracked bench script).

## Config

- Frozen Parakeet-TDT-0.6B-v2 **int8** ONNX (encoder/decoder/joiner), unmodified weights.
- `build_encoder_session` default graph_opts `linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`;
  `mel_frontend` per-utterance normalization → `single_shot_encode` (whole utterance, one call,
  cache_len=0, empty KV past, zero conv state) → `batch_tdt` greedy TDT.
- No chunking, no streaming state, no collapse fallback, no final pass: **offline int8 ceiling**.
- Threads=2; ORT 1.22.0; CPU only. Run in two segments from one checkpoint after a transient
  `MemoryError` caused by the streaming LinPosCache pin policy growing pinned whole-file lengths;
  resume used `linpos_pin=False` (arena=True). Outputs are independent of allocator/pin knobs.

## Scores (three contracts, kept separate — no OASR rank claimed)

| Split | n | Whisper-proxy pooled WER / CER | macro WER | frost.wer pooled | OASR-component pooled WER (I/D/S) |
|---|---|---|---|---|---|
| test-clean | 2620 | **1.6943% / 0.5070%** (898/53,000) | 2.0894% | 1.9409% | **1.3472%** (55/66/593; 714/53,000) |
| test-other | 2939 | **3.2021% / 1.1910%** (1692/52,841) | 4.0734% | 3.4137% | **2.8141%** (133/101/1253; 1487/52,841) |
| combined | 5559 | **2.4471% / 0.8434%** (2590/105,841) | 3.1383% | 2.6766% | **2.0795%** (188/167/1846; 2201/105,841) |

The Whisper-proxy contract = vendored Whisper `EnglishTextNormalizer` + plain token Levenshtein
(same as the legacy streaming proxy). `frost.wer` is the stricter in-repo normalizer/scorer.
OASR-component = official OASR alignment components (`open_asr_leaderboard` normalizer + alignment)
without submission/ranking; the alignment manifests were cross-checked against pooled edits.

## Timing / system (MEASURED)

- Combined: wall 2452.5 s for 10.745 h audio → **RTF 0.06340** (enc 0.05808, dec 0.00346, mel 0.00186);
  RTFx 15.77. Per-utt wall mean 0.441 s, p95 1.061 s.
- 242,362 TDT joins; empty hypotheses 0; fallbacks 0; runtime memory peak RSS ~2,758 MB (first
  segment), ~2,523 MB (resume segment).
- first segment (test-clean idx 0..1852) RTF ~0.068; resume segment completed test-clean and all
  test-other at RTF ~0.072 aggregate with no further errors.

## Interpretation for the next-frontier plan

- This is the **same-checkpoint offline ceiling** for streaming comparisons: streaming full-Libri
  legacy Whisper-proxy baseline was effective 2.730% / pure 3.159% (smart 2.535%), so offline int8
  at 2.447% leaves a ~0.28 pp gap to the effective full-Libri streaming number (different
  normalizer/parent-routing ledger; compare within the same scorer contract before claiming gains).
- Digit/ticker/view ITN and final pass are streaming-only post-processing and are **not** included
  in this offline anchor.
- Cross-checkpoint comparison to published fp32 Parakeet-TDT-0.6B-v2 numbers is DERIVED and only
  valid on the explicit split/normalizer contract named in the plan §1.2.
