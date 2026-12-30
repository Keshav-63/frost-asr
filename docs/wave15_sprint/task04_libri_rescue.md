# Task 0.4 / O-01 — Full-LibriSpeech `rescue="auto"` validation + free feature dump (MEASURED, PASS)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/full_libri_bench.py --final-pass off --rescue auto --threads 2 --feature-dump …`
(fresh checkpoint `wave15/libri_rescue_ckpt`, started 12:47, finished 14:36 IST, 129.2 min wall).
Results: `results/libri_full_rescue.json`; regression verification: `results/libri_full_rescue_verify.json`.

## Headline (5,559/5,559 utts, 10.745 h audio)

| Split | Whisper-proxy effective WER / CER | frost.wer | e2e RTF | fallbacks | rescue utts/events |
|---|---|---|---|---|---|
| test-clean | **1.87% / 0.60%** (n=2620) | 2.26% | 0.1978 | 0 | 19 / 20 |
| test-other | **3.60% / 1.41%** (n=2939) | 3.93% | 0.1897 | 0 | 12 / 12 |
| combined | **2.73429% / 1.00%** (2894/105,841 edits) | 3.0949% | **0.19374** | **0** | **31 / 32** |

- Pure `stream_text` == effective `text` on every utterance (no whole-file fallback used);
  `text_source_counts = {streaming: 5559}`, empty hypotheses 0.
- Chunks: 33,009 total; chunk ms mean 204.1, p95 373.0; collapse-cancelled 978 utts; rescue2_utts=1.
- RTF is streaming-only (final_pass off, 0 refinement wall). This host window was more contended
  than the older fixed run (0.1316/0.1606 split RTFs) — timing is MEASURED here but not a like-for-like
  quiet-window comparison.

## Gates (plan §2 Task 0.4) — all PASS

1. **fallbacks ≤ 1** → **0**.
2. **effective Whisper ≤ 2.75%** → **2.73429%**, exactly the DERIVED projection 2.7343%.
3. **0 regressions on the 5,528 non-fallback utts** → verified against the archived
   `full_libri_bench_run_v2` checkpoints: **0 text diffs, 0 worse, 0 better, edit delta 0**.
   On the 31 previously whole-file-fallback utts, 29 texts changed under local rewind rescue;
   net combined delta vs the old fallback baseline is **+5 edits (+0.0047 pp)**, i.e. rescue keeps
   essentially the same accuracy while eliminating all 31 whole-file fallbacks.

## Free feature dump (for Exp 3D H01/H04/Z1)

- `wave15/task04_full_libri_features.jsonl`: **32,995 rows** (exactly the plan's predicted chunk count
  after rescue-stale replay rows are dropped), 12.99 MB, plus `.meta.json` (run signature) and
  `.done.jsonl` (5,559 utterance completion markers).
- Every row has real `chunk_idx, utt_id, idx, n_tok, raw_mel_max_db, final_frame_norm_mean,
  joiner_p_blank_mean, token_logprob_mean` (+min, joins, frames, split); join stats came from the
  already-computed joiner logits, 0 extra ORT calls.
- Temp sidecar, not committed (13 MB); the summary and verification JSONs are committed.

Next: Phase 1 queue (Exp 1A → MT-KV canaries/Libri90 → paired digit timing) started automatically
at 14:36:37.
