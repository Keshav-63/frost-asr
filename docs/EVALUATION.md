# Evaluation and timing contract

This page defines how Frost reports accuracy and timing. It applies to the full-LibriSpeech and locked evaluations in `results/frost_*`.

## Primary WER

Accuracy uses the official Open ASR Leaderboard component protocol:

1. `EnglishTextNormalizer` from `huggingface/open_asr_leaderboard@fc2f8dd5a42b`.
2. `kaldialign.edit_distance(..., merge_compounds=True)`.
3. Pooled micro WER: `(S + D + I) / reference_words`, cross-checked against alignment manifests.

`experiments/wave17_eval_contract.py` implements the scorer. Reported WER is for normalized words; macro-utterance WER is a separate diagnostic.

## Separate diagnostics

| Metric | Meaning |
|---|---|
| `hf_wer` | Raw `jiwer.process_words` with whitespace normalization only; case and punctuation matter. Never substitute for OASR WER. |
| `whisper_proxy` | Earlier English normalizer without compound merging; kept for continuity only. |
| `frost.wer` / `frost.cer` | Internal normalizer and character error counts. |
| OASR-normalized CER | The OASR normalizer followed by grapheme alignment; a component diagnostic, not an official OASR leaderboard column. |

## Full LibriSpeech

- `test-clean`: 2,620 utterances.
- `test-other`: 2,939 utterances.
- Total: 5,559 utterances, 10.745 hours.
- Stable text is the committed streaming output before EOS refinement.
- Final text is the DEVL output after the same-model full-utterance pass at Stop.

Every utterance writes a checkpoint row containing references, stable/final hypotheses, per-utterance error counts, preview metrics, and timing fields. Summaries are assembled from those rows; no inference is required to recompute them.

## Paced22

The locked paced set contains 12 canary clips and the first 10 Libri90 clips: 22 clips, 627 reference words. It uses a work-conserving 1× stream clock with 100 ms feed ticks and measures late feeds, preview lag, survival, visible revisions, and Stop-time EOS refinement.

Paced22 is a streaming behavior check, not a replacement for the full-set accuracy result.

## Timing

- `alignment_clock="model_clock"` and `gate_eligible=false` apply to preview and stable lag. These are model estimates, not acoustic word-end measurements.
- Independent forced alignment has not been run, so acoustic latency and preview WER are not reported.
- `wall_s` and `refine_s` are measured wall-clock times.
- Full-set compute RTF uses checkpoint timers. Unpaced `enc_s` already includes stable and preview decoding; the v2 summary therefore does not add `dec_s` and `preview_decode_s` again.
- The combined summary records the superseded v1 compute fields and the corrected v2 totals.

## Checkpoint and signature rules

- One frozen model, ONNX Runtime 1.22.0, two threads, one encoder session under `heavy_eval.lock`, memory-only graphs.
- Summaries and checkpoints must not mix different models, runtime versions, graph options, or configs.
- The v2 harness accepts only the two recorded legacy inference script hashes when every other signature field matches, preserving completed evidence without weakening model/config checks.
- A malformed trailing checkpoint record is truncated before resume; malformed middle records raise an error.

## Evaluation files

- `results/frost_full_libri_devl_eval.json`
- `results/frost_paced22_devl_eval.json`
- `results/frost_full_libri_devl_combined.json`
- `docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md` — locked Pareto results.
- `docs/history/EVALUATION_CONTRACT_WAVE17.md` — archived earlier wording.
