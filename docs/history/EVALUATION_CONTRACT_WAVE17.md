# Wave-17 Evaluation Contract (Open ASR Leaderboard primary)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Decision

Wave-17 uses the **official Hugging Face Open ASR Leaderboard component protocol as the primary ASR
word-error metric** for LibriSpeech, dev_screen, and locked Libri90 evaluation. This is the meaningful
HF/OASR comparison required by the execution plan and preserves normal ASR case/punctuation handling.

Raw Hugging Face `evaluate.load("wer")` output is retained only as a separately labeled diagnostic.
It is **not** the gate metric: on LibriSpeech its case- and punctuation-sensitive comparison produces
approximately 96% WER for ordinary mixed-case/punctuated Parakeet output against uppercase,
unpunctuated references. That value is valid under raw HF semantics but is not the Open-ASR leaderboard
comparison and must not be used with the 4% target.

Legacy `whisper_proxy`, `frost.wer`, OASR-component, AA-duration, raw-HF, and macro-utterance metrics
remain separate units. Never substitute one for another or subtract percentages across families.

The numerical Wave-17 engineering gates (`4.0%`, `4.5%` replay unlock, and `>=2 pp` JMT-FIR
improvement) are **redeclared under official OASR WER** for new Wave-17 decisions. They are not claimed
to be numerically equivalent to old Whisper-proxy gates. U24/U24H14/sibling anchors must be rescored
from raw stored texts or rerun as controls so Pareto comparisons use OASR-on-OASR values.

## Primary scorer: official OASR components

Implementation: `experiments/wave17_eval_contract.py:oasr_wer`.

Primary sources and provenance:

- [Hugging Face Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard)
- Vendored normalizer/evaluator revision: `huggingface/open_asr_leaderboard@fc2f8dd5a42b`
- [KaldiAlign](https://github.com/pzelasko/kaldialign)

Protocol:

1. `EnglishTextNormalizer` on reference and hypothesis.
2. `kaldialign.edit_distance(..., merge_compounds=True)`; split/joined compounds such as
  `white paper` / `whitepaper` receive zero error in either direction.
3. Primary aggregation is pooled micro `(S+D+I)/ref_len`, crosschecked against
  `align_manifests` in `oasr_wer(...)`.
4. Fractions use `*_wer`; percentages use `*_wer_percent`. Macro-utterance WER is separate.

## Raw HF diagnostic

`experiments/wave17_eval_contract.py:hf_wer` implements
[Hugging Face `evaluate` WER](https://github.com/huggingface/evaluate/blob/main/metrics/wer/wer.py)
with installed `jiwer==4.0.0`:

- `process_words` + `wer_default` (strip/collapse whitespace only).
- Case and punctuation are preserved; no Whisper normalization or compound merging.
- Unit-cost word Levenshtein with pooled `(S+D+I)/(H+S+D)` aggregation.

This scorer is labeled `hf_wer`, never `hf_open_asr_leaderboard`, and is not compared numerically with
OASR or legacy Whisper-proxy values.

## Other scorer boundaries

| Metric | Usage |
|---|---|
| `hf_open_asr_leaderboard` | **Primary LibriSpeech/dev_screen/Libri90 metric** |
| `hf_wer` | Raw HF diagnostic only |
| `whisper_proxy` | Legacy comparison only; explicit normalizer, no compound merge |
| OASR + AA duration-weighted | Separate AA-method metric only, never pooled-OASR substitution |
| `frost.wer` | Internal diagnostic only |

Punctuation/case stripping is permitted only inside the **commit reconciliation algorithm**. Raw output
text is passed to each scorer according to that scorer's own documented transform.

## Mid-utterance and preview scoring

1. Audio cutoff is `prefix_end_s = now_s - h_right*0.08`. Mid-utterance ticks satisfy
  `0 < prefix_end_s < duration`; EOS/horizon-padded ticks are excluded.
2. Freeze a candidate-independent reference-word timeline before scoring. Preferred: independent
  forced alignment (`alignment_clock="acoustic_forced"`). Fallback: frozen offline-model timeline
  (`alignment_clock="model_clock"`). Never derive the timeline from each candidate's own future.
3. Score visible prefix text against only reference words due at that cutoff. Do not use the full
  future reference and do not choose the reference-prefix length by minimizing edit distance and then
  call it WER.
4. If no valid frozen timeline exists, prefix WER is null with a reason. PWER may be reported as a
  different, explicitly named metric.
5. EOS final committed WER uses the full reference and includes all uncommitted/deleted words.
6. `ticks[].observation_text` is not assumed to be the actual LA-visible snapshot. Persist visible
  text per tick or label the proxy explicitly.

## Pacing, lag, coverage, and stability

For audio tick deadlines `D_k` and work `work_k`, use a sequential work-conserving clock:

```
A_k = max(D_k, C_{k-1})
C_k = A_k + work_k
```

At 1× pace, event lag is `C_k - stream_start - event_audio_s`. Unpaced compute timestamps are not
stream time.

- Acoustic committed lag: `t_commit - t_end_forced`, reported p50/p95/max.
- Model-clock fallback is labeled `model_clock_lag_s` and is not gate-eligible acoustic lag.
- `Cov(tau)` counts committed reference words with `lag <= tau`; never-committed words remain in the
  denominator. Realtime `Cov(0.56 s)` requires paced execution and independent acoustic alignment.
- Exp 1.1 replay is unpaced, so it yields only model-clock diagnostics where valid and
  `gate_eligible=false` for acoustic/paced claims.
- UPWR/UPSR follow [Shangguan et al.](https://arxiv.org/abs/2006.01416), using actually displayed
  partials and final hypotheses; values are not clipped at 1.
- PWER follows [Bruguier et al.](https://www.bruguier.com/pub/deflickering.pdf), with min-over-
  reference-prefix only for non-final partials and ordinary full-reference alignment for the final
  partial. PWER is never compared numerically with final WER.
- Retraction rate uses displayed preview words as its denominator. Existing reference-word-based
  `retraction_per_1000` is a different field.
- ICE requires a declared frozen offline transcript anchor and alignment. Candidate-final text is not
  silently substituted for an independent offline anchor.

## Locked-eval discipline

All model/rank/lambda/window/mask/threshold choices are frozen on `calib_train`, `calib_dev`, and
`dev_screen`. Locked Libri90, long27, TV, canaries, and u24_paced22 run once afterward. Any baseline
rerun is a control measurement, not a tuning pass. Raw references and hypotheses are retained in
checkpoints so official rescoring does not require another inference run.

Tests: `tests/test_wave17_eval_contract.py` (**8 passed**), including case/punctuation normalization,
both compound directions, manifest crosscheck, real substitutions, raw-HF distinction, and pooled
aggregation.
