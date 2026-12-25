# Wave-17 Evaluation Contract (HF-primary)

## Decision

Wave-17 uses **Hugging Face WER semantics as the primary word-error metric** for LibriSpeech,
dev_screen, and locked Libri90 evaluation. Existing `whisper_proxy`, `frost.wer`, OASR-component,
and AA-duration metrics are separate units and are never substituted for HF WER or used in the same
percentage-point subtraction.

The numerical Wave-17 engineering gates (`4.0%`, `4.5%` replay unlock, and `>=2 pp` JMT-FIR
improvement) are **redeclared under HF WER** for new Wave-17 decisions. They are not claimed to be
numerically equivalent to the old Whisper-proxy gates. U24/U24H14/sibling anchors must be rescored
from raw stored texts or rerun as controls so Pareto comparisons use HF-on-HF values. A separate
legacy table may preserve the old numbers for traceability.

## HF WER implementation

Primary sources:

- [Hugging Face `evaluate` WER source](https://github.com/huggingface/evaluate/blob/main/metrics/wer/wer.py)
- [Hugging Face WER card](https://github.com/huggingface/evaluate/blob/main/metrics/wer/README.md)
- [JiWER official repository](https://github.com/jitsi/jiwer)

Local implementation: `experiments/wave17_eval_contract.py`.

- Installed backend: `jiwer==4.0.0`, called through `jiwer.process_words` because the old
  `compute_measures` API is absent.
- Transform: `wer_default` (strip/collapse whitespace and split into words).
- **No lowercasing, punctuation removal, contraction/number expansion, Whisper normalization, or
  compound merging.** Case and punctuation errors count.
- Alignment: unit-cost word Levenshtein; reference is the first argument.
- Primary aggregation: pooled micro `(S+D+I)/(H+S+D)`, matching HF's default multi-utterance
  aggregation. Per-utterance macro WER is separately labeled and never the primary value.
- Fractions use `*_wer`; percentages use `*_wer_percent`.
- Empty references contribute insertions but zero reference words. Zero total reference words is an
  error, not an invented zero-WER result.

Tests: `tests/test_wave17_eval_contract.py` (**5 passed**).

## Scorer boundaries

| Metric | Usage |
|---|---|
| `hf_wer` | Primary LibriSpeech/dev_screen/Libri90 metric |
| `whisper_proxy` | Legacy comparison only, with explicit normalizer; fail loudly if unavailable |
| OASR component + `kaldialign(merge_compounds=True)` | Earnings22/Open-ASR protocol only |
| AA duration-weighted | Separate AA-method metric only |
| `frost.wer` | Internal diagnostic only; never HF/OASR |

Punctuation/case stripping is permitted only inside the **commit reconciliation algorithm**. Raw
output text is passed to HF WER without that normalization.

## Mid-utterance and preview scoring

1. Audio cutoff is `prefix_end_s = now_s - h_right*0.08`. Mid-utterance ticks satisfy
   `0 < prefix_end_s < duration`; EOS/horizon-padded ticks are excluded.
2. Freeze a candidate-independent reference-word timeline before scoring. Preferred: independent
   forced alignment (`alignment_clock="acoustic_forced"`). Fallback: a frozen offline-model timeline
   (`alignment_clock="model_clock"`). Never derive the timeline from each candidate's own future.
3. Score visible prefix text against only reference words due at that cutoff. Do not score against
   the full future reference and do not choose the reference-prefix length by minimizing edit
   distance and then call it WER.
4. If no valid frozen timeline exists, set prefix WER to null with a reason. PWER can be reported as
   a different, explicitly named metric; it is not final WER.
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
