# Internal review — Future-Marginalized TDT Transport (FMT)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source proposal: `research/FMT_KIMI_REPORT.md` (Kimi max-effort research track).
This review separates the useful mechanism from unvalidated latency and posterior claims.

## What is genuinely new relative to the negative ledger

FMT fits corrections to **paired causal/offline joiner behavior at the same `(frame, predictor
state)`**, rather than reconstructing intermediate encoder activations. A small causal feature
vector conditions three closed-form residual experts and a mode posterior. Mixing the experts
produces a joint token–duration distribution before the existing TDT transition.

This differs from:

- Causal-CORP's independent per-layer `Y ≈ XM` activation fits.
- The closed single global 1,030-parameter logit bias, which was not conditioned on current state.
- Linear future-frame forecasting, which predicts acoustics/hidden states rather than output behavior.
- Local Agreement, because FMT changes the local TDT distribution rather than comparing previews.
- A second-model runtime, because all learned matrices would be initializers inside the same ONNX
  graph and the teacher exists only during calibration.

The local implementation facts used by the proposal are confirmed: 1,025 token logits plus blank
ID 1024, five duration logits covering 0–4 80 ms frames, a two-layer 640-wide LSTM predictor, and
independent token/duration softmax heads in the existing greedy decoder.

## Best first experiment: same-state oracle, not calibration

Before fitting random features or modes, run a diagnostic where each streaming join is replaced by
the **offline joiner output at the identical acoustic frame and identical predictor prefix**. Follow
the resulting token/duration transitions and measure whether the trajectory actually recovers offline
text.

This separates two completely different failure modes:

1. **Output-transport ceiling:** even the true same-state teacher logits cannot repair the closed-loop
   TDT trajectory. If so, fitting a residual regressor is futile.
2. **Regression problem:** the oracle recovers most offline behavior, leaving a measurable gap that a
   small closed-form map might approximate.

The oracle is calibration-only diagnostics and is not a proposed runtime teacher.

Implementation must prove acoustic-frame alignment first. Raw mel, running/offline normalization,
Q/A alignment, duration skips, and cache timestamps can otherwise make two tensors labeled `t` refer
to different audio. The predictor state must be byte/state-equivalent at each paired join.

## Claims that remain hypotheses

- **“Future-marginalized” is a modeling interpretation, not an established posterior over futures.**
  The proposal marginalizes three empirical residual modes. It does not sample or integrate actual
  future audio. The mode-predictability ablation is therefore essential.
- **Near-offline early commitment is not supported yet.** Initial use must be mutable preview only;
  no speculative FMT token enters the authoritative spine.
- **The adapter compute may be small, but the total RTF projection is unvalidated.** Approximately
  468k adapter parameters (~1.8 MiB fp32) and roughly 1 MFLOP/join are plausible. However, the
  proposal's Q5/A3 encoder estimate extrapolates `T(E)=50.4+3.14E ms` to E=8 even though that fit was
  measured on E=24..40 and is explicitly unvalidated outside it. The claimed ~0.19 steady RTF and
  ~0.52 s mean lag are budget hypotheses, not measurements.
- **A same-state logit correction can change the future trajectory.** Calibration must decode complete
  sequences on held-out data; per-join residual MSE or NLL is insufficient.
- **Three modes are optional, not assumed useful.** Compare one deterministic ridge expert against the
  mixture. If the mixture does not beat it, kill the future-posterior claim rather than renaming
  ordinary conditional logit regression as FMT.

## Required minimal ablations

1. Raw short-horizon preview, unchanged.
2. Same-state offline-joiner oracle ceiling.
3. Global constant residual baseline (already-negative reference, for diagnosis only).
4. One conditional closed-form residual expert.
5. Three-mode FMT with and without the mode posterior.
6. Token-only versus duration-only versus joint correction.
7. Easy/offline controls to detect the tiny-CORP-style generalization failure immediately.

## Promotion discipline

The primary metrics are complete-sequence Whisper-normalized WER, teacher word disagreement,
duration divergence, blank loops/empty outputs, word revisions, paced lag, E2E RTF, and peak RSS.
Activation cosine is irrelevant to promotion. A small adapter passing while the required Q/A preview
geometry misses its compute or collapse gate is not a product success.

## Current recommendation

Keep FMT as a **high-value diagnostic candidate**, not a promised solution. If selected after the
remaining research tracks arrive, implement only the same-state oracle and alignment checks first.
Do not build the full calibration pipeline unless the oracle demonstrates a substantial recoverable
sequence-level gap.
