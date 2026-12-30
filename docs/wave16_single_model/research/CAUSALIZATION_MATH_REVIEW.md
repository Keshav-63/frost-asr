# Internal review — causalization math research track

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source report: `research/CAUSALIZATION_MATH_REPORT.md`.

## Cross-track synthesis with FMT

The strongest common signal across the independent research tracks is to move the calibration target
from intermediate activation similarity to **TDT token/duration behavior**. FMT directly transports
joiner distributions on the causal trajectory; this track's JAW proposal instead fits a final-hidden-
state correction weighted by the frozen joiner Jacobian. They are complementary diagnostics, not two
independent reasons for optimism.

### Priority order from this track

1. **JAW / behavior-weighted calibration — potentially useful, below FMT.**
   The frozen joiner Jacobian is the right local weighting if the desired quantity is emission behavior.
   A pointwise correction could fold into an encoder/joiner projection with zero additional FLOPs.
   However, that version remains a linear final-hidden correction and may have a ceiling close to the
   failed IAR. Its teacher-forced alignment can also look good while free-running token/duration
   histories diverge. FMT's same-state causal-trajectory oracle should run first because it directly
   tests the closed-loop problem.

2. **DRT shared nonlinear residual transport — screening-only.**
   A shared low-rank basis across depth is a sensible parameter/sample reduction over 24 independent
   CORP maps, and temporal/random features are materially different from pointwise ridge. It is still
   activation reconstruction, however, and cannot establish that future-specific information is
   identifiable. Require a large residual-MSE improvement over both CORP and its linear-only ablation
   before any ONNX integration. Even then, an offline-control and complete-sequence decode gate is
   mandatory.

3. **VKV virtual future K/V — do not run in the proposed form yet.**
   Predicted virtual future keys/values overlap the previously closed virtual-Mean-KV route and the
   failed linear future forecast. Low-rank, multi-layer, multi-horizon random features are differences
   of parameterization, but not yet evidence of a different information mechanism. It remains a
   literature/speculation entry unless a written analysis demonstrates why it is not virtual Mean-KV
   and a cheap cached-activation test shows strong held-out predictability beyond mean and linear
   controls. No ORT graph build is justified before those checks.

## RRR/CCA/PLS and optimal transport

Reduced-rank regression, CCA, PLS, whitening/coloring, and Gaussian OT are useful **solvers or
parameterizations**, not standalone causalization mechanisms. They can reduce sample complexity or
provide shared bases for JAW/DRT. An affine WCT/OT map has the same fundamental inability as CORP to
recover future-specific content and should not be presented as a new model conversion result.

## Required discriminating experiments

- For every output-space method: run the FMT same-state oracle first and verify exact acoustic-frame
  and predictor-state alignment.
- Compare teacher-forced versus free-running decoding to expose off-policy gains that disappear when
  the corrected token/duration changes later states.
- Include zero/mean, global logit bias, IAR, deterministic linear, and nonlinear-only ablations.
- Use complete-sequence WER, token/duration agreement, blank loops, empty outputs, and offline-control
  preservation as primary metrics. Residual R²/MSE is only a screening metric.
- Do not use the two calibration clips from tiny CORP as evidence of generalization for a higher-
  capacity random-feature model.

## Current recommendation

Preserve JAW as a cheaper alternative to FMT's direct joiner adapter, preserve DRT as a low-priority
activation-space ablation, and hold VKV unless it clears the closed-route overlap analysis. The common
behavior-level oracle remains the cheapest way to eliminate or unlock this entire family.
