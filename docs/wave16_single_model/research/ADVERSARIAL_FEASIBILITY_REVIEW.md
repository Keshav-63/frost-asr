# Internal review — adversarial feasibility audit

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source report: `research/ADVERSARIAL_FEASIBILITY_AUDIT.md` (Neon DeepSeek max-effort track).

## Confirmed reinterpretation of Exp 1.1

The raw `results/wave16_exp11_sliding_prefix.json` evidence confirms the audit's central warning:

- `config.paced=false` and paced latency fields are null.
- The approximately 3.27–5.63% values are final/interim transcript-quality measurements under a
  prefix-local normalizer, not deadline-constrained committed-word WER.
- There are **828 EOS conflicts** across 1,416 rows. Examples show final preview text with many more
  words than `commit_text`, so the 40–54% commit WER is substantially a commitment/EOS integration
  failure rather than a pure encoder accuracy failure.
- Whole-prefix re-encoding remains too expensive (per-config RTF about 0.55–0.67, with worse long-clip
  rows).

Therefore the sliding-prefix branch is neither proven nor refuted as a 0.48 s production streamer.
It is an **accuracy oracle with broken commitment accounting and excessive compute**.

## Change in research priority

The first decisive work should address measurement and compute before another calibration family:

1. Define deadline-constrained word WER with independent reference word-end times, explicit late-word
   penalties, and EOS flushing.
2. Measure small-E encoder calls directly; the `T(E)=50.43+3.143E ms` fit was measured at E=24..40 and
   cannot be assumed at E=5..9.
3. If compute permits, prototype **fused tail-refresh sliding prefix (RTS)**: freeze old prefix state,
   refresh a short contiguous tail plus new frames in one layer-by-layer weight stream, and replace
   LA-2 with an explicit word clock/deadline policy.

This attacks the actual sliding-prefix blocker. FMT/JAW may improve emission behavior, but they do not
remove whole-prefix re-encoding, so they are secondary unless the RTS accuracy oracle fails and the
same-state joiner oracle shows a recoverable output-space gap.

## RTS technical constraints not solved by the proposal

- A full-layer refresh must initially use a **contiguous temporal tail**. Gathering arbitrary
  TDT-visited old positions through a 24-layer Conformer changes DWConv geometry and relative-position
  semantics. Sparse visited-position refresh is more credible for attention-only/top-layer processing
  than for the full convolutional stack.
- Refreshing tail queries requires rewinding and rebuilding the corresponding conv state, K/V, relative
  positions, quantization ranges, and cache indices at every layer. Prefix K/V cannot be frozen while
  accidentally allowing stale tail K/V to masquerade as refreshed values.
- New and refresh queries must be processed in one layer-by-layer call to avoid paying the full encoder
  weight-stream/fixed overhead twice.
- The one-hop word clock needs a formal rule for token span revisions, piece-to-word conversion,
  punctuation, duration zero, forced MAX_TOKENS, and final EOS flush. TDT-predicted timestamps are not
  ground-truth lag measurements.
- Top-slice compute estimates that scale the 50.4 ms fixed floor by `L_t/24` are hypotheses. ORT call
  overhead and actual weight traffic must be measured for a 2–3-layer subgraph.

## Claims to keep open rather than over-close

- The tiny CORP configuration failed, but it is not a mathematical proof that every larger or
  behavior-level calibration is impossible. It is low priority because the measured evidence is poor
  and better compute/accuracy leads now exist.
- FMT is not equivalent to the previously closed global logit bias: it is state-conditioned and
  token/duration structured. Nevertheless, it does not attack the current primary compute bottleneck.
- Cache-aware Unified/G4 is a **different-checkpoint fallback**, not a successful conversion of the v2
  weights. Because the user explicitly asked about component replacement and open-source models, keep
  it visible as an alternative product path while labeling that distinction honestly.

## Revised decision sequence

| Order | Experiment | Why it comes now |
|---:|---|---|
| 0 | Saved-tick metric/EOS replay | Zero or minimal ORT; determines the real accuracy ceiling and fixes false commit failures |
| 1 | Small-E timing microbenchmark | Kills or unlocks every RTS/FMT latency budget before model coding |
| 2 | Contiguous fused RTS prototype | Directly attacks whole-prefix recompute with the same frozen weights |
| 3 | Deadline word clock + optional TDT risk features | Produces valid committed text and measures real word lag |
| 4 | Top-slice wide refresh | Only if RTS is close on WER but needs a longer effective refresh horizon |
| Parallel diagnostic | FMT same-state joiner oracle | Optional output-space ceiling test; does not replace the compute work |

No RTS/FMT accuracy or RTF claim is a measured result yet. The immediate value of this audit is a
better experiment order and prevention of two opposite mistakes: promoting final-tick preview WER as
production streaming, or killing a good encoder mechanism because its EOS commit policy was broken.
