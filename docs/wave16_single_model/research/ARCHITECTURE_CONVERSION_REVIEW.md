# Internal review — architecture conversion research track

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source report: `research/ARCHITECTURE_CONVERSION_REPORT.md`.

## Immediate verdict for the training-free project

This track supplies a strong literature review but **no new immediately runnable training-free
architecture candidate**. Its three deployment plans all require learned parameters or weight updates:

- VFK requires a trained recurrent sidecar after an oracle diagnostic.
- Cyclic depth reuse requires fine-tuning for early exits and cached complements.
- Shared-boundary cache-aware conversion requires causal-convolution and encoder distillation.

They belong to the fenced GPU-research roadmap, not the current zero-backprop experiment queue.

## Fatal VFK precondition

Plan 1 assumes a cache-aware backbone with **causal depthwise convolution**. Our U24 cache-aware graph
still uses the original non-causal Parakeet convolution with explicit lookahead; caching does not make
that convolution causal. Min-phase conversion was rejected, and the 24-layer K=9 convolution cone has
96 future taps before attention is considered.

Consequently, the proposed S=4 / zero-real-right-context VFK graph cannot be built as claimed from the
current frozen backbone. An oracle using true future K/V may be scientifically interesting, but it is
not the cheapest next test: it requires solving/fencing the convolution problem and building a modified
24-layer attention graph before any sidecar question is answered. It also sits adjacent to the closed
virtual-Mean-KV family. No VFK ORT work is authorized by this review.

## Cyclic depth reuse and full re-distillation

Spiralformer-style depth rotation is a compute mechanism, not a source of missing future evidence. Its
proposed full-depth pilot already includes fine-tuning, so it is not a zero-backprop diagnostic.
Likewise, Plan 3 is the architecturally strongest long-term route precisely because it trains causal
convolutions and chunk-consistent attention; that places it in the same fenced cloud-GPU category as
MCR-RNNT/LoRA, with no laptop training allowed.

If cloud training is later authorized, the report's ordering is reasonable: establish the short-horizon
accuracy ceiling first, then invest in sidecar/depth/cache training. Plan 3 has the strongest published
architectural precedent; Plan 2 is a compute-efficiency fallback.

## Useful training-free implications

1. **Frame/token work dominates attention-slot work** at these context lengths. This supports attacking
   whole-prefix re-encoding (RTS) rather than expecting small KV-cache savings to solve RTF.
2. **A shared chunk boundary avoids depth-additive lookahead**, but it does not make the frozen weights
   accurate under that boundary. RTS can use real right context and recomputation without claiming
   exact R<=7 offline equivalence.
3. **Wall-clock lag must include compute.** A nominal 560 ms buffer has no execution headroom on the i3;
   400–480 ms geometries are more realistic. This agrees with the adversarial audit.
4. **Exact offline behavior at R<=7 is not a valid gate for an approximate product.** The meaningful
   gates are actual WER, deadline-constrained word lag, RTF, and reliability. RTS should be judged on
   those measurements rather than impossible bit-exactness against full-context inference.

## Relationship to RTS

RTS differs from all three report plans: it adds no learned predictor and does not assert that a
frozen full-context model can become exact append-only causal inference. It selectively recomputes a
short real tail with actual future audio while sharing old prefix work. That is precisely why it stays
in the training-free search space and remains the leading v2-derived candidate.

## Action

Preserve the report as the literature/architecture reference for a future fenced training track. Do
not implement VFK, cyclic early exits, causal-conv training, or full re-distillation in the current
zero-backprop queue. Continue with metric repair, small-E timing, and contiguous fused RTS validation.
