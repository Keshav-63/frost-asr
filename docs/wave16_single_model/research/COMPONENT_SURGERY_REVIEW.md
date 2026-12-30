# Internal review — component surgery research track

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source report: `research/COMPONENT_SURGERY_REPORT.md`.

## What the compatibility findings actually unlock

- **Parakeet-v2 ↔ Unified/Nemotron head/tokenizer swapping is blocked.** Only 675/1,024 token strings
  overlap, 349 pieces are unique on each side, and only 20 nonblank IDs match. There is no exact vocab
  permutation.
- That mismatch does **not** by itself block a Nemotron encoder → Parakeet-v2 TDT head bridge: an
  encoder does not emit BPE IDs, and the runtime would retain the v2 decoder/joiner/tokenizer. The
  blockers are latent semantics, TDT duration calibration, measured accuracy, and compute.
- **Unified ↔ Nemotron RNNT head exchange is the cleanest diagnostic pair** because their 1,025 token
  IDs match and their encoder/predictor/joiner dimensions are reported compatible. It isolates latent
  alignment without introducing TDT duration behavior at the same time.

## Ranking within this track

### 1. G4 cache-aware Unified — strongest alternative-checkpoint fallback

Unified already has the desired accuracy ballpark; buffered left-context recomputation is its primary
local failure. Official sources confirm that naive cache passing breaks the buffered training match,
so a frozen cache graph is approximate, not an exact conversion. The third-party qvac cache-aware
implementation cited by the adversarial track is nevertheless evidence that this is more than a purely
hypothetical graph exercise. Its long-clip/third-party numbers are not local Libri90 evidence.

Keep G4 visible as a **different-checkpoint product path**, not a successful v2-weight conversion. A
local 160/320 or 160/400 experiment must measure WER, actual wall lag, RTF, and RSS on the i3. A
 diagnostic RTF below 0.3 may justify optimization, but final promotion still requires the original
0.20 target and <=4% WER; do not relax the gate silently.

### 2. Unified ↔ Nemotron head-swap diagnostic — useful science, not yet a product

This is the cheapest way to determine how much of Nemotron's measured WER comes from its encoder versus
its RNNT head/latent interface. Start with the exact-ID RNNT pair before attempting the more difficult
TDT bridge. An identity-adapter run is only a sanity control; a ridge bridge needs a fit to the chosen
teacher encoder's features on disjoint calibration audio.

A head swap does **not** change the measured encoder compute or algorithmic lookahead. Nemotron 160
still has RTF 0.870, and Nemotron 560 has measured wall lag 0.739 s and RTF 0.224. Therefore even a
large WER improvement would not by itself satisfy the product target. Proceed only with a simultaneous
credible plan for the encoder's compute/lag operating point.

### 3. Nemotron encoder → ridge → Parakeet TDT head — high-risk hybrid

This is the most literal implementation of the user's mix-and-match suggestion and is graph-feasible:
24 layers, d=1024, 80 ms frames, a small affine adapter, and the existing v2 TDT head. It is not a
low-memory improvement (the projected mixed artifact is around the current size or larger), and the
acoustic/duration ceiling is unknown. Do not download/build it merely because tensor shapes match.

Required order:

1. Audit the anomalous Nemotron-560 configuration; its measured WER being worse than 160 contradicts
   the official trend, so 5.52% is not yet a reliable encoder ceiling.
2. Run the exact-ID Unified-RNNT diagnostic first.
3. Continue to TDT only if that diagnostic materially improves accuracy and there is a feasible compute
   and lag plan. Otherwise close the hybrid without fitting a second bridge.

### 4. Cache-consistent/TDT student training — fenced GPU research only

This is a valid architecture if cloud training is later authorized, but it is not training-free and
must not consume laptop experimentation time now.

## Interaction with the leading RTS direction

Component surgery does not displace fused tail-refresh as the first v2-derived experiment. RTS directly
attacks the positive sliding-prefix mechanism's recompute cost using the existing accurate model. G4 is
the best parallel **alternative checkpoint** route; Nemotron/TDT hybrids are lower-priority diagnostics
until their accuracy and operating-point assumptions are repaired.

No direct Parakeet-v2/Unified/Nemotron weight averaging, tokenizer permutation, decoder-only latency
fix, EOU sidecar, or offline-TDT-v3 cache extraction should be reopened.
