# Internal review — memory and compute research track

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Source report: `research/MEMORY_COMPUTE_REPORT.md`.

## Role in the combined plan

Closed-form FFN-width pruning is a **supporting compute/memory technique**, not an independent
causalization method. Its best use would be to widen the small-E/RTS compute budget if the fused
refresh mechanism achieves acceptable WER but slightly exceeds RTF. It should not delay the metric
repair, small-E timing, or RTS accuracy-oracle experiments.

## Proposal ranking

1. **FFN-width pruning with output reconstruction — plausible, accuracy-gated.**
   Removing intermediate FFN channels and refitting `W2` by ridge preserves the existing graph type:
   smaller MatMuls, no second model, no adapter, and no runtime teacher. Start with a conservative
   12.5% width reduction and a one-layer/offline-control diagnostic before a model-wide export.
   Calibration must use disjoint non-evaluation audio and accumulate Gram matrices rather than store
   activations.

2. **Attention-head removal with `W_o` reconstruction — secondary.**
   The graph surgery is clean, but the estimated compute gain is small and attention/head sensitivity
   may be disproportionate at chunk boundaries. Consider only if per-head reconstruction identifies a
   clear low-risk subset.

3. **Depth replacement by linear surrogates — high-risk research, not an immediate candidate.**
   Replacing a nonlinear attention/convolution block with a linear residual map is a substantial
   function change. One-layer failure closes the direction; do not begin with a four-layer removal.

4. **4-bit, frame dropping, post-hoc weight sharing, early exits, and further KV quantization.**
   No immediate credible path under ORT 1.22 and the frozen-model constraint. They require unsupported
   kernels, training, or offer negligible local benefit.

## Arithmetic and evaluation cautions

- Parameter/MAC reductions are not measured wall-clock gains. FFNs dominate parameters, but the local
  profile attributes roughly 64% of chunk compute to FFNs, not 100%. Recompute expected RTF from the
  measured encoder/decoder split after selecting the exact layers and widths.
- The report's suggestion to evaluate on “200–500 Libri90 utterances” is inconsistent with the actual
  90-utterance benchmark. Use Libri90 for the first paired gate; larger full-Libri clean/other sets
  are a later promotion gate, not additional Libri90 rows.
- Do not calibrate on Libri90, long27, TV, or canaries. Reconstruction, channel selection, ridge
  strength, and quantization ranges belong to calibration/dev splits only.
- Re-quantization can change behavior independently of pruning. Compare the unpruned re-exported INT8
  control against the pruned re-export to isolate the surgery effect.
- Smaller MatMuls are not guaranteed faster on two cores; measure actual per-op and E2E time, including
  the fixed weight-stream floor that RTS also depends on.

## Open-source replacements

Moonshine v2 Streaming is not identical to the older Moonshine models already rejected internally, so
it remains a legitimate shadow benchmark if a compatible runtime is available. Its published clean-
LibriSpeech number must not be compared directly with Libri90, and its Open-ASR average and full-
attention autoregressive decoder are significant risks. NVIDIA's 114M streaming FastConformer is
attractive for memory but its published test-other WER suggests a likely accuracy regression. Neither
is evidence of a better local Pareto point until measured with the same audio, scorer, pacing, and RTF.

## Integration rule

If RTS misses RTF by approximately 5–15% while meeting accuracy/lag, a conservative FFN-pruned variant
may be tested as an amplifier. If RTS misses accuracy, pruning is more likely to hurt than help and
should not be used to conceal that failure. Every pruned artifact requires the same offline controls,
Libri90 WER, canary, paced-lag, and peak-RSS gates as the unpruned candidate.
