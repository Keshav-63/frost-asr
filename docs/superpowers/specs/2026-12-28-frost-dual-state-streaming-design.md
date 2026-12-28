# Frost Dual-State Streaming Preview — Validation Design

**Date:** 2026-12-28  
**Status:** Proposed for approval; no implementation or inference authorized yet

## Intent and why

Frost's developer users want responsive word-by-word transcription and high final accuracy without model training. The measured Q8/A6 configuration already provides **4.0625% official OASR WER**, **0.141553 compute RTF**, zero empty outputs, and zero loop-4-gram detections on the 30-clip `dev_screen`, but its stable model-clock lag is **0.806 s p50 / 1.11645 s p95**.

Q8/A6 computes six lookahead encoder rows on every full hop that are currently excluded from the stable decoder stream. The proposed product direction is to expose those rows as a **revisable preview**, while preserving the existing stable transcript exactly.

The moat is an honest developer streaming experience: **fast visible preview, stable committed text, accurate final transcript, and explicit latency/stability metrics**. It is not a claim that final words are available within 0.56 seconds.

## Goals

- Produce preview tokens from the already-computed Q8/A6 lookahead rows using the same ASR model and no additional encoder pass.
- Keep preview text, preview timing, and preview statistics separate from committed/final state.
- Preserve every final committed token ID, frame, and transcript exactly.
- Measure actual preview lag, coverage, survival against later committed tokens, preview-word accuracy where a valid frozen timeline exists, revisions, and added decoder work.
- Expose a small event contract suitable for a future developer SDK: `preview_updated`, `words_committed`, and `segment_finalized`.

## Non-goals and anti-goals

- No GPU training, NeMo fine-tuning, Kaggle job, or new ASR checkpoint.
- No second ASR model, teacher, forced aligner, or runtime sidecar.
- No claim of immutable/final words within 0.56 seconds.
- No production SDK/UI rollout in this validation project.
- No locked Libri90, long27, TV, canary, or u24_paced22 evaluation.
- No conversion of model-clock timestamps into unsupported acoustic-lag claims.
- No hiding preview revisions or presenting preview text as committed text.

## Constraints

- One ~0.6B encoder + decoder + joiner at inference; the same TDT state is snapshot/restored for speculation.
- `onnxruntime==1.22.0`, two ORT threads, one encoder session, and `heavy_eval.lock` around every ORT phase.
- Memory-only patched graph construction by default; at least 2 GB free on C: before each ORT phase.
- `dev_screen` only for this validation; official OASR remains the primary final-text metric.
- Existing four-way split and locked-eval fence remain unchanged.
- Preview lag is labeled `model_clock`; independent acoustic alignment remains a separate unresolved requirement.

## Approaches considered

1. **Chosen: Q8/A6 dual-state preview.** Uses work already performed by the accurate local model; preserves final output and requires no training. Its preview quality and real latency remain to be measured.
2. **Native pretrained streamer.** Architecturally attractive, but available English OASR/stable-word/i3 evidence is missing or accuracy is materially worse.
3. **Offline Whisper plus LocalAgreement/AlignAtt.** Can provide previews and near-offline final accuracy, but repeated decoding is expensive and primary sources do not establish a 560 ms stable-word bound.
4. **GPU/API-native service.** May reduce device compute constraints, but changes Frost's local/privacy/developer-deployment proposition.
5. **Cache-aware GPU training.** Explicitly ruled out by the user.

## Validation design

### Same-model speculation

1. Capture the full E=14 encoder output before IOBinding storage can be reused, following the existing Exp1A `LookaheadEncoder` pattern.
2. Emit the stable Q=8 core tokens first using the current path.
3. Snapshot the stable TDT state.
4. Decode the six A=6 lookahead rows into a separate preview buffer with chunk/horizon/frame provenance.
5. Restore the exact stable TDT state, truncating speculative pieces and restoring predictor state, counters, and frame position.
6. Never include speculative tokens in committed text, final traces, join statistics, collapse detectors, or final OASR scoring.

The six rows cover only the first six of the next hop's eight core frames. The last two frames and short tail windows may have no preview; coverage must be reported rather than hidden.

### Event semantics

```text
preview_updated(segment_id, revision, text, frame_range, event_clock)
words_committed(segment_id, words, frame_range, event_clock)
segment_finalized(segment_id, final_text, event_clock)
```

A future UI may render preview text gray/italic and committed text solid. This validation records events and metrics; it does not build that UI.

### Required measurements

- Final committed text/token IDs/frame traces versus the saved Q8/A6 baseline, all 30 clips.
- Added speculative decoder milliseconds and total compute RTF, including controller and preview bookkeeping.
- Actual preview-event lag p50/p95 by horizon and pooled, labeled `model_clock`.
- Preview coverage and token survival against the later committed core.
- Preview revisions/retractions and visible-preview snapshots.
- Preview-word error only against a valid frozen reference timeline; otherwise null with an explicit reason.
- Empty outputs, loops, collapse flags, and any stable-lag/backlog regression.

The arithmetic `0.806 - 0.48 = 0.326 s` is only a clock-shift estimate for the furthest lookahead row. It is not an expected or promised measured preview p50.

### Validation sequence and decision gates

1. Implement with pure unit/state-isolation tests first.
2. Smoke-test one cached long clip under the ORT lock.
3. Continue to the same 30-clip `dev_screen` only if the smoke test preserves final state and produces sane events.
4. Require **30/30 final committed transcripts, token IDs, and frame traces identical** to the saved baseline.
5. Require total compute RTF **<=0.20** and no new final-text collapse.
6. Report actual preview usefulness; do not invent a survival, coverage, or preview-WER threshold after seeing the results.

This is an exploratory validation, not a product promotion. A later product decision must separately approve measured preview quality and stability. Locked evaluation remains closed.

## Deliverables

- Isolated preview capture/decoder implementation and pure tests.
- One smoke-test result and, if unlocked, one 30-clip validation result containing raw events and predictions.
- A comparison against the existing Q8/A6 baseline with explicit measured/estimated labels.
- A short recommendation: proceed to SDK design, revise the preview policy, or stop this direction.

## Left to the builder

Exact module/test names, checkpoint schema, horizon bucketing, preview-word grouping, and minimal event-record layout. These choices must not alter the stable model, final decoding decisions, split discipline, or metric boundaries.

## Size and approval

This is a **small validation project**. A full developer SDK, UI, additional model backends, and locked evaluation are separate projects requiring their own designs.
