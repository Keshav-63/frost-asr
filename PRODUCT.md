# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

**Explicit-brief assumption:** Developers evaluating Frost ASR locally, primarily on a laptop, who need to inspect real-time word delivery rather than only final transcript metrics.

## Product Purpose

Frost provides local English speech transcription with an immediate revisable preview, stable committed text, and an authoritative finalized transcript. The current task is a localhost web server for hands-on microphone and audio-file testing without model training.

## Positioning

**Explicit-brief assumption:** Frost's distinction is honest dual-state streaming: fast visible hypotheses remain visually and programmatically separate from stable and final output, with measured timing and revision metadata rather than a claim that every early word is final.

## Operating Context

- Local browser microphone capture and user-supplied audio-file playback.
- One active utterance at a time on the developer's machine.
- Existing validated Q8/A6 dev_screen evidence is available; live microphone quality and acoustic word-end lag are not yet measured.

## Capabilities and Constraints

- One approximately 0.6B encoder + decoder + joiner at inference; no training, runtime teacher, second ASR model, or extra encoder pass for lookahead preview.
- Preview text is revisable; committed and finalized text are separate event classes.
- ONNX Runtime 1.22.0, two threads, one encoder session, and `heavy_eval.lock` held for the live ORT server lifetime.
- Localhost-only HTTP/SSE interface. No production deployment, authentication model, locked evaluation, or acoustic-latency claim is included in this task.
- Preview and stable timings remain model-clock unless independent acoustic alignment is later added.

## Evidence on Hand

- `results/frost_q8a6_dual_state_preview.json`: 30/30 final identities, 4.0625% OASR, RTF 0.133607, preview lag 0.313 s p50 / 0.48865 s p95.
- `docs/frost_dual_state_preview/VALIDATION_REPORT.md`: validated mechanism, limitations, horizon survival, coverage, and visible revisions.
- `experiments/stateful_live_server.py`: existing microphone capture, resampling, session lifecycle, and SSE pattern to reuse.

## Product Principles

- Show preview, committed, and finalized states honestly.
- Reuse the measured single-model mechanism rather than introducing another model.
- Make local developer testing direct: open a page, start audio, inspect events and final text.
- Do not turn exploratory validation into production accuracy or latency promises.
