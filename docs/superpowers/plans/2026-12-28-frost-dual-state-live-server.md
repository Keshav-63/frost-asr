# Frost Dual-State Live Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a developer test real-time Q8/A6 dual-state transcription from a localhost browser using microphone or audio-file input.

**Architecture:** Reuse the existing stdlib HTTP/SSE lifecycle and AudioWorklet capture. A focused live worker owns `StreamingLogMel`, RunningNormalizer, one LookaheadEncoder, and one IncrementalTDT per utterance; it emits JSON-safe preview, commit, final, status, and error events without changing the validated U24 server.

**Tech Stack:** Python stdlib HTTP/SSE, NumPy, existing Frost ONNX/mel/streaming code, static HTML/CSS/JavaScript, pytest, browser verification.

**Spec:** `docs/superpowers/specs/2026-12-28-frost-dual-state-streaming-design.md` and `PRODUCT.md`

## Global Constraints

- Localhost only, one active utterance, one Q8/A6 encoder session and TDT decoder, two ORT threads, memory-only graph construction.
- Hold `heavy_eval.lock` for the live ORT server lifetime; no second ASR model, training, or extra encoder pass.
- Preview remains revisable and visually distinct; no acoustic-lag, preview-WER, production-readiness, or locked-eval claim.
- Preserve the validated dual-state adapter and U24 server unchanged.
- All browser events are JSON-safe and use actual completion timestamps with `alignment_clock="model_clock"`.

## Review Focus

- Odd-byte/empty PCM and non-16k input must not crash or corrupt mel state: Task 1 tests odd bytes, silence, and resampling.
- Speculation must not contaminate stable text or emit after finalization: Task 1 tests event order and final-state isolation.
- SSE disconnect/idle stop must clean up the active utterance: Task 1 tests lifecycle and error events.
- Browser controls must work with microphone unavailable and clearly label UI-demo events: Task 2 tests accessible file/demo paths and event labeling.
- Page must remain usable on desktop/mobile and expose preview/commit/final states: Task 3 browser checks console, layout, and interactions.

---

### Task 1: Live Event Stream and Backend

**Files:**
- Create: `frost/stream/dual_state_live.py`
- Create: `experiments/frost_dual_state_live_server.py`
- Test: `tests/test_frost_dual_state_live.py`

**Interfaces:**
- `DualStateEventStream.process(chunks, event_wall_s) -> list[dict]`
- `DualStateEventStream.finish(event_wall_s, t_expected) -> list[dict]`
- `DualLiveSession` reuses the existing `LiveSession` queue/lifecycle with a Q8/A6 worker.

- [ ] **Step 1: Write failing pure tests**
  Cover stable→preview order, six-row horizons, committed/final events, empty lookahead, no post-final events, odd PCM, resampling, fixed start validation, and JSON serialization. Use fake chunks/TDT; no ORT.
- [ ] **Step 2: Verify RED**
  Run `python -m pytest tests/test_frost_dual_state_live.py -q`; expect missing-module failures.
- [ ] **Step 3: Implement event stream and live worker**
  Reuse `speculate_lookahead`, `build_preview_event`, `ensure_event_contract`, base resampling, HTTP handler, and active-session sweeper. Hold the heavy lock for the ORT server lifetime and build Q8 with Exp1A `LookaheadEncoder`.
- [ ] **Step 4: Verify GREEN**
  Run pure tests and Ruff; expect all pass.
- [ ] **Step 5: Commit backend and tests**

### Task 2: Browser UI

**Files:**
- Create: `web_ui/dual_state_live.html`
- Create: `web_ui/dual_state_live.css`
- Create: `web_ui/dual_state_live.js`
- Test: `tests/test_frost_dual_state_live.py`

**Interfaces:**
- `/`, `/dual_state_live.css`, `/dual_state_live.js`, `/frost-capture.worklet.js`
- `/api/start`, `/api/audio?sid&sr`, `/api/stop`, `/api/events?sid`, `/api/status`

- [ ] **Step 1: Add failing static/interaction tests**
  Require labeled Start/Stop/file controls, separate preview/commit/final regions, an explicitly synthetic UI-demo path, keyboard labels, and no unsupported accuracy/latency claims.
- [ ] **Step 2: Verify RED**
  Run static tests; expect missing assets.
- [ ] **Step 3: Implement the responsive developer page**
  Use the existing system-font/quiet-tool pattern: one transcript workspace, solid committed text, gray preview, final region, actual event log, status/error recovery, and file/demo alternatives when microphone is unavailable. No fake ASR results.
- [ ] **Step 4: Verify static tests and Ruff**
- [ ] **Step 5: Commit UI and route tests**

### Task 3: Real Server and Browser Validation

**Files:**
- Create: `docs/frost_dual_state_preview/LIVE_SERVER.md`
- Test: `tests/test_frost_dual_state_live.py`

- [ ] **Step 1: Run all pure tests**
  Run both live and prior dual-state test files; expect all pass.
- [ ] **Step 2: Start the model server on port 8766**
  Use the original local model directory and memory-only Q8 graph. POST start, 100 ms PCM silence, and stop; verify started/audio/final/done and one-active-session cleanup.
- [ ] **Step 3: Verify browser behavior**
  Open `http://127.0.0.1:8766/`, check console/network, exercise the clearly labeled UI-demo stream, Start/Stop error recovery, and desktop/mobile layout. Do not claim microphone accuracy without human speech.
- [ ] **Step 4: Document launch/test steps and commit**
  Record exact command, URL, API, measured backend smoke evidence, limitations, and remaining human-microphone/acoustic checks. Commit source, tests, and docs.
