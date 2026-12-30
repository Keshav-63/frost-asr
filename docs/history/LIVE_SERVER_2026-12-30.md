# Frost dual-state live server

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

A localhost developer console for real-time Q8/A6 transcription. It exposes three distinct states: revisable preview, committed text, and finalized transcript.

## Start

From the repository root, with the local Parakeet ONNX model directory:

```powershell
python -m experiments.frost_dual_state_live_server `
  --port 8766 `
  --model-dir "C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2"
```

Open **http://127.0.0.1:8766/** in Chrome or Edge.

- **Recognition mode**: the selector defaults to **Best accuracy ┬╖ DEVL final at stop** (`Q8A6_DEVL_utt`). Choose **Fast preview ┬╖ no EOS refinement** (`Q8A6_dual_preview`) to use the previous behavior. The selection applies to the next microphone or file session and is locked while that session is active.
- **Start microphone**: grant microphone access, speak, then select **Stop**.
- **Play audio file**: choose a browser-decodable audio file. It is streamed to the engine in real time; local playback can be muted.
- **Run interface demo**: renders five explicitly synthetic browser events. The demo uses no audio and no ASR; its labels are not transcription results.
- **Event log**: inspect the actual SSE event sequence and revisions.

Stop the server with **Ctrl+C**. The server holds `heavy_eval.lock` for its whole ORT lifetime, so do not run another heavy ORT evaluation concurrently.

## Runtime contract

- One Q8/A6 encoder session and one incremental TDT decoder.
- Two ONNX Runtime threads.
- Memory-only patched graph construction; `--cache-dir` is rejected.
- Loopback-only binding; non-loopback `--host` values are rejected.
- One active utterance at a time, with idle cleanup. Terminal event buffers remain replayable for 30 seconds after active-session release, so fast initialization failures are still visible to the browser. An unexpected SSE disconnect stops the active utterance after a two-second reconnect grace unless the client returns; idle TTL remains the fallback when no SSE was connected.
- The stable core is decoded first. The already-computed A6 lookahead rows are then speculated with TDT snapshot/restore for the revisable preview. Preview speculation adds no second encoder pass, second ASR model, training, or runtime teacher.
- With `Q8A6_DEVL_utt` selected, Stop runs the existing same-model full-utterance EOS refinement once and replaces the authoritative final transcript. This adds finalization time; fast-preview mode leaves EOS refinement off.
- The existing U24 live server and validated dual-state evaluation adapter are unchanged.

## Browser API

| Route | Contract |
|---|---|
| `POST /api/start` | JSON `{}` retains the API default `Q8A6_dual_preview`. The browser sends its selected mode, such as `{"config":"Q8A6_DEVL_utt"}`; returns a session `sid`. |
| `POST /api/audio?sid=<sid>&sr=16000` | Binary little-endian PCM16 mono. The server resamples non-16 kHz input; maximum request size is 1 MiB. |
| `GET /api/events?sid=<sid>` | Server-sent events until `done`. |
| `POST /api/stop?sid=<sid>` | Flush audio/tail state and finalize the utterance. |
| `GET /api/status?sid=<sid>` | Active session and ownership status. |
| `GET /` | Developer console. |
| `GET /dual_state_live.css` | Console styles. |
| `GET /dual_state_live.js` | Capture, SSE reconciliation, and demo logic. |
| `GET /frost-capture.worklet.js` | AudioWorklet microphone capture; ScriptProcessor fallback remains available. |

### Event semantics

- `started`: engine/session metadata.
- `words_committed`: full stable `text`, newly committed `tokens`, `revisable: false`.
- `preview_updated`: `committed_text`, revisable `preview_text`, combined `visible_text`, frame provenance, and `revisable: true`. Empty previews are valid on tails and uncovered regions.
- `segment_finalized`: authoritative final `text`, token count, and compute/audio statistics.
- `error`: a surfaced worker failure.
- `done`: stream/session cleanup complete.

Stable commit events precede their corresponding preview events. Preview decoding never mutates stable TDT state. Nonterminal next-core ranges retain their full Q8 extent; only chunks emitted by `encoder.finish()` are clamped to the final utterance extent. Clamping happens before SSE serialization, never by mutating an event after delivery. When live decoding is active, `event_wall_s` is read after stable decoding and again after preview decoding; the `alignment_clock` remains `model_clock`. These timestamps are **not acoustic word-end latency measurements**.

## Verification evidence

### Pure tests

```powershell
python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py -q
python -m ruff check frost/stream/dual_state_live.py experiments/frost_dual_state_live_server.py tests/test_frost_dual_state_live.py --output-format concise
node --check web_ui/dual_state_live.js
```

**Latest result: 37 passed.** The live tests cover event order/state isolation, terminal-only clamping before serialization, separate stable/preview completion clocks, stable decoder timing, PCM odd-byte/empty/resampling behavior through the worker, full worker tail/stats/active release, fast-failure SSE replay, disconnect and idle cleanup, fixed start validation, loopback/memory-only launch guards, static routes and Host checks, accessible UI controls, and mobile zoom/hover behavior.

`tests/dual_state_live_error_harness.mjs` runs 13 real-JavaScript scenarios inside the pytest wrapper: upload failure, stop failure, late `done`, slow microphone permission, file playback cleanup, inactive EventSource recovery, missing microphone support, raw-DSP fallback, stereo downmix behavior, complete tail upload, DEVL-default microphone start, selected fast-preview file start, selector locking/restoration, and synthetic-demo isolation.

### Real server smoke

Artifact: `results/frost_dual_state_live_server_smoke.json`.

A real model server received 1,600 PCM16 samples (100 ms digital silence at 16 kHz) through `/api/audio`, followed by `/api/stop`:

```text
started ΓåÆ words_committed ΓåÆ preview_updated ΓåÆ segment_finalized ΓåÆ done
```

Post-checks passed: 1,600 samples queued, terminal preview range clamped to `[2, 2]`, stable decoder time included in stats, preview completion clock not earlier than commit, `/favicon.ico` returned 204, and `/api/status` returned `active: null` after completion. A second real 1.4 s silence stream verified that the nonterminal next-core range remains `[8, 16)` instead of being clamped to partial audio, with ordered commit/preview completion clocks. These are tiny-clip lifecycle tests, not latency or throughput benchmarks.

DEVL selector lifecycle artifact: `results/frost_devl_live_server_smoke.json`. An explicit `Q8A6_DEVL_utt` session received the same 1,600-sample digital-silence input and produced `started.config=Q8A6_DEVL_utt`, `eos_mode=always`, `segment_finalized.stats.eos_refined=true`, `text_source=eos_single_shot_utt`, `done`, and `active=null`. The managed server shutdown released `heavy_eval.lock`. The transcript from this tiny silence input is not recognition-accuracy evidence; this check covers only the DEVL request/finalization lifecycle.

### Browser checks

- The synthetic demo rendered commit, preview, final, and done states and restored the controls.
- A 1.4 s silence WAV streamed through the real browser file-input path produced nine SSE events and released the session; no speech was expected or recognized.
- Simulated microphone denial displayed a recovery message, re-enabled file/demo controls, and released the real backend session without recording audio.
- Fresh-tab console errors: **0**. Failed requests: **0**. Favicon: **204**.
- Rendered at **1440├ù1000** and **390├ù844** with no horizontal overflow. The accessibility tree exposes labeled controls, status, transcript regions, and event log.
- JavaScript syntax check passed.

Lighthouse is unavailable in this OpenCode desktop harness, so no Lighthouse score is claimed. Mobile touch behavior still needs confirmation on physical hardware; viewport emulation does not prove real-device tap, safe-area, or microphone behavior.

## Remaining human checks and limits

- Speak through the microphone and try representative audio files to judge recognition quality on your own audio. No live speech-accuracy claim was made from silence or synthetic events.
- No acoustic-latency, preview-WER, production-readiness, or locked-evaluation claim is included.
- Preview text can revise or disappear. Do not treat it as immutable output.
- The console is a local developer tool, not an authenticated multi-user/production server.
