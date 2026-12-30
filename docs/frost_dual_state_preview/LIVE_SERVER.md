# Live server

The localhost console exposes Frost's three transcript states: revisable preview, committed words, and final text. It runs on CPU with one frozen Parakeet model.

## Start

From the repository root:

```powershell
python -m experiments.frost_dual_state_live_server `
  --port 8766 `
  --model-dir "path\to\parakeet06b-v2"
```

Open **http://127.0.0.1:8766/** in Chrome or Edge.

- **Recognition mode** defaults to **Best accuracy · DEVL final at stop** (`Q8A6_DEVL_utt`). Choose **Fast preview · no EOS refinement** (`Q8A6_dual_preview`) to compare. The selected mode is locked while a microphone, file, or demo session is active.
- **Start microphone** records until **Stop**.
- **Play audio file** streams a browser-decodable file at real-time pace; local playback can be muted.
- **Run interface demo** displays synthetic browser events only. It does not use audio or ASR.
- **Event log** shows the actual SSE sequence and revisions.

Stop with **Ctrl+C**. The server holds `heavy_eval.lock` for its lifetime; do not run another heavy ORT session concurrently.

## Runtime contract

- One Q8/A6 encoder session, one incremental TDT decoder, two ONNX Runtime threads.
- Graph patching happens in memory; `--cache-dir` is rejected.
- Binding is loopback-only; non-loopback `--host` values are rejected.
- One active utterance at a time, with idle cleanup. Terminal event buffers remain replayable for 30 seconds after release. An unexpected SSE disconnect stops the active utterance after a two-second reconnect grace unless the browser returns; the idle TTL remains the fallback when no SSE was connected.
- Stable decoding runs first. Preview decoding speculates on the already-computed A6 lookahead rows via TDT snapshot/restore; it does not add an encoder pass, second ASR model, training, or runtime teacher.
- In `Q8A6_DEVL_utt`, Stop runs one same-model full-utterance encode and batch TDT decode, then replaces the authoritative final text. This adds finalization time. `Q8A6_dual_preview` skips that refinement.

## Browser API

| Route | Contract |
|---|---|
| `POST /api/start` | JSON `{}` uses the API default `Q8A6_dual_preview`. The browser sends its selected mode, for example `{"config":"Q8A6_DEVL_utt"}`. Returns a session `sid`. |
| `POST /api/audio?sid=<sid>&sr=16000` | Little-endian PCM16 mono; non-16 kHz input is resampled. Maximum request size: 1 MiB. |
| `GET /api/events?sid=<sid>` | Server-sent events until `done`. |
| `POST /api/stop?sid=<sid>` | Flush audio and tail state, then finalize the utterance. |
| `GET /api/status?sid=<sid>` | Active session and ownership state. |
| `GET /` | Console page. |
| `GET /dual_state_live.css`, `/dual_state_live.js`, `/frost-capture.worklet.js` | Console assets and AudioWorklet capture; ScriptProcessor fallback remains available. |

### Events

- `started` — session and mode metadata.
- `words_committed` — full stable `text`, new `tokens`, `revisable: false`.
- `preview_updated` — `committed_text`, revisable `preview_text`, `visible_text`, frame provenance, `revisable: true`. Empty previews are valid on tails and uncovered regions.
- `segment_finalized` — authoritative `text`, token count, and compute/audio stats.
- `error` — surfaced worker failure.
- `done` — session cleanup complete.

Stable commits precede their corresponding preview events. Preview decoding never mutates stable decoder state. Nonterminal next-core ranges keep their full Q8 extent; only terminal chunks emitted by `encoder.finish()` are clamped to the utterance extent, before SSE serialization. When live decoding is active, `event_wall_s` is read after stable decoding and again after preview decoding. `alignment_clock` is `model_clock`; these timestamps are not acoustic word-end measurements.

## Verification

```bash
python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py -q
python -m ruff check frost/stream/dual_state_live.py experiments/frost_dual_state_live_server.py tests/test_frost_dual_state_live.py
node --test tests/dual_state_live_error_harness.mjs
node --check web_ui/dual_state_live.js
```

Current results: **37 Python tests** and **13 browser-harness scenarios** pass. They cover event ordering, state isolation, terminal clamping, decoding clocks, PCM/resampling behavior, worker cleanup, SSE replay/disconnect handling, mode validation, loopback/memory-only guards, static routes, accessible controls, and mobile zoom behavior.

`results/frost_devl_live_server_smoke.json` records a real `Q8A6_DEVL_utt` lifecycle run: 100 ms of digital silence produced `eos_mode=always`, `eos_refined=true`, `text_source=eos_single_shot_utt`, `done`, `active=null`, and lock release. It is a lifecycle check, not accuracy or latency evidence.

Earlier browser verification exercised the synthetic demo, a 1.4 s silence WAV through the file input (nine SSE events), simulated microphone denial and recovery, and layouts at 1440×1000 and 390×844 with no horizontal overflow. The fresh-tab console showed zero errors and failed requests.

## Limits

- Preview text can change or disappear before finalization.
- The console is a localhost developer tool, not an authenticated or multi-user production server.
- Physical mobile behavior and real-device microphone quality still require manual testing.
- No acoustic-latency, preview-WER, or production-readiness claim is made.
