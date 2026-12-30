# DEVL live UI integration design

Date: 2026-12-30
Status: Approved (2026-12-30)

## Intent

Let the user try the measured `Q8A6_DEVL_utt` configuration in the existing localhost dual-state web console while retaining the previous fast-preview behavior for comparison.

## Goals

- Add an accessible **Recognition mode** selector with two choices:
  - `Q8A6_DEVL_utt` — **Best accuracy · DEVL final at stop**; selected by default.
  - `Q8A6_dual_preview` — **Fast preview · no EOS refinement**.
- Use the selected value in `POST /api/start` for both microphone and audio-file sessions.
- Disable the selector during starting, live, stopping, and synthetic-demo states; restore it with the other idle controls.
- Keep the existing stable, revisable-preview, and final transcript regions unchanged.
- Document how to start the server and what DEVL changes at Stop.

## Non-goals and constraints

- No model, decoder, encoder, or EOS implementation changes; the backend already supports `Q8A6_DEVL_utt` with `eos_mode="always"`.
- No change to empty `POST /api/start` requests or `DEFAULT_LIVE_CONFIG`; existing API clients retain the old default.
- No additional modes in the selector; the other experimental configurations remain API-only.
- No non-loopback deployment, authentication, production-readiness, acoustic-latency, or preview-WER claims.
- The existing DEVL EOS refinement remains a same-model full-utterance pass at Stop and may add finalization time.

## Approaches considered

1. **DEVL default plus a two-mode UI selector — selected.** Gives the user the measured best-overall mode immediately and preserves an easy fast-preview comparison without changing API defaults.
2. **Pin the browser to DEVL.** Smallest diff, but removes the ability to compare modes in the UI.
3. **Change the global server default.** Also changes empty API requests and therefore existing client behavior; unnecessary for the requested browser trial.

## Implementation outline

- `web_ui/dual_state_live.html`: add the labeled selector and a short mode-description note in the session controls.
- `web_ui/dual_state_live.css`: style the native selector consistently with existing controls, including focus, disabled, and mobile behavior.
- `web_ui/dual_state_live.js`: read the selected mode in `openSession()` and include it in the existing busy-state control management.
- `tests/dual_state_live_error_harness.mjs`: exercise the default DEVL request, explicit fast-preview selection, and selector disabled/restored behavior.
- `tests/test_frost_dual_state_live.py`: check the accessible selector contract and preserve the backend default-compatibility test.
- `docs/frost_dual_state_preview/LIVE_SERVER.md`: document the selector, explicit API configurations, and EOS finalization behavior.
- Preserve and commit the completed full-Libri/paced evaluation harness and measured result JSON files. Leave the unrelated pre-existing raw cache untracked.

## Verification

- Run focused Python and real-JavaScript tests, JavaScript syntax checking, and the relevant lint checks.
- Run a real localhost server smoke with an explicit DEVL start and verify `started.config=Q8A6_DEVL_utt`, `eos_mode=always`, finalization, and session release.
- Start the integrated server on `http://127.0.0.1:8766/` for the user after tests pass.
- Commit and push only the reviewed integration, design, evaluation harness, and measured results; do not include the unrelated pre-existing raw cache.
