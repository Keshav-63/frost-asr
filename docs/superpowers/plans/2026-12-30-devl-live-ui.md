# DEVL Live UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Q8A6_DEVL_utt` the default browser recognition mode while retaining a selectable fast-preview mode, then verify, commit, push, and start the localhost console.

**Architecture:** Use the existing backend `LIVE_MODE_SPECS` and EOS implementation unchanged. Add a native HTML selector and pass its value through the browser's existing `/api/start` request; keep the empty-request API default compatible.

**Tech Stack:** Python/pytest, vanilla JavaScript/HTML/CSS, Node.js `node:test`, localhost HTTP/SSE server.

**Spec:** `docs/superpowers/specs/2026-12-30-devl-live-ui-design.md`

## Global Constraints

- Do not modify model, encoder, decoder, EOS, or backend mode-resolution behavior.
- `Q8A6_DEVL_utt` is the browser default; `Q8A6_dual_preview` remains the empty-API-request default.
- Only those two modes appear in the UI.
- Do not add acoustic-latency, preview-WER, or production-readiness claims.
- Do not include `results/frost_stage2_devl_p3z_dev_screen.raw_cache.json` in any commit.

## Review Focus

- A mode change during an active session must not alter that session: pin selector disabling in Task 1's busy-state test.
- Microphone and file paths must both send the selected config: cover each path in Task 1's Node request tests.
- The synthetic demo must remain no-ASR and must not start a backend session: extend Task 1's demo assertions.
- Empty API requests must retain `Q8A6_dual_preview`: retain the existing backend compatibility test in Task 2's Python run.
- DEVL finalization must execute only through the existing Stop/EOS path: verify `eos_mode=always`, `eos_refined=true`, and final session release in Task 2's real smoke.

---

### Task 1: Accessible two-mode browser control

**Files:**
- Modify: `web_ui/dual_state_live.html`
- Modify: `web_ui/dual_state_live.css`
- Modify: `web_ui/dual_state_live.js`
- Modify: `tests/dual_state_live_error_harness.mjs`
- Modify: `tests/test_frost_dual_state_live.py`

**Interfaces:**
- Consumes: existing `openSession()` `POST /api/start` flow and `updateControls()` busy-state logic.
- Produces: DOM control `#configSelect` with values `Q8A6_DEVL_utt` (selected) and `Q8A6_dual_preview`; request JSON `{config: ui.configSelect.value}`.

- [ ] **Step 1: Write failing browser-contract tests**

Add Node tests proving that microphone start defaults to `Q8A6_DEVL_utt`, file start honors an explicit `Q8A6_dual_preview` selection, the selector is disabled while busy and restored afterward, and demo mode sends no start request. Extend the Python HTML parser test to require a labeled `configSelect` and the two options with DEVL selected.

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `python -m pytest tests/test_frost_dual_state_live.py -q` and `node --test tests/dual_state_live_error_harness.mjs`.
Expected: the new selector/config assertions fail because the control and request selection do not exist.

- [ ] **Step 3: Implement the minimal selector and request wiring**

Add the labeled native selector and mode note, style it using existing control tokens/focus/mobile rules, add it to the JS `ui` map and busy-state disabling, and replace the hardcoded start config with the selector value. Update the Node DOM fixture to mirror the HTML default. Do not change server code.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run the same pytest and Node commands plus `node --check web_ui/dual_state_live.js`.
Expected: all focused tests pass and JavaScript syntax is valid.

- [ ] **Step 5: Commit the reviewed UI change and planning documents**

Stage only Task 1 files plus `docs/superpowers/specs/2026-12-30-devl-live-ui-design.md` and this plan. Commit with `add DEVL mode selection to live UI`.

### Task 2: Documentation and end-to-end verification

**Files:**
- Modify: `docs/frost_dual_state_preview/LIVE_SERVER.md`
- Create: generated real-server smoke evidence under `results/` only if a new smoke artifact is needed
- Verify: `experiments/frost_dual_state_live_server.py` remains unchanged

**Interfaces:**
- Consumes: Task 1's `#configSelect` behavior and the existing explicit `Q8A6_DEVL_utt` backend mode.
- Produces: documented startup/API behavior and measured real-server DEVL lifecycle evidence.

- [ ] **Step 1: Document the two browser modes**

Explain the default DEVL selection, fast-preview alternative, finalization at Stop, unchanged empty-API default, and explicit `{"config":"Q8A6_DEVL_utt"}` API usage.

- [ ] **Step 2: Run the complete relevant checks**

Run `python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py -q`, the Node error harness, `node --check web_ui/dual_state_live.js`, and the documented focused Ruff command. Record actual counts; do not reuse the old documented count.

- [ ] **Step 3: Run a real DEVL localhost smoke**

Start the server with the frozen model, explicitly start `Q8A6_DEVL_utt`, send a tiny 16 kHz PCM silence input, stop, and verify `started.config`, `eos_mode=always`, `segment_finalized.stats.eos_refined=true`, `text_source=eos_single_shot_utt`, `done`, and `active=null`. This is lifecycle evidence, not an accuracy or latency benchmark.

- [ ] **Step 4: Commit documentation and smoke evidence**

Stage only Task 2 files and commit with `document DEVL live console behavior`.

### Task 3: Preserve evaluation evidence, review, push, and launch

**Files:**
- Add: `experiments/frost_full_libri_devl_eval.py`
- Add: `results/frost_full_libri_devl_eval.json`
- Add: `results/frost_paced22_devl_eval.json`
- Add: `results/frost_full_libri_devl_combined.json`

**Interfaces:**
- Consumes: completed full-Libri/paced evaluation and the verified Tasks 1–2 branch.
- Produces: pushed branch and a running localhost console for the user.

- [ ] **Step 1: Re-run evaluation artifact checks**

Run the external DEVL unit tests and confirm full `5559/5559`, paced `22/22`, exact final-transcript identity checks, valid JSON, and no heavy lock. Do not rerun ASR inference.

- [ ] **Step 2: Review the complete diff**

Inspect `git diff --check`, tracked/untracked file scope, and the final diff. Request an independent code review and address only verified findings. Confirm the unrelated raw cache remains untracked and unstaged.

- [ ] **Step 3: Commit evaluation evidence and push**

Commit the three measured result files and evaluation harness with `add full Libri DEVL evaluation evidence`. Push the current branch to its existing `origin/frost-dual-state-streaming` upstream and report the commit hashes.

- [ ] **Step 4: Start the integrated console**

Launch `python -m experiments.frost_dual_state_live_server --port 8766 --model-dir "C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2"` in the background. Verify the URL and engine-ready state, then give the user `http://127.0.0.1:8766/` and note that the server remains running under `heavy_eval.lock`.
