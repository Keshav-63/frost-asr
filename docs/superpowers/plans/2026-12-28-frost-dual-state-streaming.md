# Frost Dual-State Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a same-model, revisable Q8/A6 lookahead preview while proving that the existing stable transcript remains byte-for-byte unchanged.

**Architecture:** Reuse Exp1A's full-window capture and TDT snapshot/restore pattern. Decode stable core rows first, speculate only the six lookahead rows into a separate event stream, restore all stable decoder/join state, and evaluate through the existing paced Step-3 machinery with an injected adapter.

**Tech Stack:** Python 3.11, NumPy, pytest, ONNX Runtime 1.22.0, existing Frost streaming/pacing/OASR utilities.

**Spec:** `docs/superpowers/specs/2026-12-28-frost-dual-state-streaming-design.md`

## Global Constraints

- No training, second ASR model, extra encoder pass, runtime teacher, or locked evaluation.
- One encoder session, two ORT threads, `onnxruntime==1.22.0`, memory-only graph construction, and `heavy_eval.lock` for every ORT phase.
- `dev_screen` only; final OASR uses the official Wave-17 scorer. Preview metrics are separate and `model_clock` labeled.
- Stable text/token IDs/frame traces must match `results/wave17_step3_q8a6_paced.json` on all 30 rows; total compute RTF must be `<=0.20`.
- Do not call `0.326 s` a measured result. It is only an arithmetic clock-shift example.
- Preserve raw preview events and final predictions in checkpoints. Rejected checkpoints are removed only after their JSON evidence is saved.

## Review Focus

- IOBinding output reuse could corrupt lookahead rows: Task 2 tests full-frame capture and six-row slicing before any speculation.
- TDT duration skips and short tails could cross preview boundaries: Task 1 tests skips, empty rows, and short tails with exact state restoration.
- Speculation could contaminate final tokens or join statistics: Tasks 1–2 test predictor, trace, counter, and recorder equality.
- Preview timing could be mislabeled as acoustic or stable-word lag: Task 1 tests event-time calculations and `model_clock` metadata.
- Resume/final comparison could silently accept a changed model or baseline: Task 3 tests checkpoint signatures and fail-closed final identity.

---

### Task 1: State-Safe Speculation and Pure Preview Metrics

**Files:**
- Create: `frost/stream/lookahead_preview.py`
- Test: `tests/test_frost_dual_state_preview.py`

**Interfaces:**
- Produces: `speculate_lookahead(tdt, frames, *, chunk_index, emitted_before, timer=time.perf_counter, join_recorder=None) -> PreviewBatch`
- Produces: `build_preview_event(segment_id, revision, tokens, *, encoder_start, encoder_end, next_core_start, next_core_end, event_wall_s) -> dict`
- Produces: `preview_survival(events, committed_trace) -> dict` and `final_identity(row, baseline_row) -> dict`

- [ ] **Step 1: Write failing pure tests**

Cover `test_speculate_restores_tdt_and_join_stats_after_duration_skip`, `test_speculate_empty_and_short_tail_has_no_side_effects`, `test_event_lags_use_actual_completion_wall_clock`, `test_survival_uses_lcs_inside_next_core_region`, and `test_final_identity_requires_text_ids_and_frames`. Use fake TDT/recorders; no ORT import.

- [ ] **Step 2: Run tests and verify the new module is missing**

Run: `python -m pytest tests/test_frost_dual_state_preview.py -q`
Expected: FAIL during import because `frost.stream.lookahead_preview` does not exist.

- [ ] **Step 3: Implement the pure interfaces**

`speculate_lookahead` snapshots TDT and recorder counters, feeds lookahead rows, annotates each token with `chunk_index`, `local_j`, `horizon`, global `frame`, `token`, `piece`, and `t_s`, then restores everything in `finally`. Empty input performs no feed and returns `PreviewBatch(tokens=[], decode_s=0.0)`.

`build_preview_event` records raw tokens, text, encoder/next-core spans, actual completion `event_wall_s`, `alignment_clock="model_clock"`, and per-token `lag_s=event_wall_s-t_s`. `preview_survival` computes per-event LCS token survival against committed tokens in that event's next-core region, pooled for `horizon>=0..5`. `final_identity` compares hypothesis, token IDs, and frame sequence and returns per-field booleans plus `passed`.

- [ ] **Step 4: Run the pure tests and lint**

Run: `python -m pytest tests/test_frost_dual_state_preview.py -q`
Run: `python -m ruff check frost/stream/lookahead_preview.py tests/test_frost_dual_state_preview.py --output-format concise`
Expected: all tests and lint pass.

- [ ] **Step 5: Commit**

```bash
git add frost/stream/lookahead_preview.py tests/test_frost_dual_state_preview.py
git commit -m "Add state-safe lookahead speculation and preview metrics"
```

### Task 2: Paced Adapter Integration

**Files:**
- Modify: `experiments/wave17_step3_small_e_baseline.py`
- Create: `experiments/frost_q8a6_dual_state_preview.py`
- Test: `tests/test_frost_dual_state_preview.py`

**Interfaces:**
- Adds optional `adapter_factory=None` to `evaluate_paced_item(...)`; default constructs `TinyRawMelAdapter` exactly as before.
- Produces `DualStatePreviewAdapter(s3.TinyRawMelAdapter)` with `preview_events: list[dict]` and `preview_decode_s: float`.
- Produces `evaluate_preview_item(..., baseline_by_key: dict[str, dict], clock=None)` for the existing baseline phase runner; the runner supplies it with `functools.partial`.

- [ ] **Step 1: Add failing adapter tests**

Cover `test_adapter_captures_six_rows_after_stable_core`, `test_adapter_restores_encoder_tap_and_keeps_preview_events`, and `test_evaluate_paced_item_defaults_to_stock_adapter`. Use fake chunks/adapters and monkeypatched pacing/teacher helpers, not ORT.

- [ ] **Step 2: Run the new tests and verify failure**

Run: `python -m pytest tests/test_frost_dual_state_preview.py -q`
Expected: FAIL because `DualStatePreviewAdapter` and `adapter_factory` are absent.

- [ ] **Step 3: Implement capture and paced speculation**

Add only the backward-compatible `adapter_factory` injection to Step 3. `DualStatePreviewAdapter` requires an Exp1A `LookaheadEncoder`, processes one chunk at a time through the parent adapter, then calls `speculate_lookahead` on `ch.lookahead_frames`. Record an event using the timeline's actual completion clock. Keep preview work inside the paced adapter's measured work interval and outside committed timeline records.

`evaluate_preview_item` holds the injected adapter reference, calls `s3.evaluate_paced_item`, then attaches raw `preview_events`, `preview_decode_s`, survival, and identity against the corresponding saved baseline row. It fails loudly if preview capture is missing on a full E=14 chunk.

- [ ] **Step 4: Run adapter and prior Step-3 tests**

Run: `python -m pytest tests/test_frost_dual_state_preview.py tests/test_wave17_step3_small_e_baseline.py -q`
Expected: all pass; default Step-3 behavior remains covered.

- [ ] **Step 5: Commit**

```bash
git add experiments/wave17_step3_small_e_baseline.py experiments/frost_q8a6_dual_state_preview.py tests/test_frost_dual_state_preview.py
git commit -m "Integrate dual-state preview with paced Q8/A6 adapter"
```

### Task 3: Resumable Validation Runner and Gates

**Files:**
- Modify: `experiments/frost_q8a6_dual_state_preview.py`
- Test: `tests/test_frost_dual_state_preview.py`

**Interfaces:**
- CLI: `python -m experiments.frost_q8a6_dual_state_preview [--smoke-only] [--lock-max-wait 120]`
- Outputs: `results/frost_q8a6_dual_state_preview_smoke.json` and `results/frost_q8a6_dual_state_preview.json`.
- Uses Exp1A `LookaheadEncoder` in the existing Q8 baseline phase runner with memory-only graphs and a distinct checkpoint signature.

- [ ] **Step 1: Write failing runner/gate tests**

Cover `test_smoke_selects_longest_dev_row_without_new_dataset`, `test_checkpoint_rejects_changed_preview_contract`, `test_result_fails_closed_on_final_identity_or_rtf_regression`, and `test_locked_eval_is_not_exposed`. No ORT.

- [ ] **Step 2: Run tests and verify failure**

Run: `python -m pytest tests/test_frost_dual_state_preview.py -q`
Expected: FAIL because CLI/gate assembly is absent.

- [ ] **Step 3: Implement the runner**

Reuse the split, preflight, heavy-lock, single-session guard, checkpoint, and summary patterns from `wave17_step3_q8a6_paced.py`. Load `summary.rows` from the saved Q8/A6 baseline once, index them by `key`, and pass `baseline_by_key` into `evaluate_preview_item` with `functools.partial`. `--smoke-only` selects the longest `dev_screen` item and writes the smoke output; the full run uses all 30 and can resume that same row under the identical signature. Do not run the full set when smoke final identity fails, events are malformed, or full-window preview capture is absent.

Final assembly requires 30/30 identity, no new final-text collapse, and pooled compute RTF `<=0.20`; otherwise `complete=false`, `verdict=FAIL`, and locked evaluation remains false. Include explicit measured/estimated labels and no acoustic-lag claim.

- [ ] **Step 4: Run all pure tests and lint**

Run: `python -m pytest tests/test_frost_dual_state_preview.py tests/test_wave17_step3_small_e_baseline.py -q`
Run: `python -m ruff check frost/stream/lookahead_preview.py experiments/frost_q8a6_dual_state_preview.py experiments/wave17_step3_small_e_baseline.py tests/test_frost_dual_state_preview.py --output-format concise`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add experiments/frost_q8a6_dual_state_preview.py tests/test_frost_dual_state_preview.py
git commit -m "Add resumable dual-state preview validation runner"
```

### Task 4: Smoke and 30-Clip Measured Validation

**Files:**
- Create: `results/frost_q8a6_dual_state_preview_smoke.json`
- Create: `results/frost_q8a6_dual_state_preview.json`
- Create: `docs/frost_dual_state_preview/VALIDATION_REPORT.md`

- [ ] **Step 1: Run the longest-dev-row smoke test**

Run: `python -m experiments.frost_q8a6_dual_state_preview --smoke-only --lock-max-wait 120`
Expected: one measured row, exact final identity, valid separate preview events, and no locked evaluation. If this fails, stop and preserve the failure JSON; do not start the full run.

- [ ] **Step 2: Run the full 30-clip validation only after smoke passes**

Run: `python -m experiments.frost_q8a6_dual_state_preview --lock-max-wait 120`
Expected: 30/30 final identity, no new final-text collapse, and total compute RTF `<=0.20`. Preview lag, survival, coverage, revisions, and overhead are measured results, not assumed values.

- [ ] **Step 3: Write the validation report and verify artifacts**

Summarize final identity, RTF, actual model-clock preview lag p50/p95 by horizon, survival/coverage/revisions, stable-lag impact, and the decision: proceed to SDK design, revise preview policy, or stop. Explicitly state that no independent acoustic-lag or locked-eval claim was made.

Run: `python -m pytest tests/test_frost_dual_state_preview.py tests/test_wave17_step3_small_e_baseline.py -q`
Expected: all pass and JSON gates match the report.

- [ ] **Step 4: Commit measured evidence**

```bash
git add results/frost_q8a6_dual_state_preview_smoke.json results/frost_q8a6_dual_state_preview.json docs/frost_dual_state_preview/VALIDATION_REPORT.md
git commit -m "Measure Q8/A6 dual-state preview quality and latency"
```
