# H14 (`U24H14`) integration handoff — 2026-12-23

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Exact exp2e mechanism mirrored

`experiments/exp2e_negative_control.py` does **not** run a Q16/A16 normalizer ramp. Its `run_direct` first normalizes the complete raw mel with `RunningNormalizer.set_encoder_geometry(16, 24)`, then preloads that normalized mel into a U24 encoder. Immediately before each `_run_chunk`, it sets:

- chunk 0: `Q=16`, `A=16`, `conv_halo="mean"` (`halo_scale=1.0`), so the first full window ends at mel frame 256 and has `E=T_new=32`, with 16 committed core frames;
- chunks 1+: `Q=16`, `A=24`, `conv_halo="none"` (`halo_scale=0.0`, exact zero pad), so the next full-window boundaries are 448, 576, ... and `E=T_new=40` on full chunks.

The normalizer therefore retains the steady Q16/A24 schedule throughout: block ends `128, 192, 256, 320, 448, 576, ...`. In particular, the extra 320-mel block remains after the A16 chunk-0 window. `U24H14` reproduces this with `chunk0_lookahead=16`, `chunk0_conv_halo="mean"`, and steady `lookahead=24` / `conv_halo="none"`; it does not invent a different warmup or normalizer mechanism.

Evidence remains candidate-level, not a full-set promotion: Libri90 2.3577% vs U24 2.5302% with 0 collapses, long47 2.4185% with 1/47 collapses, canaries 2.804%.

## Changes

- `frost/stream/stateful_encoder.py`
  - Added opt-in `STREAM_CONFIGS["U24H14"]` and default-off `StreamConfig` / encoder fields for chunk-0 lookahead and halo.
  - `_full_window_ready`, `_run_chunk`, tail-gated halo geometry, and the rescue driver use the chunk-index-dependent lookahead. Snapshot/restore therefore recovers A16 when rewinding to chunk 0 and A24 elsewhere.
  - The chunk-0 preset halo composes with the existing rescue callback: no rescue gives chunk-0 mean then steady zero-pad; quarantine still forces mean from the rescue rewind point onward.
  - `from_pretrained` adds the `conv_halo` graph option whenever the preset needs it, including `rescue="off"`. `rescue="auto"` still resolves to rewind on the halo-capable graph.
  - All legacy presets have both new fields set to `None`; their fixed geometry and normalization schedules are unchanged.
- `experiments/full_libri_bench.py`: `--config U24H14` is accepted through the existing shared preset factory; help now names it. No benchmark inference path was special-cased.
- `experiments/earnings22_aa_bench.py`: the existing `--config` path likewise accepts `U24H14`; help updated.
- `tests/test_h14_preset.py`: seven pure tests cover preset values, byte-for-byte equality with a fake-session reproduction of the exp2e loop, steady-normalizer alignment, rescue-auto scheduling/halo composition and rewind geometry, default-U24 bit identity against the explicit legacy constructor, `from_pretrained` graph/config wiring without ORT, and full-Libri CLI/checkpoint wiring with fake sessions.
- `tests/test_stateful_encoder.py`: preset-set expectation and its config-driven test helper include the new fields.

## Pure test results

From the repository root:

```powershell
python -m pytest tests/test_h14_preset.py tests/test_normalizer_geometry.py tests/test_feature_dump.py -q
# 21 passed in 1.01s
```

Additional targeted legacy compatibility checks (pure, no model tests):

```powershell
python -m pytest tests/test_stateful_encoder.py::TestFrontendNormalizersMask::test_provisional_configs tests/test_stateful_encoder.py::TestGraphTransformsAndFinalPassHelpers::test_halo_mode_and_graph_opt_helpers tests/test_stateful_encoder.py::TestGraphTransformsAndFinalPassHelpers::test_rescue_normalization_and_state_helpers -q
# 3 passed in 0.49s
```

`python -m py_compile` also passed for the modified engine, both benchmark CLIs, and both modified/new test files. The Python installation prints an unrelated `google_cloud_aiplatform` namespace-`.pth` startup warning and a pytest-asyncio deprecation warning; neither affected collection or results.

No ORT/model inference was run, `heavy_eval.lock` was not acquired, no packages were installed, and no git commit/push was made.

## Exact full-Libri validation command

Run from `C:\Users\Keshav suthar\Desktop\frost-asr` in PowerShell. The checkpoint path is intentionally fresh (`wave15/libri_h14_ckpt`); do not reuse another run's checkpoint directory.

```powershell
python experiments/full_libri_bench.py `
  --config U24H14 `
  --rescue auto `
  --final-pass off `
  --threads 2 `
  --out-json results/libri_full_h14.json `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\libri_h14_ckpt"
```

This uses both full splits (`test-clean,test-other`), no `--limit`, running normalization, the preset's built-in chunk-0 mean/steady zero-pad halo policy, and rescue auto. `--conv-halo` should be omitted so the preset policy is used.

## Blockers / remaining validation

No code or pure-test blocker is known. Full-Libri and Earnings22 model validation were deliberately **not run** under this task's restrictions; `results/libri_full_h14.json` and the fresh checkpoint will be produced only by the command above. Candidate promotion still depends on those measured results and the predeclared regression/fallback/rescue gates.
