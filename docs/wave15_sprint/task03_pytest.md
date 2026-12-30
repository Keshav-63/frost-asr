# Task 0.3 — clean pytest checkpoint (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Command: `python -m pytest tests -q --tb=short` (repo root, 2026-12-23 ~01:55 IST, quiet host,
no heavy benchmark running concurrently).

**Result: 184 passed in 268.64 s (4:28), 0 failed, 0 errors.**

- Includes the new Wave-15 tests: `test_normalizer_geometry.py` (5), `test_feature_dump.py` (9),
  `test_mtkv_relpos_slice.py` (6), plus the model/graph tests that previously hit a host-memory
  `MemoryError`; on this quiet run the graph-transform test passed as well.
- Only warnings: the pre-existing `pytest_asyncio` deprecation notice and the unrelated
  `google_cloud_aiplatform` `.pth` import noise from the system Python.
- Log: `%LOCALAPPDATA%\Temp\opencode\wave15\task03_pytest.log`.
- **Re-check after all Wave-15 harnesses (2026-12-23 18:10): `282 passed in 152.15 s`, 0 failures**
  (adds local_agreement 23, paired timing 6, relpos cache 8, exp1d parity 14, exp2c 14, exp2 pads 33,
  exp3a 18 and the other new suites). Log: `wave15/task03_pytest_rerun.log`.

This is the verified baseline for Phase 1+ diffs; Phase 0 code checkpoint is commit `93bb891`
(plus this report). Replaces the stale `162 passed` note in older docs.
