# Step 0.5 — direct-path cached ONNX session loader

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-23  
**Scope:** `frost/stream/stateful_encoder.py`, with pure unit tests in `tests/test_direct_path_loader.py`.

## What changed

- `_build_patched_encoder_bundle(...)` now has a private `direct_path=False` option. On an existing, valid (>10,000,000-byte) patched-ONNX cache hit, `direct_path=True` returns the cache `Path` rather than executing `cpath.read_bytes()`.
- `build_encoder_session(...)` requests that option and passes `str(cache_path)` to the existing `create_ort_session(...)`; ORT therefore loads the model directly from disk. Thread, arena, provider, graph-option, LinPos `.npz`, prefix-session, and session-tag behavior are unchanged.
- Cache misses (including calls without `cache_dir`) still run the original `_build_patched_model_ex` → `SerializeToString` → optional checker → optional atomic cache write → ORT-from-bytes route. A newly written cache is **not** switched to the direct-path route during that same call.
- `build_patched_encoder_bytes(...)` retains its public bytes-only behavior and the legacy `read_bytes()` cache-hit route because `direct_path` defaults to `False`.

## Verification

### Pure tests

`python -m pytest tests/test_direct_path_loader.py -q` → **4 passed in 0.69 s**.

Coverage:

1. Existing cache hit passes the exact path to session construction and never calls `Path.read_bytes`.
2. Both a cache miss and no-`cache_dir` call pass the exact original serialized bytes to session construction; a miss writes those same bytes to cache.
3. The public bytes API still returns the legacy cached bytes without rebuilding.
4. Direct-path and legacy-byte loaders produce the same input-model SHA-256 on a synthetic cache.

Additional selected regression run: `python -m pytest tests/test_direct_path_loader.py tests/test_relpos_slice_cache.py -q` → **12 passed in 20.00 s**. `python -m py_compile frost/stream/stateful_encoder.py tests/test_direct_path_loader.py` also succeeded. Tests mocked session construction; no ORT session or inference was used.

### Wave12 real-cache input-byte parity

Compared a streaming SHA-256 of each direct-path file with SHA-256 of the legacy `path.read_bytes()` result, one graph at a time. Cache: `%LOCALAPPDATA%\Temp\opencode\wave12\rewind_onnx_cache`.

| Cached graph | Bytes | SHA-256 (both loaders) | Result |
|---|---:|---|---|
| `stateful_encoder_la16_g4789f7f8f5_src652282309_1797237234955680000.onnx` | 586,545,005 | `3802d343ee82b78996dbef40137f86b5c8f92d011b45e72662b03ba955ae471c` | identical |
| `stateful_encoder_la16_g5bf2c955f2_src652282309_1797237234955680000.onnx` | 586,537,075 | `93965baa32c8d36d601e90d489229ed286365e19d044fe246a61ba389c26c1d9` | identical |

**Result: 2/2 cached graphs have identical input model bytes.** The cache contains two graphs, not 74 graphs; 74 is the encoder output count.

## Explicitly not measured/run

- **ORT-level 74/74 output parity was not run.** No ORT session was constructed, no encoder output was produced, and no `maxabs=0.0` smoke comparison is claimed. Input-byte identity is the verification performed here.
- **Startup time and RSS are unmeasured for this integration.** The previously validated prototype figures (~3.0 s startup and ~610 MB steady-RSS reduction in `docs/wave13_research/08_exact_compute_runtime_hardware.md` §1.4) are not presented as new measurements.
- The shared `heavy_eval.lock` was not acquired because no heavy ORT work was run. No packages were installed and no git commit/push was performed.
