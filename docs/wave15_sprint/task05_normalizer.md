# Task 0.5 — Generalized `RunningNormalizer` geometry + read-only `preview_normalize`

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## What changed

Only two files touched (no commits/pushes, no ORT/model inference, no pip installs):

1. `frost/stream/stateful_encoder.py` — `RunningNormalizer` only (L2146–L2393):
   - **L2187** `__init__`: added per-instance `_align_block = self._BLOCK` (128 default) so steady stride is configurable without changing `_ALIGN_BOUNDARIES` / `_ALIGN_BASE` / `_BLOCK`.
   - **L2191–L2240** new static helper `geometry_schedule(core_q, lookahead) -> (early_boundaries, base, block)`; **L2242–L2254** `set_encoder_geometry(core_q, lookahead)` now just applies it. Validates `Q >= 1`, `A >= 0`.
   - **L2264–L2268** `_next_boundary` uses `self._align_block` instead of the class constant `_BLOCK`.
   - **L2321–L2332** new `stats_snapshot()`: read-only dict of copies `{count, mean, m2, var}` for MT-KV.
   - **L2334–L2392** new `preview_normalize(raw_mel_tail, *, blend_tail=False)`.
   - No change to `reset`, `var`, `_process_block`, `update`, or `flush`; `_process_block` arithmetic/eps untouched.
2. `tests/test_normalizer_geometry.py` — new pure-numpy test file (356 lines, 5 tests):
   - `test_normalizer_legacy_geometry_bit_identical`: hard-coded legacy schedules + copied pre-change reference block-Welford implementation; asserts byte-identical (`tobytes()` / `np.array_equal`) outputs for U24, U20H, U22H, M8/U8 (whole-input and arbitrary chunk splits), plus default constructor == U24.
   - `test_normalizer_delta_norm_zero_for_target_geometries`: all 8×11 = 88 target `(Q, A)` pairs, 16 chunks each; checks `_next_boundary(end_mel - 1) == end_mel` and simulates feeding raw mel up to each `end_mel(c)` asserting released frame count == `end_mel`, `count == end_mel`, and `_pending` empty.
   - `test_normalizer_preview_readonly_correct_count_and_prior`: count>0 exact frozen-stat normalization, count==0 prior mean 0 / var 1, empty tail, `stats_snapshot` copy safety, `blend_tail=True` (count>0 and count==0), invalid-shape ValueError, and full spine-state snapshot unchanged before/after every call.
   - `test_normalizer_preview_chunk_split_invariance`: full-tail preview == arbitrary chunk splits == per-frame previews == direct formula, bit-exact, across 7 geometries, state unchanged.
   - `test_normalizer_preview_does_not_perturb_future_updates`: previews (frozen + blend) and snapshot mutation on one normalizer leave subsequent `update`/`flush` output byte-identical to a control normalizer.

## General alignment formula

Encoder subsampling is `SUBSAMPLE = 8`. Chunk `c` (0-based) requires normalized mel up to

```
end_mel(c) = 8 * ((c + 1) * Q + A) = T0 + c * (8 * Q)
T0         = 8 * (Q + A)      # first full encoder window (cache_len == 0)
stride     = 8 * Q            # steady-state chunk cadence in mel frames
```

For `delta_norm(c) == 0` every `end_mel(c)` must be a release boundary. General rule:

```
base  = T0 = 8 * (Q + A)           # first boundary
block = gcd(8 * Q, 128)            # 128 = historical block size; block divides 8Q
```

Since `base + k*block` contains `base + c*(8Q)` for every chunk `c`, all chunk thresholds land exactly on block ends. For target Q: Q=2→16, Q=4→32, Q=8→64, Q=12→32, Q=16→128, Q=20→32, Q=24→64, Q=32→128 (so Q=32,A=96 has base=1024, block=128, zero wait).

Early boundaries for general geometries: historical anchors `(128, 192, 256, 320)` below `base`, then the `block` grid points strictly between the last anchor (or 0) and `base`, ascending, ending at `base`. `_next_boundary(pos)` returns the first early boundary > `pos`, then `base + ((pos - base)//block + 1)*block`.

**Exact legacy schedules preserved** (special-cased in `geometry_schedule`):
- U24/U24H/U24M (16,24): `((128, 192, 256, 320), base=320, block=128)`
- U20H/U20M (16,20): `((128, 192, 256, 288), base=288, block=128)`
- U22H (16,22): `((128, 192, 256, 304), base=304, block=128)`
- M8/U8 (16,8): `((128, 192, 256, 320), base=320, block=128)` (unchanged from previous `else` branch; `delta_norm=0` because 192 and 320/448/... are boundaries).

## `preview_normalize` API

```python
def preview_normalize(self, raw_mel_tail: np.ndarray, *, blend_tail: bool = False) -> np.ndarray
```

- Input: raw/unnormalized log-mel `[128, n]` (same convention/shape validation as `update`).
- Output: `float32 [128, n]`; `[128, 0]` for `n == 0`. Same per-feature formula as `_process_block`: `(x - mean) / (sqrt(max(var, 0)) + eps)` computed in float64 then cast to float32.
- Default (`blend_tail=False`): pure read-only normalization using frozen spine `(count, mean, m2)`; never mutates `count`, `mean`, `m2`, `_pending`, geometry fields, or `eps`.
- `count == 0` with `blend_tail=False`: prior mean 0 / variance 1 → `x / (1 + eps)`.
- `blend_tail=True`: computes a local copy of the parallel-Welford update including the tail's block stats (identical math to `_process_block`, including `n0 == 0` → tail-only stats) and normalizes the tail with those local stats; spine state untouched.
- Does NOT automatically consume `self._pending`; caller passes the desired raw tail explicitly.

```python
def stats_snapshot(self) -> dict  # keys: count (int), mean, m2, var (float64[128] copies)
```

## Test command and exact pass counts

```
python -m pytest tests/test_normalizer_geometry.py tests/test_stateful_encoder.py -q -k "normalizer or final_pass_mode_normalization or zero_output_guard"
```

Result: **18 passed, 44 deselected in 0.79 s** (collected 62 items; includes 5/5 new tests in `tests/test_normalizer_geometry.py` and 13 selected existing tests in `tests/test_stateful_encoder.py`, including `test_final_pass_mode_normalization` around L1492–1534 with the L1500–1510 `_align_boundaries`/`_align_base` assertions).

## Caveats

- Legacy experimental config `U16` (Q=16, A=16) previously fell into the stock `(128,192,256,320)` schedule and was **misaligned** (`delta_norm != 0` at chunk 1). It now gets the general aligned schedule `((128, 192, 256), base=256, block=128)` so `delta_norm == 0` for target pair (16,16); its normalized values therefore change vs before. U16 is marked experimental/unreliable and is not one of the protected bit-exact configs (U24/U20H/U22H/M8/U8). U24M/U20M share geometry with U24/U20H and remain bit-exact.
- For new geometries, early boundaries keep the historical anchors below `base` plus a `block`-aligned grid to `base`; no prior output existed for those geometries, only alignment and new output determinism are tested.
- Only pure numpy tests were run; no model/ORT loading, no heavy jobs, no commits/pushes.
