# Exp 1D.1 RelPosSliceCache — wiring report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23. Repo: `C:\Users\Keshav suthar\Desktop\frost-asr`.

Status: **pure-numpy implementation and unit tests complete; integration patch generated but NOT applied.**
No ORT/model inference, `heavy_eval.lock`, pip install, git commit/push, full pytest, or benchmark was used.
No existing tracked file was edited.

## 1. Existing LinPosCache / feed path

`frost/stream/stateful_encoder.py` currently does the following:

* `_build_linpos_prefix_model()` slices the raw position buffer at
  `[5000-T_total : 5000+T_total-1]`, then runs DQL and the 24 integer projections.
  With `linpos_pt`, each output is pretransposed to `[1,8,128,2*T_total-1]`.
* `LinPosCache.get_with_timing(T_total)` caches by **`T_total`** (not by E).
  A miss runs the prefix ORT session and stores 24 C-contiguous arrays.
* The pin policy is `T_total = pin_base + k*pin_mod`; the encoder sets
  `pin_base=Q+A`, `pin_mod=Q`. U24 therefore pins `40,56,...,168` (up to 9 entries).
  Other shapes use a 2-entry tail LRU. Thus steady MT-KV probes `156,160,164`
  cyclically evict one another, while commit `168` remains pinned.
* `StatefulParakeetEncoder._run_chunk()` obtains `lpo` at the current
  `get_with_timing(T_total)` call, validates full `P_T` shapes, optionally calls
  `LinPosTrimmer.trim_array(arr,T_total,E)`, and fills `linear_pos_0..23` feeds.
  The trimmer supplies the used prefix `M=T_total+E-1`, but only **after** the
  direct per-T projection has already been computed/cached.
* IOBinding output slots are separately keyed by `(E,T_total)` with a 2-key LRU.
  This Exp 1D.1 patch does not change that policy.

For bounded U24/MT-KV, `T_max = cache_window + core_q + lookahead = 128+16+24 = 168`.

## 2. New standalone design

New module: `frost/stream/relpos_slice_cache.py`.

`RelPosSliceCache(P_max, max_entries=4, max_cache_bytes=None)` accepts either one
pretransposed float32 C-contiguous `P_max` or a non-empty sequence (normally 24
layers). It infers `T_max` from `[1,8,128,2*T_max-1]` and returns the same
single-array/list structure.

For `T_total=past_len+E`:

```text
start = T_max - T_total = E_max - E       # when T_max=past_len+E_max
full  = P_max[..., start : start + 2*T_total - 1]
used  = P_max[..., start : start + T_total + E - 1]
M     = T_total + E - 1
```

API:

* `get(E,T_total,used=True)` returns an exact ndarray/list, or `None` for direct compute.
* `get_with_status(E,T_total,used=True)` returns `(slice_or_None,direct_compute_flag)`.
* Valid `T_total < 8` and `T_total > T_max` requests return `None`; invalid
  geometries (`E<1`, `T_total<E`) raise `ValueError`.
* Every returned slice is a new C-contiguous float32 array suitable for ORT CPU
  feeds. A geometry LRU avoids repeat copies. Both entry count and optional byte
  count are bounded; oversized entries are returned but not retained. Eviction
  cannot invalidate arrays already handed to callers.
* The maximal buffers and slice LRU persist until `clear()`; `clear()` drops only
  materialized slices, not `P_max` or cumulative counters. Operations are locked.

Stats deliberately distinguish two kinds of “miss”:

* `hits/misses`: served from `P_max` / refused for direct compute.
* `lru_hits/lru_misses`: reused / newly materialized a contiguous slice.
* Also exposed: `direct_compute`, `materializations`, `evictions`, `uncacheable`,
  `entries`, `lru_keys`, `cache_bytes`, `max_buffer_bytes`, and
  `resident_cache_bytes_estimate`.
* `bytes_saved_estimate` is cumulative **full-feed bytes minus used-feed bytes**
  for served requests. It is not measured RSS, saved ORT time, or a claim that the
  old direct cache necessarily missed on every request.

The module imports only numpy and the standard library; it has no ORT, model,
`stateful_encoder`, or experiment import (and therefore creates no import cycle).

## 3. Unapplied integration patch

Patch: `%LOCALAPPDATA%\Temp\opencode\wave15\exp1d_stateful_encoder.patch`

SHA-256: `37C36AA61078ADD67E020EE9F20AF11AAC21FF5E126CE9A261BB8BED40376346`

Validation: `git apply --check <patch>` exited 0. The source file itself was not changed.

The minimal patch adds:

1. `StatefulParakeetEncoder(..., relpos_single_max=False)` — **default off**.
2. Opt-in guards requiring 4-D `linpos_pt` feeds and bounded `cache_window`.
3. Lazy one-time acquisition of `P_max` through the existing
   `LinPosCache.get_with_timing(T_max)`, preserving the exact existing projection
   source and including that first compute in `prefix_s/enc_s`.
4. A four-geometry `RelPosSliceCache` for `8 <= T_total <= T_max`. Successful
   slices already have shape `[1,8,128,M]`, so the old trimmer is bypassed only
   on this path. T=6/7 and shapes above `T_max` use the unchanged direct path.
5. `relpos_slice_stats` for diagnostics. The cache is intentionally retained
   across encoder resets, like the existing rel-pos trimmer.

With the patch applied, the intended research opt-in is:

```python
enc = StatefulParakeetEncoder(
    session, core_q=16, lookahead=24, cache_window=128,
    relpos_single_max=True,
)
```

Default construction follows the original direct `P_T` + trimmer statements with
no numerical or graph changes. No ONNX graph surgery is involved.

## 4. Unit tests and exact result

Only the requested new test file was run:

```powershell
python tests\test_relpos_slice_cache.py -v
```

Final result:

```text
Ran 8 tests in 67.296s
OK
```

Coverage:

* Synthetic exact-shape table: **4,257/4,257 bit-exact used slices** for every
  `E=8..40`, `past_len=0..128` (`np.array_equal`, C-contiguous output).
* Cached `wave12/gs_linpos_params.npz` raw position buffer: another
  **4,257/4,257 bit-exact** direct-table comparisons over the same full grid.
* Cached asset DQL check: identical scale/zero-point to `P_168` for every direct
  `T=8..168`; only T=6/7 have the exceptional scale.
* Cached layer-0 integer projection emulation: bit-exact used slices for all
  **41 MT-KV warmup + past-ramp + first capped steady geometries**. The cached
  projection tests also confirm T=6/7 direct output differs from the unsafe
  `P_168` slice and that the cache refuses both.
* Full central slices, multi-layer input/output, direct-compute status flags,
  beyond-`T_max` fallback, invalid input/layout rejection, LRU recency/eviction,
  clear semantics, entry bound, byte bound, and oversized-entry non-retention.

The Python startup emitted the environment's pre-existing non-fatal
`google_cloud_aiplatform-...-nspkg.pth` warning; all 8 tests passed.

## 5. Expected LinPos prefix-miss elimination (derived, not ORT-measured)

Assumptions: cold `LinPosCache`, U24 pin policy, 2-entry tail LRU, MT-KV(4/16/24),
warmup probes `E=10,14,...,38`, commit 40, steady probes `E=28,32,36`, commit 40,
and `past_len=16,32,...,112,128` after commits.

| Phase | Direct-T requests | Existing prefix misses | Single-max prefix misses |
|---|---:|---:|---:|
| Lazy one-time `P_168` acquisition | 1 extra maximal request | 0 | 1 |
| Warmup probes + first commit, past=0 | 9 | 9 | 0 after acquisition |
| Seven ramp cycles, past=16..112 | 28 | 28 | 0 |
| First capped cycle, past=128 | 4 | 4 | 0 |
| **Total through first capped cycle** | **41 original shapes** | **41** | **1 maximal acquisition** |

Therefore the expected cold-start reduction is **41 -> 1 prefix computations**,
i.e. **40/41 = 97.56% eliminated** through the first capped cycle. If `P_168` is
already warm, the maximal acquisition is also a hit.

On every later capped cycle, the existing tail-2 policy incurs **3 misses** at
`T=156,160,164`; pinned commit `T=168` hits. Single-max serves all four from
`P_168`, so the recurring direct prefix misses become **3 -> 0 per cycle**. Later
warmups likewise require no direct prefix compute. These are prefix-compute
misses, not slice-LRU copy misses and not IOBinding slot rebuilds.

## 6. Memory accounting (24 layers, float32)

At capped steady state:

* `P_168`: `335*1024*4*24 = 32,931,840 bytes` (31.406 MiB).
* Four full direct entries T=156/160/164/168:
  `127,008,768 bytes` (121.125 MiB).
* `P_168 / four-full` footprint ratio: four-full / P168 = **3.8567×**, the basis
  for the plan's approximate “4× less” maximal-buffer claim.
* Four used slices M=183/191/199/207: `76,677,120 bytes` (73.125 MiB).
* Patch configuration (`P_168` + all four retained used slices):
  `109,608,960 bytes` (104.531 MiB), **13.70% below four full entries**, not 4×
  below them. This is cache-owned storage, not measured process RSS.
* With slice retention disabled/reduced, `P_168` plus the largest single transient
  used slice is at most `53,280,768 bytes` (50.813 MiB), at the cost of repeated
  contiguous copies.
* `bytes_saved_estimate` for the four capped steady feeds is
  `50,331,648 bytes` (48 MiB) per cycle versus feeding full direct arrays. This is
  feed-footprint accounting, not a measured allocation/RSS saving.

## 7. Files created

* `frost/stream/relpos_slice_cache.py`
* `tests/test_relpos_slice_cache.py`
* `%LOCALAPPDATA%\Temp\opencode\wave15\exp1d_stateful_encoder.patch` (NOT applied)
* `%LOCALAPPDATA%\Temp\opencode\wave15\exp1d_integration.md`

`git status --short -- frost/stream/stateful_encoder.py frost/stream/relpos_slice_cache.py tests/test_relpos_slice_cache.py`
showed only the two intended `??` new files; the tracked encoder was unchanged.

## 8. Risks / next gates

1. **No end-to-end ORT validation was run.** Bit-exactness is established by the
   pure projection tests and the previously ORT-cross-checked emulator, but the
   unapplied encoder wiring still needs an ORT smoke/parity run under the normal
   heavy lock before any benchmark or default-on decision.
2. **Copy/RSS trade-off.** C-contiguous ORT feeds require materialization. The
   patch retains four geometries for steady-copy reuse; reduce `max_entries` to
   0/1 if RSS dominates. Measure copy time and RSS rather than claiming 4× total
   savings from the maximal buffer alone.
3. **Fallback must remain intact.** Never slice for T=6/7; their DQL lattice is
   different. Shapes beyond `T_max` also direct-compute. Three-dimensional
   `linpos_cache` graphs and unbounded KV caches are rejected by the opt-in guard.
4. **Pre-existing direct entries are not purged.** Enabling the feature on an
   already-warm LinPosCache does not automatically release old per-T arrays.
   Memory comparisons should start from a fresh cache or explicitly clear it.
5. **IOBinding is separate.** The patch does not increase `io_max_keys=2`, so
   `(E,T_total)` output-slot rebuilds can remain even after LinPos prefix misses
   are eliminated. Exp 1D performance evaluation should attribute them separately.
6. Patch context was valid against the concurrently active source at the time of
   `git apply --check`; re-check before applying if `stateful_encoder.py` changes.
