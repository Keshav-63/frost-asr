# Exp 1D.1 ORT parity/speed harness — implementation handoff

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23
Repo: `C:\Users\Keshav suthar\Desktop\frost-asr`
Integration under test: commit `09c2f61` (`relpos_single_max=False` default, opt-in `True`)

## Status

**Code and pure validation complete. ORT/model inference was NOT run. `heavy_eval.lock` was NOT acquired.**
No pip install, git commit/push, benchmark, or edit to an existing tracked file was performed.
Consequently there is no measured parity verdict or speed result yet, and no fake result JSON was created.

## Files created

1. `experiments/exp1d_parity.py` — standalone locked ORT parity/speed harness plus pure comparison/aggregation helpers.
2. `tests/test_exp1d_parity.py` — 14 pure unit tests; no ORT session, model inference, dataset loading, or lock acquisition.
3. `%LOCALAPPDATA%\Temp\opencode\wave15\exp1d_parity_harness.md` — this report.

Pre-existing untracked `desktop/` and `docs/wave13_research/` were left untouched. Final `git diff --name-only` was empty; the only new experiment/test files are the two listed above.

## Harness design

### Independent arms

- Builds **two cold independent encoder sessions** with identical `threads`, `lookahead_q=16`, and `graph_opts=DEFAULT_GRAPH_OPTS + ("conv_halo",)`.
- Constructs `MTKVEncoder` subclasses with identical Q16/A24/L128/W128, IOBinding, and conv-halo settings, varying only `relpos_single_max=False` vs `True`.
- Independent sessions are essential: sharing one session would share `LinPosCache`, allowing the default arm to warm `P_168` and corrupt optimized-arm miss measurements.
- Reuses `experiments/mtkv_proto.py`'s `HeavyLock`, `MTKVEncoder`, `MTKVEngine`, checkpoint, statistics, RSS helpers, and `new_result_schema` read-only.

### Identical sequences on cached raw mels

- Reuses `exp1a_lookahead.load_dataset_items` and rejects pre-normalized items.
- Default selection is all 12 canaries plus 3 Libri90 clips (`--libri-limit 3`).
- Each arm runs, in the same order:
  1. Full MT-KV two-view normalizer flow: warmup probes E=`10,14,...,38`, steady probes E=`28,32,36`, commit E=40, and EOS tails.
  2. U24 RunningNormalizer flow: full steady chunks and all `finish()` tails.
- Instruments every unmodified `_run_chunk` call, including probes and partial tails, and copies its core frames before later IOBinding reuse.
- Compares aligned calls between arms with zero tolerance: geometry, shape, `np.array_equal`, and `maxabs == 0.0`; also compares complete committed token-ID streams for each route.

### LinPos, fallback, IOBinding, and RSS evidence

- Wraps each arm's `LinPosCache.get_with_timing` and records every request's T, hit/miss, prefix compute ms, and get wall ms.
- Per graph call records LinPos requests, prefix ms, cache-get wall ms, encoder ms, runner wall ms, and IOBinding counter deltas.
- Records cumulative/delta LinPosCache, RelPosSliceCache, trimmer, and IOBinding stats, plus RSS/peak RSS snapshots.
- Computes measured default-vs-single-max prefix misses eliminated, elimination percentage, total prefix ms saved, and per-chunk prefix-ms-saved distribution.
- Proves T=6/7 direct compute from actual direct `LinPosCache` requests for T=6/7. It does **not** incorrectly rely on `RelPosSliceCache.direct_compute`: the integrated runner bypasses the slice cache entirely for T<8, so that counter need not increment. T>T_max direct fallback is checked too.
- Also verifies that valid `8 <= T_total <= 168` calls never direct-compute their own smaller P_T; their only permitted prefix request is one P_168 acquisition. This prevents a disabled/miswired optimized arm from receiving a vacuous PASS.
- IOBinding notes explicitly separate `(E,T_total)` output-slot builds/evictions from LinPos prefix savings; E<Q partial tails use plain `session.run`.
- Timing order is fixed default then single-max. Prefix savings are labelled MEASURED after an ORT run, but are not represented as whole-encoder speedup. Peak RSS is process-lifetime RSS and is reported rather than attributed causally to one cache.

### Gate and output

- Default output: `results/exp1d_relpos_parity.json`.
- Mandatory schema mirrors `mtkv_proto.new_result_schema`; detailed per-route/per-chunk evidence is under `diagnostics` and `rows`.
- `PASS` requires completed non-empty comparisons, every chunk bit-exact and geometry-identical, equal committed token streams, and direct fallback/single-max protocol checks. Otherwise a completed mismatch produces `FAIL`; no completed rows produce `DIAGNOSTIC`.
- Prefix-miss elimination and LinPos timing sections carry `label="MEASURED"` only for completed/resumed measured rows.
- Dataset-qualified checkpoint IDs prevent collisions when the same Libri key occurs in canaries and Libri90.
- Checkpoint signature includes selection, threads, graph options, geometry, routes, arm order, and independent-session contract.
- `--limit`, `--keys`, `--ckpt-dir`, and `--out-json` are supported. `--keys` intentionally requires one `--datasets` value to make key ownership unambiguous.
- `--dry-run` loads/prints selected raw mels without ORT or the lock.

## Exact locked run command

Run later only when the shared heavy queue permits it. This is the full default gate (12 canaries + 3 Libri90 clips), with resumable checkpoints:

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python experiments\exp1d_parity.py `
  --datasets canaries,libri90 --libri-limit 3 --threads 2 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1d_parity_ckpt" `
  --out-json results\exp1d_relpos_parity.json
```

The process waits for `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock`, builds both cold arms only after acquiring it, runs both routes for every utterance, and returns exit code 0 only for PASS (2 for FAIL/DIAGNOSTIC, 1 for setup/runtime error).

Optional one-clip smoke before the full gate:

```powershell
python experiments\exp1d_parity.py `
  --datasets canaries --keys test-other:2702 --limit 1 --threads 2 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1d_parity_smoke_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1d_parity_smoke.json"
```

## Pure validation actually run

```powershell
python -B tests\test_exp1d_parity.py -v
```

Result: **Ran 14 tests — OK** (final run 0.678 s).

Coverage: CLI defaults/options/validation; canary+3-Libri default; shared HeavyLock/MTKVEncoder and graph/T_max configuration; dataset-qualified checkpoint IDs; exact frame/token/geometry/chunk-count comparisons; one-float-ULP rejection; T=6/7 direct acceptance and unsafe-slice rejection; in-range direct-projection protocol rejection; hit/miss/by-T aggregation; measured miss elimination and per-chunk savings; PASS/FAIL/DIAGNOSTIC behavior; mandatory schema; JSON serialization without frame arrays.

Both files also passed `py_compile` using temporary `.pyc` targets that were removed immediately. `python -B experiments\exp1d_parity.py --help` succeeded. No `__pycache__/*exp1d_parity*.pyc` remains.

The environment emitted its pre-existing non-fatal `google_cloud_aiplatform-...-nspkg.pth` warning during Python startup; it did not affect compilation or tests.

## Next action

When the lock is free, run the full command above, inspect `gate_verdict`, every comparison's `maxabs_core_frames`, `direct_fallback`, `prefix_miss_elimination`, `linpos_prefix_ms_saved`, IOBinding deltas, and RSS. Do not enable the integration by default solely from this harness's existence or from pure tests; an actual locked ORT PASS is still required.
