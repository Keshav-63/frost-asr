# Exp 3A exact-cone harness handoff

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23  
Repo: `C:\Users\Keshav suthar\Desktop\frost-asr`

## Delivered

Created only the requested source/test files plus this report:

- `experiments/exp3a_exact_cone.py`
- `tests/test_exp3a_exact_cone.py`
- `%LOCALAPPDATA%\Temp\opencode\wave15\exp3a_harness.md`

No existing tracked file was edited. A scoped `git diff --stat` over the plan, research document, streaming runtime, existing harnesses, and offline anchor was empty. No git commit/push was performed.

### Implemented

- Four arms, all with `L=W=128`, aligned running normalization, zero-pad, `rescue=off`, `final_pass=off`, and no fallback that could hide a collapse:
  - `q32a96`: Q32/A96, E=128, steady `T_total=256`, full 24-layer conv cone.
  - `q16a96`: Q16/A96, E=112, steady `T_total=240`, full 24-layer conv cone / Doc 02 U5 diagnostic.
  - `q24a48`: Q24/A48, E=72, steady `T_total=200`, **partial-cone comparator only**: 12 conv-clean layers, not exact U5.
  - `u24`: Q16/A24, E=40, steady `T_total=168`, paired control.
- Pure geometry validation through the production `RunningNormalizer.geometry_schedule` and `_next_boundary`: `delta_norm == 0` at every tested full-window threshold for all four Q/A pairs. Tests also feed real raw-mel arrays and verify `count == required_end` with zero pending frames.
- Cache feasibility and memory bounds:
  - all streaming `T_max` values are far below `LINPOS_MAX_T_TOTAL=5000`;
  - default ramp pinning is disabled;
  - existing bit-exact `relpos_single_max` path is enabled;
  - one `P_max`, one tail entry, and one materialized rel-pos slice are retained;
  - Q32/A96 `P_max` is 50.233 MB, Q16/A96 47.088 MB, Q24/A48 39.223 MB, U24 32.932 MB.
- Q24 edge case documented and tested: steady `T_total=200` is not on its default pin grid `[72,96,120,144,168,192]`.
- Per-geometry graph-cache directories under `%LOCALAPPDATA%\Temp\opencode\wave15\exp3a_onnx_cache\<geometry>`.
- Hard disk preflight before dataset/checkpoint/ORT/lock work and again before every geometry build. It refuses free space below 1.2 GiB and the limit cannot be lowered by CLI.
- Raw-mel streaming rows with committed WER, exact token IDs/text, per-chunk token counts, blank joins/fraction, zero-token and speech-active-zero runs, join-weighted `p_blank`, collapse Z1/finish detection, empty/loop detection, encoder/decode/wall timing, RTF, RSS, IOBinding and rel-pos counters.
- Optional `--with-offline`: same-aligned-running-mel `single_shot_encode` + `batch_tdt`, whole-file WER, streaming-minus-whole WER pp, exact-token comparison, and aligned final-hidden cosine/relative-L2/max-abs. The 0.00 pp goal and token-exact rate are reported separately from the plan's <=0.08 pp PASS allowance.
- Mandatory section 8.3 JSON fields, explicit per-arm PASS/KILL/DIAGNOSTIC evidence, per-row JSONL checkpoint/resume with signature guard and torn-tail tolerance, and `heavy_eval.lock` around every real encoder/decoder session.
- Full-Libri offline anchor loaded from `results/libri_full_offline_int8.json`: combined Whisper-proxy WER 2.4470668%, clean 1.6943396%, other 3.2020590%. It is correctly labeled utterance-normalized/full-set reference, not a paired subset comparator.

## Graph/Q and engine-limit evidence

A different **Q** needs a different patched graph; a different **A** does not:

- `frost/stream/stateful_encoder.py` `_build_patched_model_ex` writes `convsub/state_starts=[lookahead_q]` and `state_ends=[lookahead_q+4]` (around lines 1301-1304).
- `_cache_file` includes `lookahead_q` in the filename (around lines 1449-1452).
- `StatefulParakeetEncoder.__init__` rejects `core_q != session._frost_core_q` (around lines 2812-2815).
- A only changes the dynamic window size. The harness nevertheless isolates each named geometry's cache directory for auditability and disk-safety.

No static A=96 engine prohibition was found:

- the runner warns only for `lookahead < MIN_SAFE_LOOKAHEAD` (20); A=48/96 is above it;
- `T_total = past_len + E` is dynamic;
- the binding absolute constraint found in `LinPosCache.get_with_timing` is `1 <= T_total <= 5000`;
- the largest requested steady value is 256.

Thus A=96 is **runnable in principle**, but ORT kernel behavior, actual RTF, and peak RSS at E=112/128 remain unmeasured. Whole-file single-shot is guarded by the same 5000-frame limit; the harness fails clearly for `T_new>5000` rather than truncating audio.

## Gates

All gates are explicitly scoped to selected clips. Missing evidence gives DIAGNOSTIC, never a synthetic PASS. A completed measurement violating a hard gate gives KILL.

| Gate | KILL condition | PASS evidence required |
|---|---|---|
| Known collapse clips | Any collapse on `test-other:1455` or `test-clean:1790` | Both identities covered; zero collapses |
| New collapse vs U24 | Variant collapse count exceeds paired U24 | Complete U24 pairing; no increase |
| WER drift vs U24 | `> +0.08 pp` | `<= +0.08 pp` |
| Q32/A96 encoder RTF | `> 0.24` | `<= 0.24` (plan PASS) |
| Q16/A96 encoder RTF | `> 0.360` | `<= 0.360` (plan-derived budget, not an explicit plan PASS) |
| Q24/A48 encoder RTF | `> 0.156` | `<= 0.156` (plan-derived budget, not an explicit plan PASS) |
| A96 final-hidden U5 diagnostic | Measured known-clip mean cosine `< 0.96` | Both known clips have whole-file hidden anchors and pooled mean cosine `>=0.96`; at least one full-cone chunk observed |
| Q32 same-mel offline gap | Complete paired measurement `> +0.08 pp` | Whole-file comparison on every selected row; gap `<= +0.08 pp` |

The 0.08 pp WER-drift-vs-U24 threshold is a conservative harness budget derived from the plan's Q32 offline-gap allowance; the plan does not separately state that exact U24-drift threshold. Secondary RTF ceilings are also labeled as derived budgets. Top-level PASS requires every selected non-control arm to PASS; any non-control KILL makes the top-level verdict KILL.

The full plan's 0/47 + Libri90 + Earnings22 promotion claim is **not** inferred from this canaries/long27/Libri90-subset run. The harness does not instrument the separate Doc 02 U5 layer-0 core relative-L2 <=0.06 predicate; it measures final-hidden cosine and transcript/hidden whole-file comparisons only.

## Validation actually run

Final results:

```text
18 passed in 0.44s
```

- Pure tests cover geometry/cone math, exact normalizer release, actual normalizer output thresholds, cache/T_max and Q24 pin behavior, A96 feasibility and the 5000 limit, Q-keyed graph names, per-geometry cache directories, disk boundary/refusal, hidden metrics, per-chunk blank/token metrics, paired WER/collapse aggregation, PASS/KILL/incomplete gates, checkpoint resume/torn tail, and mandatory JSON schema.
- `python -m py_compile experiments/exp3a_exact_cone.py tests/test_exp3a_exact_cone.py` succeeded. Bytecode was redirected to `%LOCALAPPDATA%\Temp\opencode\wave15\exp3a_pycache`.
- `python -u experiments/exp3a_exact_cone.py --check-env` completed the pure geometry/asset/disk report without ORT inference or lock acquisition.
- Existing environment warnings appeared from a third-party `google_cloud_aiplatform` `.pth` file and pytest-asyncio configuration; they did not affect compilation or test success.

## Current runnable vs blocked status

### Runnable now

- Imports, CLI parsing, `--check-env`, pure geometry validation, pure unit tests, and `py_compile`.
- The harness is ready for later ORT execution once the external resource blockers clear.

### Blocked now (no inference attempted)

The no-ORT environment check measured:

- **0.601 GiB free** on the target C: volume, below the mandatory **1.2 GiB** preflight. The real CLI will refuse before dataset cache construction, checkpoint creation, ORT, or lock acquisition.
- `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` **busy=true**. It was not acquired, removed, or modified.

Four fresh patched graph+LinPos caches are roughly 0.65 GB each, so allow approximately 2.7 GB total beyond other work even though the hard preflight is per build. The harness rechecks free space between geometries to catch disk exhaustion mid-run.

No ORT/model inference, benchmark, heavy lock acquisition, pip install, or tracked-file edit was performed.

## Exact commands (PowerShell, from repo root)

First free sufficient disk space and let the existing lock holder finish. Do not delete a live lock. Re-check:

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python -u experiments/exp3a_exact_cone.py --check-env
```

### Pure tests and compile

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest -q -p no:cacheprovider tests/test_exp3a_exact_cone.py
$env:PYTHONPYCACHEPREFIX = "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_pycache"
python -m py_compile experiments/exp3a_exact_cone.py tests/test_exp3a_exact_cone.py
```

### Dataset/graph dry run (no ORT or lock; still enforces disk preflight)

```powershell
python -u experiments/exp3a_exact_cone.py --datasets canaries,long27,libri90 --libri90-limit 30 --geometries q32a96,q16a96,q24a48,u24 --dry-run
```

### Full requested screen with same-mel offline comparison

This selects 12 canaries + long27 + a 30-utterance Libri90 subset (69 dataset rows per geometry; 276 geometry rows including any intentional dataset overlap). Use a fresh checkpoint only for a changed signature.

```powershell
python -u experiments/exp3a_exact_cone.py --geometries q32a96,q16a96,q24a48,u24 --datasets canaries,long27,libri90 --libri90-limit 30 --with-offline --threads 2 --cache-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_onnx_cache" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_exact_cone_ckpt" --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_exact_cone.json"
```

Actual graph paths are `<cache-dir>\q32a96`, `<cache-dir>\q16a96`, `<cache-dir>\q24a48`, and `<cache-dir>\u24`.

### Resume

Re-run the **identical** full command. Completed `row_id` entries are skipped; changing datasets, keys, geometry, model, graph options, or `--with-offline` intentionally requires a fresh `--ckpt-dir`.

### Focused Doc 02 U5 known-collapse diagnostic

```powershell
python -u experiments/exp3a_exact_cone.py --geometries q16a96,u24 --datasets canaries --keys known:1455,known:1790 --with-offline --threads 2 --cache-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_onnx_cache" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_u5_ckpt" --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_u5.json"
```

### Streaming-only screen (offline/U5 PASS evidence intentionally incomplete)

```powershell
python -u experiments/exp3a_exact_cone.py --geometries q32a96,q16a96,q24a48,u24 --datasets canaries,long27,libri90 --libri90-limit 30 --threads 2 --cache-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_onnx_cache" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_stream_only_ckpt" --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp3a_stream_only.json"
```

Expected behavior: hard measured violations can KILL, but exact-cone arms remain DIAGNOSTIC without required whole-file/final-hidden evidence. A successful completed run exits 0 even when its research verdict is KILL; resource/preflight failures exit 2 and ordinary dataset/runtime errors exit 1.
