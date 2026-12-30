# Exp 2C + Exp 2E harness report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23  
Repository: `C:\Users\Keshav suthar\Desktop\frost-asr`

## Scope / constraints

Implemented only new experiment/test files. No tracked file was edited (`git diff --name-only` returned no paths). No ORT session or model inference was run, `heavy_eval.lock` was not acquired, no packages were installed, and no git commit/push was performed. The original encoder ONNX was inspected read-only for node structure; no model was executed.

## Files created

1. `experiments/exp2c_future_mass.py` — NumPy attention math, auditable ONNX logit transforms, and the virtual mean-KV structural BLOCKED audit.
2. `experiments/exp2e_negative_control.py` — lock-guarded tiny-Q / MT-KV / H14 evaluation CLI with checkpoint/resume and mandatory JSON.
3. `tests/test_exp2c_future_mass.py` — 14 pure NumPy tests; no ONNX, ORT, model, audio, or lock dependency.
4. `%LOCALAPPDATA%\Temp\opencode\wave15\exp2ce_harnesses.md` — this report.

## Exp 2C status

### Runnable now: pure math and graph-transform library

`experiments/exp2c_future_mass.py` provides:

- `mean_kv_content_logits(queries, keys)`: exact NumPy reference for `q @ mean(K) / sqrt(d)`, explicitly excluding the undefined relative-position term.
- `future_mass_softmax(...)`: reference softmax for real keys plus one optional virtual slot, with virtual value `mean(V)` and additive `beta`; disabled compensation is exactly the real-key baseline.
- `tail4_logit_penalty(...)` and `late_softmax_temperature(...)`: pure reference formulas for plan interventions 1 and 3.
- `apply_tail4_logit_penalty(model, ...)`: in-memory `onnx.ModelProto` transform, default L18–L23 at A=6. It subtracts a scalar lambda from the final four score columns before the existing mask/Softmax. Scalar `exp2c_tail4_enable=False` selects the original score tensor. Tensor ranks and exported `present_key/value` shapes do not change.
- `apply_late_softmax_temperature(model, ...)`: corresponding pre-Softmax `1/tau` transform, default L19/L20, with `exp2c_temperature_enable=False` scalar bypass.
- `tail4_feeds(...)` and `temperature_feeds(...)`: NumPy scalar feed builders for later probe-only integration.

These graph functions lazily import ONNX and never create an ORT session. They validate the actual `MatMul_1 -> Add_2(Slice_3) -> Div -> Softmax -> MatMul_2` structure and topologically sort inserted nodes. They support both mask-capable and `nomask` graphs. **They were not applied to the full model or executed in this constrained task**, so no encoder numerical/WER claim is made.

### BLOCKED: exact virtual Mean-KV future slot on the actual graph

`audit_future_mass_compensation(...)` returns an explicit `status: BLOCKED` report with per-layer evidence. `apply_future_mass_compensation(...)` raises `FutureMassGraphBlocked`; it never substitutes an approximation.

Exact structural reason:

- Every real score is `/layers.k/self_attn/Add_2(MatMul_1 content + Slice_3 relative-position)`, followed by `Div -> Softmax`; the value read is `MatMul_2(present_value_k)`.
- Appending a virtual key/value to `present_key_k` / `present_value_k` changes their declared `T_total` graph outputs and would feed a synthetic frame back into the KV cache.
- Adding only a post-`Add_2` virtual logit avoids that cache problem but omits the virtual key's relative-position contribution. The plan defines no relative-position coordinate/logit for the synthetic key, so this would be an invented approximation, not exact plan surgery.

Unblocking requires (1) a defined virtual relative-position rule for every query, (2) separate non-exported virtual K/V plumbing that cannot enter future cache inputs, and (3) preserved mask/full-future/bypass semantics. The NumPy virtual-slot reference is only a formula test and does **not** clear this blocker.

## Exp 2E status

### Implemented for later heavy-lock execution; not run here

CLI: `experiments/exp2e_negative_control.py`

Default arms:

| Arm | Protocol |
|---|---|
| `q4a4_zero`, `q4a4_halo` | deliberately cache-poisoning committed Q4/A4, zero pad vs all-chunk mean halo |
| `q4a6_zero`, `q4a6_halo` | committed Q4/A6, zero pad vs mean halo |
| `q8a6_zero`, `q8a6_halo` | committed Q8/A6, zero pad vs mean halo |
| `mtkv_a6` | Exp 1B clean immutable U24 spine + ephemeral A_min=6 probes |
| `h14` | chunk 0 Q16/A16 + mean halo, then Q16/A24 + zero pad |

Harness properties:

- Uses existing `RunningNormalizer.set_encoder_geometry` for aligned Q4/Q8 schedules; H14 uses the legacy Q16/A24 schedule, whose 256-mel boundary also fits chunk-0 E=32.
- Tiny-Q writes each chunk's resulting K/V and conv state forward deliberately; this is the negative control, not a safe streaming configuration.
- MT-KV comparison uses earliest-coverage probe WER at exact h=6 (480 ms), then spine tokens for uncovered/EOS frames. h=4/8/12 remain null because A_min=6 probes do not contain those rows; the harness does not fabricate them.
- H14 immediately checkpoints and exits FAIL if `known:1008` or `known:1533` collapses.
- Records corpus/per-dataset WER, collapse rate, exact-h6 WER deltas, token LCS comparisons, and per-chunk token, join, blank-join, blank-fraction, zero-token, speech-active-zero-run, `p_blank`, timing, halo, geometry, and raw-mel speech metrics.
- MT-KV blank/join metrics come from a token-identity-checked decoder-only replay; that diagnostic time is separate from engine wall time.
- All ORT encoder/decoder construction and inference is inside `mtkv.HeavyLock`. Q4/Q8/Q16 graph sessions are built sequentially, not co-loaded.
- `ArmCheckpoint` resumes by `(dataset, clip, arm)` rather than the parent's clip-only key, rejects mismatched run signatures, fsyncs every JSONL row, and tolerates a truncated final line.
- Mandatory schema JSON is written on success, H14 kill, and runtime/dataset failures. `--check-env` and `--dry-run` do not acquire the lock or create ORT sessions.
- Actual ORT execution remains unvalidated here by constraint; no accuracy, collapse-rate, latency, or WER result is claimed.

## Validation performed now

### Pure unit tests

Command:

```powershell
python -B tests/test_exp2c_future_mass.py -v
```

Result: **14 tests ran, 14 passed, 0 failed/skipped** (`OK`, 0.314 s on the final run).

Coverage: row stochasticity, exact full-future bypass, beta monotonicity, within-real-key ratio preservation, mean-K and mean-V definitions (not oldest-key sink), fully masked and extreme rows, input validation, tail-4 identity/monotonicity/ratios, and temperature identity/entropy/hard-mask behavior.

### Compilation

All three Python files passed `py_compile` with bytecode directed to an auto-deleted temporary directory:

- `experiments/exp2c_future_mass.py`
- `experiments/exp2e_negative_control.py`
- `tests/test_exp2c_future_mass.py`

Result: **3/3 PASS**; no repository `__pycache__` artifacts were created.

### Additional pure smoke check

An import-only synthetic Exp 2E check passed for arm parsing, H14 A16/A24 and halo toggles, h=6 MT-KV tiling, rejection of unavailable h=4 fabrication, and empty aggregate/schema generation. This was not an ORT test.

## Commands for later execution

Run from `C:\Users\Keshav suthar\Desktop\frost-asr`.

Environment/assets check (no ORT or lock):

```powershell
python -B experiments/exp2e_negative_control.py --check-env
```

Small initial canary control (acquires heavy lock automatically; unique checkpoint/output paths):

```powershell
python -B experiments/exp2e_negative_control.py --datasets canaries --arms q4a4_zero,q4a4_halo,mtkv_a6 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_q4a4_canaries.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_q4a4_canaries_ckpt" --lock-max-wait 3600
```

Complete tiny-Q canary screen at both A=4/A=6 geometries:

```powershell
python -B experiments/exp2e_negative_control.py --datasets canaries --arms q4a4_zero,q4a4_halo,q4a6_zero,q4a6_halo,q8a6_zero,q8a6_halo,mtkv_a6 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_tiny_canaries.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_tiny_canaries_ckpt" --lock-max-wait 3600
```

Accuracy screens (run after the canary screen; resume by reusing the same command):

```powershell
python -B experiments/exp2e_negative_control.py --datasets libri90,long27 --arms q4a4_zero,q4a4_halo,q4a6_zero,q4a6_halo,q8a6_zero,q8a6_halo,mtkv_a6 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_tiny_libri90_long27.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_tiny_libri90_long27_ckpt" --lock-max-wait 3600
```

H14 staged gate (only after its canary run shows no immediate kill):

```powershell
python -B experiments/exp2e_negative_control.py --datasets canaries --arms h14 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_canaries.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_canaries_ckpt" --lock-max-wait 3600
python -B experiments/exp2e_negative_control.py --datasets long47 --arms h14 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_long47.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_long47_ckpt" --lock-max-wait 3600
python -B experiments/exp2e_negative_control.py --datasets libri90 --arms h14 --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_libri90.json" --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2e_h14_libri90_ckpt" --lock-max-wait 3600
```

Use a fresh `--ckpt-dir` whenever datasets, arms, keys, threads, model, or protocol signature changes. Reusing the identical command resumes completed rows without rerunning them.
