# Exp 2A + Exp 2B harness scaffold (coding-only)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23  
Repo: `C:\Users\Keshav suthar\Desktop\frost-asr`

## Honesty / execution boundary

- Implemented only new code and pure unit tests. **No ORT session, model inference, WER benchmark, training, pip install, git commit/push, or `heavy_eval.lock` acquisition was performed.**
- No existing tracked file was edited. The only repository files created are:
  - `experiments/exp2a_tailpad.py`
  - `experiments/exp2b_pad_zoo.py`
  - `tests/test_exp2_pads.py`
- This report is the fourth/new file, outside the repository.
- All Phase-2 accuracy claims remain **UNTESTED**. No PASS/FAIL experimental conclusion is reported here.

## Exp 2A — `experiments/exp2a_tailpad.py`

### Runnable later

The full pre-registered grid is wired into the clean-spine MT-KV probe path at `Q=16`, `A_min=6`:

- `unpadded_mean` paired control;
- `floor_const_p{4,8,16,24}`;
- `exp_fade_p{8,16}`;
- `norm_zero_p{8,16}`.

Key properties:

- Raw log-mel injection only for `floor_const` / `exp_fade` (never waveform injection); `norm_zero` is the plan's explicit normalized-mel control.
- **Units:** `P` counts encoder/conv frames. Constructors append exactly `8*P` raw/normalized mel columns. Fade `tau=P/3` encoder frames = `8P/3` mel columns.
- Noise floor is causal for each probe prefix and also measured over the full utterance for diagnostics:
  - broadband frame energy = `10*log10(mean_b exp(raw_logmel[b,t]))`;
  - select frames at/below the running 5th percentile;
  - average selected raw columns per mel bin;
  - report exact dB values for the injected float32 floor using `dB = 10/ln(10) * raw`, plus SHA-256 and selection statistics.
- Fade uses an endpoint-renormalized exponential. First column exactly equals the last real raw-mel column and final column exactly equals the floor.
- Pads are appended only at real mid-utterance probe boundaries (`abs_end=8*(s+E)`). The immutable U24 spine is never padded or advanced by synthetic data.
- Dynamic `E+P` graph geometry is supported without editing the engine. The runner's lookahead cap is restored to U24 immediately after each ephemeral probe.
- TDT receives only real rows `[0:E-a_min]`; synthetic rows are sliced off. Token horizons use the real edge `E`, never `E+P`.
- Real normalized probe frames remain bit-identical when a pad is appended, including blended preview mode. Preview normalization remains read-only.

### Metrics / output

- Same-utterance paired WER(h), `h={4,6,8,12}`, using an explicit latest-real-frame-coverage replay. Covered blank frames are not silently repaired by the spine; uncovered frames use spine tokens.
- Per-commit and per-probe token traces in checkpoint rows, blank runs, speech-active blank-outs, collapse and 4-gram loop counters.
- Mutable-only token survival (spine replay fallback excluded), revision/flicker edits per 100 spine words, punctuation/early-EOS counters, and paired latency deltas.
- Default probe-vs-whole hidden cosine and relative-L2 on the first 10 work items (`--whole-hidden 10`). One whole-file anchor is shared across variants; only real emitted hidden rows are compared. Its extra encoder time is reported separately from streaming RTF. Use `--whole-hidden 0` to disable.
- Signed JSONL checkpoint/resume, mandatory §8.3 JSON, heavy-lock-guarded ORT main, and no-ORT/no-lock `--dry-run` / `--check-env`.
- PASS fields implement the conservative `h=4` **and** `h=6` >=0.8 pp rule OR >=5% h=6 flicker reduction, plus punctuation/EOS, collapse/loop, and latency conditions. Kill fields cover h=6 worse/within ±0.2 pp across variants and punctuation/early-EOS surge >15%, including new-from-zero events without non-standard JSON `Infinity`.

## Exp 2B — `experiments/exp2b_pad_zoo.py`

### Runnable later

- `zero_pad`: existing `conv_halo='none'` / `halo_scale=0`.
- `window_mean`: existing `conv_halo='mean'` / `halo_scale=1`.
- `U24` A=24 control on every utterance, with exact token/frame commit-parity fields and pooled control WER.
- Same datasets, replay metrics, hidden diagnostics, checkpoints, §8.3 output, dry-run, and heavy-lock discipline as Exp 2A.
- Pure numpy Step-1 pad construction and saved-activation depthwise-conv MSE screening for `zero_pad`, `window_mean`, `reflect_pad`, and `damped_repeat`; pooled ratio gate `<=0.72x` zero-pad. The NPZ input contract is documented in the module docstring. `--preflight-only` uses no ORT, dataset, model, or heavy lock.

### Explicitly BLOCKED (no silent fallback and no new ONNX transform written)

- `reflect_pad`: existing halo graph hard-wires four identical window means; reflection needs per-layer gather/reverse of the last four `where_out` columns.
- `damped_repeat`: needs last-frame gather and position-specific `alpha=[0.75,0.50,0.25,0]`; one global `halo_scale` cannot express it.
- `halo_mask_tail4_l18_23`: the single `attn_mask` is all-layer, and `hide_lookahead_keys` masks all lookahead after core rather than only the final four real lookahead keys at L18..23. Removing `nomask` is necessary but insufficient; a six-layer-specific mask transform is required.
- `halo_l0_5`, `halo_l6_11`, `halo_l0_11`: `halo_scale` is shared by all 24 layers; layer-restricted halo needs independent per-layer scales/vector routing.

PASS fields implement >=0.4 pp h=6 improvement over `window_mean` OR elimination of speech-active probe blank-outs with <=0.1 pp WER drift. Kill/MSE fields include canary-specific collapse/loop deltas and the 0.72 screen; the notes correctly state that Exp 2B has no separate pre-registered numeric WER-kill threshold.

## Exact commands

Run from PowerShell:

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
```

### No-ORT checks / dry runs

```powershell
python experiments/exp2a_tailpad.py --check-env
python experiments/exp2b_pad_zoo.py --check-env

python experiments/exp2a_tailpad.py --datasets libri90,long27,canaries --variants all --dry-run
python experiments/exp2b_pad_zoo.py --datasets libri90,long27,canaries --variants all --dry-run
```

The dry-run loads raw-mel datasets through the Exp 1A loaders but returns before runtime import/version probing, ORT construction, checkpoint creation, or heavy-lock acquisition. In this coding task, dry-run control flow was tested with synthetic loader mocks rather than reading/changing the live jobs' datasets.

### Optional pure numpy MSE preflight

```powershell
python experiments/exp2b_pad_zoo.py `
  --preflight-only `
  --mse-npz "<path-to-where_out-screen.npz>" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2b_mse_preflight.json"
```

### Later full Exp 2A run (heavy-lock guarded)

```powershell
python experiments/exp2a_tailpad.py `
  --datasets libri90,long27,canaries `
  --variants all `
  --whole-hidden 10 `
  --threads 2 `
  --lock-max-wait 7200 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2a_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2a_tailpad.json"
```

### Later Exp 2B runnable controls + U24 (heavy-lock guarded)

```powershell
python experiments/exp2b_pad_zoo.py `
  --datasets libri90,long27,canaries `
  --variants all `
  --whole-hidden 10 `
  --threads 2 `
  --lock-max-wait 7200 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2b_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp2b_pad_zoo.json"
```

`--variants all` runs only the two currently runnable pad arms plus U24 and records every blocked arm/reason in the result. Add `--mse-npz <path>` if a saved-activation screen is available. Resume by reusing the identical command/checkpoint directory; a changed signature is rejected.

## Validation performed now

```powershell
python -m pytest tests/test_exp2_pads.py -q -p no:cacheprovider
```

Result: **33 passed**.

Coverage includes shapes/dtypes/contiguity, finite values and NaN rejection, exact dB/floor selection, causal prefixes, reproducibility, fade endpoints/tau, `8*P` units, normalized-zero domain, latest-coverage schedules and blank preservation, synthetic-row exclusion from TDT, dynamic `E+P` geometry restoration, read-only blended preview, hidden cosine/relative-L2, all conv-pad formulas, depthwise MSE/NPZ screening, blocked reasons, dry-run no-lock/no-ORT guards, synthetic §8.3 aggregation, U24 parity fields, and PASS/KILL fields.

All three Python files also passed `py_compile` (compiled to a temporary directory outside the repo). Both `--check-env` commands completed successfully. The environment prints an unrelated `google_cloud_aiplatform` `.pth` startup warning and a pytest-asyncio deprecation warning; neither affected the passing tests or compilation.
