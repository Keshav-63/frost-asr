# Exp 1.3 (M2-S3) Harness Report — MT-KV Opt, PC-Softmax, LA Sweep

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-23  
**Repo:** `C:\Users\Keshav suthar\Desktop\frost-asr`  
**Scope executed:** coding + pure unit tests + read-only saved-trace replay only.

**Constraints honored**
- No ORT session/model inference.
- No `heavy_eval.lock` acquisition.
- No pip install, download, git commit/push.
- No existing tracked file edited; no tracked `mtkv_proto.py` patch applied.
- Real drivers are implemented but **NOT RUN**; all measured WER/RTF/PC fields remain unmeasured.

---

## 1. Files created

| File | Purpose |
|---|---|
| `experiments/exp13_mtkv_opt.py` | Paced MT-KV arm driver (`baseline`, `vad`, `q8_reuse`), explicit energy gate, Q8 incremental probe-prefix reuse engine/session builder, U24 commit-parity/RTF aggregation, saved-trace `LocalAgreementPolicy` sweep CLI. |
| `experiments/exp13_pc_softmax_probe.py` | NumPy-only PC-Softmax/Mean-Field `v_bg` hook math, grouped PASS/KILL gates, lock-guarded ORT adapter driver with explicit `module:factory` hook contract. |
| `tests/test_exp13.py` | 20 pure tests: PC math/gates/driver mock, energy gate, Q8 geometry/state retention, LA replay, read-only trace load, dry-run schema. |
| `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\exp13_harness.md` | This report. |
| `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\exp13_la_sweep.json` | Full 27-policy replay output with per-utterance details. |

---

## 2. Exact commands run

From `C:\Users\Keshav suthar\Desktop\frost-asr`:

```powershell
python -m py_compile experiments/exp13_mtkv_opt.py experiments/exp13_pc_softmax_probe.py tests/test_exp13.py

python -m pytest -q tests/test_exp13.py

# Equivalent direct runner (avoids unrelated site-packages/tests namespace collision):
python tests/test_exp13.py -v

# Read-only LA sweep on saved Wave-15 single-max MT-KV traces:
python experiments/exp13_mtkv_opt.py --la-sweep-only `
  --trace-ckpt "$env:LOCALAPPDATA\Temp\opencode\wave15\mtkv_libri90_smax_ckpt" `
  --la-out-json "$env:LOCALAPPDATA\Temp\opencode\wave16\exp13_la_sweep.json"
```

**Results**
- `py_compile`: PASS (exit 0).
- `pytest -q tests/test_exp13.py`: **20 passed in 0.41s**.
- LA sweep: **90 rows, 1,503 probes, 536 spine chunks, 27 policy configurations**.

A non-fatal site-customization warning from `google_cloud_aiplatform-1.95.1-py3.10-nspkg.pth` appears on Python startup in this environment; it does not affect the test or sweep results. Do not use `python -m unittest tests.test_exp13`: this machine has an unrelated installed `tests` package that shadows the repo namespace because `tests/` has no `__init__.py`.

---

## 3. MT-KV implementation and speed arms

### 3.1 Baseline paced five-clock run (driver ready, not measured)

`baseline` uses the existing `MTKVPacedAdapter` / `MTKVEngine` with `keep_commit_frames=True`. `run_paced_utterance` + `paced.aggregate_rows` populate:
- `latency_s.ttft_p50` (first committed token)
- `latency_s.mutable_lag_p50` / `mutable_lag_p95`
- `latency_s.spine_lag_p50` / `spine_lag_p95`

All rows are verified against `mtkv.run_u24_baseline(..., keep_frames=True)` with `mtkv.compare_parity(atol=0.0)`; any parity failure forces `gate_verdict="FAIL"`. `compute_rtf` is compared to `SINGLE_MAX_BASELINE_RTF = 0.45436`; pacing sleep and the separate U24 verification pass are excluded from arm RTF. Candidate speed threshold recorded as `<= 0.35 RTF` (diagnostic field; no verdict is emitted without a real run).

### 3.2 VAD-gated probing (driver ready, not measured)

- **Backend label:** `energy_logmel_frozen_noise_p20_first_0.32s_plus_6dB` (explicit energy gate; no Silero lookup/download).
- **Rule:** frame dB = `10*log10(mean(exp(log_mel)))`; freeze noise floor at 20th percentile of the first 32 frames; subsequent frames below `floor + 6 dB` accrue contiguous low time; skip a probe only when `low_s > 0.32` s (strict, so 0.32 s exactly does not skip). Any speech frame resets `low_s=0`.
- **Never gated:** commit ticks and EOS.
- Skipped probe metadata is attached to the current feed and recorded in row `speed_diagnostics.energy_skipped_probes`; skipped probes do not create fake blank provisional ticks.
- Pure tests cover calibration, strict 0.32 s boundary, and speech reset.

### 3.3 Q_tick=8 + incremental probe-prefix reuse (driver ready, not measured)

Implemented only in the new module; no tracked `MTKVEngine` edit:
- `FlexibleStateMTKVEncoder(MTKVEncoder)` uses a flex cache of the existing patched graph where the two shared conv-state Slice offset initializers (`convsub/state_starts`, `convsub/state_ends`) become int64 graph inputs. **One encoder ORT session** serves both paths:
  - commits/EOS: Q=16 state slice = stock behavior;
  - ephemeral probes: state slice at E, so all probe rows are retained.
- `IncrementalSpineMTKVEngine(MTKVEngine)` forks the clean spine; commits are inherited unchanged and restore spine state. `run_probe_tail_captured` retains full-prefix present KV bounded to `W=128`, advances the ephemeral cache cursor through all E rows, and keeps the required 8-mel left cache.
- **Schedule (`cycle_schedule(8,16,24,6)`):** warmup probes `[14,22,30,38]`, steady probe `[32]`, commit E=40. Incremental call encoded rows are `[14,8,8,8]` with reused rows `[0,14,22,30]`. The single steady probe at E=32 is fresh from the new spine (no cross-commit reuse), so KV reuse affects **warmup only**; Q8 also cuts steady probes from three (Q4) to one.
- **Claim boundary:** incremental previews freeze previously encoded prefix rows as future rows arrive, so they are **not claimed bit-exact vs a fresh full-E probe** (`full_window_probe_parity="NOT_CLAIMED"`). They are ephemeral and always discarded. The **committed spine** remains the stock Q16 path and must pass bit-exact U24 frame/token/geometry parity (`atol=0`) on every row.
- Pure tests cover Q8 geometry, noncontiguous fallback to fresh probe, bounded KV bounds, dynamic Slice feeds, and full-prefix state/mel cursor retention.
- The flex graph is cached beside the base patched graph as `*_exp13_flexconv.onnx` **only during a future real run**; production ONNX files are untouched.

### 3.4 Future real command (NOT RUN)

```powershell
python experiments/exp13_mtkv_opt.py `
  --arms baseline,vad,q8_reuse `
  --datasets canaries,libri90 --libri90-limit 10 `
  --rate 1.0 --preview-mode auto `
  --out-json results/wave16_exp13_mtkv_opt.json `
  --ckpt-dir results/wave16_exp13_mtkv_opt_ckpt
```

No RTF, lag, TTFT, or parity measurement has been fabricated; these remain `null` until this command is run under `HeavyLock` with ORT available.

---

## 4. LocalAgreementPolicy sweep on saved real MT-KV traces

**Source (read-only):** `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave15\mtkv_libri90_smax_ckpt`  
- 90 utterances, 1,503 probe ticks, 536 commit/EOS chunks, 1,728 reference words.
- `rows.jsonl`: 2,492,227 bytes; SHA-256 `416c66ffb8569be93ba176cd9520655abf918e30196b066f92413b0e0b5f693e`.
- Loader/replay only reads this directory; no files written there. Full details in `exp13_la_sweep.json`.

**Sweep:** k∈{1,2,3} × holdback∈{0,1,2} × max_rewrites∈{1,2,3} = 27 configs. Fixed `min_stable_ticks=2`, `rewrite_window_ticks=8`, `max_window_rewrites=4`.

**Metric definitions**
- **Retraction:** old visible whitespace words beyond token-LCP that disappear or are replaced; pooled per 1,000 reference words.
- **Flicker:** word edit distance between successive visible snapshots (including appends); pooled per 100 final-spine words.
- **Conflict:** strict `SpineConflictError` from `commit_spine`; replay stops that row/config at the first conflict. Aggregate event metrics for conflicted configs therefore cover processed events only.

### Results (max_rewrites 1/2/3 were identical in every k/holdback cell)

| k | holdback | completed / 90 | conflict rows | retraction / 1000 ref words | flicker edits / 100 spine words | suppressed rewrites |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 42 | 48 | 0.000000 | 76.802326 | 0 |
| 1 | 1 | 50 | 40 | 15.625000 | 96.104651 | 2 |
| 1 | 2 | 55 | 35 | 23.726852 | 98.604651 | 8 |
| 2 | 0 | 54 | 36 | 30.092593 | 103.488372 | 46 |
| 2 | 1 | 58 | 32 | 32.407407 | 107.209302 | 67 |
| 2 | 2 | 62 | 28 | 42.245370 | 111.569767 | 79 |
| 3 | 0 | 69 | 21 | 52.662037 | 114.593023 | 121 |
| 3 | 1 | 71 | 19 | 57.291667 | 116.860465 | 130 |
| 3 | 2 | 73 | 17 | 64.236111 | 122.034884 | 150 |

**Findings**
1. **No zero-conflict config exists** under the strict append-only `LocalAgreementPolicy` (`best_zero_conflict_by_flicker = null`). 17–48 of 90 utterances hit a `SpineConflictError` at a later commit/EOS event because agreement-committed speculative tokens disagree with the clean spine.
2. More conservative settings (larger k / holdback) reduce conflict rows (48 → 17) but increase retraction (0 → 64.24 per 1k words) and visible flicker (76.80 → 122.03 per 100 words), while suppressing more preview rewrites.
3. `max_rewrites` has no observed effect on these traces under the fixed debounce/window caps; the three values produce identical aggregate metrics for each k/holdback pair.
4. **Integration implication (MEASURED replay, not a production change):** do not promote agreement locks into final committed text without a separate visual-only lock or explicit spine-override/retraction path. For final text, keep the clean spine authoritative; LA can style provisional tokens only.

---

## 5. PC-Softmax + Mean-Field `v_bg` micro-eval

### 5.1 Implemented math (tested)

For finite active logits `s_i`, `W_act` active keys, `m = max(0, T_ref - W_act)`:
- Top-trim removes `floor(0.15 * W_act)` largest logits (well-defined for small `W_act`; at least one remains).
- `mu_bg = mean(s_trim)`, `sigma_bg = min(3, 1.25 * std(s_trim, ddof=0))`.
- `b_pc = log(m) + mu_bg + 0.5*sigma_bg^2`; `z_bg = exp(b_pc - s_max)`.
- Stable softmax denominator = `sum(exp(s_i - s_max)) + z_bg`.
- `v0`: background numerator = 0.
- `mean_field`: numerator adds `z_bg * v_bg_mean` (default active-value mean), then divides by the same denominator.
- Unscoped helper accepts `T_ref`/`W_act`; future-key helper targets Q8/A6 and MT-KV h=6 with active future 6 vs reference future 24, hence `m=18` per active query.

**Pure tests passed**
- `mu_bg`, scaled/capped `sigma_bg`, and `b_pc` formula.
- Denominator adds exactly the stabilized background weight; argmax remains unchanged; probabilities + background sum to 1.
- `m=0`: weight 0, null `b_pc`, probabilities and context exactly equal plain softmax.
- Mean-Field numerator equals the zero-numerator context plus `background_probability * v_bg_mean` (default and custom mean).
- Future-only scope gives `m=18`, active/reference future `6/24` for both targets.

### 5.2 Gates

Evaluated per variant (`v0`, `mean_field`) from pooled counts, requiring **zero U24 regressions**:
- **PASS:** h=6 WER cut `>= 2.0 pp` OR Q8/A6 rescued collapses `>= 50%` of baseline collapses (baseline collapses > 0).
- **KILL:** measured h=6 WER cut `< 1.5 pp` and no PASS route.
- U24 regressions > 0 → **FAIL**; missing evidence → **DIAGNOSTIC**.
- h=6 WER is pooled from edits/reference words (not macro-averaged).

### 5.3 ORT driver status (NOT RUN)

Stock ONNX Runtime exposes no Python pre-softmax callback. Rather than perform undeclared graph surgery or claim fake WER, `exp13_pc_softmax_probe.py` exposes a lock-guarded adapter driver:
- `--ort-adapter module:factory` loads an explicit Python-hook adapter; factory returns `executor(target=..., variant=..., hook=...)`.
- The executor runs inside `HeavyLock`, receives `PCSoftmaxHook("v0"|"mean_field")`, applies it to missing future keys, and returns pooled integer count fields (`h6_baseline_edits/words`, `h6_variant_edits/words`, `q8a6_rows`, `q8a6_baseline_collapses`, `q8a6_rescued`, `u24_regressions`).
- Pure test verifies adapter invocation occurs inside the lock, pooled WER arithmetic, rescue fraction, and PASS result.
- **No adapter implementation exists yet for the stock exported graph, so no PC verdict was measured.** No production ONNX was modified.

Future command shape (requires replacing `<module>:<factory>` with a real Python-hook ORT adapter):

```powershell
python experiments/exp13_pc_softmax_probe.py `
  --ort-adapter "<module>:<factory>" `
  --targets q8a6,mtkv_h6 --variants v0,mean_field `
  --out-json results/wave16_exp13_pc_softmax.json
```

---

## 6. Test inventory — 20 passed

`tests/test_exp13.py` groups:
- **TestEnergyGate** (2): strict low duration/reset, explicit backend/validation.
- **TestIncrementalGeometryAndState** (4): Q8 schedule/warmup-only reuse, noncontiguous fallback, bounded prefix retention/dynamic feeds, full-prefix KV + mel cursor state.
- **TestPCSoftmaxMath** (6): trim/stat/`b_pc`, exact denominator/argmax preservation, `m=0` no-op, Mean-Field numerator/custom `v_bg_mean`, future scope `m=18`, invalid inputs.
- **TestPCGatesAndDriver** (4): h=6 boundary/intermediate fail, KILL/missing evidence, 50% rescue + zero-regression guard, mock ORT adapter inside lock and pooled WER.
- **TestLocalAgreementReplay** (3): chronological merge/retraction/flicker, 27-config grid/pooling, read-only synthetic checkpoint sweep.
- **TestDriverDryRun** (1): five-clock schema and no lock/ORT touch on dry-run.

**Final count: 20 tests passed.**
