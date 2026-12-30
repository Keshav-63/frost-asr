# Frost `Q8/A6` Recovery — Final Results (Stages 1–4 + Locked Evaluations)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

- **Branch:** `frost-dual-state-streaming` (base commit `f575841`)
- **Model (single frozen ~0.6B):** `parakeet-tdt-0.6b-v2` INT8 ONNX (`encoder.int8.onnx` SHA-256 `92a10bd9c23936ea...`, `joiner.int8.onnx` SHA-256 `77a29f3e5ac7d370...`)
- **Runtime:** `onnxruntime==1.22.0`, `threads=2`, `HeavyLock`, memory-only graphs (`cache_dir=None`), 1 encoder session at a time (no training, no second ASR/teacher at runtime, no extra encoder pass on preview path).
- **Split Discipline:** `wave17_splits.json` (`split_digest = dae83b8cdabcf751`). Verified **zero overlap** between `calib_train`/`calib_dev`/`dev_screen` and `libri90` (90) / `long47` (47). All locked evaluations ran with frozen configs (`0` tuning on locked sets).
- **Primary Metric:** Official HF Open ASR Leaderboard (`hf_open_asr_leaderboard`: `EnglishTextNormalizer` + `kaldialign` `merge_compounds=True`, `fc2f8dd5a42b`). `whisper_proxy`, `frost.wer`/`CER`, and `raw_hf` are reported separately. Latency uses `alignment_clock = "model_clock"`, `gate_eligible = false`.

---

## Final Locked-Evaluation Pareto Frontier (`MEASURED`, `139` Unique Clips, `N = 3,817` Words)

| Mode (live server `--config`) | Pooled `N=3817` main / `+P3Z` | `libri90` (`N=1739`) main / `+P3Z` | `long47` (`N=1902`) main / `+P3Z` | `canaries` (`N=428`) main / `+P3Z` | `tv` (`N=167`) `+P3Z` | `paced22` `fp` p50/p95 | Steady preview p50/p95 | Surv / Retract | RTF (main / `+P3Z`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q8A6_dual_preview`** (base, `N8_6`) | `4.847%` (`185`, `Z1=15`) / `3.432%` (`131`) | `4.255%` / `4.198%` | `5.100%` / `2.839%` | `7.944%` / `2.336%` | `1.198%` | **`1.188 / 1.233 s`** | **`0.313 / 0.491 s`** | `0.856 / 0.064` | `0.129–0.161 / 0.147–0.182` |
| **`Q8H8_N8_16_P3Z`** (`c0A=8, N8_16`) | `3.484%` (`133`, **`Z1=9`**) / **`2.987%` (`114`)** | `3.278%` / `3.163%` | `3.312%` / `2.892%` | `3.505%` / **`2.336%`** | `1.198%` | **`1.360 / 1.389 s`** | **`0.480 / 0.649 s`** | **`0.861 / 0.059`** | **`0.129–0.153 / 0.137–0.165`** |
| **`Q8H14_N8_16_P3Z`** (`c0A=16, N8_16`) | **`3.144%` (`120`, `Z1=11`) / `2.777%` (`106`)** | **`3.163%` / `2.990%`** | **`2.839%` / `2.629%`** | **`3.271%`** / `2.570%` | `1.198%` | `2.102 / 2.322 s` | `0.496 / 0.750 s` | `0.813 / 0.058` | `0.144–0.195 / 0.154–0.201` |
| `q8h14_n8_6` (`c0A=16, N8_6`) | `3.773%` (`144`, `Z1=12`) / `3.275%` (`125`) | `3.795%` / `3.795%` | `3.628%` / `2.892%` | `3.271%` / `2.336%` | `1.198%` | `2.671 / 2.734 s` | `0.381 / 1.024 s` | — | `0.141–0.176 / 0.148–0.180` |
| `q8a6_temp125` (`L19–20, τ=1.25`) | `4.139%` (`158`, `Z1=14`) / `3.353%` (`128`) | `4.313%` / `4.255%`\* | `3.785%` / `2.629%` | `3.505%` / `2.336%` | `1.198%` | `1.227 / 1.467 s`† | `0.350 / 0.691 s`† | — | `0.132` (`ds`) / `0.201–0.221`† |
| **`Q8A6_DEVL_utt`** (`single_shot_utt` EOS) | **`1.965%` (`75`, `0` emp/loop)** | **`2.128%`** (`wh 2.243%`) | **`1.788%`** (`wh 2.313%`) | **`2.570%`** (`11/428`) | **`1.198%`** | **`1.188 s`** (`eos p50=322 ms`) | **`0.313 / 0.491 s`** | `0.856 / 0.064` | **`~0.185` proj.** (`0.129+0.056`) |
| *`U24` / `H14-U24` (hist. anchors)* | — | `2.300%` / `2.243%` | `1.998%` (`H14-U24`) | `22.196%` (`mtkv` raw) | — | `3.391 / 3.620 s` | `2.585 s` (commit) | — | `0.176` |

\* `q8a6_temp125` did **not** generalize on `libri90` (`74→75` main, `73→74` `+P3Z`), so it is rejected from promotion.
† Thermal/CPU throttling hit `q8a6_temp125` locked `paced22` (`enc=50.17 s` vs `30.02 s` for `base`). Quiet `dev_screen` with identical IOBinding measured `0.1321` RTF (`0.1335` `+P3Z`), `fp=1.203/1.227 s`.

**`empty = 0` and `loop_4gram = 0` across every arm and all 141 locked clips.** (Minor caveat: `P3Z_STOCK` triggered `0→1` edit on `test-clean:1376` across all arms.)

### Paired Bootstrap CIs (`N = 3,817` Locked Pooled, 10,000 Resamples)

- **`q8h14_n8_16` vs `q8a6_base`:** main **`−1.703 pp`** (`[−3.038, −0.714]`, **`p < 0.0001`**); `+P3Z` **`−0.655 pp`** (**`p = 0.0094`**).
- **`q8h8_n8_16` vs `q8a6_base`:** main **`−1.362 pp`** (`[−2.697, −0.358]`, **`p = 0.0024`**); `+P3Z` **`−0.445 pp`** (`p = 0.0808`).
- **`q8h8_n8_16` vs `q8h14_n8_16`:** main `+0.341 pp` (`[0.000, +0.712]`, `p = 0.0562`); **`+P3Z` `+0.210 pp` (`p = 0.2266`, not significant)** — while saving `−0.742 s` TTFT, `−0.101 s` `p95` lag, `+4.9 pp` survival, and `2` fewer `Z1` triggers (`9` vs `11`).
- **`q8h14_n8_16` vs `q8h14_n8_6`:** main **`−0.629 pp`** (**`p = 0.0142`**); `+P3Z` **`−0.498 pp`** (**`p = 0.0060`**).
- **`offline_utt` vs `U24` (`libri90`):** `40→37` (`−0.173 pp`, `p = 0.3214`); vs `H14-U24` (`long47`): `38→34` (`−0.210 pp`, `p = 0.2966`).

### Live Server Opt-In Modes (`experiments/frost_dual_state_live_server.py --config ...`)

- `Q8A6_dual_preview` (default, unchanged contract)
- `Q8A6_DEVL_utt` — `1.19 s` TTFT, `0.31 s` steady preview, `2.128%` Libri90 / `1.788%` long47 final text (`eos_mode="always"`)
- `Q8H8_N8_16_P3Z` — `1.36 s` TTFT, `0.48 / 0.65 s` preview, `0.861` survival, `Z1=9/139`, `2.987%` pooled `+P3Z` (`eos_mode="p3z"`)
- `Q8H14_N8_16_P3Z` — `2.10 s` TTFT, `0.50 / 0.75 s` preview, `2.777%` pooled `+P3Z` (`eos_mode="p3z"`)

### Key Artifacts & Reports

- `docs/frost_dual_state_preview/FROST_Q8A6_DEEP_RESEARCH_REPORT.md`
- `docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md`
- `results/frost_locked_{q8a6_base,q8h8_n8_16,q8h14_n8_6,q8h14_n8_16,q8a6_temp125,offline_utt_anchor}.json`
- `results/frost_ablate_norm_c0a_dev_screen.json`
- `results/frost_{stage2_devl_p3z,q8h14,q8h14_dual_state_paced,q8h14_n8_16_dual_state_paced,q8a6_temp125_io_dual_state_paced,exp2c_tail4,exp2c_temp,q8h14_temp125_combo,stage4_p3c}_dev_screen.json`

### Killed / Rejected Directions

- `P1` text reuse (`2/26` oracle ceiling)
- `Q8A6_MEAN_OFFSET_1024` (`5.78%`), `Q8A6_TAILGATE_W128` (`4.69%`), `Exp 2C tail4` (`4.69%`, `Z1=3`)
- `C0A6_N8_16` (`5.00%`, `112` vs `128` misaligned chunk-0 boundary)
- `q8a6_temp125` (failed `libri90` generalization), `Q8H14_C0A10/12`, `Q8A8_MEAN_DIAG` (`0.240 RTF`)
- `P3C` causal EOS triggers (only tied `P3Z_STOCK`)
