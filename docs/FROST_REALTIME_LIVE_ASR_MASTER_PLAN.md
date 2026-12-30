# FROST-ASR — Strict Single-Model Non-Streaming → Real-Time Streaming Master Research & Execution Plan

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **Date:** 2026-12-23 · **Base repo commit:** `3ff530b2c617a603b6dab7583186e9352b903c90` (`Keshav-63/frost-asr`, `main`)
> **Hard Leaderboard Constraint:** **ONE SINGLE `~0.6B` MODEL AT INFERENCE TIME** (`1` encoder + `1` decoder + `1` joiner, `≤ 650 MB` int8 ONNX). **NO second runtime model, NO dual-model UI hack, NO ensemble.** **100% Hugging Face Open ASR (`OASR`) & Artificial Analysis (`AA-WER Streaming`) single-model eligible.**
> **Goal:** Convert non-streaming **`parakeet-tdt-0.6b-v2`** into a **true live word-by-word streaming model** (**`≤ 0.30–0.56 s` live word lag**, instant emission as each word is spoken) while preserving near-offline accuracy (**offline int8 anchor: `2.4471%` Whisper / `2.0795%` OASR on full LibriSpeech; `6.05%` official Open ASR 8-dataset avg**).
> **Strategy Order:** Strictly **0-backprop first** (Model Surgery / Component Grafting / Weight Merging / DSP Minimum-Phase / Zero-Pad-Free Sliding Prefix / `MT-KV` / `PC-Softmax` / Closed-Form `Causal-CORP` Ridge Folding) → **exact single-model streaming checkpoint baseline** → **clearly fenced minimal-GPU `MCR-RNNT` LoRA self-distillation** (`arXiv:2604.19079`, *only* if 0-backprop hits the Bayes information floor).
> **Hardware (verified live 2026-12-23):** `11th Gen Intel Core i3-1115G4` (Tiger Lake, 2C/4T, 3.00/4.10 GHz, L2 `2.5 MB`, L3 `6 MB`, `8 GB` RAM, **`AVX2=1`, `AVX-512F=1`, `AVX-512 VNNI` (`Intel DL Boost`) = YES**), Win11, Python `3.11.4`, `numpy 2.4.6`, **`onnxruntime 1.22.0`** (pin! issue `#34035` regresses `1.25–1.27` by ~`1.75×`). **Disk blocker:** `C:` **`1.14 GB` free**, `D:` **`0.18 GB` free** — Phase 0 reclaims `~4.67 GB` safely before anything else.
> **Labels:** `MEASURED` = verified on disk/artifact; `DERIVED` = arithmetic from measured inputs; `HYPOTHESIS` = untested, must be falsified by its gate. Never mix **Whisper-proxy**, **OASR-component**, **frost.wer**, and **AA-dw**.

---

## 0. Executive Summary — How We Actually Turn 1 Non-Streaming Model Into 1 Streaming Model

1. **Why your current app lags `2.5–3.4 s` (algorithmic, NOT compute!):**
   - `U24` finishes a `1.28 s` chunk in `200.4 ms` (**5.7× real time**); `U24H14` in `180.3 ms` (**6.3× real time**).
   - Lag comes strictly from `Q=16` (`1.28 s` cadence) + `A=24` (`1.92 s` future lookahead) → `[1.926, 3.126] s` wait (`stateful_encoder.py:L512-515`). `U24H14` cuts chunk-0 TTFT (`3.391 → 2.703 s`) but steady lag stays **`2.496 s`**.
   - `Exp 1A` proved raw lookahead-row decode at `h=6` (`480 ms`) inside `U24` is **`16.73%` WER** (`NO-GO`); `Exp 2E` proved `Q4/A4–A6` is **`51.6–82.9%`** zero-pad / **`19.6–19.9%`** halo.
   - `web_ui/server.py` doesn't even run stateful `U24` (it runs `EnglishVadSegmentSession` w/ `6 s` min segment & up to `4 s` throttle), and `desktop/` runs `parakeet110` CTC on a `12 s` window.

2. **Why your "borrow components from a streaming sibling & graft into 1 model" insight is REAL — Exact Shape Match Verified!**
   All three NVIDIA `0.6B` FastConformer checkpoints share the **exact same macro-topology** (`24` layers, `d_model=1024`, `n_heads=8`, `d_head=128`, `d_ff=4096`, `conv_kernel_size=9`, `8×` subsampling, `2L LSTM hidden=640`, `vocab=1024` SP + `<blk>=1024`):

   | Model (Single 0.6B!) | Subsampling (`8×`) | `K=9` DWConv | Attention Mode | Decoder / Joiner | Official OASR Avg | LS-c / LS-o |
   |---|---|---|---|---|---:|---|
   | **`parakeet-tdt-0.6b-v2`** | Non-causal | Symmetric non-causal | Full offline | **TDT** (`1030`: `1024+blk+5dur`) | **`6.05%`** | `1.69 / 3.19` |
   | **`parakeet-unified-en-0.6b`** (`arXiv:2604.19079`) | Shared non-causal | **Dynamic Chunk Conv** | Dual offline + chunked w/ RC | RNN-T (`1025`) | **`5.91%`** off / **`6.14–6.52%`** (`0.56–2.08 s`) / `8.44%` (`0.16 s`) | — |
   | **`nemotron-speech-streaming-en-0.6b`** (Mar 2026) | **`causal_downsampling=true`** | **Causal DWConv** | Cache-aware (`80/160/560/1120 ms`) | RNN-T (`1025`, `blank=1024`) | `6.93%` (`1.12 s`) / **`7.07%`** (`0.56 s`) / **`7.67%`** (`0.16 s`) / `8.43%` (`0.08 s`) | `2.46/5.07` (`0.56 s`), `2.56/5.57` (`0.16 s`) |

   **What this enables (ALL produce ONE single `~0.6B` model, `OASR` + `AA` eligible!):**
   - **M1 — Component Grafting / Weight-Space Model Merging (0 backprop!):** Causal `pre_encode` + causal `K=9` DWConv transplant, **Weight Merging (`LERP/SLERP/TIES` + Git Re-Basin/Procrustes if unaligned)** between `parakeet-tdt-0.6b-v2` and `parakeet-unified-en-0.6b` / `nemotron-speech-streaming-en-0.6b`, and **Procrustes-bridged Encoder + `TDT` head graft**!
   - **M2 — Pure Single-Model Zero-Extra-Weights Surgery (0 downloads!):**
     - **S1:** Stock `single_shot_encode` **zero-pad-free sliding prefix + `LA-2`** (never tested without zero-padding!)
     - **S2:** **Minimum-Phase Spectral Factorization** of the 24 symmetric `K=9` DWConv kernels (DSP causalization: exact `|H̃(ω)| = |H(ω)|`, `0` future taps!)
     - **S3:** `MT-KV` spine-KV reuse (`0.454 → <0.25 RTF`?) + `Exp 1C` anti-flicker + `PC-Softmax` + Mean-Field `v_bg` micro-eval
   - **M3 — Zero-Backprop Closed-Form Layer-by-Layer Causalization (`Causal-CORP`):**
     - Unlike Frost's old single final-layer `IAR` (`R-02`), solve **sequential exposure-matched ridge / Procrustes matrices `L0 → L23`** from offline full-context `parakeet-tdt-0.6b-v2` teacher → causal student and **fold directly into `DWConv`, `pw2`, `W_o`, and `FFN2`** (**`0` extra runtime FLOPs, `0` extra params, `0` gradients, `~4 MB` Gram matrix fits easily in `8 GB` RAM!**).
   - **M4 — Minimal-Compute Single-Model ML (`MCR-RNNT` LoRA Self-Distillation, `arXiv:2604.19079` — fenced GPU escape hatch):**
     - If `0`-backprop cannot close the last `~1–2 pp` at `160–480 ms`, unfreeze **only** the `221K` DWConv weights + LayerNorms + `r=16–32` LoRA (`~1.5–2.5%` params) and distill `parakeet-tdt-0.6b-v2` offline → causal/dynamic-chunk streaming (`4–12` cloud GPU-hrs, **merge LoRA back → ONE single `622 MB` int8 ONNX!**).

3. **Honest Leaderboard Physics Note (No Hype!):**
   - **HF `OASR`:** Measures **offline/batch WER + RTFx** only (single model).
   - **AA `AA-WER Streaming`:** Measures **single-model** First-Partial / First-Final WER & latency **after SileroVAD detects end-of-speech** (not mid-sentence lag). On that EOS-anchored rule, single-model `U24` (`final_pass=off`) already flushes in **`~0.20–0.48 s`** (`DERIVED`, `docs/wave13_research/05_500ms_latency_frontier.md` §1.3).
   - **Mid-sentence live word lag (`≤ 0.30–0.56 s`):** Even NVIDIA's *trained* `530k`-hr streaming models lose **`+1.02 pp`** at `0.56 s` (`6.05% → 7.07%`) and **`+1.62 pp`** at `0.16 s` (`6.05% → 7.67%`). Plan expects `M1–M3` to push **training-free** single-model latency down aggressively while keeping **honest PASS/KILL gates** — and hands your agent **`M4` (`MCR-RNNT` LoRA)** as the scientifically proven way to crush the final gap if strictly zero-backprop hits the information floor.

---

## 1. Closed Dead-Ends Registry — DO NOT RE-TEST

Verify against `docs/wave13_research/04_negative_results_ledger.md` + Wave-15 before every experiment:
- **Zero-pad / naive truncation:** `A=16` zero-pad (`8/27` coll), `A=16` halo (`+1.15 pp` other), `M4` (`16.06%`), `A0` (`51.82%`), `Exp 2E` `Q4/A4–A6` (`82.9%/51.6%` zero; `19.6%/19.9%` halo), `Q8/A6` (`41.6%` zero; `7.94%` halo).
- **`Exp 1A` `h=6` free preview on `U24`:** `16.73% WER` (`NO-GO`); `h=16` (`1.28 s`) earliest `≤5.5%`.
- **`Exp 2A` tail pads (all 8 variants):** worse / flicker worse / probe collapses `0→3`.
- **`Exp 2C` virtual Mean-KV:** structurally blocked (no rel-pos logit; poisons cached `T_total`).
- **`Exp 1D` `T=6/7` single-max slice:** DQL lattice mismatch `maxabs 0.3763`.
- **Closed Wave 9–14 items:** `C-01` FFN skip/freeze, `C-02` halo pyramid, `C-03` layer wavefront (`AST-DW`, late layers *more* future-heavy corr `+0.57`), `C-04` `r=8` reuse-prefix, `C-05/06/07/09` static DQL / SmoothQuant / fp32 dec-joiner / `Split-FWHT` for WER (INT8 already saturated: `+0.004 pp` vs fp32!), `C-08` fp16/int8 KV (`25.17 MB = 1%` RSS), `QZ-Softmax` (oldest key only `0.35%` mean / `2.19%` max — no LLM sink!), `BO-CMVN` (`other30 +0.30..+0.37 pp`), `H15` `d_safe` (`0/3,979` edits), naive TDT beam, `C-17/18/19` text post-proc/ROVER/medoid, `C-22` exact warm-start (`0/24` layers), `C-23` single-shot linear `H=8` forecast (`TV 1.019×` worse than mean), single final-layer `IAR` (`R-02`, `+0.034 pp` sample282).
- **External models rejected:** `Moonshine` tiny/small (`O(T²)` RTF >1.0), `zipformer-en-20m` (50% TV), `NeMo FC-114M 80ms` (RTF 0.387, 24.8% WER).

---

## 2. Master Track Comparison (All 100% Single-Model `0.6B`!)

| Phase / Track | Method (1 Model at Inference!) | Training? | Extra Compute | Expected Live Lag | Expected WER Direction | Key Risk / Falsifier |
|---|---|---|---|---|---|---|
| **Phase 0** | Disk reclaim (`+4.67 GB`), ORT `1.22.0` pin, `T_off(L)`, `ERF alpha_l`, direct-path loader (`-610 MB`, `3 s`) | NO | Laptop 15 min | — | — | Foundation / blockers |
| **Phase 1 (`M2-S1`)** | Zero-pad-free stock `single_shot_encode` sliding-prefix + `LA-2` (`local_agreement.py`) | NO | Laptop 30 min | `~0.5–0.9 s` (`HYPOTHESIS`) | Unknown (no zero-pad!) | `h=4` WER `>10%` or `RTF >0.75` |
| **Phase 1 (`M2-S2`)** | **Minimum-Phase Spectral Factorization** of 24 `K=9` DWConv kernels + `U24`/`A6` test | NO (DSP) | Laptop 25 min | Cuts conv halo `96 → 0` frames! | `HYPOTHESIS` (phase distortion risk) | Any WER surge `>+1.5 pp` on Libri90 |
| **Phase 1 (`M2-S3`)** | `MT-KV` paced 5-clock + VAD-gated / spine-KV reuse + `PC-Softmax` + Mean-Field `v_bg` hook | NO | Laptop 45 min | `~0.9–1.3 s` mutable (`HYPOTHESIS`) | Bit-exact `U24` spine | `MT-KV RTF >0.35`; `PC-Softmax <1.5 pp` |
| **Phase 2 (`M1-Lineage`)** | **Vocab ID + Weight Cosine + Linear CKA Lineage Probe** (`tdt-v2` vs `unified` vs `nemotron`) | NO | Laptop / CPU 20 min | Gate for all grafts/merges! | — | Decides direct merge vs Procrustes/Re-Basin |
| **Phase 2 (`M1-G1..G4`)** | **Component Grafting & Weight Merging:** Causal `pre_encode`+`DWConv` transplant, `LERP/SLERP/TIES` (depth-scheduled!), `Procrustes`-bridged Encoder+`TDT` head graft, `parakeet-unified` cache-aware conversion | NO (0 grad) | Laptop 1–2 h (+ HF download) | **`0.16–0.56 s`** native if causalized! | **Best 0-grad shot at `6.1–7.5%` OASR!** | Unaligned subspaces / vocab mismatch |
| **Phase 3 (`M3`)** | **`Causal-CORP` Sequential Layer-by-Layer Closed-Form Ridge/Procrustes Folding** (`L0 → L23` into `DWConv`, `pw2`, `W_o`, `FFN2`, **`0` extra FLOPs!**) | **NO (0 grad, pure SVD/ridge!)** | Laptop `~2–6 h` CPU (`4 MB` Gram matrix!) | **`0.32–0.56 s`** (`R=4..7`) | Closes distribution/boundary gap | Cannot invent unheard phonemes |
| **Phase 4 (`M5`)** | **Single-Model Streaming Checkpoint Baseline:** benchmark `parakeet-unified-en-0.6b` & `nemotron-speech-streaming-en-0.6b` (`160/560 ms`) on `i3-1115G4` | NO | Laptop 45 min | **`0.16–0.56 s`** (`MEASURED`) | `7.07–7.67%` (`nemotron`), `6.14–6.52%` (`unified`) | DRAM floor `~25 ms/call` @ `160 ms` |
| **Phase 5 (`M4` — FENCED)** | **`MCR-RNNT` LoRA + Dynamic Chunk Conv Self-Distillation** (`arXiv:2604.19079`) starting from `parakeet-tdt-0.6b-v2`, merge back into **1 `622 MB` int8 ONNX**! | **YES (~1.5–2.5% params)** | **1 cloud GPU, `4–12 h`** (`~$3–15`) | **`0.16–0.56 s` true native!** | **`~2.5–2.9%` Libri / `~6.3–7.0%` OASR!** | Needs user opt-in + cloud GPU |
| **Phase 6** | Unified live server (`32 ms` AudioWorklet, `interim`/`commit`/`final_replace`, bright/dim UI), Wave-15 `U24H14` + `Q32/A96` full-Libri gates, full pytest | NO | Laptop 2–3 h | Ship winning single model! | Zero regressions | — |

---

## 3. Complete Autonomous Execution Plan (Phases 0–6)

> **Strict Agent Rules:**
> - Hold `HeavyEvalLock` (`experiments/offline_libri_bench.py:L105`) for EVERY ORT eval.
> - **Disk invariant:** Keep `C:` **`>= 2.0 GB` free** at all times; immediately delete any rejected downloaded checkpoint/ONNX after saving its JSON results.
> - **Never** modify `STREAM_CONFIGS["U24"]` defaults until a candidate beats it on its full-corpus gate.
> - **Never** delete `results/*.json`, `docs/`, or `%LOCALAPPDATA%\Temp\opencode\wave15\feature_dump*`.
> - Write every result to `results/wave16_<name>.json` and report summary to `docs/wave16_single_model/<name>.md`.

---

### Phase 0 — Disk Recovery, Runtime Pin & Structural Probes (~20 min)

#### Step 0.1 — Safely reclaim `~4.67 GB` duplicate temp caches
(`wave15/` = `3,549 MB` w/ 5 duplicate `559.37 MB` `.onnx` + 9×`63.08 MB` `.linpos.npz`; `wave12/` = `1,386 MB` w/ 2 duplicate `.onnx` + 3×`.linpos.npz`.)
```powershell
$t = "$env:LOCALAPPDATA\Temp\opencode"
Get-ChildItem "$t\wave15","$t\wave12" -Recurse -File -Include "stateful_encoder_*.onnx","*.linpos.npz" |
  Select-Object FullName, @{N='MB';E={[math]::Round($_.Length/1MB,1)}} | Format-Table -AutoSize
Get-ChildItem "$t\wave15","$t\wave12" -Recurse -File -Include "stateful_encoder_*.onnx","*.linpos.npz" |
  Remove-Item -Force
Get-PSDrive C | Select-Object Name, @{N='FreeGB';E={[math]::Round($_.Free/1GB,2)}}
```
**Gate 0.1:** `C:` **`>= 4.5 GB` free**.

#### Step 0.2 — Pin `onnxruntime==1.22.0`
Edit `pyproject.toml`: pin `onnxruntime==1.22.0` (add comment: `issue #34035 regresses Parakeet INT8 ~1.75x on 1.25-1.27`).

#### Step 0.3 — Measure Stock Offline Window Curve `T_off(L)` + RSS (`experiments/probe_offline_window_curve.py`)
Use `models-native/parakeet06b-v2/{encoder,decoder,joiner}.int8.onnx` via `single_shot_encode` (`stateful_encoder.py:L1700`) + `batch_tdt` (`L1971`) at `threads=2` (and `threads=1`):
- Record load time, steady/peak RSS, and median/p95 wall ms (10 reps after 3 warm-ups) for `dur_s ∈ {0.64, 0.96, 1.28, 1.60, 2.00, 2.56, 3.20, 4.00, 4.80, 6.40, 8.00, 10.00}`.
- Save: `results/wave16_offline_window_curve.json`.

#### Step 0.4 — Measure Real Per-Layer `ERF` Residual Gain `alpha_l` & DWConv Kurtosis (`experiments/probe_erf_alpha.py`)
Inspect all 24 `K=9` depthwise conv kernels in `models-native/parakeet06b-v2/encoder.int8.onnx` (dequantize uint8/int8 using exact DQL scale+zero_point!):
- Compute per-layer kernel asymmetry (`future_L2 / total_L2` across taps `[+1..+4]` vs `[-4..0]`), kurtosis, and effective 24-layer impulse-tail L2 energy past `R ∈ {2, 4, 6, 8, 12, 16, 24}`!
- **Decision value:** Tells you *immediately* WHICH exact layers rely heavily on future taps `[+1..+4]` (targets for Phase 1 `M2-S2`, Phase 2 `M1-G1`, and Phase 3 `Causal-CORP`!).
- Save: `results/wave16_erf_alpha.json`.

#### Step 0.5 — Wire Direct-Path Cached ONNX Session Loader (`-610 MB RSS`, `~3.0 s` startup)
Integrate the validated direct-path ONNX loader (`docs/wave13_research/08_exact_compute_runtime_hardware.md` §1.4) in `frost/stream/stateful_encoder.py`. Verify 74/74 SHA-256 bit-exact parity vs current `read_bytes` loader.

---

### Phase 1 — Pure Single-Model Zero-Download Surgery (`M2`: `0` Extra Models!) (~90 min)

#### Exp 1.1 (`M2-S1`) — Zero-Pad-Free Stock `single_shot_encode` Sliding-Prefix + `LA-2`
**Why NOT in `C-01..C-25`:** Every sub-1 s Frost test so far (`Exp 1A`, `M8/U8/M4/A0`, `Exp 2E`) fed **zero-padded/masked stateful chunks** (`16.73%` at `h=6`). Real growing audio ending at `now_s` via stock `single_shot_encode` has **zero zero-pad keys**, **zero DQL cross-chunk drift**, and **zero collapse states**.
- Build `experiments/exp11_sliding_prefix_la.py`:
  - Cap active buffer `[left_anchor_s, now_s]` to `W_cap_s ∈ {3.2, 4.8, 6.4}` (shift `left_anchor_s` only at committed word boundaries, keeping `≥ 1.6 s` left context).
  - Step `hop_s ∈ {0.24, 0.32, 0.48}` s (adaptive overload guard `next_hop = min(max(hop_s, last_pass_s * 1.15), 2.0)`).
  - **Measure `WER(h_right)` at real-audio horizon `h_right ∈ {0, 2, 4, 6, 8, 12}` frames** (`0–960 ms` behind `now_s`, NO zero-padding!) on `Libri90 + long-27 + TV`.
  - Feed prefixes through existing `LocalAgreementPolicy` (`frost/stream/local_agreement.py`, sweep `k ∈ {2, 3}`, `holdback ∈ {0, 1}`).
  - Measure paced wall-clock `TTFT`, `interim_lag_p50/p95`, `commit_lag_p50/p95`, `RTF`, `RSS`, `retraction_per_1000`.
- **PASS:** `h=4 (320 ms)` WER `≤ 7.5%` (vs `Exp 1A` `18.17%`), `interim_lag_p50 ≤ 0.65 s`, `RTF ≤ 0.55`, `commit_WER ≤ 2.65%`.
- **KILL:** `h=4` WER `> 10%` OR `RTF > 0.75` → proceed immediately to Exp 1.2 & Phase 2!

#### Exp 1.2 (`M2-S2`) — Minimum-Phase Spectral Factorization of the 24 Symmetric `K=9` DWConv Kernels (Pure DSP, `0` Backprop!)
**Hypothesis:** Converting each symmetric zero-phase kernel `h_{l,c}[-4..+4]` into its **unique causal minimum-phase FIR equivalent `h̃_{l,c}[0..8]`** preserves the exact magnitude spectrum `|H̃(ω)| == |H(ω)|` while eliminating **ALL 96 frames (`7.68 s`) of stacked DWConv lookahead!**
- Build `experiments/exp12_minphase_dwconv.py`:
  - **Reference kernel transform** (dequantize `DWConv` weight tensor `w[1024, 1, 9]`, transform per channel, re-quantize to INT8 with per-tensor/per-channel scale matching ORT's node type — or keep `dw_exact` float conv!):
    ```python
    import numpy as np

    def to_min_phase_fir(h: np.ndarray, n_fft: int = 512) -> np.ndarray:
        """Convert length-K symmetric/mixed-phase FIR to length-K causal minimum-phase FIR
        preserving |H(w)| via real cepstrum (Oppenheim & Schafer)."""
        K = len(h)
        if np.allclose(h, 0.0, atol=1e-12):
            return np.zeros_like(h)
        H = np.fft.rfft(h, n=n_fft)
        mag = np.maximum(np.abs(H), 1e-8)
        log_mag = np.log(mag)
        # Real cepstrum via full FFT inverse
        full_log_mag = np.concatenate([log_mag, log_mag[-2:0:-1]])
        cep = np.fft.ifft(full_log_mag).real
        # Causal minimum-phase lifter
        win = np.zeros(n_fft, dtype=np.float64)
        win[0] = 1.0
        win[1:n_fft // 2] = 2.0
        win[n_fft // 2] = 1.0
        H_mp = np.exp(np.fft.fft(cep * win))
        h_mp = np.fft.ifft(H_mp).real[:K]
        # Preserve original L2 energy & sign of peak tap (helps match SiLU/GLU polarity!)
        src_norm = np.linalg.norm(h)
        dst_norm = np.linalg.norm(h_mp)
        if dst_norm > 1e-12:
            h_mp *= (src_norm / dst_norm)
        if np.sign(h[K // 2]) != np.sign(h_mp[0]) and abs(h[K // 2]) > 1e-8:
            # Log explicitly — sign flip breaks GLU/residual polarity! Keep polarity test A/B!
            pass
        return h_mp.astype(h.dtype)
    ```
  - **Test 4 arms (all `K=9`, causal left-pad only = `0` future taps!):**
    - `arm_a`: naive right-truncation `h[0..4]` (baseline negative)
    - `arm_b`: energy-preserving fold `h_fold[4-k] = h[4-k] + h[4+k]` for `k=1..4`
    - `arm_c`: **minimum-phase `to_min_phase_fir(h)`** (zero-future taps, exact `|H(ω)|`)
    - `arm_d`: **hybrid low-layers-only** (apply `arm_c` only to layers where Step 0.4 found `future_L2 / total_L2 < 0.25`, leaving heavy-future layers untouched!)
  - Also test **with `dw_exact` + causal attention `A ∈ {0, 2, 4, 6}`** vs **stock offline attention** (isolates conv-causality error from attention-causality error!).
  - **Eval set:** `Libri90 + canaries` (102 utts).
- **PASS:** Cuts causal `A=4` or `A=6` WER by **`>= 3.0 pp`** vs naive truncation AND beats `arm_a/arm_b` by `>= 1.0 pp` AND `0` new canary collapses.
- **KILL:** Phase distortion breaks SiLU/GLU (`WER > 15%` even with full offline attention!) → log exact result in negative ledger; feed insight directly into Phase 2 (`M1-G1`!) and Phase 3 (`Causal-CORP`!).

#### Exp 1.3 (`M2-S3`) — `MT-KV` Paced 5-Clock + Spine-KV Reuse + `PC-Softmax` Micro-Eval
1. **Run existing `MTKVPacedAdapter`** (`experiments/paced_token_latency.py:L583`) to get the missing `MT-KV` `ttft_p50`, `mutable_lag_p50/p95`, and `spine_lag_p50`.
2. **Speed up `MT-KV` (`0.454 RTF` today, probes = 75% of enc time):**
   - Test **VAD-gated probing** (skip probe ticks when Silero VAD `< 0.3` for `> 0.32 s`).
   - Test **`Q_tick=8` (`640 ms`)** + **incremental spine-KV prefix reuse** (avoid re-encoding immutable spine rows on every probe!).
   - Sweep `LocalAgreementPolicy` (`k ∈ {1,2,3}`, `holdback ∈ {0,1,2}`, `max_rewrites ∈ {1,2,3}`) on real `MT-KV` traces.
3. **`PC-Softmax` + Mean-Field `v_bg` micro-eval (`experiments/exp13_pc_softmax_probe.py`, Python hook only — do NOT touch production ONNX yet!):**
   - For active logits `s_i` (`W_act` keys) and missing count `m = max(0, T_ref - W_act)`:
     - Trim top 15% of `s_i` → `mu_bg = mean(s_trim)`, `sigma_bg = min(3.0, 1.25 * std(s_trim))`.
     - `b_pc = log(m) + mu_bg + 0.5 * sigma_bg**2`; add `exp(b_pc - s_max)` to softmax denominator (keeps peak sharpness 100% intact!).
     - Test BOTH `v_bg = 0` AND Mean-Field numerator `+ exp(b_pc - s_max) * v_bg_mean`.
   - Test strictly on `Exp 2E` `Q8/A6` (`9/12` zero, `5/12` halo collapses) and `MT-KV h=6` (`16.73%` WER) — focusing on missing **future** keys `A` (since left `W=128` only misses `2.23%` mean mass!).
   - **PASS (`PC-Softmax`):** Cuts `Libri90 h=6` WER by `>= 2.0 pp` OR rescues `>= 50%` of `Q8/A6` collapses with `0` `U24` regressions. **KILL** if `< 1.5 pp`.

---

### Phase 2 — Component Grafting & Weight-Space Model Surgery (`M1`: Sibling FastConformer Parts → 1 Single `0.6B` Model!) (~2–3 h)

> **Critical disk rule:** Download **ONE** sibling checkpoint at a time (inspect `config.yaml` + `tokenizer.model` + weights in `fp16`/safetensors or `.nemo` stream-extract; **delete immediately** after extracting/saving `wave16_lineage.json` or rejected grafts!). Check `C: >= 3.5 GB` free before each download. Note: PyTorch CPU handles `0.6B` weight inspection/merging/SVD effortlessly in `~2.5 GB` RAM (NO GPU, NO backprop!).

#### Step 2.1 — Lineage, Tokenizer & Representation-Alignment Probe (`experiments/exp21_lineage_probe.py`)
Compare **`nvidia/parakeet-tdt-0.6b-v2`** (anchor) against:
1. **`nvidia/parakeet-unified-en-0.6b`** (closest dual-mode sibling: offline `5.91%`, streaming `6.14–6.52%`!)
2. **`nvidia/nemotron-speech-streaming-en-0.6b`** (true cache-aware causal sibling: `7.07%` @ `0.56 s`, `7.67%` @ `0.16 s`!)

**Compute exact compatibility diagnostics (takes ~10 min/model on CPU!):**
1. **Tokenizer exact-ID overlap:** compare `piece[i]` for `i = 0..1023` (`exact_match_pct`! Expect either `~100%` shared NVIDIA SP tokenizer OR divergent order — **DO NOT graft/merge heads without verifying this!**).
2. **Parameter shape diff:** confirm exact matching shapes across `pre_encode`, `layers.{0..23}.{feed_forward1, self_attn, conv, feed_forward2, norm_*}`, `decoder.prediction.dec_rnn`, `joint`.
3. **Per-layer weight cosine similarity `cos(W_v2^{(l)}, W_sib^{(l)})`** across `W_q, W_k, W_v, W_o, FFN1, FFN2, DWConv, pw1, pw2` (`L0..L23`).
   - `cos > 0.5`: **SAME pretrained basin** → direct **Weight Merging (`LERP/SLERP/TIES`) + Direct Component Transplant** are viable!
   - `cos ≈ 0.0`: **DIFFERENT init / permutation** → direct weight averaging will destroy accuracy! Must use **Linear CKA + Orthogonal Procrustes / ZipIt / Git Re-Basin alignment** (or graft whole contiguous blocks + Procrustes bridge!).
4. **Per-layer activation Linear CKA** on 20 Libri90 clips (`L0..L23` + post-encoder `1024`-dim space before `joint`!).
   - Also compute **Procrustes residual MSE `min_{Q ∈ O(1024)} ||H_sib Q − H_v2||_F^2 / ||H_v2||_F^2`** at every layer `l ∈ {0, 3, 6, 9, 12, 15, 18, 21, 23}`!
- Save: `results/wave16_lineage_<sibling>.json`.

#### Step 2.2 — Execute the 4 Single-Model Component Grafts & Merges (ONLY those unlocked by Step 2.1!)

*Always save **1 single `0.6B` model** and evaluate at `R ∈ {0, 2, 4, 7, 14}` (`0, 160, 320, 560, 1120 ms` lookahead!) on `Libri90 + long-27 + TV + canaries`!*

1. **Graft G1 — Causal `pre_encode` + Causal `K=9` DWConv Transplant (`nemotron` → `parakeet-tdt-0.6b-v2`):**
   - If Step 2.1 confirms **same basin** (`weight cos > 0.3` on `pw1`/`FFN` or `CKA > 0.85`):
     - Replace `pre_encode` (making subsampling **strictly causal**!) + all 24 `DWConv` kernels (making all 24 conv blocks **strictly causal**!) inside `parakeet-tdt-0.6b-v2` with `nemotron-speech-streaming-en-0.6b`'s causal weights.
     - Keep `parakeet-tdt-0.6b-v2`'s `FFN` + `MHA` + `TDT` head intact!
     - Also test **hybrid channel-aligned transplant** (if `CKA > 0.80` but weight perm differs, match `DWConv` channels via `Hungarian linear_sum_assignment` on `pw1` + `pw2` weight correlation!).
     - Test **`G1 + Causal-CORP` residual polish** (Phase 3 folds `1024×1024` ridge into `pw2`/`W_o` to heal any remaining seam shift!).

2. **Graft G2 — Procrustes-Bridged Streaming Encoder + `parakeet-tdt-0.6b-v2` TDT Head (1 Single `0.6B` Model!):**
   - **Why this is genius:** `TDT` skips blanks/durations up to 4 frames (faster CPU decode + `parakeet-tdt-0.6b-v2`'s calibrated punctuation/ITN!). `nemotron`/`unified` uses plain `RNN-T` (`1025`).
   - If `tokenizer` matches (`exact_match_pct >= 98%`, else map output rows of `joint.joint_net.2`!):
     - Take the **streaming encoder** (`nemotron` or `unified`).
     - Fit **1 closed-form `1024×1024` ridge/Procrustes matrix `M_enc`** on 50 Libri clips mapping `H_stream_enc(x) @ M_enc ≈ H_tdt_v2_enc(x)`.
     - Fold `M_enc` **directly into layer 23's output weights** (`FFN2.linear2` + `out_proj` scale — **`0` extra runtime FLOPs!**), then attach `parakeet-tdt-0.6b-v2`'s `decoder + joiner` (`TDT`!).
     - *Check:* Evaluate streaming WER at `160 / 560 ms` AND offline WER AND exact decode speed!

3. **Graft G3 — Depth-Scheduled Weight-Space Merging (`LERP` / `SLERP` / `TIES`):**
   - *Only if Step 2.1 shows same basin (`cos > 0.35`, otherwise run `Git Re-Basin` permutation match first and verify loss barrier drops!).*
   - Merge **`parakeet-tdt-0.6b-v2` (anchor `θ_v2`)** × **`parakeet-unified-en-0.6b` (`θ_uni`)** (and separately × **`nemotron` `θ_nem`**!):
     - **Uniform sweep:** `α ∈ {0.2, 0.4, 0.5, 0.6, 0.8}` where `θ = (1-α)θ_v2 + α θ_sib` (`LERP` + `SLERP` + `TIES density=0.5`).
     - **Depth-scheduled (the causal hypothesis!):**
       - Lower/conv layers (`L0..L11`): bias **causal** (`α_low ∈ {0.7, 0.9, 1.0}`) so boundary representations never demand future audio!
       - Upper/semantic layers (`L12..L23`): bias **accuracy** (`α_high ∈ {0.0, 0.25, 0.5}`) to keep `parakeet-tdt-0.6b-v2` sharpness!
     - **Also test component-wise merge:** merge **ONLY `conv + norm`** vs **ONLY `attn + FFN`** vs **all**.

4. **Graft G4 — Make `parakeet-unified-en-0.6b` Itself Cache-Aware / Low-Recompute (`0` Extra Models!):**
   - Remember `parakeet-unified-en-0.6b` **already beats `parakeet-tdt-0.6b-v2` offline (`5.91%` vs `6.05%`!)** and gets **`6.14–6.52%`** streaming at `0.56–2.08 s` — its only problem is **buffered `5.6 s` left-context recompute (`7.4×–12×`)**!
   - Test **KV-caching** `parakeet-unified-en-0.6b`'s chunked attention layers directly (using Frost's existing `stateful_encoder.py` KV-cache patcher!) + Dynamic Chunk Conv ring buffer (like `conv_state_{0..23}`) so recompute drops from **`7.4×–12×` → `1.0×–1.5×`**! (Exact streaming math parity check vs buffered reference first!)

**Phase 2 PASS Gate (for ANY graft/merge):**
- **SINGLE model** (`≤ 650 MB` int8 equivalent), `OASR` + `AA` eligible!
- At **`R ≤ 7` (`≤ 560 ms` lookahead)**: beats `U24` streaming lag (`2.58 s` → **`≤ 0.65 s`**!) AND hits **`Libri90 ≤ 4.0%`**, **`0/12` canary collapses**, **`enc RTF ≤ 0.25`** on `i3-1115G4`!
- **Stretch (world-class frontier!):** At **`R ≤ 2` (`≤ 160 ms`)** OR **`R ≤ 7` (`560 ms`)**, **matches or beats `nemotron-speech-streaming-en-0.6b`** (`7.67%` @ `160 ms` / `7.07%` @ `560 ms` OASR)!

---

### Phase 3 — Zero-Backprop Closed-Form Layer-by-Layer Causalization (`M3`: `Causal-CORP`, `0` GPU, `0` Gradients!) (~2–6 h CPU)

> **Why this is the strongest pure-math fallback on frozen `parakeet-tdt-0.6b-v2` (and stacks cleanly ON TOP of Phase 2 `G1`/`G3`!):**
> Prior Frost `R-02` (`IAR`) fit only **1** matrix at the *final* layer (`L23`), letting causal errors compound exponentially across `L0..L22`. **`Causal-CORP`** corrects EVERY layer `0 → 23` sequentially, **exposure-matched**, using pure closed-form ridge regression / SVD folded **directly into existing linear weights** (**`0` extra runtime FLOPs, `0` extra params, `0` gradients, `1` single `parakeet-tdt-0.6b-v2` ONNX!**).

#### Mathematical Formulation (`experiments/exp31_causal_corp.py`)
Let `R ∈ {2, 4, 6, 7}` frames (`160–560 ms` lookahead target). Use **`~45 min` of unlabeled audio** (`~250–350` diverse LibriSpeech + TV-style / noisy clips — **NO transcripts required!** The teacher is full-context offline `parakeet-tdt-0.6b-v2`!). *Hold out `Libri90 + long-27 + TV + canaries` strictly untouched for eval!*

Run **sequentially `l = 0, 1, ..., 23`** (at step `l`, layers `0..l-1` already carry their newly folded causal weights, so inputs `X_caus^{(l)}` are **exposure-matched** — critical!):

1. **Streaming Gram Matrix Accumulator (`4 MB` fp32 RAM — fits effortlessly on `8 GB` laptop!):**
   - Never materialize all `[N, 1024]` activations at once! Stream clip-by-clip accumulating:
     - `G_xx = Σ X_caus^T X_caus` (`1024×1024`, float64!)
     - `G_xy = Σ X_caus^T Y_off` (`1024×1024`, float64!)
     - Mean vectors `mu_x, mu_y` (if folding bias terms too!).
2. **Step A — Causal Depthwise Conv Ridge (per channel `c`!):**
   - For symmetric `K=9` `DWConv` truncated to causal (`[−8..0]` or `[−(4+r)..r]` where `r ≤ R`), solve per-channel ridge `w̃_c = (Z_c^T Z_c + λ I)^{-1} Z_c^T y_off,c` (`9×9` linear system — takes `< 5 seconds` for all 24 layers!).
   - Compare initialization `arm_minphase` (from Exp 1.2) vs `arm_orig_trunc`!
3. **Step B — Attention Output Folding (`W_o'`, zero extra FLOPs!):**
   - Compute `A_off^{(l)}` (full-context teacher MHA output before `W_o` or post-`W_o`) and `A_caus^{(l)}` (chunked/causal MHA output on `X_caus^{(l)}`, optionally with `PC-Softmax`!).
   - Solve **damped ridge toward Identity** (prevents overfitting & preserves singular spectrum!):
     ```python
     # M_l minimizes ||A_caus @ M - A_off||_F^2 + lam * ||M - I||_F^2
     d = G_xx.shape[0]
     lhs = G_xx + lam * np.eye(d, dtype=np.float64)
     rhs = G_xy + lam * np.eye(d, dtype=np.float64)
     M_l = np.linalg.solve(lhs, rhs)
     # Fold directly into W_o (post-matmul): X @ (W_o @ M_l)  (0 extra FLOPs!)
     ```
   - Sweep `lam ∈ {1e-2, 1e-1, 1.0, 10.0} * trace(G_xx) / d` on held-out 20-clip dev MSE (NEVER on `Libri90`!), and also compare **Orthogonal Procrustes** (`U, _, Vt = svd(G_xy); Q_l = U @ Vt` — strictly norm-preserving, zero amplification of collapse tails!).
4. **Step C — Full-Block / `FFN2` Folding (`W_ffn2'`, zero extra FLOPs!):**
   - Only if `M_l` on `W_o` + causal `DWConv` lowers per-layer cosine distance vs `H_off^{(l)}` by `>= 10%`, test folding a heavily damped residual matrix `M_ffn^{(l)}` (or **diagonal + rank-32** correction!) into `FFN2.linear2` (and bias `b_ffn2' = b_ffn2 @ M_ffn + (mu_y - mu_x @ M_ffn)`!).
5. **Re-export ONE single patched int8 ONNX** (`models-native/parakeet06b-v2-causal-corp.int8.onnx` in temp!) and test strictly on **held-out `Libri90 + long-27 + TV + canaries` + full LibriSpeech if green**!
6. **Mandatory Checkpoint Ablation Table:**
   - Raw causal `R=4/6` vs `min-phase DWConv` vs `causal DWConv ridge` vs `+ W_o ridge/Procrustes` vs `+ FFN2 ridge` vs **`Phase 2 G1/G3 + Causal-CORP`!**
   - **Record `cos(H_caus^{(l)}, H_off^{(l)})` at every layer `l=0..23`** so you see *visually* whether error compounding stops!

**Phase 3 PASS Gate:**
- At **`R ≤ 7` (`≤ 560 ms`)** (or `R ≤ 4`, `320 ms`!): beats baseline causal `Exp 2E` / `U24` lag by **`>= 1.8 s`**, **Libri90 `≤ 4.0%`** (stretch: `≤ 3.0%`!), **`0` new canary collapses**, **RTF `≤ 0.20`** (zero extra FLOPs!).
- **Also check full-context offline WER** (verify we didn't wreck `OASR` offline if dual-mode is desired!).
- **KILL:** If exposure-matched `L0..L23` MSE improves `< 15%` OR `Libri90` `R=6` remains `> 6.5%` → stop pure 0-backprop causalization; document exact per-layer curve proving the empirical training-free floor and escalate to Phase 4 / Phase 5!

---

### Phase 4 — Single-Model Streaming Sibling Ground-Truth Benchmark (`M5`, 0 Training) (~45 min)

*Measure the exact CPU/RAM/WER ground truth of NVIDIA's single-model native streaming FastConformers on THIS laptop (`i3-1115G4`), so every claim vs `parakeet-tdt-0.6b-v2` is 100% `MEASURED`, zero guesswork:*

1. Check `C: >= 2.5 GB` free. Benchmark **ONE at a time** via `sherpa-onnx 2.0.4` (delete tarball + unpacked dir right after saving JSON if not promoted!):
   - **`nemotron-speech-streaming-en-0.6b` INT8** (`160 ms` AND `560 ms` — **do NOT bother with `80 ms` unless `160 ms` has `chunk_ms_p95 <= 55 ms`!**; archive `~464–469 MB`, unpacked `~662 MB`).
   - **`parakeet-unified-en-0.6b` INT8** (check streaming export vs `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming.tar.bz2`).
   - *(Optional Indic/Hinglish check: `nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11.tar.bz2` with **mandatory `1.0 s` silence prepend** to prevent the `44.9%` first-word deletion bug!)*
2. Measure exact `chunk_ms (p50/p95/max)`, `RTF`, `TTFT`, `paced wall_lag_p50/p95`, `RSS_load/peak`, `Libri90 WER` (Whisper + `frost.wer`), `TV WER`, `Monsoon20 WER`, `Earnings22 (OASR)`.
3. **Why critical:** Gives you an exact **apples-to-apples chart** comparing:
   - `parakeet-tdt-0.6b-v2` (`U24`, `U24H14`, Phase 1 `M2`, Phase 2 `M1`, Phase 3 `M3`)
   - vs `nemotron-speech-streaming-en-0.6b` (`160 ms` / `560 ms`)
   - vs `parakeet-unified-en-0.6b`.

---

### Phase 5 — Minimal-Compute Single-Model Conversion (`M4`: `MCR-RNNT` LoRA Self-Distillation, `arXiv:2604.19079`) [FENCED: Requires User Opt-In + 1 Cloud GPU!]

> **DO NOT run on `i3-1115G4` laptop.** Trigger ONLY if Phases 1–3 leave `R ≤ 7` (`≤ 560 ms`) WER above target (`> 3.5%` Libri90 or `> 7.0%` OASR). This is the **single best ML algorithm known in 2026** to turn **`parakeet-tdt-0.6b-v2`** into a **single true-streaming `0.6B` model** matching/beating `nemotron` at `160–560 ms` while staying **100% OASR & AA single-model eligible**!

**Complete Training Blueprint (write `experiments/train_mcr_tdt_lora.py` ready to launch on 1× T4/L4/A10G/A100!):**
1. **Load base:** `nvidia/parakeet-tdt-0.6b-v2` (both frozen **teacher** in bf16 AND **student** copy).
2. **Make student structurally streamable (`1` model, zero extra params after merge!):**
   - Convert all 24 `DWConv` (`K=9`) layers to **Dynamic Chunk Conv / Causal Conv** (zero future taps across chunk boundary; keep kernel size `9` — `221K` trainable params!).
   - Replace full-context attention mask during student forward with **random chunk-limited mask**: sample `chunk_size Q ∈ {2, 4, 7, 14}` (`160, 320, 560, 1120 ms`) + `right_context R ∈ {0, 1, 2, 4, 6}` + `left_context L = 70` frames (`5.6 s`) **OR** `L = 128`! Sample **20% full offline** batches to guarantee `0` offline forgetting!
   - Optional: convert `pre_encode` to causal (`0` future mel frames) or keep `80 ms` shared non-causal subsampling (`arXiv:2604.19079` kept shared `8×` non-causal subsampling for best dual-mode quality!).
3. **PEFT Parameter Set (`~1.5–2.5%` trainable, freezes `~97.5%` of `609M`!):**
   - Unfreeze ALL 24 `DWConv` kernels (`221K`), `LayerNorm`/`BatchNorm` (`~100K`), optional `pre_encode` convs (`~4M`).
   - Attach **LoRA `r=32, α=64`** to `self_attn.{linear_q, linear_k, linear_v, linear_out}` and `feed_forward.{linear1, linear2}` across all 24 layers (`~12–16M` params).
   - Keep `decoder` + `joint` **frozen** first (anchors exact `TDT` timing & punctuation!), then optionally unfreeze `joint` last 500 steps.
4. **Loss (Exact Mode-Consistency Self-Distillation, `arXiv:2604.19079`):**
   - **`L_total = L_tdt(student, y) + λ_enc * (1 - cos(H_student, H_teacher.detach())) + λ_kd * KL_joint(P_teacher.detach() || P_student)`**
   - Suggested start: `λ_enc = 2.0`, `λ_kd = 1.0`, `T_kd = 1.5`, LR `2e-4` cosine w/ 10% warmup, bf16, grad clip `1.0`.
   - **Data (zero manual labeling needed — teacher pseudo-labels work too!):** `LibriSpeech 960h` (exact fast validation) + optional `200–500h` diverse spontaneous/noisy speech (`GigaSpeech-M`, `SPGI`, `AMI`, `VoxPopuli`).
   - **Duration:** `~10–30k` steps (~`4–12` GPU-hrs on 1× L4/A10G/A100!).
5. **Merge & Export (ZERO runtime overhead!):**
   - `W_merged = W_base + (α/r) * B @ A` → merge all LoRAs cleanly back into base weights.
   - Export **single cache-aware streaming ONNX (`encoder.int8.onnx` + `decoder.int8.onnx` + `joiner.int8.onnx`)** using exact dynamic-INT8 quantization (`~622 MB`!).
   - Verify **single-model `OASR` 8-dataset avg + `AA-WER Streaming` + `i3-1115G4` paced live lag**!
   - **Target:** `OASR` offline `≤ 6.1%`, **`560 ms` streaming `≤ 6.5%`** (beating `nemotron 7.07%`!), **`160 ms` streaming `≤ 7.3%`** (beating `nemotron 7.67%` and `parakeet-unified 8.44%`!), **`RTF ≤ 0.16` on `i3-1115G4`!**

---

### Phase 6 — Unify Live Server, UI & Pending Wave-15 Hygiene (~2 h)

Once the winning **single-model** engine is chosen (from Phase 1, 2, 3, 4, or 5!):
1. **Unify ALL entry points** (`experiments/stateful_live_server.py`, `web_ui/server.py`; document `desktop/` Nival bridge plan):
   - Lower `AudioWorklet` `batchSize` from `1024` (`64 ms`) → **`512` (`32 ms`)** (`web_ui/frost-capture.worklet.js:L49` & `stateful_live_server.py:L1385`)!
   - Wire `frost/stream/local_agreement.py` (`Exp 1C`) for any mutable-tail preview mode, rendering **bright immutable committed** vs **dim live interim** from the **same single model**!
   - Ensure `rescue` retraction is handled cleanly in UI (via `revision_id` + `turn_final` replace events) so `rescue="auto"` can safely turn ON live!
   - Add **live mic paced check** on `mic_laptop.wav`, `mic_ptrons.wav`, `testing_video_english_16k.wav` (`rate=1.0`).
2. **Finish pending Wave-15 gates** (now unblocked by Phase 0 disk cleanup!):
   - `U24H14` full-Libri 5,559-utt gate (`effective <= 2.73429%`, `0` regressions, `0` fallbacks) + Earnings22 check.
   - `Q32/A96` full-Libri check (accuracy operating point, after disentangling normalizer-schedule offset).
3. **Final Verification & Outputs:**
   - Full `python -m pytest -q` checkpoint (baseline was **`321 passed`**).
   - Paired bootstrap / McNemar significance test on full LibriSpeech word errors.
   - Write **`results/wave16_single_model_summary.json`**:
     ```json
     {
       "snapshot_commit": "<git rev-parse HEAD>",
       "single_model_only": true,
       "oasr_eligible": true,
       "cpu": "i3-1115G4 2C/4T AVX-512-VNNI",
       "ort_version": "1.22.0",
       "disk_free_gb_after": 0.0,
       "results": {
         "baseline_u24": {"ttft_p50_s": 3.391, "lag_p50_s": 2.585, "lag_p95_s": 3.284, "rtf": 0.1763, "libri_whisper_eff": 2.7343},
         "baseline_u24h14": {"ttft_p50_s": 2.703, "lag_p50_s": 2.496, "lag_p95_s": 3.278, "rtf": 0.1589, "libri_whisper_eff": null},
         "baseline_offline_int8": {"rtf": 0.0634, "libri_whisper": 2.4471, "libri_oasr": 2.0795, "rss_peak_mb": null},
         "m2_s1_sliding_prefix": {"h4_wer": null, "interim_lag_p50_s": null, "rtf": null, "verdict": "PASS|KILL"},
         "m2_s2_minphase_dwconv": {"a4_wer": null, "a6_wer": null, "canary_collapses": null, "verdict": "PASS|KILL"},
         "m2_s3_mtkv_opt": {"rtf": null, "mutable_lag_p50_s": null, "commit_exact": null, "verdict": "PASS|KILL"},
         "m2_s3_pc_softmax": {"libri90_h6_delta_pp": null, "q8a6_collapses": null, "verdict": "PASS|KILL"},
         "m1_lineage": {"uni_vocab_exact_pct": null, "nem_vocab_exact_pct": null, "uni_cka_min": null, "nem_cka_min": null},
         "m1_best_graft_or_merge": {"name": null, "lookahead_ms": null, "libri90_wer": null, "tv_wer": null, "rtf": null, "verdict": "PASS|KILL"},
         "m3_causal_corp": {"lookahead_ms": null, "libri90_wer": null, "rtf": null, "layer23_cos": null, "verdict": "PASS|KILL"},
         "m5_nemotron_streaming": {"chunk_ms": null, "libri90_wer": null, "tv_wer": null, "rtf": null, "rss_peak_mb": null},
         "m5_parakeet_unified": {"lookahead_ms": null, "libri90_wer": null, "rtf": null, "rss_peak_mb": null},
         "m4_mcr_lora_script_ready": false
       },
       "recommended_single_model": "<name>",
       "negative_ledger_updates": []
     }
     ```
   - Write `docs/wave16_single_model/WAVE16_FINAL_REPORT.md` + append to `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md`.

---

## 4. Paste-Ready Autonomous Kickoff Prompt for Your Coding Agent

```text
Execute docs/FROST_REALTIME_LIVE_ASR_MASTER_PLAN.md autonomously end-to-end on C:\Users\Keshav suthar\Desktop\frost-asr.
HARD RULE: ONE SINGLE ~0.6B MODEL AT INFERENCE TIME (100% Hugging Face OASR & Artificial Analysis single-model eligible). Do NOT deploy any dual-model runtime (no EOU-120M sidecar).
Mission: convert non-streaming parakeet-tdt-0.6b-v2 into a true real-time word-by-word streaming model (<=0.30-0.56 s lag) using component grafting, weight merging, DSP causalization, zero-pad-free sliding prefix, PC-Softmax, and closed-form layer-by-layer Causal-CORP ridge folding — preparing fenced MCR-RNNT LoRA code only if 0-backprop hits the empirical floor.
Constraints:
- Hardware: i3-1115G4 (2C/4T, 8 GB RAM, AVX-512F + AVX-512 VNNI confirmed live).
- Pin onnxruntime==1.22.0 (never upgrade to 1.25-1.27; issue #34035).
- Hold HeavyEvalLock for every ORT eval. Keep C: >= 2.0 GB free; delete rejected checkpoints immediately after recording JSON results.
- Never re-run closed dead ends in Section 1. Never mix Whisper-proxy, OASR, and frost.wer scorers.
- Preserve results/*.json, docs/, and wave15/feature_dump*.
Execution order (do not pause between phases unless a PASS/KILL gate escalates to cloud GPU):
1. Phase 0: safely delete ONLY duplicate cached stateful_encoder_*.onnx and *.linpos.npz in %LOCALAPPDATA%\Temp\opencode\{wave15,wave12}\ (verify C: >= 4.5 GB free); pin ORT 1.22.0; build probe_offline_window_curve.py + probe_erf_alpha.py; wire direct-path cached ONNX loader (-610 MB RSS).
2. Phase 1 (0 downloads): Exp 1.1 zero-pad-free single_shot_encode sliding-prefix + LA-2 (h_right=0..12); Exp 1.2 minimum-phase spectral factorization of all 24 K=9 DWConv kernels (arms a/b/c/d); Exp 1.3 MT-KV paced 5-clock + VAD-gated/spine-KV reuse + PC-Softmax/Mean-Field v_bg Python hook probe on h=6 & Q8/A6.
3. Phase 2 (component grafting / merging -> 1 single 0.6B model): run exp21_lineage_probe.py (exact vocab ID match, weight cosine, linear CKA, Procrustes MSE) vs parakeet-unified-en-0.6b and nemotron-speech-streaming-en-0.6b (one download at a time, delete rejected weights); execute unlocked grafts G1 (causal pre_encode + DWConv transplant), G2 (Procrustes-bridged streaming encoder + TDT head), G3 (depth-scheduled LERP/SLERP/TIES merge), G4 (KV-cached parakeet-unified-en-0.6b).
4. Phase 3 (0-backprop closed-form Causal-CORP): sequential exposure-matched L0->L23 ridge/Procrustes folded directly into DWConv, W_o, and FFN2 (0 extra FLOPs, 4 MB Gram matrix on CPU, unlabeled audio only, Libri90+long27+TV+canaries strictly held out). Stack on top of Phase 2 best graft if promising.
5. Phase 4: measure ground-truth CPU RTF, RSS, TTFT, lag, and WER of single-model nemotron-speech-streaming-en-0.6b (160ms/560ms) and parakeet-unified-en-0.6b on i3-1115G4 (delete non-promoted downloads).
6. Phase 5 (fenced — write script only, DO NOT train on laptop): emit ready-to-run experiments/train_mcr_tdt_lora.py implementing arXiv:2604.19079 MCR-RNNT LoRA self-distillation from frozen parakeet-tdt-0.6b-v2 -> causal/dynamic-chunk streaming single 0.6B model.
7. Phase 6: wire winning single model into stateful_live_server.py & web_ui/server.py (32 ms AudioWorklet, bright/dim LocalAgreement UI, safe revision_id retraction), run pending U24H14/Q32A96 full-Libri gates, run full pytest, write results/wave16_single_model_summary.json and docs/wave16_single_model/WAVE16_FINAL_REPORT.md.
```
