# Wave-11 Tiny Trained Micro-Modules via Closed-Form Regression (no GPU, no backprop)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Temp-only; no repo edits.** Directory: `%LOCALAPPDATA%\Temp\opencode\wave11_tiny\`.
Heavy ORT runs serialized under the shared `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir lock, 5 s poll,
30 s heartbeat, stale >15 min break), `threads=2`, graph built in memory, one encoder session at a time.
WER/CER use the repo `frost.wer` normaliser and whole-utterance pop-norm mel (same harness as U24/wave-10
references); incremental greedy TDT, Q=16, L=128, W=128. **Consolidated machine-readable table: `wave11_table.json`
(+ `wave11_table.md`); full per-utterance results in `results_tiny_libri.json`, `boundary_results.json`.**

## 0. TL;DR

1. **Learned conv right-halo predictor (Module 1) works in closed form and beats the wave-10 static mean halo at
   its own game, but does not fix the other-set WER regression.**
   * Per-layer PCA-VAR (last `p=2` frames -> next 4 frames in a 64-dim PCA subspace, ridge `alpha=300`) lowers
     held-out missing-frame MSE by **20% relative to the window-mean halo on Libri val (0.550 vs 0.690 of zero-pad;
     per-layer average 0.534 vs 0.689)** and by 17% on Monsoon val / Monsoon6, 4% on TV; it beats the window mean on
     **24/24 layers** on Libri/Monsoon and 19/24 on TV. Fit is closed-form numpy (17.7 s CPU, 24 clips, 2,748 frames;
     no GPU/backprop); the module is **3.96M params (15.85 MB fp32 / 7.93 MB fp16, 0.66% of the 0.6B base),
     10.2M MACs/chunk**, with no measurable chunk-time overhead (same-session median 179.9 ms vs 184.4 ms mean-only,
     delta within host noise; theory <1-2 ms).
   * **WER (pure learned halo, A=24): Libri 60+30 clean 2.37 / other 3.62%** (U24 2.63/3.13; wave-10 mean halo A24
     2.63/3.62), exact 41/90 (vs 25/90 mean halo), 18 word edits (vs 22), long-27 raw **2.34%** with **0/27 collapses**
     and both collapses rescued (1455 2.04%/105 tok, 1790 0.00%/73 tok), **TV 2.44%** (vs U24 3.66), Monsoon6 7.45%
     (+1 word vs U24). At A=20: clean 2.54 / other 3.62, exact 42/90, edits 14, long raw 2.43%, 0/27 collapses,
     TV 3.66 & Monsoon6 6.38 word-identical to U24. **Target "no other-set +0.49 pp regression" NOT met** (other stays
     3.62); learned halo A24 is a strict upgrade over static mean halo A24 (clean −0.26 pp, exact +16, edits −4, TV
     2.44, long raw 2.34) and ties U24 overall (2.80 vs 2.80), but trades other-set (+0.49 pp) for clean/TV/long gains.
2. **Best overall config is training-free: tail-gated window-mean halo at A=20** (`halo=0` on truncated final
   windows). Libri **clean 2.28 / other 3.46%** (overall 2.69 vs U24 2.80, mean halo A20 2.86), **exact 61/90** (vs 22),
   **10 word edits** (vs 15), tokens 3454 vs U24 3466 (other-set tokens 1131 = U24 exactly), long-27 raw **2.43%**,
   **0/27 collapses**, both rescued (2.04%/0.00%), **TV 2.44%** (2 edits vs U24 6), **Monsoon6 6.38% word-identical to
   U24 (6/6 exact strings)**. It removes the systematic `clean:559` / `other:0` flips and shrinks the other-set
   regression from +0.49 pp to **+0.33 pp** (3.46 vs 3.13), though it does not eliminate it.
3. **Lookahead/future-frame predictor (Module 2): feasibility falsified, not deployed.** Linear forecasts of the 8
   frames A=16 would have to invent to mimic A=24 are far worse than at the 4-frame halo horizon: pred/window-mean
   MSE 0.882 in-domain (Libri val) but **1.019 on TV (worse than a static mean)** and 0.919 on Monsoon val; final
   encoder frames 0.923 in-domain / 1.010 TV. Per-horizon error grows 0.45→0.70 (Libri val) and 0.58→0.81 (TV).
   The conv halo is only 4 taps; replacing 8 attention lookahead frames needs trained adapters, not closed-form
   regression.
4. **Boundary correction / output calibration (Module 3): negative.** Paired U24 streaming vs whole-file frames
   differ strongly (cos 0.86-0.92, MSE 0.69-1.48 across splits) and are not a fixed channel-wise linear function:
   the best global 1024x1024 ridge map (`alpha=10`) makes held-out frame MSE 1.19-1.40× **worse than identity**;
   applied to frames it gives Libri **4.56/4.12%**, TV 7.93%, Monsoon6 9.57% (despite 0/27 long collapses). A
   boundary-only variant (last-4 + first-4 core frames) gives clean 4.73%; diagonal affine gives 2.63/3.62 with a
   **new long collapse** (`test-clean_long:319`, 4.34% raw); a 1030-param TDT logit-bias calibration rescues long
   collapses (0/27; 1455 18.37%, 1790 0.00%) but worsens Libri other to 3.79% (+0.66 pp vs U24) and long raw to
   3.39%. None beats halo/U24.
5. **Bottom line:** closed-form micro-training is viable and cheap for the **local 4-tap conv halo** (17.7 s CPU,
   15.9 MB, no measurable inference cost) and yields the first learned improvement over the wave-10 static mean
   halo (MSE −20%, clean WER −0.26 pp vs mean halo A24, TV 2.44%, collapse rescue preserved). It does **not** beat
   the training-free tail-gated mean halo A20 on overall WER/exactness, and closed-form linear modules fail for
   attention lookahead and streaming-to-whole hidden alignment. Recommended: validate tail-gated mean halo A20
   more widely; keep the learned halo as an optional A24 clean/exact/TV module, not as an other-set fix.

## 1. What was explored and how (data, leakage, constraints)

Three mathematically clean closed-form micro-modules were explored on top of the frozen Parakeet-TDT-0.6B-v2
int8 stateful graph (`stateful_encoder._build_patched_model_ex`, masked graph `linpos_cache + dw_exact`, Q=16):

1. **Learned conv right-halo predictor (Module 1).** Wave-10 replaced the 4 zero frames appended after each chunk's
   last GLU-conv input (`where_out_k`, `[1,1024,E]`) with 4 copies of the chunk mean: collapses 2/27→0/27 but
   other-set WER +0.49 pp. Instead of a static mean, fit per layer a low-rank linear predictor of the **actual next
   4 frames** of `where_out_k` from the last `p` frames: PCA-VAR in a 64-dim PCA channel subspace (last p=2 frames ->
   4 future frames, ridge alpha=300), closed-form numpy PCA + ridge. The predictor is evaluated inside the ONNX
   graph per layer (Pad/Slice/Transpose/Sub/MatMul/Reshape/Add/Transpose, 165,120 params/layer, 3,962,880 total =
   15.85 MB fp32 / 7.93 MB fp16, 10.2M MACs/chunk total) and blended at runtime:
   `halo_k = w_all*mean_all4 + w_rec*mean_rec4 + w_pred*pred4_k`; `halo_tail_scale` optionally zeroes the halo on
   truncated final windows (tail gating). Models: `learned_libri.npz` (primary), `learned_monsoon.npz` (cross-domain).
2. **Lookahead / future-frame predictor feasibility (Module 2).** Using extracted whole-utterance `where_out` and
   final encoder frames, test held-out linear forecasts (PCA-VAR p=4, r=64, alpha=300) at the A=24 halo horizon
   (H=4) and at the horizon A=16 would have to invent to mimic A=24 (8 missing frames: a+32..a+39 from window
   a..a+31). No WER deployment (E stays 32 at A=16; the 4-tap halo cannot add attention lookahead keys/values).
3. **Boundary correction / output calibration (Module 3).** Pair U24 streaming core frames `H_s[t]` with whole-file
   single-shot frames `H_w[t]` on train clips (same global frame index) and fit closed-form maps `H_s -> H_w`
   (full 1024x1024 ridge = 1,049,600 params ≈ 4.2 MB fp32; boundary-only; diagonal affine; low-rank truncation)
   plus a 1030-param TDT logit-bias calibration (mean whole-minus-streaming joiner logit delta at matched decoder
   states). Decode corrected frames with TDT on held-out Libri 60+30, long-27, TV, Monsoon6.

### Data splits and leakage statement

| Split | Clips | Audio s | Enc frames (per layer) | Source / disjointness |
|---|---:|---:|---:|---|
| Libri **fit** | 24 (16 clean, 8 other) | 218.9 | 2,748 | test.clean/test.other parquet rows **and chapters disjoint** from Libri90 + long-27; speakers overlap 5/6 clean + 3/4 other fit speakers |
| Libri **val** (hyperparam/selection) | 8 (4, 4) | 61.4 | 770 | rows/chapters disjoint from Libri90 + long-27; speakers overlap (1221,5105 / 2414,7902) |
| Monsoon **fit** (OOD/cross-domain) | 24 (wav 10..33) | 157.4 | 1,980 | disjoint wavs from Monsoon6 (0..5) and val (34..41) |
| Monsoon **val** | 8 (wav 34..41) | 85.1 | 1,069 | same |
| Monsoon6 **eval** | 6 (wav 0..5) | 36.8 | 464 | identical six clips as wave-9 Monsoon6 |
| TV **eval** | 1 | 43.4 | 543 | single clip, wave-9 TV reference |
| **Libri 60+30 test** | 90 (60, 30) | 626.8 | 7,835 | wave-9 stride subset (536 chunks) |
| **long-27 test** | 27 | 421.7 | 5,271 | wave-9 known7 + out_clean10 + out_other10 (341 chunks) |

**Leakage honesty:** train/val/test clips are disjoint utterances and disjoint chapters, but **not speaker-disjoint**:
the 90 stride-sampled Libri test clips cover 39/40 test-clean and 30/33 test-other speakers, so the Libri-fit clips
necessarily share 5 clean + 3 other speakers with the test pool. To mitigate, a second predictor
(`learned_monsoon.npz`) was fit on Monsoon clips only (speaker/domain-disjoint from all Libri sets); its frame-level
MSE is reported on Libri val/TV. Hyperparameters were selected on Libri val / Monsoon val / TV / Monsoon6 frame MSE
only; test-90/long-27 WER was never used for selection. TV and Monsoon6 are single/six-clip OOD diagnostics (one
word ≈ 0.6-1.1 pp). Single-shot `where_out` extraction ran on one in-memory extract-only graph (~1 min total for
all 71 non-test clips; `where_*.npz` fp16).

## 2. Module 1 — Learned conv right-halo predictor

### 2.1 Frame-level (closed-form) fit, held-out MSE

Target = the 4 frames after the current 40-frame window at steady chunks (A=24, E=40, chunk stride 16; exactly the
4 frames the halo replaces). MSE normalized by zero-pad error, averaged over the 24 layers:

| Predictor (per layer) | libri_val | monsoon_val | TV | Monsoon6 |
|---|---:|---:|---:|---:|
| zero pad | 1.000 | 1.000 | 1.000 | 1.000 |
| static fit mean (global) | 0.708 | 0.750 | 0.770 | 0.727 |
| window mean (wave-10 halo) | 0.690 | 0.722 | 0.706 | 0.713 |
| recent-4 mean | 0.831 | 0.790 | 0.823 | 0.769 |
| recent-2 mean | 0.943 | 0.866 | 0.938 | 0.868 |
| persistence (last frame) | 1.068 | 0.966 | 1.111 | 1.038 |
| **learned PCA-VAR (p=2, r=64, a=300, Libri fit)** | **0.550** (per-layer avg 0.534) | **0.596** | **0.678** | **0.593** |
| 50/50 blend (window mean + learned) | 0.575 | 0.600 | **0.643** | 0.598 |
| 75/25 blend | 0.551 | 0.583 | 0.648 | **0.582** |
| learned PCA-VAR (fit on Monsoon fit only; cross-domain) | 0.611 | **0.531** | 0.673 | **0.537** |

* The learned predictor lowers missing-frame MSE by **20% relative to the wave-10 window-mean halo** on Libri val
  (0.550 vs 0.690; per-layer ratio 0.773), **17%** on Monsoon6, **17%** on Monsoon val, and **4%** on TV (per-layer
  ratio 0.946). It beats the window mean on **24/24 layers** for libri_val/monsoon_val/monsoon6 and **19/24** on TV;
  gains are largest in deeper layers (libri_val per-layer ratio 0.70-0.78 for L11-L19 vs 0.81-0.88 for L0-L6; on TV
  early layers L0-L5 are slightly worse than mean (1.01-1.05) while L7-L23 improve (0.87-0.98)).
* 50-75% blends are best OOD on TV (0.643-0.648 vs 0.678 learned-only, 0.706 mean-only) and nearly identical
  in-domain (0.575/0.551 vs 0.550); pure window mean is strictly dominated.
* Hyperparameter evidence (Libri-val, per-layer avg pred/zero): first grid (p∈{4,8}, r∈{16,24,32}, 4 alphas): best
  p=4,r=32,a=100 at 0.5545 (vs 0.6891 mean-window; 0.803 pred/meanwin). Extended grid (p∈{2,3,4,6}, r∈{32,48,64}):
  best p=2,r=64,a=100 at 0.5327; r∈{64,96,128} at p=2: 0.5337 (r64,a300), 0.5242 (r96,a300), 0.5221 (r128,a300) —
  r=128 costs 2.4× params for 1.7 pp of mean-window MSE, so r=64 was chosen as the compact model. Adding latent
  window mean as an extra feature slightly hurt (best VAR+mean 0.5615 vs 0.5327 VAR-only).
* Training cost: 17.7 s CPU numpy (single process, 2 BLAS threads) on 24 clips / 2,748 frames / 2,628 examples per
  layer; no GPU, no gradients. Parameter count per layer: V_in 1024×64 + V_out 64×1024 + W_var 128×256 + b_var 256
  + mu 1024 = 165,120 (3.96M total, 15.85 MB fp32 / 7.93 MB fp16, 0.66% of the 0.6B base model).

### 2.2 WER / CER / collapse results (fresh wave-11 runs; stored wave-10 rows marked)

| Config (A=24 unless noted) | Libri clean / other WER (CER) | Overall 90 WER | Exact / diffs | Word edits (clean/other) | Tokens (U24 3466) | long-27 raw WER | Collapses (1455 / 1790) | TV WER | Monsoon6 WER |
|---|---|---:|---|---:|---:|---:|---|---:|---:|
| U24 zero-pad (stored) | 2.63 / 3.13 (1.10 / 1.08) | 2.80 | 90 / 0 | 0 (0/0) | 3466 | 6.94 | 2/27 (63.3% / 65.6%) | 3.66† | 6.38† |
| mean halo A24 (stored) | 2.63 / 3.62 (1.06 / 1.41) | 2.98 | 25 / 65 | 22 (16/6) | 3428 | 2.43 | 0/27 (2.04% / 0.00%) | n/r | n/r |
| mean halo A20 (stored) | 2.45 / 3.62 (1.21 / 1.31) | 2.86 | 22 / 68 | 15 (8/7) | 3421 | 2.34 | 0/27 (2.04% / 0.00%) | n/r | n/r |
| mean halo A22 (stored) | 2.19 / 3.62 (0.86 / 1.34) | 2.69 | 27 / 63 | 18 (11/7) | 3436 | 2.26 | 0/27 (2.04% / 0.00%) | n/r | n/r |
| **learned halo pure A24** | **2.37 / 3.62** (0.86 / 1.34) | **2.80** | **41 / 49** | **18 (12/6)** | 3451 | **2.34** | **0/27 (2.04% / 0.00%; 105 / 73 tok)** | **2.44** | 7.45 |
| learned+mean 50/50 A24 | 2.37 / 3.62 (0.86 / 1.34) | 2.80 | 29 / 61 | 16 (12/4) | 3439 | 2.52 | 0/27 (2.04% / 0.00%; 106 / 72 tok) | 2.44 | 7.45 |
| **learned halo pure A20** | 2.54 / 3.62 (1.28 / 1.41) | 2.92 | 42 / 48 | 14 (8/6) | 3444 | 2.43 | 0/27 (2.04% / 0.00%; 105 / 73 tok) | 3.66 | 6.38 |
| learned+mean 50/50 A20 | 2.45 / 3.62 (1.20 / 1.31) | 2.86 | 28 / 62 | 12 (7/5) | 3433 | 2.43 | 0/27 (2.04% / 0.00%; 104 / 73 tok) | 2.44 | 7.45 |
| mean halo + **tail gate** A20 | **2.28 / 3.46** (0.96 / 1.31) | **2.69** | **61 / 29** | **10 (5/5)** | **3454** | **2.43** | **0/27 (2.04% / 0.00%; 105 / 74 tok)** | **2.44** | **6.38** |

† TV 3.66 / Monsoon6 6.38 are the stored wave-9 U24 references (fresh wave-11 `stream_U24` U24 texts reproduce them:
TV 3.66%, Monsoon6 6.38% 6/6 exact). n/r = not run in wave-10. Long-27 exact strings: learned A24 5/27, learned A20
5/27, tailgate 9/27 (U24 27/27; mean halo A24 0/27, A20 1/27, A22 2/27). Learned A24 long word edits vs U24 = 60
(includes the two rescued clips), tailgate = 59.

**What changed at word level (learned pure A24 vs U24):** 18 word edits total. Improvements: `clean:172` 5.77→1.92%
(2), `clean:688` 50→25% (3), `clean:1849` 9.30→6.98% (5); remaining edits: `clean:559` 0→11.11% (2; "seas"→"sea",
same systematic flip as mean halo), `other:776` 0→5.88% (1), `other:1455` 3.41→5.68% (2), single edits `other:582`,
`1552`, `2813`. It avoids the mean halo's `other:0` flip (0 edits on `test-other:0`) and 4 clean edits; at A20 the
learned model has 14 edits (clean 8, other 6), TV 3.66% with **0 word edits vs U24** and Monsoon6 6.38% with **0 word
edits vs U24** (word-identical; strings differ on punctuation in 1/6 clips). 50/50 blends give the same Libri WER as
pure learned at A24 (2.37/3.62) but worse exact (29 vs 41) and long raw (2.52 vs 2.34), and at A20 same WER as mean
halo (2.45/3.62) with better exact (28 vs 22) and fewer edits (12 vs 15).

**Inference overhead / params.** Same-session steady-chunk medians on `test-clean:172` (11 steady chunks, A=24,
alternating modes, 4 reps): mean-only `w_pred=0` 184.41 ms, learned 179.89 ms, 50/50 blend 179.86 ms → deltas
**−4.53 / −4.56 ms (within host noise; run medians 173-190 ms)**. The predictor adds 24 × (Pad 2 frames + Slice +
Transpose + Sub + MatMul 2×1024×64 + MatMul 128×256 + Reshape + MatMul 4×64×1024 + Add + Transpose) ≈ 10.2M fp32
MACs/chunk plus small ops; theoretical cost <1-2 ms/chunk on the 2-thread CPU, unresolvable against host noise here.
Params: 3,962,880 (165,120/layer) = 15.85 MB fp32 / 7.93 MB fp16; training 17.7 s CPU; data extraction 1 min ORT.

**Verdict (Module 1):** the tiny trained halo predictor is a genuine, cheap, closed-form win at the **local frame
level** and a **strict improvement over the static mean halo at A=24** (clean 2.63→2.37, exact 25→41, edits 22→18,
TV 2.44, long raw 2.43→2.34, collapses still 0/27, both rescued, overall 2.98→2.80 = U24). It does **not** deliver the
hoped-for elimination of the other-set regression (other remains 3.62 = +0.49 pp vs U24 at A24 and A20), and at
Monsoon6 it costs one word (7.45 vs 6.38) at A24 (none at A20). It is an alternative to the mean halo for
clean/exact/TV-sensitive A24 use, not a U24 replacement by itself.

### 2.3 Module 1b — tail-gated mean halo A20 (training-free follow-up to wave-10)

`halo_A20_tailgate` = wave-10 window-mean halo at A=20 with `halo_tail_scale=0` on truncated final windows
(`a+Q+A > T_expected`), i.e. exact zero pad at true utterance end and mean halo on full windows. Fresh run:
**Libri clean 2.28 / other 3.46% (CER 0.96/1.31), overall 2.69%, exact 61/90, 10 word edits (5 clean/5 other),
tokens 3454 (2323+1131; other-set tokens = U24's 1131 exactly; mean halo A20 lost 45 tokens)**, long-27 raw 2.43%,
**0/27 collapses** (1455 2.04%/105 tok, 1790 0.00%/74 tok), exact 9/27, **TV 2.44%** (2 edits vs U24 6), **Monsoon6
6.38% with 6/6 exact strings (word-identical to U24)**. Only 6 Libri utts change word edits: `clean:172` 5.77→1.92,
`clean:688` 50→25, `other:1455` 3.41→5.68 (slightly worse), `other:582` 10.53→5.26 (improved), `other:2813` (1),
`other:776` 0→5.88; notably **`clean:559` and `other:0` flips disappear**, and 39 more utterances match U24 strings
than mean halo A20 (61 vs 22). It beats the stored mean halo A20 on every headline axis (clean −0.17 pp, other
−0.17 pp, exact +39, edits −5, TV/Monsoon measured clean) at identical compute (one scalar multiply on the halo in
24 layers, <0.1 ms). Caveats: only A20 was tested; combination with the learned predictor or A22 is untested;
TV/Monsoon chunk p50s in this last config (331/299 ms) were inflated by the concurrent boundary decode and are not
comparable. **Verdict: best overall config tested in wave-11; advance tail-gated mean halo A20 to wider validation.**

## 3. Module 2 — Lookahead / future-frame predictor feasibility (no WER deployment)

Why no deployment: at A=16 the encoder window is E=32; the conv halo is only 4 taps appended to the depthwise conv
and cannot create attention lookahead positions. Mimicking A=24 requires 8 extra frames as attention keys/values at
every layer (changing geometry/state); a linear forecast cannot substitute inside attention. We therefore measured
how well linear forecasts predict the missing frames (PCA-VAR p=4, r=64, alpha∈{100,300}, trained on Libri fit,
chosen on Libri val):

| Forecast task | split | pred/zero MSE | pred/window-mean MSE | window-mean/zero | per-horizon pred/zero (h=1..H) |
|---|---|---:|---:|---:|---|
| `where_out`, H=4, A=24 geometry (halo horizon), 24 layers | libri_val | 0.540 | 0.782 | 0.689 | 0.417, 0.529, 0.585, 0.623 |
| same | monsoon_val | 0.612 | 0.842 | 0.727 | 0.489, 0.606, 0.663, 0.690 |
| same | TV | 0.688 | 0.964 | 0.715 | 0.568, 0.693, 0.738, 0.752 |
| same | Monsoon6 | 0.607 | 0.848 | 0.716 | 0.491, 0.604, 0.660, 0.680 |
| **`where_out`, H=8, A=16 geometry (8 missing lookahead frames)** | libri_val | **0.619** | **0.882** | 0.702 | 0.449, 0.562, 0.614, 0.637, 0.651, 0.670, 0.680, 0.698 |
| same | monsoon_val | 0.672 | 0.919 | 0.733 | 0.490, 0.605, 0.665, 0.700, 0.716, 0.725, 0.731, 0.739 |
| same | TV | **0.746** | **1.019** | 0.734 | 0.579, 0.697, 0.747, 0.775, 0.782, 0.787, 0.797, 0.809 |
| same | Monsoon6 | 0.674 | 0.950 | 0.710 | 0.506, 0.632, 0.665, 0.673, 0.710, 0.718, 0.735, 0.747 |
| final encoder output frames, H=4, A=24 geometry (1 PCA-VAR, r=64) | libri_val | 0.771 | 0.846 | 0.912 | 0.661, 0.741, 0.849, 0.853 |
| final encoder output frames, H=8, A=16 geometry | libri_val | 0.883 | 0.923 | 0.956 | 0.684, 0.806, 0.898, 0.912, 0.937, 0.935, 0.952, 0.959 |
| same | monsoon_val | 0.965 | 1.010 | 0.956 | — |
| same | TV | 0.998 | 1.010 | 0.988 | — |

At the **halo horizon (H=4)** linear forecasting is genuinely useful (19-24% below window-mean MSE in-domain, 4%
on TV), which is why Module 1 works. At the **A=16 lookahead horizon (H=8)** forecast error grows monotonically
(0.45→0.70 Libri val; 0.58→0.81 TV), the last-4 block pred/zero is 0.675 (Libri val), 0.794 (TV), 0.728
(Monsoon val), 0.728 (Monsoon6), and on TV it is **worse than a static mean** (pred/meanwin 1.019). Final encoder
frames are less predictable still (H=8 pred/meanwin 0.923 in-domain, 1.010 TV/Monsoon val). Since attention K/V are
linear projections of layer inputs (equally or less predictable) and errors compound across 24 layers, linear
forecasting of 8 missing lookahead frames is **not a viable A=16→A=24 substitute**. **Verdict: feasibility
falsified; no graph deployment or WER.**

## 4. Module 3 — Boundary correction / output calibration

### 4.1 Frame-level: streaming U24 frames vs whole-file single-shot frames

Paired on 2,748 Libri-fit frames (24 clips); U24 streaming core frames vs whole-file single-shot frames at the same
global index differ substantially: base MSE / cosine = **libri_val 1.139 / 0.895, monsoon_val 0.685 / 0.923, TV
0.870 / 0.923, Monsoon6 0.995 / 0.892, libri90 1.218 / 0.889, long27 1.485 / 0.861**. Per core-position (t mod 16)
MSE on Libri val ranges 0.86-1.51 with no clean boundary peak (pos 14 = 1.505, pos 15 = 1.168, pos 0 = 0.858), i.e.
boundary frames are not uniquely corrupted and the gap is context-dependent rather than a fixed channel offset. All
linear maps fitted on Libri fit fail to generalize:

| Map (`H_s -> H_w`) | Params | MSE / base MSE on held-out (libri_val / monsoon_val / TV / Monsoon6) | test libri90 / long27 |
|---|---:|---|---|
| global ridge, best alpha=10 (alphas 10..1e5) | 1,049,600 | 1.401 / 2.428 / 2.301 / 1.795 | 1.388 / 1.193 |
| low-rank 32 of that W | 65,600 | 3.523 / 5.358 / 5.166 / 3.878 | 3.406 / 2.781 |
| ridge on boundary positions only (last-4+first-4) | 1,049,600 | 1.392 / 2.003 / 1.934 / 1.642 | 1.365 / 1.247 |
| diagonal per-channel affine (scale+shift) | 2,048 | 1.000 / 1.196 / 1.221 / 1.060 | 0.995 / 0.964 |

Even the best global alpha (10, smallest tested) overfits (2,748 samples vs 1.05M params) and moves frames in a
harmful direction out-of-sample: **no linear hidden-state correction reduces frame error**.

### 4.2 TDT decode of corrected frames (held-out Libri90, long-27, TV, Monsoon6)

| Variant | Libri90 clean / other WER | Exact / word edits (of 90) | long-27 raw WER | Collapses (1455 / 1790) | TV WER | Monsoon6 WER |
|---|---|---:|---:|---|---:|---:|
| base (no map; fp16 stream frames) | 2.63 / 3.13 | 90 / 0 | 6.77* | 2/27 (63.27% / 39 tok; 65.62% / 32 tok) | 3.66 | 6.38 (6/6 exact) |
| diagonal affine (2048 params) | 2.63 / 3.62 | 85 / 3 | 4.34 | **1/27 (new `test-clean_long:319`)**; 1455 20.41%/117 tok; 1790 0.00%/74 tok | 3.66 | 6.38 |
| full global map at boundary positions {0-3,12-15} | 4.73 / 3.62 | 63 / 31 | 5.38 | 1/27 (no new: 1455 still 63.27%; 1790 9.38%) | 3.05 (7 edits vs U24) | 7.45 (3 edits vs U24) |
| full global map, all frames (alpha=10) | 4.56 / 4.12 | 48 / 40 | 2.52 | 0/27; 1455 20.41%/104 tok; 1790 0.00%/74 tok | 7.93 (12 edits vs U24) | 9.57 (5 edits vs U24) |
| TDT logit bias Δ (1030 params) | 2.63 / 3.79 | 67 / 6 | 3.39 | 0/27; 1455 18.37%/111 tok; 1790 0.00%/75 tok | 3.66 (0 edits vs U24) | 6.38 (0 edits vs U24) |

\* base uses fp16-stored streaming frames; Libri90 matches U24 exactly (90/90 exact, 0 word edits); long raw is
6.77% vs stored 6.94% because fp16 rounding changes one long clip (`test-other_long:354`, 0.10→0.05); the same two
clips collapse (1455/1790). Logit bias was fitted on 1,332 joins (Libri fit clips; mean |Δ| 0.97 ± 0.50).

**Verdict (Module 3): hidden-state boundary correction fails.** The streaming-vs-whole gap is not linearly
removable; global/boundary/diagonal maps hurt substantially (clean 4.56-4.73%, or +0.49 pp other + a new long
collapse for the diagonal map), although global maps can rescue long collapses. The 1030-param TDT logit-bias
calibration also rescues long collapses (0/27) while keeping TV/Monsoon6 word-identical to U24, but it costs
+0.66 pp on Libri other (3.79 vs 3.13) and long raw 3.39% is worse than the halo 2.34-2.43%, so it is dominated by
the halo and tail-gated halo. No boundary/output-calibration variant beats U24 or halo.

## 5. Consolidated table (full version with verdicts: `wave11_table.json` / `wave11_table.md`)

| Module | Train / test | WER clean / other | Overall 90 | Exact / diffs | Long raw WER | Collapses | TV / Monsoon6 | Overhead | Params / size | Verdict |
|---|---|---|---:|---|---:|---|---|---|---|---|
| U24 zero-pad (stored wave-10 ctrl) | training-free / Libri90, long27, TV, Monsoon6 (stored refs) | 2.63 / 3.13 | 2.80 | 90 / 0 | 6.94 | 2/27 | 3.66 / 6.38 | 0 | 0 | baseline; fails 1455/1790 |
| mean halo A24 (stored) | training-free | 2.63 / 3.62 | 2.98 | 25 / 65 | 2.43 | 0/27 | n/r | <1 ms | 0 | collapse insurance, other +0.49 pp |
| mean halo A22 (stored) | training-free | 2.19 / 3.62 | 2.69 | 27 / 63 | 2.26 | 0/27 | n/r | <1 ms | 0 | best clean, other +0.49 pp |
| mean halo A20 (stored) | training-free | 2.45 / 3.62 | 2.86 | 22 / 68 | 2.34 | 0/27 | n/r | <1 ms | 0 | Pareto A20, other +0.49 pp |
| mean halo A16 (stored) | training-free | 2.54 / 4.28 | 3.15 | 18 / 72 | 2.34 | 0/27 | n/r | <1 ms | 0 | other +1.15 pp, dominated |
| **learned halo pure A24** | Libri fit 24 clips / Libri90, long27, TV, Monsoon6 | **2.37 / 3.62** | 2.80 | 41 / 49 | 2.34 | 0/27 (rescues both) | 2.44 / 7.45 | no measurable cost (Δ −4.5 ms noise) | 3.96M, 15.85 MB fp32 | beats static halo A24 (clean/exact/TV), ties U24 overall; other +0.49 pp not fixed |
| learned+mean 50/50 A24 | same | 2.37 / 3.62 | 2.80 | 29 / 61 | 2.52 | 0/27 | 2.44 / 7.45 | same | same | dominated by pure learned |
| learned halo pure A20 | same | 2.54 / 3.62 | 2.92 | 42 / 48 | 2.43 | 0/27 | 3.66 / 6.38 | same | same | ≈mean halo A20 WER, better exact; keeps TV/Monsoon6 U24 word accuracy |
| learned+mean 50/50 A20 | same | 2.45 / 3.62 | 2.86 | 28 / 62 | 2.43 | 0/27 | 2.44 / 7.45 | same | same | ≈mean halo A20, fewest learned edits (12) |
| **mean halo A20 + tail gate** | training-free | **2.28 / 3.46** | **2.69** | **61 / 29** | 2.43 | 0/27 (rescues both) | **2.44 / 6.38** | ~0 (<0.1 ms) | 0 | **BEST overall**; other regression +0.49→+0.33 pp; Monsoon6 6/6 exact; still 10 word edits |
| lookahead predictor H=8 (A16 geometry) | Libri fit / Libri val, Monsoon val, TV, Monsoon6 (MSE only) | not deployed | — | — | — | — | — | n/a | (hypothetical) | **falsified**: H=8 pred/window-mean 0.882 in-domain, 1.019 TV; no WER run |
| boundary: diagonal affine | Libri fit / Libri90, long27, TV, Monsoon6 | 2.63 / 3.62 | — | 85 / 3 | 4.34 | 1/27 (new 319) | 3.66 / 6.38 | ~0.3 ms/chunk | 2,048 | fail: other +0.49, new long collapse |
| boundary: global map, boundary frames | same | 4.73 / 3.62 | — | 63 / 31 | 5.38 | 1/27 (no new) | 3.05 / 7.45 | 8.4M MACs/chunk est | 1.05M, 4.2 MB | harmful (+2.1 pp clean) |
| boundary: global map all frames (a=10) | same | 4.56 / 4.12 | — | 48 / 40 | 2.52 | 0/27 (rescues both) | 7.93 / 9.57 | 16.8M MACs/chunk est | 1.05M, 4.2 MB | reject: frame MSE > identity; hurts Libri/TV |
| TDT logit-bias calibration | Libri fit (1,332 joins) / same | 2.63 / 3.79 | — | 67 / 6 | 3.39 | 0/27 (rescues both) | 3.66 / 6.38 | negligible | 1,030 (4 KB) | no win: other +0.66 pp, long raw 3.39 > halo |

## 6. Verdict and caveats

**Does anything beat halo/U24?** Yes, one thing clearly improves on wave-10's halo and on U24's overall/clean/TV
profile: **tail-gated mean halo A20** (training-free) — overall Libri90 2.69% vs U24 2.80% and mean-halo A20 2.86%,
clean 2.28% (vs 2.63 U24), other 3.46% (still +0.33 pp vs U24 3.13, but better than mean halo's 3.62), exact 61/90
(vs 22 mean halo), 10 word edits (vs 15), long raw 2.43% with 0/27 collapses & both rescues, TV 2.44% (vs 3.66),
Monsoon6 6.38% identical to U24. It is the only config here that beats U24 on overall WER while keeping Monsoon6
word-identical, and it removes the systematic `clean:559` / `other:0` regressions.

**Are tiny closed-form trained modules viable?** Yes, for **local, well-posed prediction targets like the 4-tap conv
halo**: a 3.96M-param (15.85 MB) 24-layer linear PCA-VAR predictor trained in 17.7 s CPU (no GPU/backprop,
2,628 examples/layer) lowers missing-frame MSE by 20% vs the static mean halo in-domain (17% Monsoon, 4% TV; 24/24
layers better), and at A=24 improves over the static mean halo on clean WER (2.63→2.37), exact strings (25→41),
word edits (22→18), long raw (2.43→2.34) and TV (2.44% vs U24 3.66) while preserving 0/27 long collapses and both
rescues. Inference overhead is below host noise (same-session delta −4.5 ms; theory <1-2 ms for 10.2M MACs/chunk).
However, it does not remove the other-set +0.49 pp regression (both learned A24/A20 have other 3.62), it gives no
gain over mean halo at A20 (2.54/3.62 vs 2.45/3.62), and pure learned A24 costs one Monsoon6 word (7.45 vs 6.38).
**Closed-form regression is not viable** for the harder targets tested: 8-frame lookahead forecasts (A16→A24) are
only weakly predictable and worse than static mean OOD (TV pred/meanwin 1.019), and streaming→whole hidden-state
maps are not linear (held-out MSE 1.19-1.40× worse than identity; WER clean 4.56-4.73% or new long collapse); the
TDT logit bias rescues collapses but costs other-set/long WER. Compared with training-free tricks, the learned halo
is a modest (+clean/exact/TV, 16 MB) add-on; tail-gating is cheaper and stronger overall.

**Caveats.**
* Small test sets: Libri 90 utts / 1,748 words (1 word ≈ 0.06-0.07 pp; a 1-2 edit difference is noise); TV is one clip;
  Monsoon6 is 6 clips / 94 words (1 word ≈ 1.06 pp); long-27 is 27 clips (collapse rescue is 2 positives + 25
  negatives, not a population estimate).
* Speaker overlap: Libri fit/val clips are row/chapter-disjoint but share 8 speakers with Libri90 because the stride
  test subset covers 39/40 clean and 30/33 other speakers. The Monsoon-fit model is speaker/domain-disjoint and
  achieves 0.611 vs 0.690 window-mean MSE on Libri val (no WER run due to host lock time); results should be
  re-validated on speaker-disjoint Libri train/dev audio before shipping.
* Configs (pred/blend, A24/A20, tailgate A20) were chosen before seeing test WER from val-MSE and wave-10 follow-up
  reasoning; no test-WER cherry-picking, but multiple configs are reported and all numbers are single-run greedy TDT
  (no beam/whole-file refinement). Whole-file single-shot refinement at stop remains orthogonal and stronger on
  Libri other (wave-9: whole 2.54/2.31).
* Timing: shared 8 GB / 2-thread host with many concurrent waiters; p50 chunk times move 160-330 ms between quiet
  and contended windows (tailgate TV/Monsoon p50 inflated by concurrent boundary decode). Overhead conclusion for
  the learned predictor rests on same-session alternating runs whose noise (±10-30 ms) exceeds the expected 1-2 ms
  node cost; a clean dedicated microbenchmark is still needed before quoting an exact millisecond figure.
* Boundary base variant uses fp16-stored stream frames: Libri90/TV/Monsoon6 base match U24 exactly, long-27 base
  differs on 1 clip (0.10→0.05 WER, raw 6.77 vs 6.94%); relative comparisons are unaffected. Streaming frames for
  boundary analysis are U24 (zero-pad) only; boundary correction was not combined with halo.
* The learned predictor was trained on single-shot clean `where_out`; at inference its inputs are streaming
  `where_out` (slightly shifted at deep layers near the right edge). This mismatch is absorbed empirically (WER
  above), but training on streaming-context activations could improve it further.
* TV and Monsoon6 were not evaluated for the stored wave-10 mean-halo configs (n/r); comparisons on those sets are
  against wave-9 U24 references and fresh wave-11 runs only.

## 7. Artifacts (`wave11_tiny/`)

* `REPORT.md`, `wave11_table.json`, `wave11_table.md`, `wave11_comparison.json`, `offline_summary.json`
* `tiny_lib.py` (graph builder: wave-10 halo + learned PCA-VAR halo predictor + tail gate + single-shot helpers),
  `prep_data.py`, `extract_where.py`, `fit_halo.py`, `fit_halo_mean.py`, `train_model.py`, `analyze_model.py`,
  `baselines_mse.py`, `feasibility_lookahead.py`, `offline_summary.py`, `eval_tiny.py`, `master_heavy.py`, `grab_run.py`,
  `extract_frames.py` (superseded by `master_heavy.py` phase 1), `boundary_lib.py`, `run_boundary.py`, `time_overhead.py`,
  `final_analysis.py`, `make_final_table.py`
* Models: `learned_libri.npz` (primary, 3,962,880 params, 15.1 MB file / 15.85 MB fp32 arrays), `learned_monsoon.npz`
  (cross-domain), `learned_libri_stats.json`, `learned_monsoon_stats.json`
* Data: `data_mels.npz` (29.5 MB), `data_meta.json`, `ss_frames_custom.npz`, `stream_U24_*.npz`, `whole_frames_eval.npz`,
  `stream_U24_meta.json`, `stream_U24_texts.json`. Extracted `where_*.npz` (386 MB) were deleted after fitting to
  relieve tight shared disk (regenerate in ~1 min with `extract_where.py`); their fit results are in the JSONs/models.
* Results: `fit_halo_grid*.json`, `fit_halo_mean_grid.json`, `model_blend_mse_*.json`, `baselines_mse.json`,
  `feasibility_lookahead.json` (+ `_p8r24.json`), `results_tiny_libri.json`, `boundary_analysis.json`,
  `boundary_results.json`, `boundary_maps.npz`, `logit_bias.npy`, `time_overhead.json`, logs
* No repo files modified; no large ONNX written to disk.
