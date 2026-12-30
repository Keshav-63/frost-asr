# Closed-Form / Training-Free Causalization Beyond Pointwise CORP for Frozen Parakeet-TDT-0.6B-v2

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Track:** Deep-research track 1 of 5 — training-free / closed-form causalization  
**Date:** 2026-12-25  
**Scope:** Research synthesis only. No ORT inference, model downloads, repo edits, or git operations.  
**Baseline context supplied by project:** offline U24 WER 2.53%, steady lag 2.585 s, RTF 0.176 on i3 2C/4T / 8 GB; target steady lag 0.30–0.56 s, Libri90 WER ≤4% (ideally ≤3%), RTF ≤0.20. Failed causal baseline: independent per-layer pointwise maps \(Y_{l,t}\approx X_{l,t}M_l\) fitted by ridge/Procrustes on 2 train + 1 dev clips and folded into DWConv/\(W_o\)/FFN2 (final-layer cosine ≈0.406; held-out causal WER 108–117%; offline controls 83–108%). Min-phase DWConv and PC-softmax are already dead. A single final-layer \(H=8\) linear future forecast was worse than a mean baseline (TV WER 1.019×), and a single final-layer IAR correction gave only +0.034 pp on sample282. Late layers are more future-heavy (layer/ERF correlation +0.57).

> ## CAUTION — POSSIBLE OVERLAP WITH THE PREVIOUSLY CLOSED “VIRTUAL-MEAN-KV” ROUTE
>
> **Candidate 1 (VKV) generates virtual predicted future K/V tokens. It may overlap the previously closed “virtual-Mean-KV” route and MUST NOT be run unless the proposal first demonstrates a material mathematical difference.**
>
> Required difference test before any implementation or inference run:
> 1. Write down the closed virtual-Mean-KV formula and prove the proposed VKV operator is not equivalent after any folding, rank truncation, or parameterization.
> 2. VKV must be **query- and history-specific**: virtual K/V at time \(t\) depend on delay-embedded causal layer history \(z_{l,t}\) through a fitted low-rank nonlinear readout. A model that learns only an intercept, a single global virtual K/V, a query-independent constant, or a pointwise activation bias collapses to the closed route and must be rejected.
> 3. Run the **mean-KV control** (readout uses intercept only, no \(u_{l,t}\)/random features) and the **same-\(W_l\) shuffled-history control**. VKV may proceed only if held-out forecast skill beats mean-KV by a material margin (Gate 0 below: \(R^2>0.10\) and ≥20% MSE reduction), and the virtual-token attention mass varies with the query history.
> 4. If the proposal cannot state a mathematical property that holds for VKV and fails for mean-KV, or if Gate 0 does not clear both the mean-KV control and the failed final-layer \(H=8\) linear forecast control, VKV is closed as the old route and is not run.
>
> Findings 1–8 and Candidates 2–3 remain valid regardless of this caution. Candidate 2 has no virtual-KV mechanism; Candidate 3 predicts residual-stream corrections, not attention K/V tokens.

---

## 0. Notation and configuration caveat

- \(L\): encoder depth; \(d\): encoder width; \(l\): layer index; \(t\): encoder frame index.
- Working numerical example used only for tensor/FLOP estimates: \(d=1024\), \(L=24\), frame stride 80 ms (10 ms hop × subsampling 8), so 12.5 frames/s. **These configuration fields were not recovered from the official model config in this budget**; the raw `config.json` returned “Entry not found” and the [official model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) extraction returned its benchmark table rather than layer dimensions. Confirm \(L,d\), frame stride, joiner width, and TDT duration classes in the local `.nemo` before building ONNX.
- \(x^c_{l,t}\in\mathbb R^d\): causal baseline input/residual stream at layer \(l\), frame \(t\); \(x^*_{l,t}\): offline teacher’s value.
- \(h^c_{l,t},h^*_{l,t}\in\mathbb R^d\): causal and offline hidden states at layer-\(l\) output.
- \(H\in\{3,\dots,7\}\): number of virtual/future horizons, corresponding to 240–560 ms at 80 ms/frame.
- \(V\): joint vocabulary size including blank; \(D\): number of TDT duration classes.
- “Zero-backprop” means no gradient-based weight training and no backprop through model weights; it can still include ridge/least-squares/SVD calibration and evaluation of frozen Jacobians.
- “Training” means gradient-based optimization of model or simulator weights.

---

## 1. Verified findings

### Finding 1 — Strong causal conversion is trained, not obtained by masking alone

[CarelessWhisper: Turning Whisper into a Causal Streaming Model (arXiv:2508.12301)](https://arxiv.org/abs/2508.12301) analyzes why converting a noncausal Whisper encoder–decoder into a low-latency streaming model is not straightforward. The method **fine-tunes both encoder and decoder with LoRA** on weakly aligned data, applies causal masking, and reports that at low-latency chunk sizes (<300 ms) the fine-tuned model outperforms existing **non-fine-tuned** streaming approaches in most cases.

- **Mechanism:** causal masking plus gradient-based adaptation (LoRA) of encoder and decoder; a separate inference scheme for greedy/beam decoding.
- **Training status:** requires gradient training in the paper.
- **Implication:** masking and weight-copy causalization alone is a weak baseline for a frozen model. Zero-backprop methods must add information or compensate behaviorally; they cannot assume frozen weights already tolerate causal masks.

### Finding 2 — CUSIDE/CUSIDE-T validate recursive future-context simulation, but train the simulator

[CUSIDE: Chunking, Simulating Future Context and Decoding for Streaming ASR (arXiv:2203.16758)](https://arxiv.org/abs/2203.16758) and [CUSIDE-T: Chunking, Simulating Future and Decoding for Transducer based Streaming ASR (arXiv:2407.10255)](https://arxiv.org/abs/2407.10255) address the core problem directly: instead of waiting for real right context, recursively simulate future contextual frames and feed the extended chunk to the encoder.

- **Mechanism:**
  \[
  \tilde x_{t+h}=g_\theta\!\left(x_{\le t},\tilde x_{t+1},\ldots,\tilde x_{t+h-1}\right),\qquad h=1,\ldots,H,
  \]
  then run the encoder on the current chunk augmented with the simulated right context and discard outputs for synthetic positions.
- CUSIDE-T describes the simulation module as lightweight and fast, **jointly optimized with the RNN-T objective from scratch**, with chunk jittering and right-context randomization.
- One CUSIDE AISHELL-1 table reports **400 + 2 ms latency and 5.47 CER**, dropping to **4.79 with NNLM rescoring**.
- **Training status:** training-required as published (joint simulation + ASR optimization).
- **Why the internal negative does not test this:** the failed final-layer \(H=8\) linear forecast predicts high-level, future-heavy layer-24 states from a single late state. CUSIDE predicts lower-level future context recursively and feeds it where the encoder expects context. A closed-form simulator remains unproven; this motivates Candidate 1’s low-rank virtual K/V predictor and Candidate 3’s residual transport rather than absolute final-layer state regression.

### Finding 3 — Exact DMD gives a closed-form linear future propagator, including a reduced-rank version

[Tu et al., “On Dynamic Mode Decomposition: Theory and Applications” (arXiv:1312.0041)](https://arxiv.org/abs/1312.0041) defines data matrices \(X=[x_1,\ldots,x_{m-1}]\), \(Y=[x_2,\ldots,x_m]\) and the exact DMD operator
\[
A=YV\Sigma^{-1}U^*,\qquad X=U\Sigma V^*,
\]
with rank-\(r\) truncation
\[
A_r=YV_r\Sigma_r^{-1}U_r^*,\qquad x_{t+h}\approx A_r^h x_t.
\]

- **Training status:** zero-backprop; one SVD and matrix products.
- **Implication:** closed-form multi-step forecasting is straightforward, but a single linear operator on the current state is exactly the weak family that already failed (final-layer \(H=8\) forecast worse than mean). Any useful version should add delay embedding/Hankel state, nonlinear features, low-rank layer projections, and direct multi-horizon fitting rather than just \(A^h x_t\).

### Finding 4 — Random Fourier features provide a closed-form nonlinear lift; the readout is closed-form ridge

[Rahimi & Recht, “Random Features for Large-Scale Kernel Machines” (NIPS 2007 PDF)](https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf) gives
\[
z(x)=\sqrt{\frac{2}{D}}
\begin{bmatrix}
\cos(\omega_1^\top x+b_1)&\cdots&\cos(\omega_D^\top x+b_D)
\end{bmatrix}^\top ,
\]
with \(\omega_i\sim p(\omega)\) the Fourier transform of a shift-invariant kernel \(k\), and \(b_i\sim\mathcal U[0,2\pi]\), so that
\[
z(x)^\top z(y)\approx k(x-y).
\]
For the Gaussian kernel \(k(x,y)=\exp(-\gamma\|x-y\|^2)\), \(\omega_i\sim\mathcal N(0,2\gamma I)\). Once features \(\Phi\) are drawn and frozen, the readout to targets \(Y\) is
\[
W=(\Phi^\top\Phi+\lambda I)^{-1}\Phi^\top Y.
\]

- **Training status:** zero-backprop; only the linear readout is fitted.
- **Implication:** cheap nonlinearity for low-rank correctors/predictors. With only 2 train + 1 dev clips, variance is the main danger; always ablate random features against the identical architecture without random features.

### Finding 5 — RRR/CCA/PLS give shared-factor subspace fits, not independent layer maps

[Borga et al., “A Unified Approach to PCA, PLS, MLR and CCA” (PDF)](https://www.diva-portal.org/smash/get/diva2:288565/FULLTEXT01.pdf) frames PCA, PLS, CCA, and MLR through generalized eigenproblems
\[
Ae=\lambda Be,
\]
as maximum variance, maximum covariance, maximum correlation, and minimum squared error respectively; low-rank MLR is reduced-rank regression/redundancy analysis.

For centered \(X,Y\) with covariances \(\Sigma_{xx},\Sigma_{xy},\Sigma_{yy}\), rank-\(r\) reduced-rank regression
\[
\min_{M:\,\mathrm{rank}(M)\le r}\|Y-XM\|_F^2
\]
is solved by SVD
\[
\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}=USV^\top,\qquad
M_r=\Sigma_{xx}^{-1/2}U_rS_rV_r^\top\Sigma_{yy}^{1/2}.
\]
The singular values are canonical correlations.

- **Training status:** zero-backprop.
- **Implication:** use RRR/CCA to fit one shared \(r\)-dimensional latent across several layers or residual targets instead of independent per-layer \(M_l\). This addresses the parameter/sample blow-up and overfitting of independent layerwise CORP.

### Finding 6 — Whitening–coloring and Gaussian OT are closed-form covariance transports, but remain affine

[WCT: Universal Style Transfer via Feature Transforms (arXiv:1705.08086)](https://arxiv.org/abs/1705.08086) whitens content features and colors them to a target covariance:
\[
\hat f_c=E_cD_c^{-1/2}E_c^\top(f_c-m_c),\qquad
\hat f_{cs}=E_sD_s^{1/2}E_s^\top\hat f_c+m_s,
\]
where \(E_c,D_c\) and \(E_s,D_s\) diagonalize source and target covariances. The feature transform is training-free at application time.

[A Closed-form Solution to Universal Style Transfer (arXiv:1906.00668)](https://arxiv.org/abs/1906.00668) reformulates feature transfer as optimal transport and notes that WCT matches covariance but has an orthogonal ambiguity. The symmetric Gaussian OT/Bures map from \(\mathcal N(\mu_c,\Sigma_c)\) to \(\mathcal N(\mu_s,\Sigma_s)\) is
\[
B=\Sigma_c^{-1/2}\big(\Sigma_c^{1/2}\Sigma_s\Sigma_c^{1/2}\big)^{1/2}\Sigma_c^{-1/2},\qquad
T(x)=Bx+\mu_s-B\mu_c .
\]

- **Training status:** zero-backprop.
- **Implication:** useful for conditioning residuals or fitting cross-layer bases; **not a standalone causalization mechanism**. A pointwise \(T\) is affine and belongs to the same class as CORP; it cannot recover missing future content.

### Finding 7 — Output/Jacobian matching is a different objective, but published Jacobian distillation is trained

[Srinivas & Fleuret, “Knowledge Transfer with Jacobian Matching” (arXiv:1803.00443)](https://arxiv.org/abs/1803.00443) matches output Jacobians, not just activations:
\[
\mathcal L_J=\mathbb E_x\left\|
\frac{\partial f_s(x)}{\partial x}
-
\frac{\partial f_t(x)}{\partial x}
\right\|_F^2,
\]
typically plus the task loss. The paper reports that directly optimizing Jacobian losses in their setting was difficult because of second-order gradients.

- **Training status:** published method requires gradient training.
- **Zero-backprop translation:** freeze the teacher joiner and use its local Jacobian \(J_t=\partial z_t/\partial h_t\) only as a linear constraint:
  \[
  z^*_t\approx z^c_t+J_t\,\delta h_t,\qquad \delta h_t=B\phi_t.
  \]
  For fixed \(J_t\) and features \(\phi_t\), fitting \(B\) is a ridge solve. No model weights are trained; no teacher runs at inference. This is Candidate 2.

### Finding 8 — Parakeet-TDT-0.6B-v2 is a strong offline reference; the design margin is real but tight

The [official Parakeet-TDT-0.6B-v2 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) reports average WER 6.05 across its benchmark suite, with LibriSpeech **test-clean 1.69%** and **test-other 3.19%**; other listed WERs are AMI 11.16, Earnings-22 11.15, GigaSpeech 9.74, SPGI Speech 2.17, TEDLIUM-v3 3.38, and VoxPopuli 5.95.

- **Training status:** reference model, no additional training.
- **Implication:** the target causal Libri90 WER ≤4% is plausibly achievable only if the causalized model retains most of a very strong offline encoder–decoder–joiner. The 0.56 s lag ceiling limits useful right context to roughly 7 frames at 80 ms/frame, and the RTF ceiling leaves little room for extra encoder passes. This favors small closed-form branches or folded corrections over simulated-input chunk reruns that multiply encoder compute.
- **Caveat:** the exact layer/width configuration and steady-state RTF were not independently re-measured here; treat architecture numbers as local-config dependencies.

---

## 2. Three candidate methods

The candidates below are ordered by priority. **Candidate 2 is cheap and mostly foldable but has a low ceiling; Candidates 1 and 3 are the substantive mechanism bets. Candidate 1 is blocked by the virtual-Mean-KV caution above until a formal non-equivalence and Gate 0 pass are documented.**

---

### Candidate 1 — VKV: virtual future K/V tokens from a low-rank nonlinear multi-horizon predictor

> **BLOCKED UNTIL VIRTUAL-MEAN-KV OVERLAP IS RULED OUT.** Before running VKV, execute the four checks in the caution box at the top. In particular, an intercept-only readout is the mean-KV control and must be evaluated on the same split. VKV proceeds only if its query/history-dependent readout beats mean-KV materially and is formally non-equivalent to the closed route.

**Idea.** Do not forecast final-layer activations. At selected layers, predict **low-rank future token states** from causal history at that layer, project them into that layer’s existing key/value subspaces, and let each current query attend to them as virtual future positions. No future frame is run through the network.

**Calibration math.**

At layer \(l\), take delay-embedded causal layer inputs
\[
z_{l,t}=[x^c_{l,t};x^c_{l,t-1};\ldots;x^c_{l,t-p+1}]\in\mathbb R^{pd},\qquad p=3.
\]
Project and lift:
\[
u_{l,t}=P_l z_{l,t}\in\mathbb R^q,
\]
\[
\phi_{l,t}=
\left[1;\ u_{l,t};\
\sqrt{\tfrac{2}{m}}\cos(W^{rf}_l u_{l,t}+b_l)
\right]\in\mathbb R^{1+q+m}.
\]
Let \(U_l\in\mathbb R^{d\times r}\) be the top-\(r\) left singular vectors of centered offline future layer-\(l\) inputs \(\{x^*_{l,t+h}\}_{t,h}\). Set targets
\[
a^*_{l,t,h}=U_l^\top x^*_{l,t+h}\in\mathbb R^r,\qquad h=1,\ldots,H.
\]
Fit one multi-horizon linear readout \(W_l\in\mathbb R^{(1+q+m)\times Hr}\):
\[
W_l=(\Phi_l^\top\Phi_l+\lambda I)^{-1}\Phi_l^\top A_l^*,
\]
with intercept unpenalized. All zero-backprop.

**Runtime integration.**

For each query \(t\) and horizon \(h\), build
\[
a_{l,t,h}=W_{l,h}\phi_{l,t}\in\mathbb R^r,
\]
\[
\hat k_{l,t,h}=(W^K_lU_l)\,a_{l,t,h},\qquad
\hat v_{l,t,h}=(W^V_lU_l)\,a_{l,t,h},
\]
where \(W^K_l,W^V_l\) are the frozen layer weights. Attention logits concatenate real past keys with the \(H\) virtual keys, adding the frozen relative-position term for offset \(+h\) (or the equivalent position rotation for RoPE-like attention); values are concatenated accordingly. Virtual tokens are **per-query** and are not inserted into the persistent real-frame cache.

**Worked shapes/FLOPs** (\(d=1024,\ L=24,\ H=5,\ r=16,\ q=64,\ m=64,\ p=3\), 12.5 Hz):

| Item | Per layer | All 24 layers |
|---|---:|---:|
| \(P_l\) (\(q\times pd\)) | 196.6k MACs | |
| \(W^{rf}_l u\) | 4.1k MACs | |
| readout \(W_l\phi\) | 10.3k MACs | |
| virtual K + V low-rank expands | \(2Hdr=163.8\)k MACs | |
| extra attention \(q\cdot\hat k,\ \alpha\hat v\) | \(2Hd=10.2\)k MACs | |
| **Total** | **385k MACs/frame = 0.77 MFLOPs** | **0.231 GFLOP/s** |

- Calibrated parameters: \(P_l\) 196.6k + \(W^{rf}_l\) 4.1k + \(W_l\) 10.3k ≈ 211k/layer; **≈5.1M total (0.84% of 0.6B)**. Using only 8 selected layers cuts this to ≈1.7M and 0.077 GFLOP/s. Precomputed \(W^K_lU_l,W^V_lU_l\) buffers add ≈0.8M floats for all 24 layers.
- Nominal model compute is about \(2\cdot0.6\text{B}\cdot12.5=15\) GFLOP/s of audio, so full 24-layer VKV is about **1.5% extra FLOPs** before kernel overhead.
- Extra memory: last \(p-1\) layer inputs per layer, about 200 KB total.

**Runtime/folding compliance.** Not foldable into frozen weights. It is a small ONNX branch inside the encoder plus modified attention subgraphs; feasible with standard MatMul/Softmax/Concat/Cos, but fused attention may need disabling at modified layers. It does not add a teacher, second model, or algorithmic lookahead. **Its status as “single-model integration” rather than a new sidecar must be reviewed before implementation because it adds ≈5M calibration parameters and a custom attention path.**

**Why different from CORP and the failed forecast.**
- CORP: pointwise, activation-target, folded linear map. VKV: generates synthetic future tokens and changes attention, multi-layer, nonlinear in causal history.
- Failed final-layer \(H=8\) linear forecast: predicts high-level future-heavy final states from one late state. VKV predicts low-rank future K/V at multiple earlier/mid layers via multi-horizon readout with delay embedding and optional random features. It predicts only directions that matter as K/V, not the whole residual stream.
- **Required distinction from virtual-Mean-KV:** mean-KV is the intercept-only special case \(W_{l,h}=0\) on \(u_{l,t}\) and random features. VKV is only materially different if the history-dependent term contributes most of the forecast skill and the virtual-token attention distribution varies across queries.

**Cheapest staged experiment and kill criterion.**
1. **Gate 0, no ASR change (and before any VKV run):** on cached 2-train-clip causal/offline activations, evaluate future-K/V coefficient \(R^2\) on a held-out clip against (a) **mean-KV/intercept-only readout**, (b) the exact failed final-layer \(H=8\) linear forecast, (c) VKV without random features, and (d) shuffled-history control. Require held-out \(R^2>0.10\) for \(H\le5\) at ≥4 selected mid layers, ≥20% MSE reduction over mean-KV, and ≥5% over the no-random-feature ablation. If any fails, **kill VKV; do not run it as an ASR experiment.**
2. **Gate 1, one-layer decode:** only after Gate 0 and written non-equivalence check pass, enable VKV at the best dev-selected layer, \(H=4,r=16\), and decode a held-out subset. Require ≥10% relative WER reduction versus causal-no-VKV, ≥5% relative better than the best CORP control, emission-KL improvement on teacher-forced frames, RTF increase ≤0.005, and no added lag. Otherwise kill.

---

### Candidate 2 — JAW: joiner-sensitivity behavior calibration (cheap, mostly foldable)

**Idea.** Fit the correction to the **TDT emission behavior** of the offline teacher, not to encoder activation cosine. Use the frozen joiner’s local Jacobian to turn the nonlinear behavior target into a closed-form linear least-squares problem.

**Calibration math.**

On the offline teacher’s TDT alignment, use the same teacher-forced decoder history \(\bar g_t\) for both models:
\[
z^*_t=f_J(h^*_t,\bar g_t),\qquad z^c_t=f_J(h^c_t,\bar g_t)\in\mathbb R^{V+D},
\]
where \(D\) is the number of duration classes. Compress the logit residual to \(K\approx32\) directions \(U_K\in\mathbb R^{(V+D)\times K}\) (top left singular vectors of \(z^*-z^c\)), and let
\[
J_t=\left.\frac{\partial f_J(h,\bar g_t)}{\partial h}\right|_{h=h^c_t}\in\mathbb R^{(V+D)\times d},
\qquad
J^K_t=U_K^\top J_tU\in\mathbb R^{K\times r},
\]
for a fixed low-rank output basis \(U\in\mathbb R^{d\times r}\) from the offline residual SVD. Let \(u_t=P[h^c_t;h^c_{t-1};h^c_{t-2}]\in\mathbb R^q\) (or \(u_t=h^c_t\) for the pointwise version), and
\[
y_t=U_K^\top(z^*_t-z^c_t)\in\mathbb R^K.
\]
Fit \(W\in\mathbb R^{r\times q}\):
\[
\min_W\sum_t w_t\|y_t-J^K_tWu_t\|_2^2+\lambda\|W\|_F^2,
\]
with \(w_t\) upweighting nonblank/decision frames, e.g. \(w_t=1+\beta(1-p^*_{\mathrm{blank},t})\). Closed-form:
\[
\operatorname{vec}(W)=
\left[
\sum_t w_t\,(u_tu_t^\top)\otimes(J^{K\top}_tJ^K_t)+\lambda I
\right]^{-1}
\sum_t w_t\,(u_t\otimes J^{K\top}_t)y_t.
\]
Inference correction:
\[
\tilde h_t=h^c_t+UWu_t.
\]

**Folding/runtime.**
- **Pointwise \(u_t=h^c_t\):** correction \(UWh^c_t\) folds exactly into the encoder output projection or joiner encoder projection. **Zero added runtime FLOPs/params.**
- **Temporal \(q=64\):** \(P\in\mathbb R^{64\times 3d}\) (196.6k), \(U\) 32.8k, \(W\in\mathbb R^{32\times 64}\) (2k); ≈231k MACs/frame ≈ **0.006 GFLOP/s**, negligible. This part is a tiny non-foldable FIR/MLP branch.

**Training status.** Zero-backprop for \(W\); requires evaluating frozen-joiner Jacobians on calibration frames (analytic, or autodiff through the frozen joiner only). No teacher at runtime.

**Why different from CORP/IAR.** The target is output-space logit change weighted by local joiner sensitivity, including TDT blank/duration behavior, not encoder activation cosine. The pointwise version is still linear and close to CORP, so treat this as a cheap diagnostic and calibration layer, not the primary bet.

**Cheapest experiment and kill criterion.**
1. Fit the pointwise foldable version on 2 train clips; evaluate teacher-forced emission KL/CE and top-1 TDT emission agreement on held-out frames against (a) activation-target IAR, (b) blank-bias/temperature-only calibration. Require ≥10% emission-KL reduction over IAR and ≥1 pp more top-1 emission agreement on nonblank frames. Otherwise kill.
2. Free-running held-out decode: require ≥0.05 pp absolute WER improvement over the reported IAR +0.034 pp result and ≥5% relative WER improvement over causal-no-correction, without lag/RTF increase. Kill if the teacher-forced gain vanishes under free-running decoder histories or if it loses to blank-bias calibration. Do not proceed to the temporal branch unless this passes.

---

### Candidate 3 — DRT: shared low-rank nonlinear residual transport across depth and time

**Idea.** Instead of independent per-layer maps, compute **one shared correction signal at a mid-layer tap** from causal temporal history, then decode it into residual corrections at several downstream layers. Fit to the cross-layer residual stream in a shared low-rank subspace.

**Calibration math.**

Choose tap layer \(l_0=12\) (input stream \(x^c_{l_0,t}\)) and target layers \(\mathcal L=\{14,16,18,20,22,24\}\). Let
\[
z_t=[x^c_{l_0,t};x^c_{l_0,t-1};x^c_{l_0,t-2}]\in\mathbb R^{3d},\qquad
u_t=Pz_t\in\mathbb R^q,
\]
\[
\phi_t=\left[1;u_t;\sqrt{\tfrac{2}{m}}\cos(W^{rf}u_t+b)\right]\in\mathbb R^{1+q+m}.
\]
Stack offline residuals
\[
r^*_t=[\,h^*_{l,t}-h^c_{l,t}\,]_{l\in\mathcal L}\in\mathbb R^{6d}.
\]
Take top-\(r\) left singular vectors \(Q\in\mathbb R^{6d\times r}\), with layer blocks \(Q_l\in\mathbb R^{d\times r}\), and targets \(a^*_t=Q^\top r^*_t\in\mathbb R^r\). Fit \(W\in\mathbb R^{(1+q+m)\times r}\):
\[
W=(\Phi^\top\Phi+\lambda I)^{-1}\Phi^\top A^*.
\]
At runtime, after the tap layer computes \(\phi_t\), add
\[
h_{l,t}\leftarrow h_{l,t}+Q_lW\phi_t,\qquad l\in\mathcal L.
\]

**Worked shapes/FLOPs** (\(q=48,m=64,r=32,6\) target layers):
\[
P:48\times3072=147.5\text{k},\quad
W^{rf}:64\times48=3.1\text{k},\quad
W:(1+48+64)\times32\approx3.6\text{k},
\]
\[
Q_l:6\times(1024\times32)=196.6\text{k}.
\]
Total **≈351k parameters (0.059% of 0.6B)** and **≈351k MACs/frame = 0.009 GFLOP/s**, effectively free.

**Runtime/folding compliance.** Not foldable when random features are included; tiny Cos/MatMul/add nodes inside the existing graph. With random features removed and \(p=1\), the per-layer map \(Q_lWP\) becomes pointwise linear and could be folded, but that also removes the main difference from CORP.

**Why different from CORP and IAR.**
- CORP fits independent \(M_l\) at each layer on current-frame activations. DRT fits one shared temporal/nonlinear latent at a mid-layer tap and transports it through a shared cross-depth SVD basis \(Q\).
- It predicts the **current causal-to-offline residual**, not absolute future states, so it is not the failed final-layer \(H=8\) forecaster.
- It injects across depth, so it is not the single final-layer IAR that gave +0.034 pp.

**Cheapest experiment and kill criterion.**
1. **Gate 0:** fit on cached activations; evaluate held-out residual \(R^2\) on target layers against (a) zero residual, (b) independent pointwise CORP, (c) single final-layer IAR, and (d) DRT with random features removed. Require mean \(R^2>0.10\) at ≥4 layers, ≥20% residual-MSE reduction over pointwise CORP, and ≥5% over the linear-only ablation. Otherwise kill.
2. **Gate 1:** inject at 2–3 best dev layers and decode. Require ≥10% relative WER reduction over causal-no-correction, ≥5% relative better than best CORP, and RTF increase ≤0.002. Kill if injection at the first two layers is unstable or fails to beat CORP on dev.

---

## 3. Direct negative-baseline comparison

| Internal negative | What it rules out | How each candidate differs | Mandatory control |
|---|---|---|---|
| Final-layer \(H=8\) linear forecast worse than mean (TV WER 1.019×) | Absolute future final-state regression from one late state | VKV predicts low-rank K/V at several layers; DRT predicts current residual across layers; JAW changes target | Mean predictor + exact final-layer \(H=8\) linear control |
| Single final-layer IAR +0.034 pp | Tiny final activation correction | VKV adds virtual attention tokens; DRT injects across depth/time; JAW uses output-space behavior | IAR control on same split |
| Layer/ERF correlation +0.57 | Late layers are the worst place to start | VKV/DRT tap or inject at selected mid layers, not only layer 24 | Layerwise gain curve |
| 2-clip fit does not kill whole family | Overfitting is family-specific | Low-rank SVD/CCA bases, small readouts, held-out clip validation | Linear-only and mean ablations |
| Closed virtual-Mean-KV route | Query-independent mean virtual K/V added to attention | VKV must be query/history-specific and beat mean-KV at Gate 0 | Intercept-only mean-KV + shuffled-history controls |

---

## 4. Strongest fundamental objection

**The causal past cannot identify future-specific residual content.** Closed-form regression can only learn the conditional mean of the missing future given the past. Where the future phoneme or acoustic event is uncertain from the past, synthetic K/V tokens or residual corrections average over possibilities; the frozen network was never trained to trust these hallucinated tokens, and late layers are precisely where real future information dominates. Published systems that make synthetic future context work—CUSIDE/CUSIDE-T, and causalized Whisper via CarelessWhisper—therefore train the simulator or the adapted model. With only 2 train + 1 dev clips, any nonlinear/random-feature predictor may also fit clip-specific dynamics. A secondary objection is off-policy decoder mismatch for JAW: teacher-forced calibration can look good while free-running causal histories diverge. JAW is also linear at the final layer, so its ceiling may be close to the already-failed IAR. For VKV, the mean-KV overlap objection is additional and must be cleared before any inference run.

---

## 5. Unresolved gaps

1. **No verified primary precedent** for zero-backprop causalization of a frozen FastConformer/TDT at 0.30–0.56 s; the closest working mechanisms all train.
2. **Exact Parakeet-TDT-0.6B-v2 fields** (encoder depth/width, frame stride, joiner width, duration classes, relative-position form) were not verified from the official config; recalculate shapes/FLOPs after reading the local `.nemo`.
3. **CUSIDE/CUSIDE-T simulator internals and full result tables** were not fully recovered (module width, exact number of simulated frames, all WER/latency rows).
4. **Sample complexity:** whether 2 train + 1 dev clips (~a few hundred 80-ms frames) can fit random-feature predictors at \(m=64\) is empirically unknown.
5. **Virtual-token attention cost and export:** fused ONNX attention may need replacement at modified layers; actual i3 RTF overhead is unmeasured.
6. **Joiner Jacobian calibration:** softmax/TDT curvature, alignment shifts, and duration-class coupling are only first-order approximated; iterative refinement would no longer be a single-solve closed form.
7. **No direct test yet** of whether any residual/future correction can beat the reported CORP baseline by the required margin; the staged gates above are designed to kill cheaply before full ONNX integration.
8. **Virtual-Mean-KV overlap documentation:** the exact closed-form definition and experimental history of the previously closed route are not included in this report. Whoever runs VKV must attach the formal comparison against that route and the Gate 0 mean-KV/shuffled controls.

---

## 6. Sources

- CarelessWhisper: <https://arxiv.org/abs/2508.12301>
- CUSIDE: <https://arxiv.org/abs/2203.16758>
- CUSIDE-T: <https://arxiv.org/abs/2407.10255>
- Exact DMD: <https://arxiv.org/abs/1312.0041>
- Random Features for Large-Scale Kernel Machines: <https://people.eecs.berkeley.edu/~brecht/papers/07.rah.rec.nips.pdf>
- WCT: <https://arxiv.org/abs/1705.08086>
- Closed-form optimal transport style transfer: <https://arxiv.org/abs/1906.00668>
- Borga et al., PCA/PLS/MLR/CCA: <https://www.diva-portal.org/smash/get/diva2:288565/FULLTEXT01.pdf>
- Knowledge Transfer with Jacobian Matching: <https://arxiv.org/abs/1803.00443>
- NVIDIA Parakeet-TDT-0.6B-v2 model card: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2>
