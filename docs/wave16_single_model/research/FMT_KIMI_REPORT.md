# Blue-sky research report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Bottom line

**I do not find a credible training-free route to append-only, near-offline text at 0.30–0.56 s lag under all the stated constraints.** The obstruction is both informational and computational, not another missing hidden-state regression.

The strongest new idea worth falsifying is **Future-Marginalized TDT Transport (FMT)**: fit a small, closed-form posterior over *future-conditioned offline joiner behavior*, then marginalize that posterior inside the TDT token–duration distribution. It attacks short-preview quality without altering the 0.6 B encoder or running a teacher at inference.

Its appropriate first use is a **single-model mutable preview**, not irreversible commitment.

Labels below: **[F]** established external fact, **[M]** measured project evidence, **[D]** derived arithmetic, **[H]** hypothesis, **[S]** speculation.

---

## 1. Formal diagnosis: what is missing, and what is causally identifiable

### 1.1 The frozen model computes the wrong causal object

For encoder time \(t\) and predictor prefix \(u\), let

\[
h_t^c=E_c(x_{\le t},\mathcal C_t),\qquad
h_t^o=E_o(x_{1:T})
\]

be the streaming and offline encoder states, where \(\mathcal C_t\) includes caches, normalization, and stale-prefix state. The TDT joiner produces

\[
z^v=J_v(h_t,g_u)\in\mathbb R^{1025},\qquad
z^d=J_d(h_t,g_u)\in\mathbb R^5,
\]

\[
p(k,d\mid t,u)=\operatorname{softmax}(z^v)_k\,
                  \operatorname{softmax}(z^d)_d .
\]

**[F]** TDT’s duration is the number of input frames covered by an emitted token, and inference can skip that many frames. The two heads are independently normalized within a joiner call ([Xu et al., ICML 2023](https://arxiv.org/abs/2304.06795)).

**[M]** Frost’s Parakeet export has 1,024 pieces plus blank, five durations \(d\in\{0,1,2,3,4\}\), 80 ms encoder frames, a 640-wide two-layer predictor, and 1,024-wide encoder output. Thus durations cover 0–320 ms; they describe alignment, not unseen phonetic content (`docs/wave13_research/07_tdt_emission_beam.md`).

**[F]** Parakeet-TDT-0.6B-v2 was trained with full attention ([official model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)). Consequently, \(h_t^o\) is generally a function of acoustics after \(t\), including revisions of earlier states as new keys arrive.

### 1.2 Non-identifiability is a word-level statement, not an activation-MSE statement

Suppose a prefix \(x_{\le t}\) admits two continuations \(F,F'\) such that the offline model emits different next words:

\[
D(E_o(x_{\le t},F))\ne D(E_o(x_{\le t},F')) .
\]

Every causal function \(f(x_{\le t})\) receives exactly the same argument in both cases. It therefore cannot be correct in both cases. No ridge, Procrustes map, random feature map, or deterministic hidden-state forecast escapes this counterexample.

The ideal causal object is instead

\[
P_t(k,d)=
\int P\!\left(k,d\mid h_t^o(F),g_u\right)\,
P(F\mid x_{\le t},\mathcal C_t)\,dF .
\]

That is a **posterior over future-conditioned behavior**, not

\[
P\!\left(k,d\mid \mathbb E[h_t^o\mid x_{\le t}],g_u\right).
\]

This distinction explains why activation cosine and MSE are weak objectives:

\[
D(\mathbb E[h^o\mid x])\ne \mathbb E[D(h^o)\mid x],
\]

and a high-cosine conditional mean can still cross a token or blank decision boundary.

### 1.3 What is and is not identifiable

**Causally identifiable or estimable:**

- Completed acoustic evidence already present in the prefix.
- A language prior carried by \(g_u\).
- Empirical distributions of offline behavior conditioned on streaming joiner features.
- Alignment uncertainty represented by the five TDT duration probabilities.
- Whether a word is safe to display provisionally, subject to a calibrated revision risk.

**Not generally identifiable at 0.30–0.56 s:**

- Unheard phonemes and coarticulatory evidence.
- Homophone or name disambiguation requiring following words.
- Sentence-final punctuation, capitalization, and some compound boundaries.
- Exact future attention keys/values.
- A guarantee that a locally confident word will survive all futures.

**[H]** Some words will be causally easy and could be committed early. A controller can identify only a subset of them. It cannot turn the remaining hard cases into early, exact commitments without using a stronger learned prior or accepting errors.

### 1.4 Why the previous regressions missed the target

Per-layer fitting addresses

\[
\widehat H_\ell \approx H_\ell^cM_\ell,
\]

whose squared-error optimum is approximately a conditional mean. The actual requirement is sequence behavior after 24 nonlinear layers, duration-dependent time transitions, and recurrent predictor feedback.

There is a second exposure problem: correcting a token or duration changes \((t,u)\), so the next calibration state changes as well. Independently fitted per-layer maps do not model this closed loop.

**[M]** The tiny Causal-CORP experiment’s bad offline controls are particularly important: the fitted maps failed to preserve teacher behavior even before missing causal future was considered (`docs/wave16_single_model/causal_corp_tiny_smoke.md`).

### 1.5 Temporal residual dynamics: why I would not make open-loop forecasting the main candidate

A tempting model is

\[
s_{t+1}=As_t+B\phi(x_t),\qquad r_t=Cs_t+D\phi(x_t),
\]

where \(r_t\) is an offline-minus-streaming residual. Unlike runtime Kalman filtering, the true residual innovation is never observed online. After a duration skip or predictor divergence, the filter therefore runs open-loop on a new trajectory. Stability clipping prevents explosion but also drives the correction toward its mean.

**[H]** A short finite-memory feature is safer than another open-loop forecaster. FMT below uses current and first-difference joiner features rather than claiming to identify a persistent residual dynamical system.

---

## 2. Three candidate mechanisms

Novelty claims here are relative to the supplied ledger and searched sources, not a guarantee that no related work exists.

---

### Candidate A — Future-Marginalized TDT Transport (FMT) **[H]**

This is the recommended experiment.

#### Core object

At a matched streaming state \((t,u)\), evaluate both encoder views through the **same predictor state** \(g_u\):

\[
p_c=J(h_t^c,g_u),\qquad p_o=J(h_t^o,g_u).
\]

The target is the offline local behavior conditioned on the *actual streaming history*, not a hidden-state target and not a separately aligned teacher transcript.

Define the centered log-probability residual

\[
r=\operatorname{clip}
 \left(\log p_o-\log p_c,-4,4\right)
 \in\mathbb R^{1030}.
\]

Rather than predicting only \(\mathbb E[r]\), partition calibration residuals into three future modes using quantiles of their first principal component. Fit three nonlinear residual experts and a closed-form mode posterior:

\[
\pi_m(x)=P(m\mid x),\qquad m\in\{1,2,3\}.
\]

Each expert produces corrected token and duration distributions \(p_m^v,p_m^d\). Marginalizing the latent future gives

\[
\boxed{
P(k,d\mid x)=
\sum_{m=1}^{3}\pi_m(x)\,
p_m^v(k\mid x)\,p_m^d(d\mid x)
}
\]

and therefore

\[
P^v(k)=\sum_m\pi_m p_m^v(k),
\]

\[
P(d\mid k,x)=
\frac{\sum_m\pi_m p_m^v(k)p_m^d(d)}
     {P^v(k)} .
\]

**The TDT-specific point is important:** although each expert retains the model’s independent token/duration factorization, integrating over the unknown future induces a joint token–duration posterior. A single mean residual cannot represent this.

#### Input statistic

Use an 80-dimensional causal statistic:

\[
x_t=[
P_v^\top c_t\;(24),\;
P_v^\top(c_t-c_{t-1})\;(24),\;
P_g^\top g_u\;(8),\;
P_h^\top h_t^c\;(16),\;
e_t\;(8)
].
\]

Here \(c_t\) contains both joiner log-softmax heads. The eight engineered features are:

1. blank log probability;
2. top-token margin;
3. token entropy;
4. duration entropy;
5. \(p(d=0)\);
6. expected duration;
7. same-frame emission count;
8. clipped frames since the last nonblank.

Nonlinear features are

\[
\phi(x)=\sqrt{\frac{2}{128}}
\cos(\Omega x/\sigma+b),\qquad \phi\in\mathbb R^{128}.
\]

#### Calibration and closed-form solver

- **Data:** 30–60 minutes of speaker-disjoint paired streaming/offline traces, plus a separate 10–15 minute decoding dev set. Include the exact short-horizon/stale-cache geometry intended for deployment.
- **Sample weighting:** upweight token disagreement, duration disagreement, and word-boundary events. This is a behavior-weighted fit, not an activation reconstruction.
- **Residual experts:**

\[
A_m=(\Phi_m^\top W\Phi_m+\lambda I)^{-1}
       \Phi_m^\top WR_m ,
\qquad A_m\in\mathbb R^{128\times1030}.
\]

- **Mode posterior:** regularized shared-covariance LDA in \(\phi\)-space:

\[
\pi_m\propto
\exp\!\left(
\phi^\top\Sigma^{-1}\mu_m
-\tfrac12\mu_m^\top\Sigma^{-1}\mu_m
+\log\widehat P(m)
\right).
\]

- **Model selection:** choose ridge, residual scale, and mode temperature by actual held-out TDT decoding, minimizing teacher word disagreement, reference WER, and retractions—not activation cosine or residual MSE alone.

No gradients, EM, LoRA, or optimizer training are required.

#### Exact single-ONNX integration

Insert the adapter between the existing joiner and TDT argmax nodes:

1. Original joiner produces \(z[1030]\).
2. `MatMul` nodes form the PCA features.
3. `MatMul + Cos` forms \(\phi[128]\).
4. Three `MatMul`s produce residual logits \([3,1030]\).
5. Split, `Softmax`, and mode weighting produce \(p_m^v,p_m^d\).
6. Broadcast multiplication and `ReduceSum` form \(P_{\text{joint}}[1025,5]\).
7. `ReduceSum` over duration gives \(P^v[1025]\).
8. `ArgMax` selects \(k\); `Gather` and `ArgMax` select \(d\mid k\).
9. Existing TDT predictor and duration guards consume \((k,d)\).

`prev_c24` is an additional 24-float loop state. All matrices are ONNX initializers. There is no second model, teacher session, or external adapter.

#### Cost

Approximately:

| Item | Parameters |
|---|---:|
| PCA projections | 46,224 |
| Random projection | 10,240 |
| Three residual experts | 394,080 |
| Full LDA precision and class statistics | ≈16,800 |
| Miscellaneous normalization/state | <300 |
| **Total** | **≈468k** |

- **Memory:** approximately **1.8 MiB fp32**.
- **Compute:** approximately **0.95 MFLOP per join**, plus about 3,090 expert softmax exponentials and a \(1025\times5\) joint mixture.
- At the measured average of roughly 6.3 joins/audio-second, this is about **6 MFLOP/audio-second**.
- **[H]** Fused into the joiner graph, the likely RTF increment is below 0.005; this requires measurement, and separate ONNX calls must not be allowed to dominate it.

#### Why it is not in the negative ledger

- It does not fit \(Y\approx XM\) on encoder layers.
- It does not forecast future hidden frames.
- It does not use a constant logit bias.
- It does not merge vocabularies or weights.
- It predicts a **posterior over output behavior**, then changes the joint token–duration distribution by marginalization.
- Calibration follows the streaming trajectory and evaluates actual sequence decoding.

#### Main uncertainty

The residual modes may be largely unpredictable. In that case LDA collapses toward base rates and FMT becomes an expensive smoothed mean residual.

---

### Candidate B — Posterior Attention Sufficient-Statistic Bridge **[S]**

This is a higher-risk alternative to whole-hidden-state prediction.

#### Equations

For one attention query, separate observed and future unnormalized softmax terms:

\[
P_i=\sum_{j\le t}e^{s_{ij}},\qquad
U_i=\sum_{j\le t}e^{s_{ij}}v_j,
\]

\[
Z_i^F=\sum_{j>t}e^{s_{ij}},\qquad
N_i^F=\sum_{j>t}e^{s_{ij}}v_j .
\]

The exact attention context is

\[
c_i^o=\frac{U_i+N_i^F}{P_i+Z_i^F}.
\]

Thus the minimal local missing object for that attention operation is \((Z_i^F,N_i^F)\), not the entire future sequence.

For each layer/head, approximate the future numerator in a learned rank-four basis:

\[
N_i^F\approx \bar N+ B\alpha_i,\qquad
B\in\mathbb R^{128\times4},\quad \alpha_i\in\mathbb R^4.
\]

Predict \(\mu_i=(\log Z_i^F,\alpha_i)\) and use a fixed residual covariance. Three-point Gaussian quadrature,

\[
\xi\in\{-\sqrt3,0,+\sqrt3\},\qquad
weights=\{\tfrac16,\tfrac23,\tfrac16\},
\]

produces a small posterior over future attention mass. Early layers can use the posterior mean; the final layer/joiner can evaluate all three contexts without tripling the encoder.

#### Dimensions and calibration

- 24 layers, 8 heads, head width 128.
- Per query and layer: \(8\times(1+4)=40\) predicted sufficient-statistic values.
- Per-layer random-feature map: \(80\rightarrow64\rightarrow40\).
- Rank-four value bases: \(24\cdot8\cdot128\cdot4=98{,}304\) parameters.

Calibration targets are the exact unnormalized future sums extracted from full-context attention. Streaming randomized SVD learns \(B\); ridge learns the conditional means; residual covariance determines quadrature. Dev selection must use actual WER after graph substitution.

#### ONNX and cost

Replace the attention numerator/denominator with predicted quadrature terms inside the same encoder ONNX. Basis reconstruction and quadrature are standard `MatMul`, `Exp`, `ReduceSum`, and broadcast nodes.

Approximate added storage:

- projections and layer maps: ≈217k parameters;
- value bases and mean numerators: ≈123k;
- variances and normalization: <2k;
- **total ≈1.3 MiB fp32**.

Approximately **1.1 MMAC per adapted tail query**, or **2.2 MFLOP/query**. Adapting only three tail rows per preview keeps this small relative to the encoder.

#### Distinction from PC-softmax and Causal-CORP

PC-softmax inserted a generic background denominator and zero/active-mean numerator. This mechanism conditions both future denominator **and signed low-rank numerator** on the actual prefix and represents their variance. It also avoids predicting full 1,024-dimensional layer outputs.

#### Assessment

**Very low prior.** It still requires 24 layers of independently predicted statistics, and nonlinear LayerNorm/GLU/residual interactions can destroy the intended posterior semantics. It should be tested only if FMT’s same-state oracle shows that output-space correction is fundamentally insufficient.

---

### Candidate C — Semi-Markov Word Escrow with Future-Revision Risk **[H]**

This is a decision mechanism, not an accuracy mechanism.

#### Path posterior

Construct a shallow, coherent TDT lattice over only the last six frames:

- beam at most four;
- top-two tokens only near word starts;
- all five durations;
- logsumexp merging only for identical \((t,Y,r)\);
- the original predictor state shared across duration branches.

For a candidate next word \(w\) and word end \(e\),

\[
P_t(w,e)=
\sum_{\pi:\,w_j(\pi)=w,\ e_j(\pi)=e}
\exp S_\pi .
\]

Define

\[
R_t(w)=
\sum_{v,e}P_t(v,e)\mathbf1[v\ne w]
+\rho_t(w)
+\lambda(t-e_w),
\]

where \(\rho_t(w)\) is a binned upper-quantile estimate of later revision risk, calibrated by comparing prefix lattices with the final offline transcript.

A one-step duration/blank rollout estimates \(R_t(\mathrm{WAIT})\). A word may leave escrow only when

\[
R_t(w)<R_t(\mathrm{WAIT}).
\]

The highest-posterior word can still be shown immediately as **mutable** text.

#### Calibration and solver

Only small monotone risk tables and \(\lambda\) are fitted. Calibration directly minimizes

\[
\text{committed word edits}
+\lambda\,\text{word lag}
+\gamma\,\text{retractions}
\]

on held-out traces. There is no neural training.

#### Runtime and cost

The existing joiner/predictor ONNX remains the only neural model. A small risk subgraph in that ONNX consumes path posteriors and returns emit/wait decisions; lattice control is deterministic decoder logic.

- Six-frame, four-path state storage: **<1 MiB**, including predictor states and trie nodes.
- Calibration parameters: **<2 KiB**.
- Using the measured 63.7 µs join and 308.6 µs predictor-step costs, a worst-case dense escrow is approximately **+0.01–0.035 RTF**, depending on how often top-two expansion is allowed.

#### Why it differs from prior failures

- It is not local agreement across previews or correlated encoder geometries.
- It is not a fixed holdback of one or two tokens.
- It reasons over **duration alternatives, word identity, deletion/insertion risk, and delay jointly**.
- Bayes Risk Transducer uses risk to shape alignments during training; this is an inference-time decision rule over a frozen TDT ([Tian et al., 2023](https://arxiv.org/html/2308.10107v1)).
- Local agreement is an earlier training-free commit policy ([Macháček et al., 2023](https://arxiv.org/abs/2307.14743)); escrow does not require hypotheses to agree, but prices their disagreement.

#### Assessment

It may reduce spine conflicts and unnecessary commitments. It cannot manufacture absent acoustics, so its honest response to many 500 ms decisions will be **WAIT**.

---

## 3. Selected mechanism: FMT calibration and inference

### 3.1 Calibration pseudocode

```text
Inputs:
  frozen encoder E, predictor G, joiner J
  training utterances X_train
  exact deployment geometry G_stream
  K = 3 future modes, RFF width m = 128

Trace paired behavior:
  for utterance x in X_train:
      H_off = E.offline(x)

      initialize streaming encoder cache C
      initialize predictor state g = G.initial
      t = 0
      previous_c24 = zeros(24)

      while not stream_finished:
          H_stream = E.next_streaming_view(x, C, G_stream)

          while there is a legal join at the current (t, g):
              z_c = J(H_stream[t], g)
              z_o = J(H_off[t], g)       # same t and same predictor state

              p_c_v, p_c_d = softmax_heads(z_c)
              p_o_v, p_o_d = softmax_heads(z_o)

              c = concatenate(log(p_c_v), log(p_c_d))
              r = clip(concatenate(log(p_o_v), log(p_o_d)) - c, -4, 4)

              x80 = make_features(
                  c, previous_c24, H_stream[t], g,
                  blank_logprob, margins, entropies,
                  duration_stats, same_frame_run, frames_since_token
              )

              weight = 1
              if token_argmax(z_c) != token_argmax(z_o): weight += 4
              if duration_argmax(z_c) != duration_argmax(z_o): weight += 2
              if current_piece_is_word_boundary: weight += 2

              store(x80, r, weight)

              # Trace the unmodified student trajectory.
              k, d = original_TDT_argmax(z_c)
              previous_c24 = project_logits(c)
              (t, g) = TDT_transition(k, d, t, g)

          advance_stream_time()

Fit:
  standardize x80 using training moments only
  fit PCA projections with randomized SVD
  form Phi = sqrt(2/128) * cos(Omega @ x80 / sigma + b)

  v1 = first_randomized_SVD_component(residual_matrix R)
  mode_coordinate = R @ v1
  mode boundaries = training tertiles of mode_coordinate
  assign every event to one of three modes

  for m in [1, 2, 3]:
      A[m] = solve(
          Phi[m].T @ W[m] @ Phi[m] + lambda * I,
          Phi[m].T @ W[m] @ R[m]
      )

  fit shrinkage-LDA mode posterior on Phi and mode assignments

  freeze all PCA, RFF, LDA, expert, and normalization constants

Select on a disjoint decoding dev set:
  sweep residual scale, mode temperature, and ridge from a small frozen grid
  decode complete utterances
  minimize:
      teacher_word_disagreement
      + a * reference_WER
      + b * retraction_rate
      + c * duration_flip_rate
  reject any candidate with blank loops, empty-output failures,
  or material regression on easy controls
```

Ground-truth references are useful for dev selection and evaluation, but the residual targets themselves require no transcript labels.

### 3.2 Runtime pseudocode

```text
State:
  streaming encoder cache C
  predictor state g
  previous projected joiner c24
  mutable visible word prefix
  no offline model or teacher state

on each new audio tick:
  H = E.next_streaming_view(audio, C)

  while a legal join exists:
      z = J(H[t], g)
      x80 = make_features(z, c24, H[t], g, decoder_counters)
      phi = random_features(x80)

      pi = LDA_posterior(phi)                  # shape [3]
      if Mahalanobis_OOD(phi):
          pi = uniform_or_shrunk_posterior(pi)
          residual_scale = calibrated_OOD_shrinkage

      for m in [1, 2, 3]:
          residual_m = A[m].T @ phi             # shape [1030]
          residual_m = clip(residual_scale * residual_m, -3, 3)

          zv_m = z.tokens + residual_m.tokens
          zd_m = z.durations + residual_m.durations

          pv_m = softmax(zv_m)                  # [1025]
          pd_m = softmax(zd_m)                  # [5]

      # Latent-future marginalization induces token/duration coupling.
      P_joint = sum_m pi[m] * outer(pv_m, pd_m) # [1025, 5]
      P_token = reduce_sum(P_joint, axis=duration)

      k = argmax(P_token)
      P_duration_given_k = P_joint[k, :] / max(P_token[k], epsilon)
      d = argmax(P_duration_given_k)

      k, d = apply_original_TDT_guards(k, d)
      emit_or_display(k, d, mutable=True)
      c24 = project_current_joiner(z)
      (t, g) = TDT_transition(k, d, t, g)

  publish only the mutable preview
  do not place speculative FMT tokens in an append-only final spine
```

### 3.3 Plausible compute/latency path—not a measured claim

**[D]** The local measured cost fit is

\[
T(E)\approx50.4+3.14E\ \text{ms}.
\]

For a hypothetical incremental, zero-pad-free preview with \(Q=5\) new frames and \(A=3\) right-context frames:

\[
E=8,\qquad T(8)\approx75.5\text{ ms per }0.40\text{ s},
\]

\[
RTF_{\rm encoder}\approx75.5/400=0.189.
\]

Adding FMT at the hypothesized \(<0.005\) RTF gives approximately **0.194 steady RTF**.

Its idealized mean word age is

\[
0.24\text{ s right context}
+0.20\text{ s mean hop wait}
+0.0755\text{ s compute}
\approx0.516\text{ s}.
\]

This is a **mean-lag path**, not a p95 guarantee; best/worst tick alignment is roughly 0.32/0.72 s before additional normalization delays.

**[S]** It requires stale-prefix incremental encoding to preserve acceptable accuracy and no unmodeled mel/Welford wait. The formula came from a different U24 stateful geometry, so this is a budget argument, not evidence.

If 0.56 s is a hard maximum rather than steady mean, \(Q=4,A=2\) gives a theoretical maximum near 0.55 s but \(T(6)/320\approx0.216\) before FMT. It would need an additional roughly 10% total compute reduction. That is too little headroom to call credible today.

---

## 4. Cheap staged falsification with numeric gates

The first stage is deliberately an **oracle ceiling**. It can kill the entire output-space family before fitting anything.

### Stage 0 — Same-state oracle transport ceiling

Use approximately 20 held-out clips with fresh short-preview and offline encoder traces. At each streaming state, replace the streaming joiner output with the offline joiner output evaluated at the same \((t,g_u)\). This is diagnostic only and never a runtime proposal.

Measure actual decoding, including predictor and duration feedback.

**PASS:**

- oracle recovers at least **50% of the raw-preview-to-offline word-edit gap**;
- Libri subset WER is **≤2.75%**;
- no blank loop or duration divergence creates a new catastrophic output.

**KILL the entire same-state output-transport family if:**

- oracle recovers **<25% of the gap**, or
- oracle WER remains **>3.00%**, or
- predictor/duration feedback prevents the oracle from tracking offline behavior.

This distinguishes an information/trajectory obstruction from a mere regression-capacity problem.

### Stage 1 — Small closed-form fit

Fit on 30 minutes, tune on 10 minutes, and test on the same 20 held-out clips. Compare raw, one-expert deterministic ridge, and three-mode FMT.

**PASS to a larger preview test:**

- fitted model realizes at least **25% of the oracle edit reduction**;
- raw preview WER improves by **≥0.30 percentage points**;
- no blank loops or empty outputs;
- three-mode FMT either:
  - beats deterministic ridge by **≥0.10 pp WER**, or
  - reduces word retractions by **≥15%** at equal WER.

**KILL:**

- fitted model realizes **<10% of oracle gain**, or
- WER improvement is **<0.15 pp**, or
- any easy-control regression exceeds **0.05 pp**.

If deterministic ridge passes but the mixture does not, kill the claimed future-posterior mechanism specifically; do not relabel ordinary logit distillation as FMT.

### Stage 2 — Libri90, long/canary, and the intended incremental geometry

Run raw and FMT on identical Q5/A3 traces, followed by long-27 and canary clips.

**PASS:**

- Libri90 preview WER **≤2.90%** and at least **60% of the raw preview/offline gap closed**;
- zero new collapses, empty outputs, or repetition loops;
- retraction rate **≤100 per 1,000 words**, versus the prior 111–155 range;
- paced mean steady lag **≤0.56 s**;
- steady RTF **≤0.20**.

**KILL:**

- WER **>3.27%**, which fails even to beat the best existing short-preview result;
- any catastrophic collapse;
- mean lag **>0.65 s**;
- steady RTF **>0.23**.

Values between PASS and KILL are diagnostic only.

### Stage 3 — Generalization

Evaluate speaker-disjoint T1-A, TV/Monsoon, and Earnings22 without recalibration.

**PASS:**

- final preview WER within **0.35 pp of offline on Libri** and **0.50 pp on Earnings22**;
- at least **0.30 pp improvement over the raw preview** on each principal evaluation family;
- no material regression on clean/easy controls;
- total RTF including amortized finalization **≤0.20** for a full-constraint claim.

**KILL:**

- OOD behavior is worse than the raw preview;
- less than half of the Libri gain transfers;
- any collapse requires a second model or runtime teacher;
- total RTF exceeds **0.23**.

No stage uses activation cosine as a promotion metric.

---

## 5. Strongest objection and honest probability assessment

### Strongest theoretical objection

FMT assumes that the missing future’s effect on the joiner is predictable from an 80-dimensional causal statistic. The true residual may instead be dominated by independent future acoustics:

\[
r = r_{\mathrm{predictable}}(x)+r_{\mathrm{future\ noise}},
\]

with the second term large exactly where early words are wrong—names, homophones, coarticulation, and boundary ambiguity.

There is also a closed-loop obstruction. Even a perfect local map at states visited during calibration can change duration \(d\), token \(k\), and therefore every later \((t,u)\). The system can leave the calibration manifold after one small error. A three-mode residual posterior may improve NLL while merely smoothing the argmax and never recover the required 0.7–1.5 pp of preview WER.

The same objection applies more severely to Candidate B: attention sufficient statistics are exact only before subsequent nonlinear layers; independently predicted layer statistics do not compose into an exact posterior.

### Qualitative probabilities

- **FMT produces a measurable held-out preview improvement:** **moderate**. Output behavior is a much more relevant target than per-layer activations, and the runtime cost is small.
- **FMT’s three-mode posterior beats a deterministic residual materially:** **low-to-moderate**. It depends on whether residual modes are predictable rather than mostly future noise.
- **FMT plus incremental preview reaches near-offline WER at 0.30–0.56 s steady lag and approximately 0.20 RTF:** **low**. The accuracy, cache-staleness, and compute assumptions must all hold simultaneously.
- **Word escrow reduces premature/conflicting commitments:** **moderate**, but often by waiting longer.
- **Any training-free append-only method satisfies the original accuracy/lag/RTF target:** **very low**.
- **Posterior attention-statistic bridging succeeds across all 24 layers:** **very low**.

---

## 6. Boundary and recommended mutable-preview alternative

### Boundary

A training-free early-commit method becomes incredible when any of the following holds:

1. **Same-state oracle failure:** even the true offline joiner residual cannot preserve offline sequence behavior through the causal predictor/duration loop.
2. **Unpredictable residual:** fitted transport recovers little of the oracle gain on held-out speakers.
3. **Future-sensitive words dominate the latency budget:** the escrow controller must wait beyond 0.56 s on too many words to maintain near-offline WER.
4. **Incremental compute fails:** stale-prefix previews cannot meet WER or collapse gates at the geometry required for the RTF budget.
5. **Hard latency means p95/max rather than mean:** the current compute fit leaves no credible margin.

**[F]** Training-side sequence emission methods such as FastEmit explicitly optimize emission delay and report accuracy/latency tradeoffs; they are not evidence that a frozen full-context model can be made equivalently early without adaptation ([Yu et al., 2021](https://arxiv.org/abs/2010.11148)).

### Strongest single-model alternative

Use **FMT-corrected, zero-pad-free incremental previews as mutable text**, with no speculative preview token entering an append-only spine. Final authoritative text comes from the same Parakeet model’s clean full-context pass at utterance end or at a relaxed finalization schedule.

This offers:

- one 0.6 B model and one set of weights at inference;
- no teacher, sidecar, or second runtime model;
- a principled joint token–duration posterior rather than another hidden-state reconstruction;
- a derived steady preview budget near 0.19–0.20 RTF and mean lag near 0.52 s, subject to Stage 2;
- near-offline **eventual** text, without pretending near-offline **irreversible early** text is causally available.

The amortized final pass likely puts total RTF around or somewhat above the ideal 0.20 boundary. That must be reported honestly rather than hidden as a steady-state-only number.

**Recommendation:** run Stage 0 before any further calibration. If oracle transport fails, close output-space prediction as well and retain the existing clean committed spine with ordinary mutable previews. If it passes, FMT is the only one of these three candidates whose potential accuracy gain and negligible adapter cost justify a full short-preview experiment.

### Primary external sources

- [NVIDIA Parakeet-TDT-0.6B-v2 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- [Xu et al., *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations*](https://arxiv.org/abs/2304.06795)
- [Yu et al., *FastEmit: Low-latency Streaming ASR with Sequence-level Emission Regularization*](https://arxiv.org/abs/2010.11148)
- [Tian et al., *Bayes Risk Transducer*](https://arxiv.org/html/2308.10107v1)
- [Macháček et al., *Turning Whisper into Real-Time Transcription System*](https://arxiv.org/abs/2307.14743)

### Principal local evidence

- `docs/wave16_single_model/exp11_results.md` — 320–480 ms sliding-preview WER, commit conflicts, retractions, and RTF.
- `docs/wave16_single_model/exp13_mtkv_results.md` — MT-KV preview lag and RTF.
- `docs/wave16_single_model/causal_corp_tiny_smoke.md` — held-out and offline-control regression failures.
- `docs/wave13_research/07_tdt_emission_beam.md` — exact TDT dimensions, transitions, duration statistics, and decoder microbenchmarks.
- `docs/wave13_research/04_negative_results_ledger.md` — commitment, forecast, agreement, and geometry negative results.
- `docs/wave13_research/02_component_layer_math_model.md` — encoder cost fit used for the derived runtime budget.
