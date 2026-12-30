# Wave-9 Novel Research: Training-free / tiny-trained math & algorithm ideas for streaming conversion of frozen Parakeet-TDT-0.6B-v2

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Temp-only; no repo edits.** Directory: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave9_novel\`
Date: 2026-12-18 · Host state at probe time: ~0.81 GB free RAM (7.8 GB total), ~4.7 GB free disk. **No heavy ORT session/build was run** (would not fit safely under shared memory; lock not acquired). All empirical probes use saved activations/traces + NumPy.

Deliverables in this directory:
- `REPORT.md` (this file)
- `wave9_novel_ideas.json` (ranked idea catalog with scores, math sketches, costs, risks, experiments, prior-art refs)
- `wave9_novel_ideas_table.csv` (flat table version)
- `wave9_novel_probes.json` (compact probe results + caveats)
- Raw probe artifacts: `probe_hidden_extrap.json`, `probe_hidden_mean_vs_var.json`, `probe_hidden_stats.out.txt`, `probe_dql_online.json`, `probe_collapse_adaptive.json` (+ scripts and `.out.txt` logs)

---

## 1. TL;DR — top 3 concrete testable ideas

1. **I01 — Tail-cancelled provisional collapse alert (Z1).** Alert at the **first** speech-active zero-token chunk, not the second; cancel the alert at `finish()` if the utterance ends without another speech-active chunk (a normal blank tail). On saved traces (2 collapses, 91 good speech clips, 8 synthetic nonspeech): **TP 2/2, FP 0/91 speech + 0/8 nonspeech, alert 1.28 s earlier** (`1790`: 7.68 s vs 8.96 s; `1455`: 10.24 s vs 11.52 s). Trivial to port into `CollapseDetector`; final transcript/fallback semantics unchanged. Needs full long-pool validation; onset precursor rules using `p_blank`/token-drop are far too false-positive (18–38/91) because normal final tails mimic them.
2. **I02 — Per-utterance running-envelope static DQL calibration (DQL range controller).** Replace the 223 per-chunk dynamic DQL ranges with a per-utterance running range (clean-prior init, monotone envelope/headroom/freeze) fed to `QuantizeLinear` scale/zp inputs. Probe on saved per-file DQL min/max stats (223 nodes × 19 files): **pooled static calibration is range-unsafe across domains** — LOO pooled clips **29.1% of TV nodes** (8.2% avg; up to 20% per file), q10–90 clips **53% of TV nodes**; top outlier `/layers.1/conv/activation/Mul` has **49.0× range spread**; pooled union inflates step (mean extra noise-variance proxy ~10.7×, median SNR loss ~1.94 dB). Per-file static (oracle) has **0 clipping / 0 width overhead**. Internal prior results: static-TV DQL lowered TV U24 WER **3.66% → 2.44%** but Monsoon rose **6.38% → 7.45%** (transfer failure); a per-utterance controller targets TV improvement without Monsoon clipping. Needs ORT WER test (patch graph to QuantizeLinear with scale/zp inputs; expose 446 scalar stats).
3. **I03 — Selective A20→A24 lookahead escalation (chunk-level speculative verification).** Use validated **Q16/A20** as default (0 new collapses, rescues `1790`, first-token **−0.30 s**, p50/p95 intrinsic lag **−0.26/−0.32 s**, WER +0.26/+0.82 pp on 60+30), and re-run only uncertain chunks at A24. Probe on Libri90: **90.7% of chunks (486/536) have identical token pieces** between A20 and U24; only **50/536 (9.3%)** have piece differences (45 ntok diffs; 177 frame-shift-only; 18/90 whole hypotheses differ). A reliable trigger with retry rate `r` gives work ratio vs U24 = `(36 + 40r)/40 = 0.9 + r`: break-even at `r = 10%`, +10% at `r = 20%`. Trigger/router not trained yet; retries hurt p95 and require TDT predictor snapshot/rollback or pre-commit gating.

**Strong next / high-novelty but unprobed:**
4. **I04 — Mean-extrapolated conv right halo ("anti-zero-pad").** Hidden-state extrapolation is mostly a negative result for linear predictors, but the probe reveals the salvageable signal: **static channel-mean prediction beats zero right-padding by ~26–37% MSE on missing conv taps** (0.73× xin, 0.64× GLU/conv input, 0.71× conv_out), while persistence is worse than zero. A tiny graph edit replacing the zero 4-frame right Pad at non-final chunk boundaries with a running-mean/EMA halo may reduce boundary error / collapse pressure or permit lower A. Needs ORT WER test.
5. **I05 — Halo-pyramid exact dependency-cone layer budgets.** Conv radius 4 over 24 layers; exact conv cone for final-layer Q core frames is `E_0 ≥ Q + 96` frames (A=96, 7.68 s), explaining why U24's 24 lookahead frames is a heuristic truncation. Feasible shrinking schedule `E_l = Q + max(A_min, A0 − 4l)` has exact conv-halo feasibility (`E_l ≥ E_{l+1}+4`) and cuts mean `E_l` from 40 to **25.7 (−36%)** at floor 8 or **19.5 (−51%)** at floor 0 at the same A0=24 latency; deep layers become nearly causal, so accuracy is the risk. Hand to wave9_wavefront (avoid duplication).

---

## 2. Baseline, constraints, and what was already falsified internally

**Frozen model:** Parakeet-TDT-0.6B-v2 encoder.int8 — 24 layers, d=1024, 8 heads (head dim 128), relative positional encoding (sinusoidal rel-pos, signed distance table centered at 4999), depthwise conv kernel 9 (radius 4), subsampling ×8 = 80 ms/frame, TDT decoder/joiner (vocab 1024 blank, durations 1–5).

**Fixed U24 streaming config:** Q=16 core frames/chunk, A=24 lookahead, L=128 left window, W=128 bounded KV (slice to last 128), E=Q+A=40 frames per call (E/Q=2.5 work), chunk_full mask, unmasked lookahead keys; incremental greedy TDT.

**Reference numbers (from repo docs, not rerun here):**

| Metric | U24 fixed | Notes |
|---|---:|---|
| Libri clean 60 / other 30 WER | 2.63% / 3.13% | 180-set: 2.46% / 3.31% |
| TV WER / Monsoon6 WER | 3.66% / 6.38% | Whole single-shot manual Libri clean/other: 2.54/2.31; TV 1.22 (manual whole), masked R=16 2.44 |
| enc RTF (combo exact graph opts) | 0.156 (Libri90), 0.168 (long27) | chunk mean 182.8 ms / p95 247.0 ms (quiet; pre-opts U24 ~237–287 ms mean) |
| intrinsic token lag p50 / p95 | 2.25 s / 3.05 s | theory range [A·0.08, (A+Q−1)·0.08] = [1.92, 3.12] s |
| first-token p50 (continuous) | 3.46 s | audio wait (Q+A)·0.08 = 3.20 s |
| long-clip collapse | 1/40 out-of-set (2.5%); 2/47 incl. known | detector Z_K2 + whole-file fallback at finish; ~0.10 RTF on flagged, 0.0036 RTF amortized over 95-clip probe |
| graph profile shares (combo, ~224 ms steady chunk) | FFN DynamicQuantizeMatMul ~83.6 ms; pointwise convs ~13+7.5 ms; pre_encode conv2 ~6.4 ms; attention MatMul_1+MatMul_2 ~9.2 ms; rel-pos MatMul ~8.4 ms; Transpose_3 ~9.3 ms; KV copy ~1.8–7 ms | Attention+rel-pos ~8–11% of chunk; FFN/conv dominate |

**Internal findings already established that constrain ideas:**
- Conv right-edge zero-pad error at every layer is the dominant conversion problem; lookahead A exposes future frames so boundary errors fall outside core. Unmasked attention lookahead U24 ≈ whole-file accuracy; masked M8/U8 worse; A=16 collapses on 4 long clips regardless of L/static DQL; Q8 variants dominated.
- Per-chunk DynamicQuantizeLinear (DQL) drift exists and is a collapse contributing trigger; static TV-calib DQL rescues some collapses and halved TV WER (2.44%) but hurt Monsoon (7.45%); TV-static chunked attention is bit-exact vs prefix. Static mixed calibration over heterogeneous audio loses resolution on clean speech.
- Per-layer truncation surgery on IndicConformer was falsified (attn truncation worst shallow; conv surgeries collapse WER 90–100%); stale per-layer state compounding (Phase 3) showed mixed-age K/V fails (`+29% rel WER` at best for Whisper); assembly-consistent recompute is the right form.
- Shift-voting TTA was rejected in an earlier session; causal running normalization was +16–18% rel WER worse than utterance norm on Indic; provisional display M8/U8 is already built (M8: first visual text ~1.39 s earlier, +0.139 RTF, 0 committed-transcript diffs, 10.58% dim WER; U8 3.65% dim WER but collapsed 1/10 long clips).
- Wave8 per-layer lookahead sweep (old non-stateful setup) showed schedules matter non-monotonically: first12 R32/last12 R8 WER 2.98/3.95, TV 6.71; first12 R8/last12 R32 2.89/3.29, TV 3.05; linear 32→8 2.72/3.46, TV 4.88; alternating 32/8 2.63/3.79, TV 2.44; uniform R16 3.07/3.46; R32 2.45/3.46; whole baseline 2.45/2.80.

---

## 3. Prior art check (web search) — what exists vs what is open

Searched via You.com for: streaming Conformer lookahead prediction, future hidden-state extrapolation, adaptive/layer-wise lookahead, KV cache compression in ASR, adaptive chunking, RNN-T blank stalls, quantization TTA, chunk-phase ensembles. Key closest works:

| Topic | Prior art (URL) | What it covers | Gap our ideas target |
|---|---|---|---|
| Cache-aware streaming FastConformer | Stateful Conformer, arXiv:2312.17279 | Chunk-aware lookahead, activation caches, trained streaming model | Our setting is a frozen full-attention model with training-free truncation; baseline architecture reference |
| Adaptive lookahead | ANCAT, arXiv:2305.04159 (ICML 2023) | Learned per-layer schedulers predicting lookahead span with differentiable masks | Requires joint training; no frozen-TDT A20→A24 retry gate |
| Selective lookahead | arXiv:2609.37611 | Bounded-lookahead chunk encoder sharing age rule across attention/conv; dynamic future-chunk decoding with learned trigger or confidence threshold (306 vs 860 ms median at matched WER) | Closest to I03; attention encoders, not frame-synchronous TDT; no frozen A20-default/A24-verify + whole-file fallback |
| Future-context simulation / distillation | CUSIDE (Interspeech 2022), FaT (Interspeech 2024), Shim et al. KD (Interspeech 2023) | Trained future-context simulator / future-aware distillation from later chunks / future-prediction KD | Trained predictors; our probe shows training-free linear extrapolation fails; only static-mean conv halo survives |
| Hidden-state future prediction | Future Lens, arXiv:2311.04897 | Linear probes from a hidden state to future tokens/states in LLMs | LLM token-level, trained probe; not frame-level ASR feature forecasting |
| KV eviction/compression | StreamingLLM (arXiv:2309.17453), H2O (arXiv:2306.14048), SpeechKV (arXiv:2607.06827), MergeASR (arXiv:2611.39333) | Sink+window, heavy-hitter eviction, trained speech KV compression/token merging | Relative-pos-aware summary token for frozen Conformer cache is narrow; speed upside small (~3–5%) |
| Quantizer TTA | QuAR (arXiv:2610.08358), TTAQ (arXiv:2412.09899), DM-SUTA (EMNLP 2025) | Single-pass quantizer-aligned activation recalibration (ViT), continuous PTQ adaptation, ASR model-bank TTA | No causal per-utterance DQL range controller for frozen int8 streaming FastConformer targeting TV/Monsoon transfer |
| RNN-T blank stall | NVIDIA Nemotron streaming HF discussion #5; NeMo `rnnt_restart_mixin` | Real reports of blank-only stalls after boundaries; reset/re-decode utilities | Streaming encoder OOD blank collapse specific to chunked frozen Conformer; tail-cancel alert is a new detector refinement |
| Adaptive chunking | Tibetan dynamic chunking (arXiv:2511.09085), SCALE (Amazon Science) | Trained/learned dynamic chunk boundaries | Training-free low-energy boundary snapping for frozen state-cached encoder; unprobed |

**Novelty verdict:** Most individual components exist in some form. Genuinely open / underexplored combinations with a concrete frozen-ASR path: (a) causal per-utterance DQL range control (I02), (b) mean-halo conv right-padding (I04), (c) halo-cone feasibility schedules (I05), (d) tail-cancelled provisional alert (I01, trivial but new), (e) exact layer-0 online-softmax lookahead delta (I06, tiny gain), (f) A20→A24 selective verification for frozen TDT (I03, close to Selective Lookahead but not identical). Naive hidden-state extrapolation, dual-phase ensembles, and standard KV eviction are low-novelty or likely-negative.

---

## 4. Ranked idea catalog (summary; full fields in `wave9_novel_ideas.json`)

Scores 1–5 (novelty, confidence); gain columns are qualitative. Status: **PV** = probe-verified, **PS** = probe-supported, **PF** = probe-falsified variant, **AO** = analysis-only.

| # | ID | Idea | Category | Novelty | Conf. | Latency gain | Accuracy / robustness | Compute | Status |
|---:|---|---|---|---:|---:|---|---|---|---|
| 1 | I01 | Tail-cancelled provisional collapse alert (Z1) | collapse prevention | 3.5 | 5 | alert −1.28 s earlier | final unchanged; stops dim/extra work earlier | small (−1.28 s prov. work on collapses) | **PV** |
| 2 | I02 | Per-utterance running-envelope static DQL controller | TTA / quantization | 3.5 | 3.5 | ~0 | target TV 3.66→~2.44% w/o Monsoon 7.45% regression; removes chunk DQL jitter | ~0 | **PS** (WER test needed) |
| 3 | I03 | Selective A20→A24 lookahead escalation | adaptive lookahead | 3.0 | 3.0 | A20: first-token −0.30 s, p50/p95 lag −0.26/−0.32 s; retries hit p95 | A20 already 0 new collapses; gate targets U24 transcripts on 9.3% piece-diff chunks | A20 −10% frames; ratio 0.9+r | **PS** headroom |
| 4 | I04 | Mean-extrapolated conv right halo (anti-zero-pad) | hidden-space / conv boundary | 4.5 | 2.5 | possibly −0.32 to −0.64 s if A16/A20 works | unknown; missing-tap MSE 0.64–0.73× zero | ~0 | **PS** MSE only |
| 5 | I05 | Halo-pyramid layer budgets (exact dependency cone) | layer wavefront | 4.0 | 2.5 | unchanged A0=24 | deep attention lookahead shrinks → accuracy risk | mean E 25.7 (−36%, floor 8) or 19.5 (−51%, floor 0) vs 40 | **AO** |
| 6 | I06 | Reversible layer-0 lookahead cache via online-softmax delta (+ prefill precompute) | attention reuse / cache | 4.0 | 4.0 | few ms off critical path | exact layer-0 (modulo DQL) | ~1–4% chunk | **AO** |
| 7 | I07 | Core-attention-mass lookahead token pruning | attention reuse / adaptive compute | 3.5 | 2.0 | 0–1 | unknown (mass concentration unmeasured) | potential 10–25% | **AO** |
| 8 | I08 | Relative-pos-aware sink+summary KV compaction (+ low-rank/int8 KV) | KV cache approximation | 3.0 | 2.0 | ~0 | risk (L=64 brittle); summary TBD | ~3–5% chunk, memory −50–70% | **AO** |
| 9 | I09 | Self-distilled lookahead adapter (A16→A24 teacher, tiny-trained) | hidden prediction / tiny-trained | 2.0 | 1.5 | up to −0.64 s first token if works | must fix A16 collapses; unlikely given probe | −20% frames + adapters | **PF** linear variant |
| 10 | I10 | Blank-margin precursor / soft blank-bias escape | collapse prevention | 3.0 | 2.0 | onset alert 1 chunk earlier if controlled | naive rules 18–38/91 FP; hallucination risk | ~0 | **PS** (negative) |
| 11 | I11 | Adaptive chunk boundary snapping at low-energy frames | dynamic chunking | 3.5 | 1.5 | neutral/worse p50 | potential edge-error/collapse reduction; unprobed | small | **AO** |
| 12 | I12 | Running/robust feature-normalization TTA | TTA / frontend | 2.0 | 2.0 | ~0 | likely secondary to DQL; old Indic causal norm worse | ~0 | **AO** |
| 13 | I13 | Speculative frame-level commit/rollback display | speculative / UX | 2.0 | 4.0 | visual text ~1.39 s earlier (M8) | committed U24 intact; dim mismatch high | +0.139 RTF (M8) | already built |
| 14 | I14 | Staggered dual-phase / shift-invariant ensemble | ensemble / TTA | 1.5 | 1.5 | worse | correlated failures likely; old TTA rejected | 2× enc work | **AO** (reject) |
| 15 | I15 | Wider core throughput mode Q=24/A=24 | operating point | 1.0 | 3.0 | worse (first token 3.84 s, lag p95 3.76 s) | likely ≥U24 WER; untested | E/Q=2.0, −20% frames | **AO** |

### Details for top ideas (math + cost + risk)

#### I01 — Tail-cancelled provisional collapse alert (Z1)
- **Math:** Let `Z_t = 1[speech_active_t ∧ tokens_t = 0]`, speech-active = `raw_mel_max > −12 dB`, prior tokens `C_{t-1} = cum_tokens ≥ 3`. Current `Z_K2`: flag when two consecutive `Z` chunks. Empirically, good speech clips have `Z_t` only at their final tail chunk and never have `Z_t` followed by a later speech-active chunk (0/91 speech, 0/8 nonspeech). So:
  - provisional alert at first `t` with `C_{t-1} ≥ 3 ∧ Z_t`;
  - confirm if any later speech-active chunk occurs before finish;
  - cancel if `finish()` arrives with no later speech-active chunk (the blank was a tail);
  - optional finish-rate belt (`W=4`, speech-active duration ≥2.0 s, tokens/speech-s <0.3) catches tail-only collapses.
- **Cost/risk:** runner-only, no graph; ~0 extra compute. Risk only if a good clip has a long speech-active zero-token stretch followed by resumed speech (none in probe, must test full 1268-clip pool; synthetic noise clips already excluded by `cum_tokens ≥ 3`).
- **Experiment:** port to `frost/stream/stateful_encoder.py` `CollapseDetector`, validate final flag/WER equality vs Z_K2, measure alert timing and saved provisional compute.

#### I02 — Per-utterance running-envelope static DQL calibration
- **Problem:** For DQL node n, step `Δ = (dmax−dmin)/255`. Dynamic per-chunk ranges fluctuate → re-quantization drift at every chunk boundary (static DQL removes the chunk-dependent component exactly; internal TV-static parity 0.0). Static calibration across domains fails because node ranges vary enormously.
- **Probe:** 223 nodes × 19 files:
  - per-file oracle static: 0 clipping, 0 width overhead;
  - LOO pooled: clips 8.2% nodes on average, **29.1% on TV**, max clip excess 1.7% of self range on TV; union width median overhead 0.32 bits;
  - LOO q10–90: clips 20.3% nodes avg, **53% TV**; q25–75 clips 38.5% avg, up to 72.6%;
  - node spread: median max/median range 1.23×, but 3.6% nodes >2×, 0.45% >5×; top outlier `/layers.1/conv/activation/Mul` median range 0.844, max 41.4 (**49.0×**);
  - pooled union extra quant-noise variance proxy ~10.7× (median SNR loss ~1.94 dB), concentrated on outlier nodes.
- **Controller math:** initialize `lo_n, hi_n` from clean-speech prior (e.g., quantiles of Libri/TV calibration or mixed q10–90) with headroom `h_n`; after each chunk's exposed `(m_{t,n}, M_{t,n})`:
  `lo_n ← min(lo_n, m_{t,n} − h_n)`, `hi_n ← max(hi_n, M_{t,n} + h_n)` (monotone envelope), optionally freeze when `log2(width_t/width_{t−1}) < τ` after `W` chunks, or use exponential forgetting only when growth is small. Feed `scale=(hi−lo)/255`, `zp=clip(round(−lo/scale),0,255)` into `QuantizeLinear` for the next chunk. This converges toward per-utterance static while avoiding cross-domain clipping.
- **Cost/risk:** patch 223 DQL nodes to graph inputs (446 scalars) + expose min/max outputs or keep in-graph state; ~0 compute. Risks: burn-in jitter, unseen future outlier clipping if no headroom, extra interface complexity, WER direction unknown for q-clipping vs min/max.
- **Experiment:** temp graph patch; evaluate U24 streaming TV, Monsoon6, Libri 60+30/180, long-27 for TV-static, per-utterance oracle static, running envelope (headroom 0/10/25%, freeze after 2 chunks), report WER/CER, collapse rate, enc RTF.

#### I03 — Selective A20→A24 lookahead escalation
- **Probe:** Libri90 U24 vs Q16_A20 chunk comparison: 486/536 chunks (90.7%) identical token pieces; 50/536 (9.3%) piece-diff chunks, 45 ntok-diff, 177 frame-shift-only; 25/90 utts have any piece diff; 18/90 whole hyp strings differ. A22: 40/536 piece-diff chunks, 17/90 hyp diffs.
- **Cost model:** A20 work `C36`, A24 work `C40`; retry ratio `r`: `E[work]/C40 = 0.9 + r`. Break-even `r=10%`; +10% at `r=20%`. A20 alone latency gains: first-token 3.46→3.16 s, intrinsic lag p50/p95 2.25/3.05→1.99/2.73 s. Triggered chunk waits +4 audio frames (+0.32 s) plus A24 re-run compute (~0.18–0.2 s quiet) and lands in p95, not p50.
- **Router ideas:** post-A20 joiner stats (`p_blank_mean`, `margin_blank_mean`, token drop vs trailing rate), core frame norm/energy, chunk index, and prior chunk uncertainty. Could be a tiny logistic regression/tree (tiny-trained) trained on paired A20/A24 chunk outputs; or rule threshold. Needs TDT predictor state snapshot/rollback at chunk boundary so a retried chunk does not double-emit.
- **Risk:** missed hard chunks keep A20 WER drift/collapse risk; over-trigger loses compute edge; p95 latency; unseen domains.
- **Experiment:** add joiner stats + predictor snapshot in temp runner; pair A20/A24 chunk outputs on Libri + long-27 (and TV/Monsoon if feasible); fit cost-sensitive gate with leave-one-set-out; simulate and then run gated streaming to measure WER, r, RTF, p50/p95.

#### I04 — Mean-extrapolated conv right halo (anti-zero-pad)
- **Probe summary (`probe_hidden_extrap` / `probe_hidden_mean_vs_var`):**
  For block h=1..4 (conv right taps), MSE normalized by zero-padding error:
  - static channel mean: xin **0.731** (per-layer 0.607–0.799), GLU input/where **0.637** (0.498–0.793), conv_out **0.709** (0.002–0.936; sums 0.704);
  - persistence: xin **1.199**, where **1.094**, conv_out **1.154** (worse than zero);
  - best damped linear velocity: equals persistence (best rho=0; velocity overshoots);
  - PCA(r=16/24)+ridge VAR(p=4), held-out: xin **0.820× zero**, where **0.732×**, conv_out **0.810×** — but relative to static mean, held-out VAR is **0.989 / 1.001 / 1.101** (no real temporal gain). In-sample oracle VAR fits to 0.05–0.14× zero (overfit; ~30–40 train frames).
  - Clip80 final/exports: VAR held-out vs static mean 0.95–2.12; never consistently beats persistence/mean. Pre_encode is smooth (lag1 cos 0.685; mean/zero 0.59–0.61) but its residual dynamics also not captured by VAR held-out.
- **Interpretation:** Frame-specific hidden residual is essentially unpredictable by linear extrapolation out-of-sample; do not spend on naive hidden lookahead. The only robust cheap signal is the static mean; replacing zero Pad (4 right frames) with 4 frames of recent channel mean/EMA is ~26–37% lower missing-tap MSE at near-zero cost. Keep true end-of-utterance zero padding. Optional per-layer scalar alpha blend fit on clean train audio.
- **Experiment:** graph edit per layer's conv pad (mean K=4/8 or EMA; blend with zero); eval U16/U20/U24 WER + long collapses + RTF; compare against zero-pad controls and baseline U24.

#### I05 — Halo-pyramid exact dependency-cone layer budgets
- **Exact cone:** layer L=24 depthwise conv radius r=4. Final-layer output at core index `Q−1` depends through convs up to layer-0 input index `Q−1+4·24 = Q+95`, so zero conv-edge contamination for all Q core frames needs `E_0 ≥ Q+96` input frames (A=96 frames = 7.68 s at 80 ms/frame). U24 (`E=40`, A=24) operates far inside this cone; it works because the right-edge corruption is mostly confined to the last ~4 frames per layer, which lie in the discarded lookahead region, and attention/conv mixing decays.
- **Feasible schedule:** if layer `l` computes `E_l` outputs and layer `l+1` consumes `E_{l+1}`, clean conv consumption needs `E_l ≥ E_{l+1}+4`. Halo-pyramid `E_l = Q + max(A_min, A0 − 4l)` satisfies this by construction and preserves `A_min` attention-right keys at deep layers. Average E at Q=16, A0=24:
  - `A_min=0`: mean E=19.5 (−51% frames vs 40), but deep layers see only 4 right keys (near-causal attention);
  - `A_min=8`: mean E=25.67 (−36%);
  - `A_min=12`: mean E=29.0 (−27.5%);
  - `A_min=16`: mean E=32.0 (−20%).
- **Risk/experiment:** accuracy unknown and likely sensitive on TV/Monsoon; variable per-layer T requires per-layer relative-pos slices and graph surgery. First test accuracy-only by masking tokens per layer in fixed E=40 graph; then true variable-E graph if promising. Coordinate with wave9_wavefront; old wave8 nonmonotone results suggest alternating/hybrid schedules should also be tested.

#### I06 — Reversible layer-0 lookahead cache via online-softmax delta
- **Math:** layer-0 attention input `x_norm_t = LN(pre_t + 0.5 FFN1(pre_t))` is frame-wise from `pre_t`; hence `Q_t,K_t,V_t` for lookahead frames are unchanged when those frames become core next chunk. Cache sufficient stats `(m,l,o)` per lookahead query/head over its key window. When new keys are added, update `m' = max(m, max_new s)`, `l' = l e^{m−m'} + Σ_new e^{s−m'}`, `o' = (l e^{m−m'} o + Σ_new e^{s−m'} v)/l'` (exact softmax with dropped old keys handled via stored per-key logits or by retaining window). Saves layer-0 QKV/attention computation for former lookahead core frames and lets pre_encode/layer-0 frame-wise projections run on audio arrival. Deeper layers cannot reuse exact states because their inputs change; Phase 3 stale mixed-age states failed.
- **Gain/risk:** pre_encode ~3.5% of chunk + part of layer 1/24; total ~1–4% chunk, no token-lag gain (algorithmic lag dominates). High engineering complexity for small gain unless coupled with I04/prefill pipeline.

#### I07 / I08 — Lookahead token pruning and KV compaction (analysis-only)
- Attention + rel-pos is ~8–11% of combo chunk (~18–25 ms); KV copy ~2–3%. Halving attention keys or compressing KV yields only a few ms/chunk unless it enables lower W/A or fewer collapses. Profile numbers bound ROI.
- I07: dynamic/static pruning of lookahead positions with negligible core-query attention mass (H2O-style) could cut FFN/conv tokens in deeper layers (10–25% compute), but conv right halo must be contiguous and ORT dynamic gather/slice overhead may erase gains; need attention mass maps first.
- I08: relative-pos summary tokens need effective offset `d̄ = Σ w_j (p−q_j)` because score uses `q·R[-(p−q)]`; single mean key underestimates log-sum-exp (Jensen gap ~0.5 var), so use 2–4 summaries or per-head correction. L=64 brittleness (idx258) shows naive trimming is unsafe; substantial speed unlikely.

#### I09–I15 (brief)
- **I09 Self-distilled lookahead adapter:** CUSIDE/FaT/KD prior art; A16/A12 could save 0.64–0.96 s first token if adapter corrects hidden/output states, but probe A says linear temporal extrapolation is near-useless out-of-sample; kill quickly unless paired A16/A24 adapter explains >50% residual on held-out clips.
- **I10 Blank-margin precursor/blank-bias:** onset features are strong (`p_blank` jumps 0.05→0.72 / 0.10→0.82, tokens drop to 2/1, frame_norm drops), but naive rules fire 18–38/91 good speech clips (final tails/pauses mimic); Z1 tail-cancel is strictly safer. Soft blank-bias can hallucinate on OOD frames.
- **I11 Adaptive boundary snapping:** training-free boundary choice at low-energy mel frames could place conv edge errors in silence; variable Q breaks fixed `lookahead_q=16` state slice, needs parameterized graph; no evidence boundary energy predicts chunk errors yet.
- **I12 Running normalization TTA:** secondary to DQL; existing causal Welford live mode and old negative Indic evidence; test only if I02 doesn't close TV gap.
- **I13 Speculative display/rollback:** already validated as display-only M8/U8; real commit rollback likely flickers (M8 exact commit match only 27.1%, U8 13.6%); not novel.
- **I14 Dual-phase ensemble:** 2× compute (~0.31–0.34 enc RTF), correlated failures, old shift-vote rejection; whole-file fallback costs <1.2% amortized, so ensemble is dominated.
- **I15 Q24/A24 throughput mode:** E/Q=2.0 (−20% frames), first-token wait 3.84 s and lag max 3.76 s; latency-worse, standard tradeoff, only for throughput Pareto.

---

## 5. Probe results (details)

### Probe A — Hidden-space lookahead extrapolation (`probe_hidden_extrap.py`, `probe_hidden_mean.py`, `probe_hidden_stats.py`)

**Data:** `convsub/acts.npz` real clip48: for each layer 0..23, `xin_k` (1,48,1024), `where_k` (1,1024,48) GLU/pre-conv input, `conv_out_k` (1,48,1024); plus `kvcache_all` T=80 pre_encode (80,1024) and whole_R0/orig outputs (80,1024). No ORT.

**Method:** Forecast future frames `t+h` from past `t,t−1,...`; block h=1..4 matches conv right taps. Baselines: zero-pad (predict 0), persistence, damped velocity (grid over rho, m=1/4), static channel mean (train mean), PCA(r=16/24)+ridge VAR(p=4) with first 65% frames train / later frames held-out, and in-sample oracle. Evaluate raw MSE (D-space), cosine, and horizon h=1,2,4,8,16.

**Aggregate block h=1..4 MSE / zero-pad MSE (24-layer mean; lower is better):**

| Representation | Persistence | Best damped linear | Static channel mean (held-out) | PCA-VAR(24) held-out | VAR held-out / static mean |
|---|---:|---:|---:|---:|---:|
| xin (layer input) | 1.199 | 1.199 | **0.731** [0.607, 0.799] | 0.820 | 0.989 |
| where / GLU conv input | 1.094 | 1.094 | **0.637** [0.498, 0.793] | 0.732 | 1.001 |
| conv_out | 1.154 | 1.154 | **0.709** [0.002, 0.936] | 0.810 | 1.101 |

**Findings:**
- Damped linear extrapolation degenerates to persistence (best rho=0; velocity overshoots); persistence is worse than zero-pad on average for all three activation kinds and especially bad at h=4..16 (e.g., whole_R0 output persistence/zero: h1 0.745, h4 1.534, h16 1.827).
- Out-of-sample PCA-VAR adds almost nothing over the static channel mean (0.99–1.10×); on clip80 pre_encode/final outputs it is often worse than persistence/static mean (e.g., whole_R0 h1 VAR24 held-out / persistence = 1.194; h4 VAR/mean = 1.089). In-sample oracle VAR fits to 0.05–0.14× zero, showing linear low-rank structure that does **not** generalize from ~30–40 frames.
- Adjacent-frame cosines are only ~0.42–0.78 in hidden layers (except layers 1,22,23 conv_out ~0.96–0.997); hidden states are not smooth trajectories, so trajectory extrapolation is the wrong model.
- **Actionable salvage:** static channel mean gives a consistent 26–37% missing-tap MSE reduction vs zero-padding at near-zero cost → test **I04 mean-padded conv halo**. For learned predictions, treat as CUSIDE/FaT-style trained components (I09), not training-free math.

### Probe B — Per-utterance vs pooled/static DQL calibration (`probe_dql_online.py`)

**Data:** `dql_static/perfile_stats.npz` — min/max of each of 223 DQL node inputs over 19 files: TV (43.37 s), 6 Monsoon, 6 Libri clean, 6 Libri other; node names from `calib_tv.json`.

**Scheme comparison (range each file would use, vs its own per-file static oracle):**

| Calibration scheme | Mean median width overhead (bits) | Nodes >1 bit wider | Nodes clipped (mean) | Max clip fraction any file | TV clip fraction | Extra noise proxy (range²−1 mean) |
|---|---:|---:|---:|---:|---:|---:|
| Per-file oracle static | 0.000 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 |
| Pooled all files (in-sample union) | 0.322 | 6.1% | 0.0% | 0.0% | 0.0% | 10.65 |
| Leave-one-out pooled | 0.322 | 6.1% | 8.2% | 29.1% | 29.1% | 10.65 |
| Leave-one-out q10–90 | 0.197 | 2.5% | 20.3% | 52.9% | 52.9% | 0.62 |
| Leave-one-out q25–75 | 0.105 | 0.6% | 38.5% | 72.6% | 73.0% | 0.32 |

- Node variability: median max/median range ratio 1.23×; **3.59% nodes >2×**, **0.45% >5×**. Top outlier `/layers.1/conv/activation/Mul_output_0_QuantizeLinear`: median range 0.844, max 41.4 (**49.0×**); next `/layers.1/feed_forward2/activation/Mul` 3.6×, `/pre_encode/conv/Mul_9` 2.8×, `/layers.21/conv/activation/Mul` 2.7×.
- **Interpretation:** pooled union has zero clipping only because it inflates step (bad resolution on outlier nodes); cross-file transfer clips large fractions of TV nodes (29% LOO pooled, 53% q10–90), matching the prior observation that mixed/TV static calibration transfers poorly to Monsoon. Per-utterance static ranges are the oracle; a causal running-envelope controller (I02) should approach them without cross-domain clipping. Caveats: ranges only (no histograms), noise proxy is range-width based, no WER.

### Probe C — Collapse alert timing & adaptive lookahead headroom (`probe_collapse_adaptive.py`)

**Data:** `stateful_harden/probe_long.json` (71 items with rows: 40 out-of-set long + 7 known + 16 short + 8 synthetic) + `probe_sample.json` (30) = 101 items; 2 collapses (`test-clean_long:1790`, `known:1455`), 91 good speech, 8 nonspeech. Plus `latency_sweep/libri90_results.json` U24/A20/A22 per-chunk tokens.

**Alert rules:**

| Rule | TP | FP speech /91 | FP nonspeech /8 | Alert chunks (1790, 1455) | Alert audio end s (1790, 1455) |
|---|---:|---:|---:|---|---|
| Z_K2 current | 2/2 | 0 | 0 | 6, 8 | 8.96, 11.52 |
| **Z1 provisional + tail cancel** | **2/2** | **0** | **0** | **5, 7** | **7.68, 10.24** |
| Z1 provisional + finish-rate belt | 2/2 | 0 | 0 | 5, 7 | 7.68, 10.24 |
| Onset rules (tok≤2, p_blank≥0.5–0.7, drop) | 2/2 | 18–38 | 2 | 4–5, 6–7 | 6.40–7.68, 8.96–10.24 |

- Zero-token speech chunks in good speech clips occur only as final tails (16/91 good clips have one; none followed by more speech); synthetic noise clips can have zero-token chunks followed by noise, but `cum_tokens ≥ 3` excludes them.
- Collapse onset stats (chunk before first zero): `1790` chunk 4 at 6.40 s: tokens 8→2, `p_blank` 0.049→0.718 (Δ0.669), margin +1.53, frame_norm 2.535→1.493, `cos_mean_vs_whole` 0.354 (prior max 0.936). `1455` chunk 6 at 8.96 s: tokens 7→1, `p_blank` 0.102→0.823 (Δ0.721), margin +5.04, frame_norm 2.344→1.766, cos 0.677 (prior max 0.945). Good clips have 42 low-token drop chunks (37 final tails, 5 non-final), which is why onset-only rules false-alarm.

**Adaptive lookahead headroom (Libri90, U24 vs A20/A22):**

| Comparison | Chunks piece-diff | Chunks ntok-diff | Chunks frame-diff | Chunk union diff | Utts any piece diff | Utts whole hyp diff |
|---|---:|---:|---:|---:|---:|---:|
| Q16_A20 vs U24 (536 chunks, 90 utts) | 50 (9.3%) | 45 (8.4%) | 177 (33.0%) | 179 (33.4%) | 25/90 | 18/90 |
| Q16_A22 vs U24 | 40 (7.5%) | 33 (6.2%) | 136 (25.4%) | 141 (26.3%) | 23/90 | 17/90 |

- 486/536 = **90.7%** of A20 chunks have identical token pieces to U24; RNN-T frame timing shifts in 177 chunks even when words are unchanged (matters for TDT alignment/lag, not transcript WER). `18/90` whole hypothesis differences matches the earlier latency-sweep report.
- Conclusion: there is real headroom for a selective A20→A24 policy if a trigger can identify the ~9.3% hard chunks with high precision/recall. Cheap prior-chunk metadata did not strongly separate them (diff chunks mean prior 3-chunk ntok 7.18 vs all chunks 7.09; first-chunk share 19.0% vs 16.8%); a post-A20 joiner-confidence trigger + predictor snapshot experiment is needed.

---

## 6. Recommendations / handoff

1. **Implement/probe I01 immediately** in temp `CollapseDetector`; it is low-risk and strictly earlier on existing traces. Validate on the full long pool before production.
2. **Run the I02 DQL controller ORT experiment** as the highest-value accuracy/robustness bet: patch 223 DQL nodes to `QuantizeLinear` with scale/zp inputs + stats outputs; test per-utterance running envelope on TV, Monsoon6, Libri90/180, long-27. This directly targets both TV gap (static-TV 3.66→2.44) and DQL-jitter collapse triggers without the Monsoon transfer penalty.
3. **Run the I03 paired A20/A24 trigger study** using existing temp runner: add per-chunk joiner stats + TDT predictor snapshot; collect paired chunk outputs on Libri90/180 + long-27; train/evaluate a tiny trigger (cost-sensitive) for retry rate `r` vs WER and p50/p95. Target `r≤10–15%` and preserve U24 transcripts/collapse robustness.
4. **Run the I04 mean-halo graph patch** (cheap edit) at A=16/20/24; even if U24 accuracy is unchanged, any reduction in boundary error/collapse rate or support for A=20/A=18 would be valuable. Combine with I02 (DQL range shift check).
5. **Hand I05 exact halo-pyramid schedules to wave9_wavefront**; avoid duplicating per-layer sweep; first simulate accuracy with masked fixed-E=40 graph, then true variable-E if promising.
6. **Deprioritize:** naive hidden-state extrapolation (probe negative), dual-phase ensembles, KV eviction/low-rank/int8 (small RTF payoff unless memory target), self-distilled adapters (only after cheap paired residual kill test), adaptive boundary snapping (complex graph, no evidence yet).

---

## 7. Reproduction

```powershell
cd 'C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave9_novel'
python probe_hidden_extrap.py       # -> probe_hidden_extrap.json
python probe_hidden_mean.py         # -> probe_hidden_mean_vs_var.json
python probe_hidden_stats.py        # -> probe_hidden_stats.out.txt
python probe_dql_online.py          # -> probe_dql_online.json
python probe_collapse_adaptive.py   # -> probe_collapse_adaptive.json
python validate_json.py             # validates deliverables + writes CSV
```
All scripts read only existing temp data (`convsub/acts.npz`, `kvcache_all/*.npy`, `dql_static/perfile_stats.npz`, `dql_static/calib_tv.json`, `stateful_harden/probe_long.json`, `stateful_harden/probe_sample.json`, `latency_sweep/libri90_results.json`) and write only inside `wave9_novel/`.

---

## 8. Caveats

- No heavy ORT run/WER evaluation was possible at probe time due ~0.81 GB free RAM; WER/latency numbers for proposed changes are targets from saved reports or hypotheses, not new measurements. All top ideas need temp ORT validation under `heavy_eval.lock`.
- Probe A uses one 48-frame clip for layer activations and one 80-frame clip for final/pre_encode arrays; held-out splits are within-clip. Results may vary across clips/layers, though the conclusion (persistence/linear extrapolation worse than static mean out-of-sample) is consistent across all 24 layers and both clips.
- Probe B uses per-file min/max only (no histograms/sample values); clipping penalties are range-excess proxies and noise proxy is range-width based. Static per-utterance DQL must be WER-tested.
- Probe C uses 2 collapse positives; tail-cancel zero-FP is exact on the 91 good speech + 8 nonspeech clips with rows, but needs full long-pool validation. Chunk-level token comparisons include tokenization/boundary shifts; whole-hypothesis diffs (18/90 for A20) are the accuracy-relevant number.
- Prior-art search was web-snippet based (You.com) and may miss very recent or non-indexed work; novelty scores are relative to what was found.

## 9. References (web prior art)

- Stateful Conformer with Cache-based Inference for Streaming ASR — https://arxiv.org/abs/2312.17279
- Lookahead When It Matters: Adaptive Non-causal Transformers for Streaming Neural Transducers (ANCAT) — https://arxiv.org/abs/2305.04159
- Selective Lookahead for Attention-Based Streaming ASR — https://arxiv.org/abs/2609.37611
- CUSIDE: Chunking, Simulating Future Context and Decoding for Streaming ASR — https://oa.ee.tsinghua.edu.cn/ouzhijian/pdf/cuside-intespeech2022-camera.pdf
- Learning from Back Chunks: Acquiring More Future Knowledge for Streaming ASR (FaT) — https://www.isca-archive.org/interspeech_2024/yang24m_interspeech.pdf
- Knowledge Distillation from Non-streaming to Streaming ASR Encoder using Auxiliary Non-streaming Layer — https://www.isca-archive.org/interspeech_2023/shim23_interspeech.pdf
- Future Lens: Anticipating Subsequent Tokens from a Single Hidden State — https://arxiv.org/abs/2311.04897
- Efficient Streaming Language Models with Attention Sinks (StreamingLLM) — https://arxiv.org/abs/2309.17453
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs — https://arxiv.org/abs/2306.14048
- Compress the Cache, Not the Speech Embedding: KV Compression for Efficient Speech LLMs — https://arxiv.org/abs/2607.06827
- MergeASR: Efficient ASR with Lightweight Cache-Based Token Merging — https://arxiv.org/pdf/2611.39333v1
- Test-Time Adaptation of Quantized ViTs via Single-Pass Quantizer-Aligned Recalibration (QuAR) — https://arxiv.org/pdf/2610.08358
- TTAQ: Towards Stable Post-training Quantization in Continuous Domain Adaptation — https://arxiv.org/html/2412.09899v1
- Dynamic Model-bank Test-time Adaptation for Automatic Speech Recognition — https://aclanthology.org/2025.emnlp-main.1107.pdf
- NVIDIA Nemotron streaming ASR: RNNT decoder stalls after sentence boundaries — https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b/discussions/5
- NeMo RNNT restart mixin — https://docs.nvidia.com/nemo/speech/nightly/_modules/nemo/collections/asr/parts/mixins/rnnt_restart_mixin.html
- Context-Aware Dynamic Chunking for Streaming Tibetan Speech Recognition — https://arxiv.org/pdf/2511.09085
- SCALE: Semantic chunking and label-delay engine for streaming speech-LLM — https://www.amazon.science/publications/scale-semantic-chunking-and-label-delay-engine-for-streaming-speech-llm
- Internal repo docs: `docs/COMBINED_STREAMING_REPORT.md`, `docs/COMBINED_STREAMING_SWEEP_REPORT.md`, `docs/KV_CACHE_SPEC.md`, `docs/CONVSUB_CACHE_REPORT.md`, `docs/LATENCY_SWEEP_REPORT.md`, `docs/STATEFUL_FIX_REPORT.md`, `docs/STATEFUL_HARDEN_REPORT.md`, `docs/GRAPH_OPTIMIZATION_REPORT.md`, `docs/PROVISIONAL_DISPLAY_REPORT.md`, `docs/SWARM_RESULTS.md`, `docs/ARCHITECTURE_GAP.md`, `docs/PHASE1_FALSIFICATION.md`, `docs/PHASE3_TAIL_RECOMPUTE.md`; wave8 layer schedule JSON/scripts in temp.
