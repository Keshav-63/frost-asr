> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Bottom line

- **No verified training-free ASR result exists for pruning this exact Parakeet 0.6B by enough to guarantee both lower RTF/RAM and ≤2.53% Libri90 WER.** The evidence is from LLM compression or ASR pruning that requires retraining.
- **Best risk-adjusted path:** post-training FFN-width pruning with closed-form reconstruction, then re-export INT8. It removes a large, mathematically clean fraction of compute and weights without adding inference layers.
- **No smaller open model is verified to improve the Pareto frontier.** Two native-streaming models are worth shadow evaluation—Moonshine v2 Small Streaming (123M) and NVIDIA FastConformer Hybrid Large Streaming (114M)—but neither has verified Libri90 parity.

---

## 1. Verified techniques, runtime facts, and closed paths

### Training-free structural compression: what the primary literature supports

| Method / source | Verified evidence | Status for this model |
|---|---|---|
| [SVD-LLM](https://arxiv.org/abs/2403.07378) (ICLR 2025) | Post-training SVD compression with truncation-aware data whitening and sequential low-rank parameter updates; evaluated on 7 LLMs/10 datasets. No gradient fine-tuning reported. | Supports activation-aware low-rank surgery; **no ASR/WER evidence**. |
| [ASVD](https://arxiv.org/abs/2312.05821) | Explicitly training-free activation-aware SVD; reports 10–30% LLM compression and up to 50% KV-cache reduction in LLM experiments. | Supports activation-aware factorization; **LLM-only evidence**. |
| [ShortGPT](https://arxiv.org/abs/2403.03853) | Training-free layer removal using Block Influence (BI); shows LLM layers are redundant and layer removal is orthogonal to quantization. | Supports layer-selection scoring; **aggressive depth cuts can degrade quality; no ASR evidence**. |
| [Pruning as Regularization](https://arxiv.org/abs/2511.08092) | One-shot magnitude pruning of Whisper-small without fine-tuning; late encoder layers 9–12 tolerated 50% pruning and improved test-other WER by 1.72 points absolute. | Sensitivity clue only; magnitude pruning is not a structured CPU speedup recipe. |
| [Accurate and Structured Pruning for ASR](https://arxiv.org/abs/2305.19549) | Structured Conformer pruning with L0 masks + layerwise knowledge distillation: 50% size and 28% inference-cost reduction. | **Reject as immediate path: requires training/distillation.** |

### Runtime / graph facts relevant to ORT 1.22.0

- [ORT v1.22.0 release notes](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0): CPU EP/MLAS added **MatMulNBits support described as “weights quantized to 8 bits.”** The note does **not** establish 4-bit-weight CPU kernel support in 1.22.0. Probe a one-layer MatMulNBits graph on the exact Windows x64 1.22.0 package before counting on any 4-bit gain.
- [ORT graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html): all levels are enabled by default. Verified CPU extended fusions include GEMM Activation, MatMul Add, Conv Activation, GELU, LayerNorm, Attention, and Skip LayerNorm; basic rewrites include Conv Add/Mul/BatchNorm and Relu Clip fusion. Therefore, do not claim “enable optimizations” as a gain—dump the optimized graph and check whether relevant fusions actually fire, especially under QDQ/dynamic shapes.
- [ORT quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html): S8S8 QDQ is the recommended CPU baseline. This model already uses INT8, so re-quantization after surgery is bookkeeping, not a new optimization.
- **Memory-mapped weights:** I found no verified ORT 1.22 CPU-EP mechanism promising steady-RSS reduction from mmap. Unless the runtime executes directly from file-backed initializers—unverified—mapping reduces page-cache/load behavior, not private weight memory. Measure private bytes before treating this as a memory lever.

### Closed or rejected as immediate paths

- **Cache quantization/compression:** ASVD’s 50% KV reduction is LLM-specific. Locally, FP16/INT8 cache already saved only **25.17 MB (~1% RSS)**; further cache compression is immaterial. Closed.
- **Adaptive depth / early exit:** [Wright et al.](https://arxiv.org/abs/2309.09546) show early-exit ASR needs trained exit branches; fine-tuned pretrained models have worse low-exit WER, and joint training from scratch works better. Not training-free; add no extra model only as an unproven heuristic, not a current proposal.
- **Encoder-frame rate reduction:** [FastConformer](https://arxiv.org/abs/2305.05084) uses 8× subsampling as a trained architectural choice. Post-hoc frame dropping/merging changes TDT alignment and has no verified training-free ASR evidence. Reject near-term.
- **Cross-layer weight sharing:** [ALBERT](https://arxiv.org/abs/1909.11942) is a training-time design. Independently trained Parakeet layers cannot be tied post hoc without changing their function; no compute saving and high accuracy risk. Reject.
- **Structured Conformer pruning via L0 + distillation:** technically effective but requires fine-tuning/distillation; reject as immediate.
- **FFN skip/freeze, naive TDT beam, text/ROVER:** already closed internally.

### Smaller native-streaming open models: published evidence

| Model | Params / footprint | Accuracy evidence | Latency/streaming evidence |
|---|---|---|---|
| **Moonshine v2 Small Streaming** ([paper](https://download.moonshine.ai/docs/moonshine_streaming_paper.pdf)) | 123M | LibriSpeech clean 2.49%, other 6.78%; **Open ASR average 7.84%** | Ergodic streaming encoder with sliding-window attention; TTFT 65.1 ms at 1 s audio. Decoder remains full-attention autoregressive. |
| Moonshine v2 Tiny / Medium | 34M / 245M | Tiny: clean 4.49, other 12.09, average 12.01. Medium: clean 2.08, other 5.00, average 6.65. | TTFT 13.5 ms / 129.8 ms at 1 s audio. |
| **NVIDIA FastConformer Hybrid Large Streaming** ([model card](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)) | 114M, CC-BY-4.0 | LibriSpeech **test-other only**, greedy: Transducer 5.4 / 5.7 / 6.4 / 7.0 at 1040 / 480 / 80 / 0 ms look-ahead. CTC: 6.2 / 6.7 / 7.8 / 8.4. | Cache-aware native streaming; worst-case latencies 1040/480/80/0 ms (average about half). |
| **sherpa-onnx streaming Zipformer English** ([model zoo](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)) | 2023 LibriSpeech checkpoint; INT8 artifact and peak memory reported by a [third-party PR](https://github.com/FayequeP/howl/pull/24) as 69.3 MiB / 155.3 MiB, RTF 0.099 | Primary WER not verified in this pass; PR’s “WER” is an internal partial-coverage metric, not LibriSpeech WER. | Native streaming; older 2023 checkpoint. Treat size/RTF as third-party and CPU-dependent. |

Do **not** compare Moonshine’s clean-LibriSpeech 2.49% or FastConformer’s test-other 5.7% directly with the base’s Libri90 2.53%.

---

## 2. Three concrete proposals, in priority order

**Geometry assumption for arithmetic:** standard 24-layer Parakeet/FastConformer 0.6B: `d=1024`, 8 heads (`d_h=128`), FFN width `m=4096`, two FFN halves per block. Verify tensor shapes from the ONNX graph before surgery.

Per layer: attention `4d² = 4.19M` params; FFN `2 halves × 2dm = 16.78M`; total `20.97M` linear params. Across 24 layers: `503.3M` linear params. FFNs are **80%** of encoder linear parameters.

| Edit | Net parameters removed | Encoder linear MAC/param share removed |
|---|---:|---:|
| 12.5% FFN width (`4096→3584`) | 50.3M | 10.0% |
| 25% FFN width (`4096→3072`) | 100.7M | 20.0% |
| 2 of 8 heads per layer | 25.2M | 5.0% |
| 4 layers replaced by rank-256 linear surrogates | 81.8M | 16.3% |

### Proposal 1 — FFN-width pruning with closed-form output reconstruction

**Mechanism and graph math.** For one FFN half, let `A = φ(LN(X)W1ᵀ+b1)` and `Y = AW2ᵀ+b2`. Choose kept intermediate channels `K` (`|K|=m′`), restrict `W1` rows and `b1`, then solve:

`W2′ = ((A_Kᵀ A_K + λI)⁻¹ A_Kᵀ (Y − 1b2ᵀ))ᵀ`

This is the optimal linear reconstruction from the kept channels on calibration activations. Drop the corresponding columns of `W2`; fold any residual/FFN scaling into `W2′`. No gradients, no new runtime ops, only smaller existing MatMuls. Use activation-energy or greedy residual reduction to choose `K`; reuse the same calibration set for static INT8 re-export.

**Expected gain:** At 25% FFN width, **−100.7M params ≈ −101 MB INT8 weights** and **−20% encoder linear MACs**. If 50–80% of that MAC cut reaches wall-clock, end-to-end RTF falls roughly **10–16%** (0.176 → ~0.148–0.158). Start at 12.5% (−50 MB, −10% encoder linear MACs) before attempting 25%. These are graph-derived planning ranges, not measured results.

**Accuracy risk:** **Medium-high** for 25%; lower but still real at 12.5%. No direct ASR WER evidence for this recipe.

**Cheapest validation:** Capture FFN inputs/targets over 10–30 minutes of held-out in-domain audio; solve per-layer ridge systems on covariances (`m′×m′`, CPU-feasible); evaluate 200–500 Libri90 utterances at 12.5% then 25%. Stop if WER exceeds `2.53% + tolerance` or paired bootstrap CI shows a clear regression.

### Proposal 2 — Attention-head removal with closed-form `W_o` refit, plus optional break-even SVD

**Mechanism and graph math.** For each layer, `Y = ZW_oᵀ+b_o` with head outputs `Z=[z₁…z_H]`. Keep heads `K`; solve:

`W_o,K′ = ((Z_Kᵀ Z_K + λI)⁻¹ Z_Kᵀ Y_centered)ᵀ`

and refit the bias from the residual mean. Remove outgoing Q/K/V rows for dropped heads and incoming `W_o` columns. If `Q/K/V` are fused, slice output channels of the fused projection. This removes dimensions without adding kernels.

For low-rank alternatives, `W ≈ U_rΣ_rV_rᵀ` costs `r(m+n)` parameters versus `mn`; break-even rank is `r* = mn/(m+n)`:
- Square `1024×1024`: `r* = 512`
- FFN `1024×4096`: `r* ≈ 819`

Only factor at `r ≤ 0.75·r*`, using ASVD-style activation whitening; fold diagonal factors into adjacent linears/LayerNorm affine parameters where the graph permits. Factors separated by an activation cannot be folded into one MatMul, and two smaller MatMuls may be slower on a 2-core CPU because of extra kernel/memory traffic. Profile before adopting.

**Expected gain:** Two heads per layer removes **25.2M params ≈ 25 MB INT8** and **5.0% encoder linear MACs**; expected RTF gain only ~2–4%. Adding conservative SVD on top could raise the total to ~50 MB/10% encoder linear MACs, but with extra-MatMul latency risk. ORT graph fusions may add 0–5%, only if the optimized graph currently leaves patterns unfused.

**Accuracy risk:** **Medium** at 2/8 heads; higher beyond that or with aggressive rank cuts.

**Cheapest validation:** Tabulate per-head reconstruction error on calibration frames; drop 1–4 heads/layer, solve the 256×256 ridge systems, evaluate WER. Separately dump the ORT optimized graph for fusion counts. Before any SVD work, probe the 1-layer 4-bit MatMulNBits CPU path on ORT 1.22.0; if it fails or is slower than existing INT8, close it.

### Proposal 3 — Depth compression with a fitted linear surrogate for removed blocks

**Mechanism and graph math.** For a removed block, write its residual branch as `F_l(X)`. Replace the nonlinear block with a linear residual map `X + XRᵀ` (plus optional bias), fitting:

`R = ((XᵀX + λI)⁻¹ Xᵀ F_l(X))ᵀ`

For `d=1024`, full-rank `R` is only 1.05M params versus 20.97M linear params for a block; a rank-256 surrogate is ~0.525M params and compute. It adds one MatMul but removes ~97% of that block’s linear compute. Use ShortGPT’s BI score (`1 − cos(h_l,h_{l+1})`) to rank candidate layers; direct skip (`R=0`) is the first baseline.

**Expected gain:** Removing four layers and adding four rank-256 surrogates removes **~81.8M params ≈ 82 MB INT8** and **16.3% encoder linear MACs**; if 50–80% reaches wall-clock, RTF falls ~8–13% (0.176 → ~0.153–0.162). One layer at a time is the only sensible trial.

**Accuracy risk:** **High.** Replacing nonlinear attention/convolution blocks with linear maps is a research experiment with no ASR evidence. Expect failure before 4 layers.

**Cheapest validation:** Fit a rank-256 surrogate for one low-BI layer, rewrite just that block, and evaluate WER on 200 utterances. If one layer fails the WER gate, close depth compression immediately. No fine-tuning.

---

## 3. Can any open-source model realistically replace the base?

**Not on verified evidence.** No model found has both ≤0.6B parameters and a verified Libri90 WER near 2.53%.

Shadow-evaluation order, purely to test the Pareto frontier:

1. **Moonshine v2 Small Streaming (123M):** the only smaller model with a published clean-LibriSpeech WER in the same range (2.49%), but 7.84% average on Open ASR and a full-attention autoregressive decoder. Worth one local WER/lag run; likely fails outside clean read speech.
2. **NVIDIA FastConformer Hybrid Large Streaming (114M, 480 ms):** native cache-aware streaming, CC-BY-4.0, much lower weight footprint. Test-other 5.7% at 480 ms look-ahead suggests likely WER regression; ONNX/runtime support is not verified.
3. **sherpa-onnx Zipformer English (2023):** only as a low-memory fallback after measuring its actual Libri90 WER and local RTF. Published evidence found here is insufficient to recommend it as a base replacement.

If the invisible constraint is strict accuracy parity, **structural surgery on Parakeet is the better bet than swapping to any smaller model found**.

---

## 4. Local measurements required and unresolved gaps

### Measure locally

- **WER:** exact Libri90 manifest, identical text normalization/tokenizer/decoding, absolute delta and paired bootstrap CI; separate clean, noisy, silence-heavy, and domain-word subsets.
- **Lag:** algorithmic look-ahead/chunk + scheduling + decode time; p50/p95/p99 partial-emission and end-of-audio-to-final latency under target load. Do not use TTFT as end-to-end streaming lag.
- **RTF:** warm streaming RTF at 1/2/4 threads with affinity and steady clocks; report p50/p95 and encoder/decoder split.
- **RAM:** peak RSS/private working set, post-load steady RSS, per-stream cache growth over 100+ utterances, arena high-water; distinguish file-backed from private pages.
- **Artifact size:** actual INT8 bytes, initializer bytes, cache bytes, temporary arena.
- **Graph behavior:** optimized-graph dump and per-op profile; confirm which fusions fire after QDQ and whether MatMulNBits is accepted on CPU in ORT 1.22.0.

### Unresolved gaps

- No measured WER or wall-clock result for closed-form FFN/head/layer surgery on this model; all expected gains are parameter/MAC arithmetic.
- ORT 1.22.0’s verified MatMulNBits note is for 8-bit weights; 4-bit CPU availability/performance is unresolved.
- Steady-RSS benefit of memory-mapped weights under ORT 1.22 is unverified.
- FastConformer 114M test-clean WER, checkpoint/ONNX sizes, and ONNX runtime support were not verified.
- Zipformer’s primary-current WER/size numbers and Moonshine v2’s full streaming RTF (not just TTFT) remain unverified.
- Calibration-set sensitivity: reconstruction fitted on clean LibriSpeech may overfit; test across held-out clean, noisy, and silence-heavy audio before accepting any edit.
