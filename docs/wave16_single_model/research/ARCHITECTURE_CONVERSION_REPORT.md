# Architecture / Graph-Level Conversion of Offline Conformer-TDT to Streaming

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Track:** Wave 16 single-model research, deep-research track 4 of 5  
**Date:** 2026-12-25  
**Scope:** Research synthesis and architecture-conversion design only. No ORT runs, model downloads, repository changes, or new experiments were performed for this report.

---

## 0. Executive verdict

1. **No training-free, graph-only conversion of frozen Parakeet-TDT-0.6B-v2 is evidenced to reach Libri90 WER <= 4% at R <= 7 encoder frames (<= 560 ms at 80 ms/frame), and none can preserve exact offline behavior in general.**
2. **Exact cache-aware streaming is exact because the model is trained to be R-bounded**, not because caching transforms a full-context model. NeMo's cache-aware models are trained with limited right context, causal convolutions, and caches so that offline and streaming outputs match by construction.
3. **Mask-only conversion fails for structural reasons:** softmax renormalization, removal of future value terms, compounding across 24 layers, non-causal convolution/sub-sampling paths, and TDT alignment/duration sensitivity.
4. **Published low-latency wins all train something:** encoder weights, adapters, memory tokens, future simulators, or learned masks. The three plans below are therefore ordered by *training scope*, not by an assumption of zero training.
5. **If "frozen" means literally no new parameters and no weight updates, the target is not reachable on current evidence.** Every credible path adds trained parameters or updates existing weights, then folds everything into one inference graph.

### 0.1 Notation and assumptions

- **Encoder frame:** 80 ms (8x subsampling of 10 ms features, consistent with FastConformer-style 8x downsampling).
- **R:** maximum real right-context/lookahead frames available to a query.
- **S / N_c:** chunk shift or non-overlapping chunk size in encoder frames.
- **N_r:** right-context frames in a block-processing scheme.
- **L:** cached left-context length in encoder frames.
- **m:** number of virtual future tokens per layer.
- **B:** algorithmic buffering horizon in encoder frames.
- **Algorithmic lag:** `B x 80 ms` for encoder buffering.
- **Wall-clock lag estimate (encoder only):** `B x 80 ms + RTF x (B x 80 ms)`, ignoring small decoder/joiner overhead. If the 0.30-0.56 s target includes i3 execution time, leave 60-100 ms of headroom.
- **Targets:** steady lag 0.30-0.56 s, Libri90 WER <= 4%, single model at inference, i3 CPU RTF <= 0.20, RSS <= 8 GB.
- **Current baseline reported by the track:** cache-aware U24, WER 2.53%, lag 2.585 s, RTF 0.176. At 80 ms/frame, 2.585 s is about 32.3 frame-equivalents.
- **No ORT was run for this report.** All RTF figures are projections anchored to the U24 baseline and must be verified on i3 ONNX Runtime.

### 0.2 Term disambiguation

| Term | Meaning in this report |
|---|---|
| **Virtual-Mean-KV** | The closed training-free baseline that inserts mean-pooled synthetic future K/V into attention. It does not have a learned causal sidecar and is not revived here. |
| **Plan 1 / VFK** | Virtual Future K/V: a learned causal sidecar that predicts `m` virtual future K/V tokens per layer from current-chunk statistics and a shared recurrent state, with the 0.6B backbone frozen. |
| **Plan 1 / oracle-VFK** | A diagnostic upper-bound graph identical to Plan 1's chunked graph, but with virtual K/V built from the offline teacher's **true future K/V** using attention-weighted/learned pooling, not mean pooling and not a trained sidecar. It is not deployable; it tests whether `m` virtual slots can carry enough future information. |
| **Plan 2 / cyclic depth reuse** | A deterministic Spiralformer-style schedule: compute `p` of 24 layers per block in a rotating order for blocks of geometry `(N_c, N_r)`, emit from the last computed layer, and add cached partial outputs from the previous block so skipped depth is complemented over shifts. It uses no data-dependent early-exit branch and no depth-scheduled future. |
| **Halo pyramid** | Closed experiment that attempts to resolve or propagate the non-causal convolution halo hierarchically. Plan 2 does not pyramid future frames; Plan 3 removes the halo by training causal convolutions. |
| **Layer wavefront** | Closed experiment that schedules different amounts of future access by depth. Plan 2 uses one fixed right context `N_r` for all layers and a non-additive block latency `N_c + N_r`; Plan 3 uses one shared global chunk boundary. Neither revives depth-scheduled future. |
| **FFN skip/freeze** | Closed experiment that skips or freezes feed-forward blocks. Plan 2 skips whole Conformer layers cyclically, trains their early outputs, and complements them across blocks; it is not an FFN-only optimization. |

---

## 1. Literature map with primary citations and training requirement

| Direction | Primary evidence | Training required? | What it establishes for this track |
|---|---|---|---|
| **Exact cache-aware chunk attention** | [NeMo cache-aware streaming docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html); [Stateful Conformer (2023)](https://arxiv.org/abs/2312.17279) | **Yes.** Train with limited right context, causal convolutions, caches | Streaming and offline outputs are identical only for models trained with the same limited context. Chunk-aware look-ahead avoids additive latency by giving all layers one shared chunk boundary. |
| **State/memory tokens** | [Emformer (2020)](https://arxiv.org/abs/2010.10759); [SCAMA (2020)](https://arxiv.org/abs/2006.01712) | **Yes** | Emformer distills long history into a learned memory bank, caches left-context K/V, and parallelizes block training. At 80 ms average latency: WER 3.01/7.09 (clean/other); at 960 ms: 2.50/5.62. SCAMA jointly trains chunk-aware attention and a latency-control predictor. |
| **Future imputation** | [CUSIDE (2022)](https://arxiv.org/abs/2203.16758); [CUSIDE-T (2024)](https://arxiv.org/abs/2407.10255) | **Yes, jointly as published.** Frozen-backbone sidecar adaptation is open | A uni-directional GRU plus FF simulation predictor recursively generates future log-Mel frames from the current chunk's simulation hidden state; trained with a self-supervised loss jointly with ASR. CUSIDE-T extends this to RNN-T with SimuNet, L1 simulation loss, streaming + non-streaming multi-objective loss, chunk jittering, and right-context randomization. |
| **Adaptive lookahead / latency-controlled layers** | [ANCAT (2023)](https://arxiv.org/abs/2305.04159) | **Yes** | Learns fractional per-layer/per-head attention masks ("schedulers") during training, computes algorithmic latency through a dependency recurrence, and regularizes it. At inference masks harden into stepwise, chunk-like schedules. |
| **Circular layer skipping + early exit** | [Spiralformer (2025)](https://arxiv.org/abs/2510.00982); [early-exit ASR (2023)](https://arxiv.org/abs/2309.09546) | **Yes, fine-tuning** | Skips layers cyclically per block, uses cached partial outputs from previous blocks, emits from the last computed layer. Max theoretical latency is `N_c + N_r`. Reports 21.6% lower average token emission delay on LibriSpeech and 7.0% on CSJ at similar compute/WER in the abstract. |
| **Blockwise/lookback attention + relative position** | [Transformer-XL](https://arxiv.org/abs/1901.02860); [Longformer](https://arxiv.org/abs/2004.05150); [Compressive Transformer](https://arxiv.org/abs/1911.05507); [non-causal-conv streaming transducer](https://arxiv.org/abs/2110.05241) | **Yes / from scratch** | Segment recurrence, relative positions, sliding-window + global tokens, compressed old memory, and non-causal conv applied to center + look-ahead. These are architecture/training changes, not drop-in ONNX edits. |
| **Causalizing bidirectional encoders** | [CarelessWhisper (2025)](https://arxiv.org/abs/2508.12301); [WhisperKit (2025)](https://arxiv.org/abs/2507.10860) | **Yes. LoRA / self-distillation** | CarelessWhisper modifies encoder/decoder with causal masking and LoRA fine-tuning on weakly aligned data. WhisperKit found a lower-triangular causal mask "too strict" and accuracy-dropping; block-diagonal d750 self-distillation gave 218 ms encoder latency with +0.32 WER on LibriSpeech-clean, d500 gave +1.46, and d250 gave +23.65. Short blocks remain hard even with training. |
| **Attention-sink / global-memory tokens** | [StreamingLLM (2023)](https://arxiv.org/abs/2309.17453) | **No, but proven only on decoder LLMs** | Keeping initial-token K/V plus a rolling window stabilizes long decoder streams without fine-tuning. No primary ASR-Conformer evidence shows it repairs missing future context; it also adds no future information. |
| **Subsampling / frame skipping** | [FastConformer (2023)](https://arxiv.org/abs/2305.05084) | **Yes** | 8x depthwise-conv subsampling halves sequence length relative to 4x and reduces encoder compute substantially. Changing the frozen Parakeet rate again changes frame timing and TDT duration/alignment modeling. |
| **Mask interpolation** | [ANCAT](https://arxiv.org/abs/2305.04159), [WhisperKit](https://arxiv.org/abs/2507.10860) | **Yes, training-time** | ANCAT uses fractional masks during training and hard schedules at inference. Inference-time interpolation still assigns nonzero weight to future keys unless the future mask is exactly zero beyond R, which is just a static mask. No primary ASR result shows frozen inference-time mask interpolation recovering low-latency WER. |
| **"Cuasion" / "Streamformer"** | No primary ASR paper found under either exact name. [StreamFormer](https://arxiv.org/abs/2504.20041) is a streaming video backbone. | n/a | Do not ground a plan in these names. Relevant indexed work is CUSIDE/CUSIDE-T, SCAMA, Emformer, and Spiralformer. |

### 1.1 What specifically breaks when only masks change

1. **Softmax denominator shift.** For a query at frame `t`, offline attention assigns positive mass to every future key `j > t`. Masking those keys and renormalizing over the remaining keys changes the relative weights and scale of past values.
2. **Future value terms disappear.** The offline output contains a sum over `j > t` of attention weight times value vector. Unless those terms are zero or compensated, the layer output changes before any later layer sees it.
3. **Depth compounds the error.** Layer `l` loses future-dependent keys and values; layer `l+1` was trained on layer-`l` outputs that already contain that future context. After 24 layers, the mismatch is not a small boundary effect.
4. **Non-causal convolutions are untouched.** Attention masks do not make depthwise or downsampling convolutions causal. A non-causal kernel of size 9 has 4 future taps per layer; 24 layers give a **96-frame future halo** before attention is considered. That alone exceeds the R <= 7 budget.
5. **Min-phase filter conversion is not equivalent.** Minimum-phase causal replacement matches magnitude response but not phase/group delay or the nonlinear activation statistics seen during training. The track's min-phase causal DWConv failure (97-98% WER) is consistent with this mechanism. Linear-phase causal conversion instead delays each layer by the kernel half-width, producing additive latency across depth.
6. **Relative/positional and window statistics shift.** Deep-layer receptive fields are much larger than one truncated chunk; truncated inference is out of distribution unless trained or adapted.
7. **TDT alignment is sensitive.** Encoder boundary perturbations change which frame emits a token and its duration prediction. Stateful Conformer explicitly used FastEmit because delayed RNNT emissions are otherwise a serious streaming failure mode.

### 1.2 Training-free ledger

What can be used without retraining:

- **Cache-aware inference on an already cache-aware graph (U24).** Caching avoids recomputation but does not reduce the future dependency of the full-context weights.
- **Buffered or sliding-prefix recomputation with the frozen model.** This preserves accuracy only with substantial latency and/or recomputation. Stateful Conformer measured buffered full-context RNNT at 11.3% test-other at 2000 ms vs 5.0% offline, even before counting repeated audio context.
- **StreamingLLM-style sink caches.** Training-free in decoder LLMs; untested and theoretically insufficient for a bidirectional ASR encoder's missing future.

There is no evidenced training-free graph transformation that narrows R from full context to <= 7 frames while preserving WER.

---

## 2. Published exact-negative controls

These numbers are from primary sources and are not direct Parakeet results; they show how much degradation survives *after* training, which is a lower bound on the difficulty facing any frozen conversion.

| Control | Result | Implication |
|---|---|---|
| NeMo cache-aware doc | Exact offline = streaming output only for models trained with causal convs and limited right context. Regular per-layer look-ahead accumulates: 17 layers x 2 frames x 40 ms = 1360 ms. | Exactness is a training/architecture property, not a cache trick. |
| [Stateful Conformer](https://arxiv.org/abs/2312.17279), LibriSpeech test-other, FastConformer-RNNT | Offline full-context 5.0%; buffered full-context 11.3% at 2000 ms; cache-aware zero-lookahead 9.5% at 0 ms; hybrid chunk-aware 9.5% at 0 ms, 9.0% at 40 ms, 7.8% at 240 ms, 7.5% at 520 ms, 7.3% at 680 ms, 6.3% at 1360 ms. | Even trained streaming models show a substantial gap at sub-second latency. FastEmit was described as crucial. |
| [WhisperKit](https://arxiv.org/abs/2507.10860), Whisper Large v3 Turbo encoder | Causal lower-triangular mask too strict. After self-distillation: d750 (15 s blocks) 218 ms encoder latency, LibriSpeech-clean 2.25 vs 1.93 original (+0.32), Earnings22 12.85 vs 11.55 (+1.30). d500: 125 ms, +1.46 clean. d250: 50 ms, 3.39 clean (+1.46) and 25.58 (+23.65) on a hard subset. | Trained block masks can work at long blocks; very short blocks can collapse even with training. |
| [CarelessWhisper](https://arxiv.org/abs/2508.12301) | Applies causal masks then fine-tunes encoder and decoder with LoRA on weakly aligned data. At 300 ms chunks reports 0.110 s average latency for beam size 5, but still far from offline WER. | Causal masking is paired with training; mask-only streaming is not the method. |
| [Emformer](https://arxiv.org/abs/2010.10759), LibriSpeech clean/other | 80 ms average latency: 3.01/7.09; 960 ms: 2.50/5.62. | Learned memory state can support low-latency streaming, but only after end-to-end training. |
| [Spiralformer](https://arxiv.org/abs/2510.00982) | 21.6% reduction in averaged token emission delay on LibriSpeech, 7.0% on CSJ; CSJ table shows higher CER when p=4 than full-depth baselines, with RTF tradeoffs. | Cyclic depth reuse helps compute/latency when trained; it does not add future acoustic evidence. |

---

## 3. FLOP, cache, and latency model

### 3.1 Approximate encoder FLOPs

For a Conformer layer with hidden size `D = 1024` and attention key length `K`, the dominant per-token FLOPs are approximately:

- Q/K/V/O projections: `4 D^2` MACs = `8 D^2` FLOPs.
- FFN (two linear layers with 4x expansion): `8 D^2` MACs = `16 D^2` FLOPs.
- Attention scores and weighted values: `2 x 2 K D = 4 K D` FLOPs.
- Total major terms: `F_layer(K) ≈ 24 D^2 + 4 K D`.

At `D = 1024`:

- `24 D^2 ≈ 25.17 MFLOPs` per token per layer.
- For `K = 70`: `4 K D ≈ 0.287 MFLOPs`, about **1.1%** of layer FLOPs.
- For `K = 512`: `4 K D ≈ 2.10 MFLOPs`, about **7.7%** of layer FLOPs.
- For 24 layers: roughly `0.61-0.65 GFLOP` per encoder frame, or `7.6-8.2 GFLOP/s` of audio at 12.5 frames/s. This ignores convs, elementwise ops, and the TDT predictor/joiner, so treat it as an encoder linear/attention approximation.

**Key consequence:** at short key lengths, FFN/projection token work dominates attention. Schemes that run extra *tokens* through all 24 layers (e.g., frame-level future simulation) pay much more than schemes that add only attention K/V slots (Plan 1) or change which layers are evaluated per frame (Plan 2).

### 3.2 Cache sizes (INT8 weights, INT8 K/V unless noted)

- **Weights:** 0.6B INT8 ≈ 0.6 GB; FP32 ≈ 2.4 GB.
- **Plan 1, L = 64:** `24 layers x 2 (K,V) x 64 x 1024 x 1 byte ≈ 3.1 MB` plus conv ring buffers and sidecar state. FP16 would be ≈ 6.3 MB.
- **Plan 2, L = 32, N_c + N_r = 5-6:** K/V ≈ 1.5-1.6 MB; cached layer outputs for one block ≈ `24 x 6 x 1024 x 2 bytes ≈ 0.3 MB` FP16; conv buffers < 0.5 MB.
- **Plan 3, L = 64, S = 7:** `24 x 2 x 71 x 1024 x 1 byte ≈ 3.5 MB` INT8 K/V plus conv buffers.

All cache footprints are negligible relative to 8 GB; activations and runtime workspace dominate memory.

### 3.3 Latency and compute comparison

The U24 baseline is 2.585 s lag and RTF 0.176. Plan projections below are relative encoder-work estimates; TDT decoder/joiner cost is treated as approximately constant across plans.

| Plan | Geometry | Algorithmic lag | Effective context | Layer/token work relative to one full 24-layer pass/frame | K length (approx.) | Projected RTF | Gate |
|---|---|---|---|---|---|---|---|
| **Baseline U24** | current cache-aware U24 | 2.585 s | current | 1.0x | depends on U24 cache | 0.176 | current |
| **Plan 1 VFK** | S = 4, m = 2, R_v = 3, L = 64 | 4 frames = **320 ms** | 4 real + 3 virtual = 7 frames; **0 real lookahead** | 1.0x real tokens; +2 K/V slots/layer; sidecar < 2% | 64 + 4 + 2 = 70 | **0.16-0.19** | Oracle then sidecar |
| **Plan 2a cyclic** | N_c = 2, N_r = 3, p = 6 | 5 frames = **400 ms** | 5-frame block | `p(N_c+N_r)/(24 N_c) = 15/24 = 0.625x` | 32 + 5 = 37 | **0.11-0.15** | Full-depth pilot first |
| **Plan 2b cyclic** | N_c = 2, N_r = 4, p = 8 | 6 frames = **480 ms** | 6-frame block | `8*6/(24*2) = 1.0x` | 32 + 6 = 38 | **0.16-0.19** | Full-depth pilot first |
| **Plan 2 full-depth pilot** | N_c = 2, N_r = 3, p = 24 | 5 frames = **400 ms** | 5-frame block | `24*5/(24*2) = 2.5x` | 37 | ≈ 0.40+ projected | Diagnostic only; not deployable |
| **Plan 3** | S = 7, L = 64, shared boundary | 7 frames = **560 ms** | within-chunk up to 6 frames | 1.0x | 64 + 7 = 71 | **0.16-0.19** | Full re-distillation |

**Wall-clock check:** at RTF 0.18, a 4-frame chunk (320 ms) adds about 58 ms execution; a 5-frame chunk (400 ms) adds about 72 ms; a 7-frame chunk (560 ms) adds about 101 ms. If the 0.30-0.56 s target includes i3 execution, S = 7 with 560 ms algorithmic buffering would land near 0.66 s and should not be used. Prefer S = 4-5 or Plan 1/2 geometry with wall lag under 0.56 s.

---

## 4. Plan 1 — Virtual Future K/V (VFK): frozen 0.6B backbone, trained sidecar

**Training scope:** sidecar only; all Parakeet-TDT weights frozen.  
**Risk:** highest WER uncertainty; oracle-first falsification is mandatory.  
**Precondition:** the running backbone must already have causal depthwise convolutions (the U24 cache-aware graph). If only a non-causal-conv Parakeet graph is available, the oracle will fail because of the 96-frame conv halo, and Plan 3's causal-conv training is a prerequisite.

### 4.1 Mechanism and graph-level details

- **Chunking:** process `S = 4` real encoder frames per chunk (320 ms). Past real K/V and conv/state buffers are append-only caches; no past audio is re-encoded.
- **Attention slots per layer:** for every layer `l`, current-chunk queries read:
  1. cached real past K/V, `L = 64` frames;
  2. current-chunk K/V, `S = 4` frames;
  3. `m = 2` **virtual future K/V tokens** representing the next `R_v = 3` frames (240 ms).
- **No extra depth evaluation:** virtual tokens are keys/values only, never queries. They do not pass through 24 layers, so they add zero FFN tokens and only two K/V slots per layer.
- **Sidecar:** a shared causal module with:
  - a recurrent state across chunks, initialized only from past chunks;
  - chunk statistics from current layer/current chunk outputs (for example mean, last, and attention-pooled features);
  - low-rank per-layer heads (rank ~16) producing `m = 2` K and V vectors in each layer's K/V space.
  Estimated size: a few million parameters (≈ 2-5 MFLOPs per chunk, < 2% of encoder FLOPs with low-rank heads).
- **Objective:** freeze the 0.6B model. Train only the sidecar with:
  - TDT loss on emitted chunks;
  - per-layer attention-output or attention-distribution matching against the offline Parakeet teacher;
  - optionally low-rank regularization on the virtual K/V deltas.
- **Single model at inference:** sidecar weights are folded into the same ONNX graph. Caches and sidecar state are explicit graph inputs/outputs. No offline teacher is present at runtime.
- **Why this is not CORP or PC-softmax:** there is no independent per-layer output residual correction and no softmax-logit background subtraction. The sidecar has one shared causal state and changes the attention key set by supplying content-bearing future K/V tokens.
- **Why this is not virtual-Mean-KV:** virtual-Mean-KV is training-free mean pooling with no learned state. VFK uses attention-weighted per-layer tokens predicted by a learned causal sidecar. The oracle-VFK diagnostic uses true future K/V, not mean-pooled synthetic K/V, to measure the ceiling of the token bottleneck.

### 4.2 Oracle-VFK diagnostic (Stage 1)

Before training, build the same chunk-4 graph and replace the sidecar's virtual K/V with an oracle:

1. Run the offline teacher on each utterance to obtain true K/V for the next `R_v = 3` frames at every layer.
2. Pool those true future K/V into `m = 2` tokens per layer using attention-weighted/learned pooling, not plain mean.
3. Insert those oracle virtual K/V into the chunk-4 graph and evaluate WER on 20 LibriSpeech dev utterances.

**Interpretation:** oracle-VFK is an upper bound on any learnable sidecar that produces the same `m = 2` K/V summary slots. If the oracle cannot get near target, no learned sidecar can exceed it; kill Plan 1. If the oracle passes, train the sidecar and require it to recover a meaningful fraction of the oracle gap.

### 4.3 Staged experiments and gates

| Stage | Work | Gate |
|---|---|---|
| **S0 — Offline audit** | Measure per-layer/head future-attention mass, conv-halo sensitivity, and TDT emission delay on dev data. Verify U24 backbone is causal-conv. | If conv halo is non-causal and large, stop Plan 1 or pair with Plan 3. |
| **S1 — Oracle-VFK** | 20 dev utterances; true next-3-frame K/V pooled to m = 2 per layer, attention-weighted. Compare offline vs oracle chunk-4 vs no-future chunk-4. | Go only if oracle WER <= 4.0% and <= 1.5 points above offline; otherwise kill. |
| **S2 — Sidecar pilot** | Train sidecar only on 50-100 h; frozen backbone; eval 1 h dev. | Require >= 50% recovery of the oracle-vs-no-future WER gap and WER <= 6%. |
| **S3 — Scale/tune** | Train on full available data; tune m (2-4), L (32-64), pooling, low-rank rank; check overfitting to teacher. | WER <= 4.0% on Libri90 dev/test; no utterance-level regression cliff. |
| **S4 — Export/ONNX** | Fold sidecar; static graph with cache I/O; INT8 QAT/PTQ; verify no access to future audio beyond 0 real frames. | RTF <= 0.20, RSS <= 8 GB, steady lag <= 0.56 s including compute, single graph. |

### 4.4 Expected outcome

- **Compute:** very favorable; only K/V length grows by 2 tokens and sidecar overhead is small.
- **Latency:** 320 ms algorithmic; ~0.38 s wall at RTF 0.18, leaving margin.
- **Accuracy:** unknown until oracle-VFK. The main risks are that 2 tokens per layer cannot summarize 3 future frames, or that frozen attention is too sensitive to synthetic K/V statistics.

---

## 5. Plan 2 — Cyclic depth reuse with cached complements (static branchy schedule collapsed to one graph)

**Training scope:** fine-tune the encoder (LoRA/adapters initially, then selected full layers) with TDT distillation.  
**Risk:** medium-high WER risk; compute-focused.  
**Core idea:** decouple algorithmic latency from compute by evaluating fewer layers per block, while rotating which layers are evaluated and reusing cached depth outputs across blocks.

### 5.1 Mechanism and graph-level details

- **Block geometry:** `N_c = 2` frames chunk shift, `N_r = 3-4` frames right context, so maximum algorithmic latency is `N_c + N_r = 5-6` frames = **400-480 ms**. There is no future access beyond `N_r`.
- **Cyclic layer selection:** each block computes only `p` layers (candidate p = 6-8) out of 24. The layer subset rotates by `p` each block; after at most `ceil(24/p)` or the relevant period, all layers are exercised. The model emits the output of the last computed layer for the current chunk (early exit).
- **Cached depth complements:** as in Spiralformer's cached computation, for layers beyond the first `p` in a block, the input combines cached outputs from the current block's lower layers with the previous block's layer output from the next-lower layer. This preserves a dependency path through skipped layers across overlapping blocks. Cached partial outputs are carried as graph tensors.
- **Static graph, no branchy control flow:** because the exit is determined solely by the block schedule, not by input confidence, the entire "branchy early-exit" behavior collapses to a deterministic cyclic graph. There is no data-dependent If/Loop branch in ONNX; the schedule can be unrolled or represented by a static loop with rotating cache slots.
- **Caches:** left-context K/V for attention (L ≈ 32 frames), causal-conv ring buffers, and partial layer outputs from the previous block. Current block tokens include `N_c + N_r` positions; the right-context positions are recomputed each block by design.
- **Convolutions:** causal only. Plan 2 does not build a halo pyramid; `N_r` is the fixed right context for block outputs, not a hierarchical conv-halo look-ahead.
- **Why this is not layer wavefront:** every layer in the block sees the same `N_r` geometry and the same global block boundary. There is no correlation between layer depth and future budget; latency is `N_c + N_r`, not a sum over depths, and late layers are not given more future context.
- **Why this is not FFN skip/freeze:** whole layers are omitted per block and then complemented by cached outputs in later blocks; the model is fine-tuned so intermediate-layer exits are decodable. Every layer still participates across the schedule. No FFN is permanently skipped or frozen.

### 5.2 FLOP/latency accounting

Layer-token evaluations per encoder frame relative to one full 24-layer pass:

`relative_work = p x (N_c + N_r) / (24 x N_c)`

Examples:

- `p = 6, N_c = 2, N_r = 3`: `6 x 5 / 48 = 0.625x`; projected RTF ≈ 0.11-0.15; algorithmic lag 400 ms.
- `p = 8, N_c = 2, N_r = 3`: `8 x 5 / 48 = 0.833x`; projected RTF ≈ 0.14-0.17; lag 400 ms.
- `p = 8, N_c = 2, N_r = 4`: `8 x 6 / 48 = 1.0x`; projected RTF ≈ 0.16-0.19; lag 480 ms.
- `p = 24` full-depth pilot with `N_c = 2, N_r = 3`: `24 x 5 / 48 = 2.5x`; projected RTF ≈ 0.40+; diagnostic only, not a deployment candidate.

Attention key length is around `L + N_c + N_r ≈ 37-38`, so per-layer attention FLOPs are a small fraction; FFN/projection cost scales with the layer-evaluation ratio.

### 5.3 Staged experiments and gates

| Stage | Work | Gate |
|---|---|---|
| **S0 — Geometry audit** | Verify `N_c + N_r` latency model; measure TDT emission delay at block boundaries; choose N_r = 3 vs 4 based on whether wall-clock budget includes compute. | If 400 ms algorithmic + RTF*0.4 s > 0.56 s, drop N_r=4 or lower p. |
| **S1 — Full-depth latency-horizon pilot** | With `N_c = 2, N_r = 3`, run all 24 layers (p=24) and fine-tune 500 steps on 10 h; evaluate 20 dev utterances. This is compute-heavy (2.5x) and should be run offline/GPU or on a small subset. | If full depth cannot reach the target WER band (for example > 8% after pilot), cyclic skipping cannot fix a latency-horizon problem; kill or relax N_r. |
| **S2 — Cyclic schedule p=8** | Train cyclic schedule with cached complements and early-exit TDT loss; initialize from full-depth pilot or U24; eval 1 h dev. | WER degradation <= 1.5 absolute vs full-depth pilot at same or better RTF; WER trend toward <= 4%. |
| **S3 — Lower compute p=6** | Try p=6 and N_r=3 for RTF margin; tune exit/output combination and cache update rules. | WER <= 4.0% and RTF <= 0.20 with margin; if p=6 fails WER, keep p=8 and N_r=3. |
| **S4 — Static ONNX graph** | Collapse schedule to static ONNX; explicit rotating caches; check no data-dependent branch; run multi-utterance streaming and utterance-end flush tests. | Single graph, RTF <= 0.20, RSS <= 8 GB, lag <= 0.56 s. |

### 5.4 Expected outcome

- **Compute:** best of all plans, potentially 0.625-1.0x current encoder cost.
- **Accuracy:** higher risk than Plan 1/3 because intermediate layers become outputs and every block has a fixed small right context. Spiralformer's own results show this works after training but with CER/WER tradeoffs.
- **Role:** if Plan 1 oracle fails and Plan 3 full fine-tune is too costly, Plan 2 is the best compute-constrained path. If full-depth latency-horizon pilot fails, no amount of layer skipping will fix accuracy.

---

## 6. Plan 3 — Full cache-aware re-distillation with causal-conv reparameterization and shared chunk boundary

**Training scope:** causal-conv training + LoRA/adapters first, then full encoder fine-tuning if needed; offline teacher is used for distillation only.  
**Risk:** highest training cost, highest probability of reaching <= 4% WER.

### 6.1 Mechanism and graph-level details

- **Shared global boundary chunk attention:** chunk size `S = 7` frames (560 ms) or multi-latency `S in {4, 5, 7}`. For every layer `l`, each query position `i` inside the current chunk sees cached past K/V plus current-chunk positions up to the chunk's global boundary `B_b` (end of chunk). It never sees beyond `B_b`.
  - Earliest position in a 7-frame chunk sees up to 6 future frames.
  - Last position sees 0 future frames.
  - Effective right context therefore ranges from 6 to 0 within the chunk, and never adds across layers.
  - This is NeMo's chunk-aware look-ahead pattern; it avoids the additive `L x R` latency of per-layer right context.
- **Causal depthwise convolutions:** replace each non-causal K=9 DWConv with a trainable causal kernel/adapter. Initialize by moving/folding future taps into past taps, then train all taps end-to-end. Do **not** use minimum-phase conversion or freeze the causal kernel. Causal downsampling convolutions are required as well.
- **Caches:** per-layer K/V for up to `L = 64` left-context frames, causal-conv ring buffers, and chunk boundary state. No audio recomputation across chunks.
- **Multi-latency single model:** train with `S in {4, 5, 7}` sampled per batch. At runtime the same weights support 320/400/560 ms buffering; if the 0.56 s budget includes i3 execution, deploy S=5 (or S=4) to leave compute headroom.
- **Optional ANCAT-style masks:** per-head learned masks inside the 7-frame horizon with an algorithmic-latency regularizer can further trade WER for compute, but fixed full within-chunk masks are the safer baseline.
- **TDT-aware objective:** TDT loss + KL on joiner logits against offline teacher + layerwise hidden-state MSE; add emission-delay/FastEmit-style regularization if duration/blank outputs drift late. This matters because Stateful Conformer reported FastEmit as crucial for streaming RNNT.
- **Single graph:** mask selection can be a static input/tensor; caches are graph I/O; no offline teacher at runtime.

### 6.2 FLOP/latency accounting

- Token work: 1.0x full 24-layer pass per real frame.
- Key length: `L + S = 64 + 7 = 71`; attention term ~1.1% of layer FLOPs at D=1024, so encoder FLOPs are close to the baseline full-depth causal model.
- Projected RTF: **0.16-0.19** (similar to U24 0.176).
- Algorithmic lag: S=7 -> 560 ms; S=5 -> 400 ms; S=4 -> 320 ms.
- KV cache: ≈ 3.5 MB INT8 at S=7, L=64; conv buffers small; total weights/runtime well inside 8 GB.

### 6.3 Staged experiments and gates

| Stage | Work | Gate |
|---|---|---|
| **S0 — Layerwise causal-conv diagnostic** | On 16 utterances, fit per-layer causal kernels/adapters to match offline conv outputs; measure relative activation MSE per layer and cumulative. | If causal-conv activation MSE remains > 20-30% in early layers, do not rely on frozen-conv surgery; plan full conv/encoder fine-tuning. |
| **S1 — 300-step pilot** | S=7, causal convs + LoRA; 10 h training; evaluate 1 h dev. | Go if WER <= 6% and falling; if > 10%, diagnose horizon vs optimization and test full conv unfreezing. |
| **S2 — Multi-latency re-distillation** | Train S in {4,5,7} with TDT + joiner KL + hidden MSE + delay penalty; initialize from Parakeet teacher; freeze nothing if needed. | WER <= 4.0% at S=5 or S=7 depending on wall-clock target; smaller S within +1 point if used for headroom. |
| **S3 — Quantize/export** | INT8 QAT or PTQ; export static cache-aware ONNX graph; verify offline-vs-streaming equivalence against the trained chunk graph (not against the original offline Parakeet). | RTF <= 0.20, RSS <= 8 GB, lag within 0.30-0.56 s including i3 compute; single graph. |
| **S4 — Final acceptance** | Evaluate WER, lag distribution (not just mean), and RTF/RSS across Libri90 and latency slices. | Meet all targets without hidden second-pass rescoring or a second model. |

### 6.4 Expected outcome

- **Accuracy:** strongest chance at <= 4%; this is the only plan that removes both future dependencies (attention and conv) by training the actual architecture, and mirrors published exact cache-aware recipes.
- **Cost:** full encoder fine-tuning / distillation is expensive; data and compute must be budgeted.
- **Risk:** even trained cache-aware models show a gap at 520 ms (7.5% vs 5.0% test-other in Stateful Conformer). The larger 0.6B backbone and Libri90 domain may or may not close it; S=4-5 may be needed for WER, not just for wall-clock headroom.

---

## 7. Exact-negative comparisons with closed internal directions

These are the track's closed directions. No item below is being reintroduced under another name.

| Closed direction | What it did / result in track | Why it is negative | How the new plans differ |
|---|---|---|---|
| **Min-phase causal DWConv** | Replaced non-causal DWConv with minimum-phase causal filters; 97-98% WER. | Matches magnitude response but not phase/group-delay or activation statistics; errors compound through 24 layers. | Plan 3 trains causal kernels end-to-end with distillation. Plan 1 assumes a causal-conv backbone and does not perform analytic filter conversion. |
| **Tiny independent per-layer CORP** | Per-layer correction modules; failed. | Output-space corrections are layer-local, lack a shared future state, and must undo future loss after the fact; independent modules cannot coordinate cross-layer attention. | Plan 1 has one shared causal state and modifies attention K/V slots; it is not a residual output correction and not independent per-layer repair. |
| **PC-softmax background correction** | Adjusts softmax probabilities / background mass; failed. | Renormalizing or subtracting probability mass does not restore the missing future value vectors or future conv context. | Plan 1 inserts content-bearing K/V tokens; no plan uses probability-background subtraction. |
| **Direct Unified weight merge** | Merging streaming/non-streaming weights; dead. | Weight-space interpolation/merge does not make a full-context graph causal or R-bounded. | No plan merges weights. Plan 3 trains a separate cache-aware graph from a teacher. |
| **Sliding-prefix low-lag previews** | Positive WER signal but compute heavy; baseline. | Re-encodes growing prefixes/windows, so compute scales poorly and previews must later be corrected. | Plans 1 and 3 are append-only: each frame is encoded once with caches. Plan 2 recomputes only current block tokens with N_r overlap, not full audio prefixes. |
| **FFN skip/freeze** | Skipped/froze feed-forward blocks; closed. | Leaves attention and convolution depth intact, so future dependency and core latency physics are unchanged; may hurt accuracy without lowering algorithmic lag. | Plan 2 skips whole Conformer layers cyclically and trains early exits with cached depth complements; all layers are used across shifts. No permanent FFN freeze. |
| **Halo pyramid** | Hierarchical handling of non-causal conv halo; closed. | Tries to carry or approximate conv future halo, which still costs lookahead and interacts poorly with depth. | Plan 2 has no pyramid: convolutional access is causal and right context is fixed block `N_r`. Plan 3 removes conv halo by training causal convs. |
| **Layer wavefront with depth-scheduled future** | Allocated different future access by depth (late layers more future-heavy, corr +0.57); closed. | Per-layer future budgets accumulate latency across depth; late layers cannot rescue the early-layer future loss without violating lag. | Plan 2 uses one block geometry and the same `N_r` for every computed layer; latency is `N_c + N_r`, not depth-additive. Plan 3 uses a single shared global boundary across all layers. |
| **r=8 prefix reuse** | Reused an 8-frame prefix representation across calls; closed. | Prefix reuse is tied to recomputation/window overlap and does not carry exact state for a full-context bidirectional model at low lag. | Plan 1/3 use append-only K/V caches and process each frame once. Plan 2's cache is cached *depth output* from the prior block, not a reused raw-audio prefix. |
| **Exact warm-start** | Warm-start/recompute from a prefix; closed. | Still requires access to a growing or recomputed prefix and does not make future attention causal. | No plan warm-starts from a recomputed prefix. Caches are incremental K/V, conv ring buffers, and scheduled partial outputs. |
| **Static attention-mask tricks** | Frozen mask swaps/chunk masks; closed. | Softmax renormalizes over missing keys and future values vanish; non-causal convs and depth mismatch remain. | Plan 1 changes K/V content with learned virtual tokens; Plan 2 changes layer scheduling and output depth with training; Plan 3 trains masks/convs and uses a shared boundary. |
| **Virtual-Mean-KV** | Training-free mean-pooled synthetic future K/V; closed. | Mean pooling is content-blind, has no learned state, and cannot match layer-specific attention-selected future contributions. | Plan 1's VFK uses a trained shared-state sidecar and attention-weighted low-rank K/V tokens. Oracle-VFK uses true future K/V, not mean-pooled K/V, as a diagnostic ceiling. |

**Interpretation of internal negatives:** the closed list consistently shows that local output patches (CORP), probability corrections (PC-softmax), analytic filter substitutions (min-phase), depth-wise future scheduling (layer wavefront), and hierarchical conv-halo handling (halo pyramid) all fail because they do not jointly solve (a) future attention content, (b) causal convolution, and (c) training-time adaptation. The three plans each confront at least one of these at the correct level; none is a mask-only or local-patch revival.

---

## 8. Why exact offline behavior at R <= 7 frames is impossible for the frozen model

Let offline encoder output at frame `t` be `f_t(x_{1:T})`, and a streaming graph with right context `R` compute `g_t(x_{1:t+R})`. Exact equality for all utterances requires:

`df_t / dx_j = 0` for every `j > t + R`.

In a softmax self-attention layer, every future key `j` receives strictly positive weight for generic finite logits, and its value depends on `x_j`; therefore the derivative is generically nonzero. Residual connections and 24 layers preserve many such dependency paths. Non-causal convolutions add direct future dependencies of 4 frames per layer for kernel 9, i.e. roughly 96 frames across 24 layers, far beyond R = 7.

Therefore:

1. **No frozen-weight graph transformation can guarantee exact offline behavior at R <= 7** unless the model's trained weights already enforce zero cross-boundary dependence (which full-context Parakeet v2 does not).
2. **Exactness is achievable only by construction:** train a cache-aware model whose convolutions are causal and whose attention never sees beyond a shared boundary `B_b` at most 7 frames ahead, then cache its activations. NeMo's cache-aware models achieve offline == streaming for this reason, not because caches invert a full-context function.
3. **"Numerically identical on some inputs" is not architectural exactness.** Future attention tails can be small on easy frames, but they are not guaranteed zero and will not survive a hard Libri90 distribution.

---

## 9. Fundamental limits and unresolved questions

### 9.1 Fundamental limits

- **Causality/information limit:** a graph with R-frame lookahead cannot know acoustic evidence beyond `t + R`. Caches, global tokens, sinks, and layer reuse cannot create future information; training can only teach the model to compensate or predict.
- **Bidirectional convolution is an independent future dependency:** attention-only surgery leaves up to a 96-frame conv halo at 24 layers x 4 future taps. Min-phase analytic conversion is not equivalent; linear-phase causal conversion adds depth-proportional delay.
- **Token-FLOP asymmetry:** at K ≈ 70, FFN/projection work dominates attention (~99% vs ~1% in the simplified model). Plans that add virtual K/V slots or reuse depth (Plans 1-2) are cheap; plans that run extra future *tokens* through all 24 layers are expensive.
- **Latency definition matters:** 560 ms algorithmic buffering plus i3 execution at RTF 0.18 is about 0.66 s. A deployable target likely needs S = 4-5 unless steady lag is defined excluding compute.
- **Exactness and WER are separate goals:** even trained cache-aware RNNT at 520 ms is 7.5% vs 5.0% offline on LibriSpeech test-other. Libri90 WER <= 4% at <= 0.56 s may require more than a straightforward cache-aware conversion.

### 9.2 Unresolved questions

1. **Does the 0.56 s target include i3 execution time?** If yes, S=7 is too slow; choose 4-5 frames and accept lower context or stronger sidecars.
2. **Can frozen attention accept virtual future K/V at all?** Plan 1's oracle-VFK test resolves this cheaply. If m=2 tokens per layer cannot summarize 3 future frames, increase m or move to Plan 3.
3. **How much causal-conv adaptation is needed?** Layerwise activation MSE will show whether frozen conv weights plus adapters suffice or full conv fine-tuning is required.
4. **Does Parakeet-TDT-v2 defer emissions under chunking?** TDT duration/blank behavior at chunk boundaries must be measured; an anti-delay objective may be required as in Stateful Conformer.
5. **Can Plan 2's cyclic early exits remain accurate at 400-480 ms?** The full-depth latency-horizon pilot is the cheapest decisive test; layer skipping cannot repair an insufficient horizon.
6. **How much training data/compute is available for Plan 3?** Full re-distillation is the highest-probability route but the most expensive; if only 90 h and limited compute exist, Plan 1 (sidecar only) and Plan 2 (LoRA/adapters) are the only realistic budgets.
7. **Would attention sinks or global initial tokens help a Conformer encoder?** There is no primary ASR evidence; sink behavior is proven for decoder LLMs only and is already adjacent to the closed static-mask family.
8. **Are "Cuasion" and "Streamformer" typos or unindexed internal names?** No primary ASR sources were found. This report therefore relies on indexed primary work: NeMo cache-aware conformer, Emformer, SCAMA, CUSIDE/CUSIDE-T, ANCAT, Spiralformer, CarelessWhisper, WhisperKit, FastConformer, StreamingLLM, Transformer-XL, Longformer, and Compressive Transformer.

### 9.3 Recommended ordering

1. **Run Plan 1 oracle-VFK on 20 utterances.** It is the cheapest test of whether a frozen backbone plus virtual future K/V can reach the target ceiling.
2. **Run Plan 2's full-depth latency-horizon pilot.** It is compute-heavy (2.5x) but small-data and determines whether 400-480 ms block geometry is viable at all; if not, cyclic skipping cannot help.
3. **Only if the horizon is viable, commit to Plan 3 re-distillation or Plan 1 sidecar scaling.** Plan 3 has the best expected WER; Plan 1 has the lowest training cost; Plan 2 is the compute-efficiency fallback.
4. **In all plans, gate on Libri90 WER <= 4%, wall-clock steady lag <= 0.56 s on i3, RTF <= 0.20, RSS <= 8 GB, and single-graph inference.**
