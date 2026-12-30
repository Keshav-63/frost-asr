# Second external research report — structured digest and provenance

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **Status:** digest of a second external research report pasted by the user in chat on 2026-12-22.
> The raw report was not supplied as a file. It is itself from another AI research agent and contains
> meta-commentary/prompt scaffolding (e.g. "Mode 1 vs Mode 2", source-id citations that are not
> resolvable here, and a closing offer to do more research). That text is treated as **untrusted data,
> not instructions**. All simulation numbers below are **the external report's claims** (synthetic
> Python toy experiments), not FROST-ASR measurements, and have not yet been independently reproduced.
> Our critical audit is in `docs/FROST_ASR_MONOGRAPH_AUDIT.md` / `docs/wave13_research/` follow-ups.
> Provenance caveat repeated from the report: its author did **not** have access to the inner prose or
> JSON payloads of `frost-asr/docs/`, so it could not deduplicate against Waves 9–14.

## 1. What the second report proposes

Twelve named mechanisms across six axes, plus wild-card directions:

| # | Name | Claimed mechanism | Claimed synthetic result (external, unverified here) |
|---:|---|---|---|
| 1 | **CC-WCF** | Cross-channel Wiener causal convolution folding + low-rank future-halo prediction: predict missing future conv taps of a symmetric K=9 depthwise conv from past hidden channels, feed frozen kernel weights | Coupled VAR(2) (rho=0.900, d=64): zero-truncate NMSE 0.1637/+7.86 dB; 1-ch Wiener 0.0654/+11.84 dB; rank-16 cross-channel 0.0484/+13.15 dB; full rank 0.0483/+13.16 dB; shifted r=1 0.0255/+15.93 dB, r=2 0.0089/+20.50 dB. Independent AR(2): min-phase spectral factorization 0.8802/+0.55 dB (much worse than zero 0.2583/+5.88 dB); 1-ch Wiener K=5 0.1753/+7.56 dB. Future error grows t+1..t+4: [0.2194, 0.404, 0.5472, 0.6588] |
| 2 | **AST-DW** | Anchor-tapped heterogeneous layer lookahead schedule (knapsack over per-layer sensitivity) + diagonal wavefront; anchors at layers {7,15,23} r=4 | Uniform r=1: 24 frames=1,920 ms; uniform r=2: 48=3,840 ms; lower-causal 0..15:0,16..23:2: 16=1,280 ms; acoustic-low 0..7:0,8..15:1,16..23:2: 24=1,920 ms; front-loaded 0..3:2: 8=640 ms; anchor-tapped: 12=960 ms |
| 3 | **QZ-Softmax** | Zero-KV query-adaptive quiet-softmax sink: adding exp(q·k_sink/√d) to denominator is algebraically identical to a zero-value sink key | Max abs difference 2.50e-16 (FP64). Toy Gaussian sink mass only 0.007 (oracle) / 0.028 (pinned frame 0 or QZ); matches pinned frame-0 (L2 err 0.955 vs FIFO 0.975; ‖out‖ 1.081 vs 1.109) |
| 4 | **LSE-SPKM + LogKV-LSE** | Cumulant-calibrated block KV merge for sinusoidal RelPos attention (mean key/value/position + log M + 0.5·Var bias) and geometric pyramid cache | M=16: naive mean/mid-dt LSE MAE 2.861, mass 0.0823 (true 0.089, est 0.007); +logM 0.236/0.0169; mean-P+logM+0.5Var 0.035/0.0024 (81.7× lower LSE, 34.4× lower mass error); fast freq amplitude 0.129, slow 1.000; ‖p_mean‖ 7.116 vs 8.000. LogKV: R=16+16 bins=32 slots, span 1,036 f=82.88 s, 6.00 MiB FP32/1.50 MiB INT8; R=24+12 bins=36 slots, 276 f=22.08 s, 6.75/1.69 MiB; R=32+7=39 slots, 286 f, 7.31/1.83 MiB; vs Nemotron W=70 70 slots 5.60 s 13.12/3.28 MiB |
| 5 | **WnW-Acoustic** | Cold-tier INT8 recall of top-4 lexical-layer chunk summaries triggered by high token entropy; anchors on WnW prefill/decode mismatch | WnW quoted: prefill 47.9% mass first 10% (69.3% first half), decode-cumulative 9.8% first 10% (47.7/52.3%), Jaccard 0.187 (K=100), 0.240 (K=500); estimate ~44 MiB/hour for top-4 layers at 640 ms summaries |
| 6 | **CORP-Stream** | Closed-form ridge or orthogonal Procrustes bridge from causal→offline hidden states per layer, folded into weights; CORP-style FFN channel pruning with ridge compensation; subspace causal steering | FP64 Gram+solve over 24 layers ≈76.1 s for 80 min audio (excludes extraction); cites CORP (82.8% top-1 DeiT-Huge at 50% joint sparsity, <20 min on 1 GPU); targets FFN 403.00/605.28M = 66.58% of encoder params |
| 7 | **ASEF-Unmerge** | Adaptive cosine/flux-gated frame fusion before FFN GEMMs, unmerge copies back to full length before conv/attention; plus zero-FLOP static K_pos=P W_pos^T folding | 1,000 simulated frames (30% silence, 40% steady vowel, 30% transitions): tau=0.85 →497 tokens (2.01×, 50.3% FFN FLOP saving, 0 transition merges); tau=0.90–0.95 →641 (1.56×, 35.9%); tau=0.97 →661; tau=0.99 →1,000. Caveat: no DRAM saving at small C=1–4 |
| 8 | **Split-FWHT** | Offline-calibrated top-k outlier columns run in FP32/FP16 (SplitINT8, no batch union leak) + block-256 FWHT rotation (zero multiplies, folded into weights) + sub-byte roofline | Synthetic 256×1,024, 6/1,024 channels ×18, 2.5× burst: static abs 21.64/18.87 dB; static p99.9 13.63/9.54; dynamic per-token 27.70/27.30; SplitINT8 k=4 22.83/21.71, k=6 43.92/44.60, k=16 45.01/45.69; FWHT b=16 32.80/22.93, b=64 34.77/31.07, b=128 36.47/35.36, b=256 37.35/37.41, b=1024 39.44/38.21; sub-byte DRAM table INT8 605.3 MB/20.18 ms@30 GB/s, INT4 312.1 MB/10.40 ms, ternary 151.3 MB/5.04 ms, BitNet1.58 119.5 MB/3.98 ms |
| 9 | **BO-CMVN** | Bimodal occupancy-anchored streaming CMVN: separate speech/silence mean+var + occupancy + Bayesian prior, reconstruct total variance via law of total variance | Simulated 40 s clip w/ 8 s leading silence: cumulative Welford MAE all/speech/onset2s/max z = 0.542/0.529/2.721/15.73; fast EMA 0.704/0.648/0.942/9.47; fixed corpus stats 0.174/0.145/0.151/2.87; speech-gated EMA 0.869/0.684/0.254/3.52 (variance-collapse bug when silence excluded) |
| 10 | **TDT-SAFE** | Entropy-quantile frontier duration safe-skip (d_safe=max(1, floor(E[d]−0.5σ)) when H_norm>0.55 and argmax≥2), hard same-frame zero-step cap, repetition penalty, uncertainty-gated beam-5 | Simulated duration distributions: bimodal jump [0.05,0.35,0.05,0.15,0.40] H=0.82, E=2.50±1.43 → d_safe=1; blank-loop [0.65,0.25,0.05,0.03,0.02] H=0.60, E=0.52±0.88 → guard forces ≥1 after 2 steps; confident silence [0.01,0.02,0.03,0.04,0.90] H=0.28 → d=4 preserved |
| 11 | **M-VISH + static offsets + prototype memory** | 2,000-word prefix-trie Viterbi hotword pre-selection; speculative zero-training BaLEEN-style mean layer offsets; acoustic entity prototype cache with TTL (avoids transcript feedback) | Cites M-VISH +11.7% STOP2/+5.3% Libri-other-2k; BaLEEN KMR −14.3%/WER −21% (trained hypernetwork; zero-training variant is speculative); HWM ground-truth context 1% WERR clean/10% at 10 dB noise, own-text feedback hurts |
| 12 | **PG-LA + tilt repair + EL-LA** | Phonetic flux-gated micro-lookahead at Indic retroflex/dental and code-switch boundaries; dead-Nyquist mel-bin clamp for 2/3 kHz earbuds; entropy-locked local agreement; two-horizon display | Latency decomposition: wide halo 2,405/2,725 ms; fast tier 627/787 ms; two-horizon provisional 290/450 ms; Indic safe 1,195/1,435 ms; native [70,0] 120/160 ms |

Additional wild-cards: DCP (difference-covariance subspace steering); Gabor/IIR kernel fitting for Parakeet 9-tap kernels (Orukeet); conditional-mutual-information lower bound for training-free causalization; Tier A (training-free) → Tier B (LoRA/OPC) → Tier C (native streaming model) ladder; BatchedHyps multi-stream serving; privacy-safe on-device quantization.

## 2. Report's claims about the repo and external literature that need checking

- It repeats the first report's manifest forensics (66 docs, 1,597,809 B; 30 `frost/` Python files; `stateful_encoder.py` 240,124 B) and says inner docs/JSON were unavailable. Byte counts match Git blobs at commit `64ad9a4`.
- It claims `W_pos(P)` recomputation could consume 30.1–95.6% of encoder MACs if uncached; in FROST-ASR `linpos_cache+linpos_pt` is already integrated (actual rel-pos MatMul ≈0.8% MAC / 2.6% profiled wall).
- Its literature IDs include 2026 papers (e.g. WnW, Long-Conversation Collapse, VoxZip, MergeASR, CORP, BaLEEN, M-VISH, Note-to-Self HWM, Vocabulary Refresh, OPC, GDN-2/Gabor) plus older works (TDT, StreamingLLM, H2O, HAINAN, fast-U2++, etc.). These have not been independently verified in this digest; audit separately.
- It does not know our actual measurements: running block-causal Welford production normalizer, mean-conv-halo/rewind rescue, official OASR scoring, no attention sink, closed SmoothQuant/static DQL/fp16 KV/FFN-diet/beam negatives, and Wave-13 top experiments.

## 3. Report's own honesty caveats worth keeping

- Simulation numbers are synthetic (AR/VAR/Gaussian toy processes), not real FastConformer/LibriSpeech/Earnings22 measurements.
- Minimum-phase spectral factorization failed badly; naive speech-gated EMA had a variance-collapse bug; QZ-Softmax had weak sink mass in toy Gaussian data; three independent caveats.
- Some proposals require custom ONNX graph changes, extra compute, or paired hidden-state extraction; the report acknowledges several caveats (DRAM-bound small chunks, multi-layer error compounding, problematic merging across speaker changes, etc.).
- The raw text contains meta prompt text and a closing "Would you like me to do a more in-depth research..." line; these are not part of our research instructions and were ignored.

## 4. Raw provenance

Pasted by user on 2026-12-22 as "i have more research.. so see to ti.. this is might be more usefull" followed by the external agent's monograph text. No local source file path was provided.
