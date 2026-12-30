> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Bottom line

No official model or zero‑training weight swap reliably meets **0.30–0.56 s lag + near‑Parakeet accuracy + low CPU RAM/RTF**:

- **Unified‑En** already has the accuracy/latency combination (your 560 setting: **2.645 WER**, algorithmic 0.56 s) but is **buffered**: it recomputes 5.6 s of left context each step, hence RTF 2.337.
- **Nemotron‑Speech‑Streaming‑En** is genuinely cache‑aware (your 560 setting: **RTF 0.224**) but its acoustic accuracy is **2.4–3.0 WER points worse**.
- There is **no official cache‑aware streaming TDT Parakeet**, and no official lower‑memory model that keeps near‑Parakeet accuracy while streaming.

Two findings change the surgery space:

1. **The tokenizer mismatch is deeper than ID ordering.** Parakeet‑TDT‑v2 and Unified/Nemotron use different 1024‑piece BPE vocabularies: only **675/1024 token strings overlap**, with **349 unique pieces on each side** and only **20/1024 identical IDs** (plus the shared blank ID 1024). There is **no exact one‑to‑one vocab remap**.
2. **Unified‑En and Nemotron‑En have exactly the same token IDs** (1024 BPE pieces + blank 1024); their decoder/joiner/tokenizer layers are row‑compatible. I verified this against Nemotron’s official `tokenizer.json` and the sherpa‑onnx‑exported Unified token list. Only that pair can exchange output layers without a tokenizer change.

And **G4 is not a free frozen conversion**:

- The Unified paper explicitly says cache passing is future work: “Currently, we recalculate the left context at each chunk step C, which slows inference speed.”
- The newer `nemotron-labs-unified-asr-0.6b` card is even more direct: cache-aware decoding is technically possible but “breaks that match and leads to accuracy degradation”; fine‑tuning with zero right context enables cache-aware decoding, at some cost to offline performance.

---

## 0. Your measured baseline (Libri90)

| Setting | WER % | RTF | Lag s |
|---|---:|---:|---:|
| Current U24 | 2.530 | 0.176 | 2.585 |
| Parakeet‑Unified‑En, 560 | 2.645 | 2.337 | algorithmic 0.56 |
| Nemotron‑En, 160 | 4.945 | 0.870 | 0.456 |
| Nemotron‑En, 560 | 5.520 | 0.224 | algorithmic 0.56 |

Your Nemotron‑560 WER being worse than Nemotron‑160 is **opposite the official trend** (the Unified paper reports Nemotron avg WER improving from 7.92 at 0.16 s to 7.22 at 0.56 s). Verify the lookahead/mask mapping for the 560 run before treating 5.520 as its true ceiling.

---

## 1. Compatibility matrix

Legend: **P** = NVIDIA/paper primary source; **D** = derived third‑party export used only for token lists or ONNX metadata. Exact URLs are in §5.

### 0.6B-class candidates

| Model | Size / license | Tokenizer | Encoder | Decoder / joiner | Streaming / context | Accuracy & CPU evidence | Reuse verdict |
|---|---|---|---|---|---|---|---|
| **Parakeet‑TDT‑0.6B‑v2** (target) | 0.6B; **CC‑BY‑4.0**; `.nemo` 2.47 GB [P1] | **1025** = 1024 BPE + `<blk>` 1024. Only 675/1024 pieces and 20/1024 IDs shared with Unified/Nemotron [D1,D2] | 24L, d=1024, 8H, 128 mel, x8; full-context, non-causal† [P2,D3] | TDT; 2×LSTM‑640; joiner emits 1025 tokens + 5 duration logits (0–4) | None. Naive streaming evaluation collapses: avg WER 69.55 @0.56 s, 95.12 @0.40 s [P4, Table 1] | Official LS clean **1.69**, other **3.19**, avg **6.05** [P1]. Your U24: 2.530 WER / 0.176 RTF / 2.585 s | Target TDT head + tokenizer donor; encoder not usable as a causal graph |
| **Parakeet‑TDT‑0.6B‑v3** | 0.6B; CC‑BY‑4.0 [P2] | **8193** = 8192 multilingual BPE + blank 8192 | 24L, d=1024, 8H, 128 mel, x8; full-context [P2 config] | TDT; 2×LSTM‑640; durations 0–4; blank 8192 | None | Official LS clean **1.93**, other **3.59** [P2] | Same TDT XL shape, different tokenizer, multilingual, not streaming. Encoder initializer for Unified‑Labs; cannot feed v2 tokenizer/head directly |
| **Parakeet‑Unified‑En‑0.6B** | 0.6B; **NVIDIA Open Model License**; `.nemo` 2.47 GB [P3] | **1025**, identical IDs to Nemotron‑En [D2,D5] | 24L Unified FastConformer; d_model not printed in card/paper (XL class, likely 1024‡); 128 FBank, x8 shared non-causal subsampling; chunked MHA + DCConv [P3,P4] | RNNT; paper L‑size predictor = 1×LSTM‑640 (XL depth not printed); 1025 classes | **Buffered only**, L=5.6 s (70 frames); 0.56 s = C 2 + R 5 frames; 0.32 s = C 1 + R 3 frames; also 2.08/1.12/0.40/0.24/0.16 | Official avg WER **5.91** offline, **6.52** @0.56, **6.92** @0.32 [P3,P4]. Your 560: **2.645 WER**, RTF 2.337 | Best accuracy/latency seed; G4 target; token IDs compatible with Nemotron head/tokenizer |
| **Nemotron‑Speech‑Streaming‑En‑0.6B** | 0.6B; NVIDIA Open Model License; fp32 2.47 GB; official **q8_0 GGUF ≈ 700 MB** [P5] | **1025**, identical IDs to Unified‑En; model blank 1024. `tokenizer.json` separately lists `<pad>` 1024 and `<blank>` 1025—use model config | 24L, d=1024, 8H, 128 mel, x8; **cache-aware**; sliding window 71; lookahead tokens [13,6,1,0] [P5 config] | RNNT; 2×LSTM‑640; 1025 classes; blank 1024 | Native cache-aware: lookahead 13/6/1/0 → chunks 14/7/2/1 frames = **1.12/0.56/0.16/0.08 s** [P5 README] | Paper avg WER 7.05 offline, 7.22 @0.56, 7.92 @0.16 [P4, Table 1]. Your 160: 4.945 / 0.456 s / 0.870; 560: 5.520 / 0.224 | Only native-cache-aware 0.6B English FastConformer encoder donor. Head/tokenizer exact-compatible with Unified‑En; accuracy ceiling below target |
| **Nemotron‑Labs‑Unified‑ASR‑0.6B** | 0.6B; **OpenMDW 1.1**; `.nemo` 2.51 GB [P6] | 25‑language shared SentencePiece; exact size/IDs not fetched; not v2-compatible | 24L Unified FastConformer; encoder initialized from **Parakeet‑TDT‑v3**; language‑ID prompt fused into encoder; d≈1024 by initialization (not printed) | RNNT; language‑ID prompt projection; decoder/vocab details not printed in card | **Buffered only**, L=5.6 s; latency 2.08→0.16 s; card explicitly warns cache-aware breaks match | Cleaned English avg **4.68** offline, **5.68** @0.56, **6.27** @0.32; LS clean **1.38/1.57**, other **2.81/3.95** [P6] | Stronger multilingual sibling, still buffered; G4 caveat applies; not low-memory officially |
| **Nemotron‑3.5‑ASR‑Streaming‑0.6B** | 0.6B; OpenMDW 1.1; official **q8_0 GGUF ≈ 742 MB** [P7] | **13088** (blank 13087), 128 language prompts | 24L, d=1024, 8H, 128 mel, x8; cache-aware; sliding window 57; lookahead [3,0,6,13] | RNNT; 2×LSTM‑640; prompt conditioning | Native cache-aware: 80/160/320/560/1120 ms chunks [P7] | FLEURS English **7.91** @1.12 s with LangID; multilingual [P7] | Low RAM/native cache, but not English-specialized; no evidence of near‑Parakeet English accuracy |

† v2’s actual `config.json` is inside the `.nemo` archive and was not opened here. 24L comes from the v3 TDT XL config [P2]; d=1024, 128 features, x8, 2×640 decoder are confirmed by derived ONNX metadata [D3].  
‡ Unified paper confirms 128 FBanks, x8, 1024 BPE pieces, 24L XL encoder and 600M params; it does not print XL `d_model` or XL predictor depth in the fetched text. Verify from the `.nemo` config before building Plan 3.

### Sub‑0.6B / streaming donors

| Model | Size / license | Tokenizer | Encoder / subsampling | Decoder / joiner | Streaming | Accuracy / verdict |
|---|---|---|---|---|---|---|
| **Parakeet‑Realtime‑EOU‑120M‑v1** [P8] | 120M; NVIDIA Open Model License | Not fetched; outputs `<EOU>`; no case/punctuation | Cache-aware FastConformer, 17 layers, context [70,1], 80–160 ms | RNNT | Native cache-aware | Avg **9.30 WER** @160 ms (LS clean 3.61, other 7.79). Single model, but far below target and not TDT |
| **FastConformer‑Hybrid‑Large‑Streaming‑Multi** [P9] | 114M; CC‑BY‑4.0 | SentencePiece 1024; lower-case | Cache-aware hybrid FastConformer; d/layers not read for this checkpoint | Hybrid RNNT + CTC | [70,13]/[70,6]/[70,1]/[70,0] = 1040/480/80/0 ms | LS‑other **5.4/5.7/6.4/7.0**. Not near Parakeet; no TDT |
| **FastConformer‑Transducer‑Large** [P10] | 114M; CC‑BY‑4.0 | SentencePiece 1024 unigram; lower-case | Offline FastConformer | RNNT | None | LS clean **1.8**, other **3.8**. Offline only; not a streaming donor |
| **Streaming Zipformer EN 2023‑06‑26** [D4] | Encoder fp32 262 MB (~65.5M params), int8 71 MB; decoder 2.09 MB (~0.52M), joiner 1.03 MB (~0.26M); total ≈66M; **Apache‑2.0** | **502 tokens**, uppercase: `<blk>` 0, `<sos/eos>` 1, `<unk>` 2 + BPE | Chunk‑16/left‑64 or left‑128 ONNX files; d_model not verified | Stateless/icefall transducer, not TDT | Chunked streaming | LibriSpeech-only; WER not fetched. Tokenizer/dim/frame rate/TDT mismatch make Parakeet head reuse impossible |

---

## 2. Three highest-value surgery plans, ranked

### Rank 1 — **G4‑En: cache-passing conversion of Parakeet‑Unified‑En‑0.6B itself**  
*Staged: frozen cache rewire, then cache-consistent fine-tune if accuracy drops.*

**Exact runtime components**
- Unified‑En 128‑mel front-end.
- Unified‑En 24‑layer Unified FastConformer encoder with cache states exposed.
- Unified‑En RNNT predictor + RNNT joiner + its 1025‑token BPE output layer.
- Total: **one ~0.6B model**, no teacher at runtime.

**Graph adapter**
- Target operating points: 0.56 s = `C=2` frames, `R=5` frames; 0.32 s = `C=1`, `R=3`; `L=70` frames (5.6 s), as in [P3,P4].
- For each layer ℓ, replace the stateless attention call with:
  - cache `K_ℓ, V_ℓ` for the last `L` frames (plus current chunk and right context),
  - attention over `[K_cache; K_new]`, `[V_cache; V_new]` with the training chunk mask.
- For each DCConv, cache the ±4‑frame convolution halo required by kernel size 9.
- For initial x8 non-causal subsampling, keep a small raw‑feature boundary cache so new stride‑8 frames can be produced without re-running the whole left window.
- Keep decoder LSTM `(h,c)` and RNNT state across emitted chunks.

**Why frozen G4 is not exact**
- Cached layer‑ℓ keys/values were computed at earlier steps with less effective right context than a fresh recomputation. Recomputing the 5.6 s window updates them; reading stale cached values breaks the training/inference match.
- Official evidence: the Unified paper lists cache passing as future work [P4 §4.3/Conclusion]; the Unified‑Labs card says cache-aware decoding “breaks that match and leads to accuracy degradation” and that zero‑right‑context fine-tuning would enable cache-aware decoding [P6].

**Stage 1: zero-training experiment**
- Implement the cache graph above and compare cached emitted logits/layer states against the buffered reference at 0.56 s and 0.32 s.
- Run Libri90 WER and RTF. If WER remains ≤~2.9 and RTF falls below ~0.3, stop—this is the winning route.
- Also sweep reduced left context `L∈{70, 35, 26}` frames (5.6 → 2.8 → 2.08 s) as the card suggests; this cuts recompute before a full cache implementation.

**Stage 2: cache-consistent fine-tune (offline, rented GPU; not laptop)**
- Initialize from Unified‑En; train cache-passing forward **without recomputation**.
- Use zero right context `R=0` with chunk `C=4–7` frames (320–560 ms), or small fixed `R`; sample chunk sizes during training so the cache schedule matches inference.
- Loss: `L_RNNT + λ_KL · D_KL(p_offline_Unified || p_cached)` using the frozen offline mode of Unified‑En as teacher, analogous to the paper’s MCR‑RNNT. This preserves the 1025‑token BPE head.
- This is the official card’s suggested cure, but done with your streaming target rather than preserving offline mode.

**Expected failure points**
- WER jump after frozen cache; RNNT insertion/deletion cascades.
- Fine-tune reduces the gap but still costs 0.5–1.5 WER absolute.
- DCConv/subsampling edge mismatch if chunk boundaries differ from training masks.

**Cheapest validation**
- One utterance: cached-vs-recompute max/logit difference per layer.
- 90‑utterance Libri90 WER/RTF at 0.56 and 0.32.
- Only if promising: short cache-consistent fine-tune on a small subset, evaluate every epoch.

---

### Rank 2 — **CEG‑TDT: Nemotron cache-aware encoder → closed-form ridge bridge → Parakeet‑TDT‑v2 decoder/joiner/tokenizer**

**Exact runtime components**
- Nemotron‑En streaming 128‑mel front-end (16 kHz, 10 ms hop, 512 FFT, 400 window, preemphasis 0.97) [P5].
- **Nemotron‑En encoder only**: 24L, d=1024, 8H, x8, sliding window 71, lookahead 1 or 6 for 160/560 ms chunks. Drop Nemotron’s decoder/joiner/tokenizer.
- **Closed-form affine adapter** `A∈R^{1024×1024}, b∈R^{1024}`: 1.05M params, ~4.2 MB fp32, ~2.1M MACs/frame.
- **Parakeet‑TDT‑v2 decoder** (2×LSTM‑640) + **TDT joiner** (1025 token logits + 5 duration logits) + Parakeet v2 `tokens.txt`.
- Runtime total: **~0.57B params, one streaming model** (encoder + adapter + TDT head). No Nemotron tokenizer/decoder/joiner needed.
- Projected weights: encoder q8 ≈700 MB + adapter 4 MB + Parakeet TDT head 36 MB fp32 (or ~9 MB int8) ≈ **0.75 GB**. The official Nemotron q8 GGUF includes its own RNNT head, so a mixed export is required; it is not a drop-in file.

**Mathematical adapter**
Let `h_t∈R^{1024}` be the frozen Nemotron streaming encoder output for frame `t` at a chosen lookahead, and `z_t∈R^{1024}` the frozen Parakeet‑v2 offline encoder output at the same 80 ms frame grid (try integer global shifts `δ∈{-2..2}` and keep the best residual).
Fit on unlabeled audio, no labels:

\[
\hat z_t = A h_t + b,\qquad
A=(H_c^\top H_c+\lambda I)^{-1}H_c^\top Z_c,\qquad
b=\bar z-A\bar h
\]

where `H_c, Z_c` are column-centered frame matrices. Optional closed-form extensions: concatenate `[h_{t-1};h_t;h_{t+1}]` (3072→1024 ridge), standardize features, or use kernel ridge (closed-form but heavier at runtime). Fit once offline; no gradient training needed.

**Strategic variant**
- **Diagnostic first:** use **Unified‑En’s RNNT decoder/joiner/tokenizer** instead of TDT on the same Nemotron encoder + ridge bridge. Its 1025 token IDs are **identical** to Nemotron’s, so there is zero vocabulary risk. This isolates whether the bridge can improve on Nemotron’s 4.945/5.520 WER.
- If the diagnostic beats ~4.5 WER on Libri90, proceed to the Parakeet TDT head. If it cannot, the TDT head will not rescue the acoustic ceiling.

**Expected failure points**
- Nemotron encoder is trained for a different latent geometry and objective; linear ridge may not align features nonlinearly.
- The frozen Parakeet TDT duration head was calibrated on full-context Parakeet features; it may emit too-short/too-long durations or over-blank.
- Acoustic ceiling: a 4.9–5.5 WER encoder is unlikely to become 2.6 WER through a linear head alone.

**Cheapest validation**
- Identity-adapter sanity run through the mixed graph.
- Fit ridge on 30–60 min unlabeled speech; sweep `λ` and shift `δ`.
- Run Libri90 at 160 and 560; inspect mean TDT duration, blank ratio, and token/word rate.
- If WER >~3.5–4.0, stop rather than scaling the adapter.

---

### Rank 3 — **Cache-consistent TDT student initialized from Unified‑En encoder + Parakeet‑TDT‑v2 head (offline GPU training only)**

*Use only if external GPU training is allowed; otherwise this plan is out.*

**Exact runtime components**
- Cache-aware FastConformer encoder initialized from **Unified‑En’s 24L encoder** (verify d_model=1024 from `.nemo`; if not, use Nemotron encoder instead).
- Ridge-initialized adapter `A,b` from Plan 2.
- **Parakeet‑TDT‑v2 decoder + joiner + tokenizer** (drop Unified’s RNNT head/tokenizer so output text uses Parakeet padding/tokenization).
- Total: **~0.6B, one streaming model**, same CPU/RAM profile as Plan 2.

**Training graph and adapter**
- Give the student explicit cache carry (KV, DCConv halo, subsampling state) during **training**, not just inference; truncated BPTT across chunks.
- Use `R=0`, chunk `C∈{1,2,7}` frames or fixed `C=4–7` (320–560 ms target latency); causal/DCConv boundary mode.
- Initialize `A,b` by ridge regression to frozen Parakeet encoder features `z_t`.
- Losses:
  - standard TDT loss on labels retokenized with Parakeet‑v2 tokens;
  - `λ_f · mean_t ||A h_t + b − z_t||²`;
  - `λ_KL · D_KL(p_parakeet_offline(·|t,u) || p_student(·|t,u))` on the joint lattice, using frozen Parakeet‑TDT‑v2 as offline teacher only (same MCR‑RNNT machinery as [P4]).
- Train the adapter + TDT head first with encoder frozen, then unfreeze last encoder blocks/LoRA; only unfreeze fully if needed. Offline GPU only.

**Expected failure points**
- Unified encoder features were trained for RNNT, not TDT duration/alignment; TDT loss may train slowly.
- Distillation may close offline-streaming gap only partially; 0.32 s may remain too hard.
- GPU cost; risk of degrading the encoder’s best-in-class streaming representations.

**Cheapest validation**
- Stage 0 only: frozen Unified encoder + ridge adapter + Parakeet TDT head, cache-aware forward, train adapter/head on a small subset (10–50 h). Evaluate Libri90 at 0.56 and 0.32 after each epoch.
- If it does not clearly beat Plan 2/Nemotron early, stop before unfreezing encoder blocks.

---

## 3. Categorically blocked or non-viable routes

1. **Exact cross-vocab head swap: Parakeet‑TDT‑v2 ↔ Unified/Nemotron.**  
   Blocked. Only 675/1024 BPE strings overlap; 349 tokens on each side have no counterpart; only 20/1024 IDs match. No permutation matrix can represent the missing tokens. Replacing the tokenizer too changes the output contract and still leaves decoder weights trained on a different encoder/latent space.

2. **Weight merging/averaging/stitching Parakeet‑v2 with Unified, or direct tensor surgery without a learned bridge.**  
   Blocked for the same tokenizer reason plus different encoder causality/objectives; your measured pooled cosine ~2.25e‑5 already confirms no shared parameter basin. Only shape coincidences exist (24L, d=1024, x8), not semantic compatibility.

3. **Replace only Parakeet’s decoder/joiner/tokenizer with a streaming model’s head.**  
   Does not reduce lag: the frozen Parakeet encoder remains full-context and non-causal. It also introduces TDT-vs-RNNT and tokenizer mismatches. Swapping Unified↔Nemotron heads is exact-ID compatible but still does nothing for latency unless the encoder is changed.

4. **“Graph-level extraction” of causal states from frozen Parakeet‑TDT‑v2 or offline TDT‑v3.**  
   Blocked as a zero-training route. Those checkpoints have no causal attention mask/cache state graph; their encoder is full-context. The Unified paper’s streaming evaluation of Parakeet‑TDT‑0.6B‑v2 collapses to **69.55 avg WER at 0.56 s** and **95.12 at 0.40 s** [P4, Table 1]. Post-hoc cache masks are not equivalent to training for streaming.

5. **Pure frozen G4 cache conversion of Unified with exact behavior preservation.**  
   Not feasible as an exact graph rewrite: DCConv, non-causal x8 subsampling and right-context attention make cached keys/values stale. Official sources call cache-passing future work and warn of degradation [P4,P6]. It is only viable as an experiment (Plan 1 Stage 1) or with cache-consistent fine-tuning (Plan 1 Stage 2 / Plan 3).

6. **Use Realtime‑EOU‑120M, Hybrid‑Streaming‑114M, or Zipformer as the final model.**  
   Blocked on accuracy/output contract. EOU is ~9.3 WER, lower-case, no punctuation, `<EOU>` token, 17 layers; Hybrid 114M is 5.4–7.0 LS-other and non-TDT; Zipformer is ~66M, 502-token uppercase LibriSpeech-only, with different tokenizer/dim/frame grid. Their decoder/joiners cannot be reused with Parakeet’s 1025-token TDT head.

7. **Front-end/feature-extractor reuse as a latency or accuracy fix.**  
   Not the bottleneck. All relevant NVIDIA 0.6B FastConformers use 128‑mel/10 ms features and x8 subsampling (80 ms frames). Use the donor encoder’s own front-end to preserve its training match; front-end compute is negligible.

8. **Hidden-dimension / positional / subsampling adapters as a general cure.**  
   Hidden-dim adapters are only needed for 114M/120M/Zipformer donors with different widths; those donors fail accuracy anyway. Among 0.6B candidates, encoder output is d=1024 and frame rate is already 80 ms, so a 1024→1024 bridge is sufficient for shape compatibility—but it cannot repair latent semantics, duration calibration, or lost acoustic information. Positional/sub-sampling mismatch is genuinely blocking for Zipformer (different frame grid/tokenizer) but not for the 0.6B FastConformer family.

9. **Direct Unified↔Nemotron decoder/joiner/tokenizer transplant alone.**  
   This is one route that is **not blocked**: both output layers use identical 1025 IDs, and hidden sizes 1024→640/joint 640 match. But alone it is not a latency fix; it is useful only as the diagnostic head variant in Plan 2 or after G4 has fixed the encoder. Note Nemotron `tokenizer.json` has `<pad>` 1024/`<blank>` 1025 while model config sets blank 1024; use model config for row swaps.

10. **Existing model with near-offline Parakeet accuracy and lower memory.**  
    None official. Unified‑En and Unified‑Labs have near-offline accuracy but 2.47–2.51 GB `.nemo` files and buffered inference. Nemotron‑En q8 (~700 MB) and Nemotron‑3.5 q8 (~742 MB) are low-memory/native-cache but less accurate. A third-party sherpa‑onnx Unified streaming int8 export exists (~42 MB graph + 611 MB weights + 7 MB decoder + 2 MB joiner ≈ **663 MB weights**) for 560 ms and 240 ms, but it is not an NVIDIA-published artifact and its true cache behavior/WER are unverified here [D2].

11. **Multitalker Parakeet Streaming 0.6B as a donor/final model.**  
    Not eligible: its card tags it as speaker-diarization/multitalker ASR, not a standard single-speaker English transcription model; output/tokenizer contract differs [P12].

---

## 4. Requested-direction screening summary

| Direction | Result |
|---|---|
| Cache-aware conversion of Unified (G4) | **Plan 1**; not exact frozen, requires approximate cache + likely zero-R/cache-consistent fine-tune |
| Replace only Parakeet encoder with native streaming encoder + reuse TDT head | **Plan 2** (Nemotron encoder + ridge bridge + Parakeet TDT head); only closed-form native-cache route |
| Replace decoder/joiner/tokenizer instead | No latency fix; exact only Unified↔Nemotron, not Parakeet v2 |
| Front-end reuse | No meaningful gain; keep donor front-end |
| Encoder + new joiner | Plan 2; diagnostic variant uses Unified RNNT head with identical IDs |
| Cross-model vocab mapping | Blocked v2↔Unified/Nemotron; exact identity Unified↔Nemotron only |
| Closed-form hidden/positional/subsampling adapters | Ridge bridge handles 1024-d latent gap; cannot fix semantics/causality; other donors fail on width/frame grid/tokenizer |
| Official same-tokenizer/architecture siblings | Unified↔Nemotron share IDs; TDT v3 changes vocab to 8193; no official streaming TDT Parakeet |
| Cache-aware EOU/Realtime variants | EOU‑120M is single-model cache-aware but 9.3 WER/no PnC/not TDT |
| Streaming Zipformer/Conformer decoders/joiners | Not reusable with Parakeet TDT head; direct models below target |
| Graph extraction of causal states | Nemotron already has explicit caches; Unified cache breaks match; Parakeet has no causal graph |
| Near-offline accuracy + lower memory | No official model; Unified is buffered/2.5 GB; Nemotron q8 is ~0.7 GB but lower accuracy; third-party Unified int8 unverified |

---

## 5. Primary sources and unresolved facts

### Primary NVIDIA / paper sources
- **P1** Parakeet‑TDT‑0.6B‑v2 model card: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
- **P2** Parakeet‑TDT‑0.6B‑v3 config/tokenizer/card: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 (config: `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/raw/main/config.json`)
- **P3** Parakeet‑Unified‑En‑0.6B model card: https://huggingface.co/nvidia/parakeet-unified-en-0.6b
- **P4** Andrusenko et al., “Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization,” arXiv:2604.19079: https://arxiv.org/abs/2604.19079 ; HTML: https://arxiv.org/html/2604.19079 (Table 1, §3.1–3.3, §4.3/Conclusion)
- **P5** Nemotron‑Speech‑Streaming‑En‑0.6B card/config/tokenizer: https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- **P6** Nemotron‑Labs‑Unified‑ASR‑0.6B card (incl. “Streaming Inference Limitation”): https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b
- **P7** Nemotron‑3.5‑ASR‑Streaming‑0.6B card/config: https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- **P8** Parakeet‑Realtime‑EOU‑120M‑v1 card: https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1
- **P9** FastConformer‑Hybrid‑Large‑Streaming‑Multi card: https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
- **P10** FastConformer‑Transducer‑Large card: https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large
- **P11** Noroozi et al., “Stateful Conformer with Cache-based Inference for Streaming ASR” (cache-aware FastConformer), arXiv:2312.17279: https://arxiv.org/abs/2312.17279
- **P12** Multitalker Parakeet Streaming 0.6B v1: https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1

### Derived artifacts (not NVIDIA-published; used for token lists/config metadata)
- **D1** sherpa‑onnx Parakeet‑TDT‑v2 export (`tokens.txt`, README): https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2
- **D2** sherpa‑onnx Unified‑En streaming exports (`tokens.txt`; 1120/560/240 ms; int8 variants): https://huggingface.co/csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-streaming-560ms ; https://huggingface.co/csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms ; https://huggingface.co/csukuangfj2/sherpa-onnx-nemo-parakeet-unified-en-0.6b-streaming-240ms
- **D3** ONNX metadata config for Parakeet‑TDT‑v2 (`encoder_hidden_size=1024`, `decoder_layers=2`, `decoder_hidden_size=640`, `features_size=128`, `subsampling_factor=8`): https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/blob/main/config.json
- **D4** sherpa‑onnx Streaming Zipformer EN export: https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26 ; origin: https://huggingface.co/Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17 ; docs: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html

### Unresolved facts / checks before committing
1. **Parakeet‑v2 raw config** is inside the 2.47 GB `.nemo`; layer count/head count were not read from NVIDIA’s actual JSON. `24L` relies on v3 config; `d=1024`, 2×640 decoder, 128 features, x8 are confirmed by D3. Open the `.nemo` config offline to verify once.
2. **Unified‑En XL `d_model`, predictor depth, and official tokenizer files** are inside `.nemo`; token-ID equality with Nemotron comes from D2 vs official Nemotron `tokenizer.json`. The card/paper confirm 24L, 600M, x8, 128 FBanks, BPE 1024, but not XL predictor depth/d_model.
3. **No measured cached-G4 WER exists** in official sources. The Unified paper says cache passing is future work; the Unified‑Labs card says cache-aware decoding degrades accuracy and suggests zero‑R fine-tuning. Stage 1 is therefore an experiment, not a validated conversion.
4. **Third-party sherpa‑onnx Unified streaming exports**: whether “streaming‑560ms” is true cache-aware or a buffered ONNX wrapper, and its Libri90 WER/RTF on your i3, is unverified here (no ORT run). License/provenance should be checked; treat weights as NVIDIA Open Model License derivatives.
5. **Nemotron 560 anomaly**: your 5.520 > 160’s 4.945 contradicts paper Table 1. Confirm lookahead token mapping (`6` vs `1`), chunk construction, and cache reset before using 5.520 as the encoder ceiling.
6. **Unified‑Labs tokenizer** was described as a 25-language shared SentencePiece tokenizer; exact vocabulary size/IDs and whether they equal TDT‑v3’s 8192+BPE are unverified.
7. **Zipformer d_model/WER** and the 114M FastConformer checkpoints’ exact widths were not fetched from their configs; they are already non-viable for head reuse on tokenizer/accuracy grounds, so this does not affect the ranking.
