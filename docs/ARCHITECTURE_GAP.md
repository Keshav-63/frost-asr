# Architecture Gap Analysis — Offline Conformer → Streaming (no training)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Synthesis of: measured replica results (this repo), NeMo/icefall/sherpa source
reverse-engineering, and 15 research agents (simul-whisper, emission policies,
continual transformers, cache-aware export, HF model hunts, quantization,
confidence policies, VAD design, speculative cascade, per-layer surgery).

## 1. Why Zipformer streams and offline Conformer does not (one line)

Zipformer **trains** under the exact chunk masks/causal convs it decodes with —
its inference cache is a truncation of its training graph. An offline Conformer
trains with full bidirectional attention, symmetric conv padding, and
utterance-level normalization, so every streaming conversion trick is a
distribution shift, not a reparameterization. (Icefall Zipformer2 source:
`_get_attn_mask` chunk sampling per batch; `ChunkCausalDepthwiseConv1d`;
`streaming_forward` caches K/V + conv per stack; simulated-vs-chunkwise WER
diff ≤0.06 in published tables = cache is exact.)

## 2. Component-by-component state requirements

| Component | Streaming state needed for exactness | Offline-trained problem |
|---|---|---|
| Mel frontend (STFT) | Overlap buffer (win−hop), hop phase counter | Center-padding at stream start differs; frame-exact with delay + overlap-save |
| Per-feature normalization | Running/global stats — **not causal** | Utterance stats unknowable; causal substitutes measured +16–18% rel WER alone |
| Subsampling convs | Left cache (kernel−1 frames) + stride phase; Zipformer ConvNeXt: 3-frame delay baked in | Symmetric padding trained; phase anchored at utterance start |
| Depthwise conv (k=31) | Post-GLU delay line, 15 frames/layer (symmetric) or 30 (causal); BN must be **eval** (per-chunk train BN = different function) | Right taps trained on future; compounding 15×17=255 frames right reach |
| Rel-pos attention | KV cache + rel-pos table offset bookkeeping (`rel_shift`); NeMo table from signed distances, scoring `((q+u)·k+(q+v)·R[−d])/√d` | Full-utterance softmax calibration; masking renormalizes → shift at every layer |
| FFN / LN / pointwise | None (per-frame) | Streamable exactly |
| CTC greedy head | 1 int (`prev_id` derived from tokens + trailing blanks) + frame offset | Exact chunk-incremental; tail flush mandatory |
| CTC beam | Per-beam scores/hash/last_label/lengths | Exact iff full state carried, no boundary pruning |
| RNNT/TDT | Predictor recurrent state + decoder_out, per hyp | Any repaired frame invalidates all later emissions; **do not stream RNNT head under repair** |
| Whisper decoder | Self-KV cache exact; cross-KV invalidated by encoder changes | Encoder itself non-incremental (30 s pad + abs pos) |

## 3. Gap list (fatal vs recoverable)

- **G1 attention mask training** — FATAL zero-shot at low latency; buffered recompute mitigates.
- **G2 symmetric conv** — FATAL inference-only causalization (NeMo `[30,0]` = lag-shift corruption; centre-truncation discards 48% taps). DCC inference-only = unpublished, expected severe.
- **G5 left-context truncation** — models never trained with mid-sequence starts; sinks help LLMs, unproven frozen ASR.
- **G9 utterance normalization** — causal substitutes measured +16–18% rel (Indic); rolling-window stats reduce but don't eliminate (window norm in ctxwin).
- **Recoverable exactly-with-delay:** conv delay lines (Recipe A: emit only after 255 frames queued — exact but 10 s latency), frontend overlap-save, pointwise ops, CTC greedy state.
- **Recoverable approximately:** buffered window recompute (ctxwin — measured frontier), VAD-segment decode (natural boundaries ≈ training conditions), LA-2/emission policies on windowed decodes.

## 4. The four candidate engines (ranked by measured evidence here)

1. **Context-window commit** (built, `frost/context_engine.py`): short clips ≈offline WER @RTF 0.09; long-form 19.1% @RTF 0.52 (W20/S4). Latency seconds.
2. **Native streaming models** (built, engine v1): Henil (pure Hindi 20.3% smoke, RTF 0.033), Candidate-A Zipformer2 (Hinglish 46.4% MUCS, RTF 0.058). Sub-second, worse WER.
3. **Speculative cascade** — **falsified on MUCS by oracle test** (`scripts/oracle_cascade.py`, MUCS×20): Henil draft 53.2%, Indic offline verifier 49.4%, per-utterance oracle selection only **47.2%** — 2.2 pts max headroom is below selector noise. Selection (not replacement) was the only sane form; even perfect selection isn't worth the second model.
4. **Mixed-context surgery (E1, measured — falsified):** per-layer truncation on the validated replica (MUCS×5): deep-only attnR8 is least-bad (+9.7% rel WER, agree 0.919) but shallow attnR8 costs +42% rel (inverse of the stream-shallow hypothesis), and **every conv surgery (causal/trunc/DCC16/32) collapses WER to 90–100% at any layer range**. Conv right-reach compounding (15×17) dominates; no near-free truncation exists to schedule on. See PHASE1 §8.

## 5. What would actually close the gap (ranked by expected accuracy/compute)

1. **Buffered/VAD hybrid** — **measured, wins**: long10_hi WER **12.36% @ RTF 0.09** (pad 0.4) vs ctxwin 19.1% @ 0.52, offline 9.98%. Session route built (`frost/vad_engine.py`): 13.86% streaming pushes. See CONTEXT_WINDOW §VAD.
2. **Confidence-gated commitment** (Selective-Lookahead transplant): LA-2 ∧ entropy ∧ edge-guard, budget B=1–2. Published: matches static-best WER at ~1/3 median latency (AED system); CTC entropy aggregates beat max-prob ~2× for wrong-word detection (Laptev). First experiment = offline trace-replay diagnostic on MUCS (signal AUC for fixable tokens) — no harness rewrite needed.
3. **History token merging** (quantization agent's only ≥1.28× measured trick): merge history frames harder than current (20%/layer history, 10% current in A-ToMe long-form config). CTC frame-budget risk (Indic ~1.3–1.7 frames/char) — probe with app-level mel pooling first.
4. ~~Per-layer mixed context~~ — **E1 measured the opposite**: shallow truncation is the most damaging; conv surgery collapses everywhere. Dead (PHASE1 §8).

## 6. Explicitly dead ends (measured or published)

- Per-layer mixed-context surgery (E1 measured: conv surgery collapses at any layer range; attn truncation worst in shallow layers; best deep-only R8 still +9.7% rel).
- Mel pooling 2x/3x before encoder (measured MUCSx5 replica: pool2 WER 34.4%->53.3% (+55% rel) for ~4x encoder speedup; pool3 collapses to 94.4%). CTC frame budget cannot spare the frames. History-only pooling untested, expected similar cost on committed context quality.
- Draft+verifier cascade on MUCS (oracle headroom 2.2 pts — below selector noise).
- Stale-state repair / selective refresh (density 100% deep; stale WER +20% rel @4 s).
- Zero-shot cache-aware export masks (published mask-transfer: 5.1→29.5–92.7 WER).
- Continual Transformers stacked (authors: exactness breaks; ≤4% compute at T=250).
- INT4 MatMulNBits on x86 (measured slower than INT8), layer skipping frozen (multi-point WER blowup), magnitude pruning (0× latency).
- Simul-Whisper on Whisper-base (needs torch cross-attention hooks + trained CIF; Base is worst case +37% rel).

## 7. Immediate experiment queue

1. ~~E1 per-layer truncation~~ — **done, falsified** (PHASE1 §8). No schedule to build.
2. ~~Engine bench with/without Frost~~ — **done** (CONTEXT_WINDOW §with-Frost): gate WER-neutral on stable models; CandA gap traced to prior-session normalizer, isolation bench (`experiments/direct_native.py`) run on VM.
3. ~~Oracle cascade test~~ — **done, falsified**: 2.2 pts headroom (see §4.3).
4. **Trace-replay confidence diagnostic:** entropy/LA signals vs fixable-token labels on cached window traces.
5. ~~VAD+ctxwin hybrid prototype~~ — **done**: VAD-segment decode measured (12.36% long10_hi); session route built + benched (13.86%). Boundary-split errors are the residual; ctxwin-inside-segment for >20 s segments is the remaining refinement (force-cut currently hard-splits).
6. **History token-merging probe:** app-level mel pooling on replica (CTC frame-budget risk measured before any engine work).
