# Training-Free Streaming Research — Feasibility and Evaluation Protocol

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

This document is the common scorecard for the Wave-16 external research swarm. It does not
assume that any proposed mechanism works. Its purpose is to reject infeasible ideas cheaply and
prevent another multi-hour run based only on activation metrics.

## 1. Hard target

| Dimension | Target / hard constraint |
|---|---|
| Runtime model | One encoder + TDT/RNNT decoder + joiner; approximately 0.6B or smaller |
| Teacher / second ASR | Offline calibration only; never an inference dependency |
| Word-level lag | 0.30–0.56 s mid-sentence, measured at 1× audio pace |
| Accuracy | Libri90 Whisper-proxy WER <=4.0%; stretch <=3.0%; U24 anchor 2.5302% |
| Compute | E2E RTF <=0.20 target on i3-1115G4, 2 threads |
| Memory | Must run comfortably in 8 GB RAM with one encoder session at a time |
| Reliability | No empty/loop canary failures and no hidden fallback to a second model |
| Training | Zero-backprop laptop track; GPU training is a separately fenced proposal |

A candidate that improves only activation cosine, encoder RTF, or offline WER has not passed the
actual objective. Word timing, final transcript behavior, decoder/joiner compute, and cache memory
are first-class metrics.

## 2. Search-space map

Every proposal must identify its category and why it differs from closed experiments:

1. **Information-preserving graph conversion:** caches, chunk masks, relative positions, convolution
   geometry, and operator transforms that leave weights unchanged.
2. **Weight-space calibration:** linear, low-rank, nonlinear, or dynamical maps folded into the
   existing single model.
3. **Behavior-level calibration:** token logits, durations, emission decisions, or sequence behavior
   rather than intermediate activation matching.
4. **Predictive compensation:** estimation of a sufficient future summary from causal states; must
   beat the already-failed single-shot linear forecast and mean baseline.
5. **Component surgery:** encoder/decoder/joiner/tokenizer/front-end replacement or compatible
   cache-aware conversion of a real open-source sibling.
6. **Decoding and commitment:** stable-prefix consensus, adaptive horizons, revision probabilities,
   duration-aware emission, and cache sharing across previews.
7. **Compute/memory restructuring:** pruning with reconstruction, low-rank graph factorization,
   cache compression, adaptive depth, frame-rate changes, and CPU operator optimization.
8. **Native smaller replacement:** a real open-source streaming checkpoint only if it can improve
   the measured WER/lag/RTF Pareto frontier rather than merely trade one dimension for another.

## 3. Mandatory feasibility questions

Before ORT evaluation, every candidate must answer:

- **Identifiability:** What information missing from the causal input is the method claiming to
  reconstruct, and why is that reconstruction possible from past states?
- **Objective:** Why should improving this objective improve TDT emissions rather than only features?
- **Generalization:** How many independent clips inform each fitted parameter? What regularization
  and held-out split prevent the tiny-CORP failure?
- **Runtime:** Which exact tensors/nodes change? Is anything added at inference? Can it be folded?
- **Latency:** Which component determines algorithmic lag: lookahead, buffering, commitment rule,
  decoder duration, or recomputation? Give the lower bound, not just the chunk size.
- **Compute:** Count extra encoder passes, decoder joins, cache copies, adapter FLOPs, and memory
  traffic. A 160 ms chunk does not imply low CPU cost.
- **Compatibility:** For surgery, verify tokenizer IDs, blank ID, d_model, frame subsampling,
  feature normalization, decoder type, tensor shapes, and license before any accuracy run.

## 4. Staged protocol

### Stage A — Static and numerical sanity (minutes, no corpus gate)

- Verify graph validity, tensor shapes, quantization scales/zero points, and cache geometry.
- Prove the unmodified/folded model's **offline-control behavior** before measuring causal WER.
- Check tokenizer/blank/joiner compatibility for component surgery.
- Estimate peak RSS and serialized artifact size before writing large files.
- Kill immediately on shape/lineage mismatch, invalid offline parity, or an unavoidable second model.

### Stage B — Mechanism screening (small, paired, early-abort)

- Use disjoint calibration, development, and screening clips; never fit on Libri90/long27/TV/canaries.
- Include short and long clips and at least one difficult clip; two clips are a transcript sanity
  check only, not corpus evidence.
- Compare against both raw causal and the unchanged U24/offline control on the same clips.
- Measure text, insertions/deletions/substitutions, empty outputs, loops, activation/error metrics,
  wall time, and memory.
- Early-abort on consecutive empty/gibberish outputs, broken offline control, or clearly impossible
  compute. Do not continue only because cosine improved.
- A screen passes only with a material transcript improvement and a credible route to RTF <=0.20.

### Stage C — Libri90 gate

- Run only after Stage B passes.
- Report pooled Whisper-proxy WER with paired U24 comparison, collapse count, TTFT, mutable and
  committed lag, p50/p95, encoder and E2E RTF, and peak RSS.
- Hard research gate: WER <=4.0%, R<=7 frames or equivalent <=0.56 s algorithmic lookahead, zero new
  canary collapses, and a plausible paced RTF path.
- Do not change default U24 based on a subset or a mutable-preview result.

### Stage D — Full promotion

- Full LibriSpeech clean/other, long-form, TV, canaries, and 1× paced audio.
- Full-Libri significance testing and zero-regression requirements from the master plan.
- One exported single-model artifact; rejected model files deleted after JSON evidence is saved.
- Full pytest and live-server/UI validation, including revision IDs and retraction behavior if
  provisional text is used.

## 5. Required evidence table for every research proposal

| Field | Required answer |
|---|---|
| Mechanism and equation | Exact, not a method-family name |
| New information / assumption | Why it can recover or avoid future context |
| Calibration or training | Closed-form / GPU / hybrid; clips and parameters |
| Runtime delta | Nodes, parameters, FLOPs, memory, decoder joins |
| Offline-control prediction | Exact expected behavior |
| Falsifiable screening prediction | Numeric threshold and sample |
| Immediate kill condition | Explicit |
| Difference from negative ledger | Minphase, PC-Softmax, tiny CORP, merging, forecast, etc. |
| Primary sources | Paper/official repository/model-card links |

## 6. Current decision discipline

The tiny Causal-CORP result rejects the exact 2-train/1-dev configuration; it is not proof that all
closed-form or distillation methods are impossible. Conversely, early activation gains and accurate
mutable previews are not evidence of a shippable committed-text model. The next experiment must be
selected by expected improvement on the **combined WER + lag + RTF frontier**, not by novelty alone.
