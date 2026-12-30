---
title: "Frost Q8/A6: Better Accuracy Without Slowing the Fast Visible Preview"
subtitle: "Self-contained evidence, literature, negative-results ledger, and research protocol for a frontier model"
date: 2026-12-29
snapshot_commit: f575841
branch: frost-dual-state-streaming
repository_root: "C:\\Users\\Keshav suthar\\AppData\\Local\\Temp\\opencode\\worktrees\\frost-dual-state-streaming"
research_status: "Read-only synthesis of saved artifacts and external primary sources; no new ASR inference and no locked evaluation"
---

# Frost Q8/A6: Better Accuracy Without Slowing the Fast Visible Preview

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **How to use this file:** give the entire Markdown document to the frontier model, together with access to this repository if possible. It is both a research prompt and an evidence packet. A text-only model can reason about it; a tool-using model can verify the artifacts, perform the zero-ORT analyses, and execute explicitly authorized experiments.
>
> **Central distinction:** the current system has a fast **revisable preview**, a slower **stable committed transcript**, and a **final transcript**. Improving final accuracy after the preview is plausible. Guaranteeing U24-quality immutable words at preview time is a different and unsupported claim.

---

## 0. Instruction to the frontier research model

You are asked to conduct rigorous, adversarial, source-verified research, not to sell an architecture and not merely to restate this packet.

### Research question

> How can Frost improve stable and/or final recognition accuracy while preserving the current Q8/A6 fast visible preview—E14 = 1.12 s total encoder window, measured model-clock preview lag 0.313 s p50 / 0.48865 s p95—without training, a second ASR model, a runtime teacher, or an additional encoder pass on the preview path? If that is insufficient, what is the smallest conditional same-model extra-compute mechanism that improves final accuracy while leaving preview behavior unchanged?

### Required behavior

1. **Verify before extending.** Read the primary local artifacts listed in §14. Where older plans conflict with newer measurements, the newer primary artifact wins.
2. **Separate three outputs:** revisable preview, immutable/stable committed text, and authoritative final text. Never transfer a result measured for one state to another.
3. **Separate evidence types:** label every claim `MEASURED`, `RECOMPUTED`, `DERIVED`, `HYPOTHESIS`, or `PROPOSED`. Do not turn arithmetic or a literature result into a Frost measurement.
4. **Do not confuse terminology:** Frost `Q8/A6` means **8 core encoder frames and 6 lookahead frames**. It does **not** mean 8-bit weights and 6-bit activations. `U24` means Q16/A24, not a 24-bit model.
5. **Respect metric boundaries:** official OASR WER, legacy Whisper-normalized WER, `frost.wer`, raw HF WER, CER, preview survival, PWER, UPWR/UPSR, model-clock lag, paced wall lag, and acoustic word-end lag are different quantities.
6. **Do not run locked evaluation.** Do not load or run locked Libri90, long27/long47, TV, canary, `u24_paced22`, or other fenced sets. Historical reports may be read as evidence. Use the declared `dev_screen` protocol for new authorized screen experiments. A production claim would require a separately authorized, frozen, one-shot evaluation outside this task.
7. **Start with zero-ORT work.** Produce the paired error atlas and the preview-to-stable oracle headroom analysis before requesting inference.
8. **Treat oracle outputs as controls only.** References, U24 transcripts, offline transcripts, and “choose whichever has lower WER” rules may never enter a deployable runtime trigger.
9. **Preserve preview deadlines.** For final-only refinement, schedule work after the last preview/EOS. For online refinement, due preview work has priority; measure p50/p95/max lag and backlog rather than average RTF alone.
10. **Search primary external sources.** Use papers and official NeMo/Riva/sherpa-onnx documentation for load-bearing external claims. Recent arXiv preprints are directional evidence, not settled consensus.
11. **Include negative and contrarian results.** A failed oracle is valuable. Do not hide per-clip regressions behind a pooled WER improvement.
12. **Do not call ITN acoustic accuracy.** Number formatting, punctuation, casing, currency, or lakh/crore presentation is a separate display task and cannot recover a word the acoustic model did not recognize.

### Required research deliverables

- A claim-by-claim verification table with source paths/URLs and any corrections to this packet.
- A paired 30-row Q8/A6-versus-U24 error atlas: edits, locations, preview horizon, error concentration, and likely mechanism.
- A zero-ORT oracle: how many stable errors are actually recoverable from already-computed preview tokens?
- A ranked Tier A/Tier B decision matrix with expected mechanism, cost, latency affected, evidence strength, and kill criterion.
- An all-rescue oracle design for delayed same-model U24 and same-model whole-utterance refinement, followed—not preceded—by a causal selective trigger design.
- A pre-registration manifest before any new inference: exact arms, data keys, hashes, controls, repetitions, statistical analysis, and stop rules.
- A final honest answer stating what is proven, what remains untested, and whether the evidence supports continuing.

If tools are available, execute only the read-only/zero-ORT stages initially. Ask for explicit authorization before ASR inference, graph changes, long runs, or any evaluation outside `dev_screen`.

---

## 1. Executive answer

### 1.1 What is most promising

The strongest research direction is:

```text
Keep the existing Q8/A6 fast preview unchanged
                    │
                    ▼
       Measure confidence/disagreement/frontend risk
                    │
                    ▼
 Conditionally refine uncertain spans, pauses, or EOS using
 the SAME frozen model with more right context or whole-utterance context
                    │
                    ▼
       Emit an explicitly separate refined final transcript
```

This is **Tier B**: it permits extra same-model encoder computation away from the preview path. It does not improve already-committed immutable words unless the output contract explicitly allows revision. It increases finalization latency and compute, and a selective trigger can miss errors or make some clips worse.

Before building that router:

1. Run the **zero-ORT preview-rescue oracle** to learn whether existing A6 preview tokens contain useful stable corrections for free.
2. Run an **all-U24 EOS refinement control** and require exact reproduction of the saved U24 control on the same 30 clips.
3. Test the simplest causal selective rule next: **confirmed-Z1-only final refinement**. The two flagged rows hold 11/26 Q8/A6 edits; U24 substitution on exactly those rows gives a derived 18-edit / 2.8125% oracle. Require the other 28 rows to remain exact and measure the actual refined output rather than claiming the projection.
4. Optionally measure a **same-model whole-utterance offline control** on `dev_screen` as another ceiling; do not assume it is universally better because refinement changes both geometry and normalization.
5. Only then evaluate broader frozen causal triggers and report missed rescues, false rescues, per-clip regret, final lag, and extra encoder fraction.

### 1.2 What strict Tier A can realistically do

Under the strict rule—no extra encoder pass anywhere, no training, no second ASR/teacher—the plausible gains are mostly:

- repairing live-audio ingestion, resampling, channel selection, and browser-DSP inconsistencies;
- detecting collapse and preventing unsafe output;
- testing whether already-computed preview tokens can recover a small number of stable deletions;
- improving commitment stability and revision behavior;
- validating feature normalization and decoder instrumentation;
- bounded decoder-side experiments, although prior corrected TDT beam search found essentially no upside.

These are worthwhile, but **there is no current evidence that Tier A can close the full 2.5-point dev-screen WER gap to U24**. Cached E14 activations do not contain the future acoustic evidence available to E40.

### 1.3 What must not be promised

- No promise of U24-level immutable words at 0.313 s median preview lag.
- No claim that the 1.12 s window itself is measured acoustic word latency.
- No claim that 83.67% preview token survival is preview accuracy.
- No claim that a lower RTF in a separate run was caused by preview.
- No production accuracy, live-microphone, or acoustic-latency claim from the 30-clip developer screen.
- No assumption that all-refine or adaptive rescue is monotonically beneficial; prior Frost refinement helped some utterances and hurt others.

### 1.4 Can a frontier model do this deep research?

**Yes, if it has repository and web/tool access.** It can verify the evidence, perform the zero-ORT oracle analyses, conduct primary-source research, design and—when authorized—execute the staged experiments. A text-only model can produce a strong plan but cannot honestly claim to have verified files or measured new results.

The model cannot remove the information-theoretic limitation: future audio not present in E14 cannot be reconstructed reliably by confidence rules, formatting, or decoder tricks. Its job is to quantify recoverable headroom and find the cheapest safe operating point, not to guarantee a predetermined success story.

---

## 2. Non-negotiable contracts and definitions

### 2.1 Research tiers

| Tier | Allowed | Not allowed | Claim enabled |
|---|---|---|---|
| **Tier A** | Frozen weights; one ASR model; existing encoder pass; decoder-only replay; deterministic reconciliation; frontend/normalization diagnostics; lightweight VAD as a segmenter; same-pass graph probes with full revalidation | Training; second ASR; runtime teacher; any additional encoder pass; oracle features at runtime | Possible stable/final improvement within existing representations; no guaranteed U24 parity |
| **Tier B** | Tier A plus conditional **same-model** encoder recomputation for uncertain spans, pause refinement, or EOS/final refinement | Training; second ASR; runtime teacher; slowing or contaminating the preview; silently rewriting committed history | Better delayed final text, or better stable text only with explicit holdback/waiting |
| **Out of scope by default** | — | GPU/NeMo training, Kaggle, second ASR, speculative draft ASR, trained cache-aware conversion, second encoder/decoder stack | Literature comparator only |

The original preview constraint remains absolute: **no extra encoder pass for preview**. Tier B is a separately labeled relaxation for stable/final recovery, not permission to put another encode on the preview path.

### 2.2 Three output states

| State | Current meaning | Accuracy/latency evidence |
|---|---|---|
| `preview_updated` | Revisable early text decoded from the six already-computed lookahead rows | Fast model-clock appearance; survival/retraction measured; preview-word WER unmeasured |
| `words_committed` | Stable append-only TDT output from the eight core rows | 4.0625% OASR WER on dev-screen; stable model-clock lag measured |
| `segment_finalized` | Authoritative final segment in the current Q8/A6 worker | Currently identical to the saved stable baseline; no new refinement gain |

A future refined final state must be explicit, for example `final_refined` or `final_replace`. Stable text must never be silently rewritten.

### 2.3 Geometry and time

- One encoder frame = **80 ms**.
- Q8/A6: `Q=8` core frames = **0.64 s**; `A=6` right-lookahead frames = **0.48 s**; `E=Q+A=14` = **1.12 s**.
- U24: `Q=16` = **1.28 s**; `A=24` = **1.92 s**; `E=40` = **3.20 s**.
- U24 therefore has **1.44 s more right context** than Q8/A6.
- Both compared configurations use `L=128` left-attention frames and `W=128` bounded KV frames = **10.24 s** each.

**E14 is an input window, not a complete latency measurement.** Actual visible delay also depends on token position, frame quantization, compute, pacing, server/SSE/browser work, and the reference clock.

### 2.4 Clock and scorer discipline

| Quantity | Required interpretation |
|---|---|
| `model_clock` lag | Derived from model/token frame timestamps; useful diagnostic, not independent acoustic word-end lag |
| Paced wall/audio ratio | Includes real-time sleeps and sequential work; unpaced compute timestamps cannot become stream latency |
| Acoustic lag | Requires a candidate-independent frozen reference-word timeline and actual commit/display timestamps |
| DOM-visible lag | Requires capture, receipt, decode, SSE, browser receipt, and actual DOM-update timestamps |
| Official OASR WER | `EnglishTextNormalizer` + KaldiAlign with compound merging; pooled edits/reference words |
| `frost.wer` CER | Internal diagnostic calculated on normalized characters; not official OASR CER |
| Token survival | Agreement with later committed tokens; not correctness against a reference |
| Visible-word retraction | SequenceMatcher deletion/replacement between actual visible snapshots; not PWER or WER |
| ITN/formatting score | Presentation quality only; never a substitute for acoustic ASR accuracy |

The authoritative scoring rules are in `docs/wave17_research/EVALUATION_CONTRACT.md`.

---

## 3. Frost architecture relevant to this decision

### 3.1 Model and frontend

```text
16 kHz mono PCM
  │  128-bin Slaney log-mel, 10 ms hop, pre-emphasis 0.97
  ▼
Geometry-aligned block-causal running Welford normalization
  │  U24: 128/192/256/320 mel frames, then every 128
  │  Q8/A6: 48/112 mel frames, then every 64
  ▼
Frozen int8 Parakeet-TDT-0.6B-v2 FastConformer encoder
  │  24 layers, d_model=1024, 8 heads, relative-position attention
  │  macaron FFN, depthwise convolution, 8:1 subsampling
  ▼
Incremental greedy TDT
  │  1,024 SentencePiece pieces + blank ID 1024
  │  five duration choices; predictor LSTM state carried across chunks
  ▼
Preview / committed / final event streams
```

Important implementation facts:

- `frost/stream/stateful_encoder.py` is the main streaming engine.
- `frost/stream/lookahead_preview.py` implements speculative preview, survival, and final-identity helpers; `experiments/exp1a_lookahead.py` contains the lookahead-row capture lineage.
- Subsampling carries an eight-mel-frame left cache.
- Each layer carries a four-frame convolution state and bounded KV state.
- The default exact graph optimizations are in-memory transformations; model weights remain frozen.
- U24 whole-file fallback/final refinement can use utterance normalization, which is not causal and is a separate condition from running normalization.
- Reference hardware for historical timing is an Intel i3-1115G4, 2 ORT threads, 8 GB RAM, Windows, ORT 1.22.0. Timing on another host or runtime is not directly interchangeable.

### 3.2 Current Q8/A6 dual-state path

```text
One E=14 encoder evaluation
        │
        ├── rows 0..7: eight core rows
        │       └── ordinary stable incremental TDT
        │             └── words_committed / segment_finalized
        │
        └── rows 8..13: six lookahead rows
                ├── snapshot stable TDT state
                ├── speculative preview TDT decode
                ├── restore exact stable TDT state
                └── preview_updated only
```

Proof and implications:

- There is **no additional encoder pass** for preview.
- The preview cannot modify stable join statistics, token state, collapse statistics, or final output.
- Across 30 clips, final text, token IDs, and emission frames matched the saved Q8/A6 baseline **30/30 exactly**.
- Preview adds decoder work: **0.540053 s total** across the evaluation, approximately **0.00225 RTF** over the audio. This is not zero compute, but it is not another encoder evaluation.
- The current live worker is a final-pass-off Q8/A6 architecture. It must not be assumed to inherit the older U24 session's mature collapse rescue/final-pass safety behavior.
- The measured Q8/A6 point uses **all-chunk mean halo**, `chunk_full` attention with lookahead keys visible, L128/W128, and the geometry-specific `running_aligned_Q8_A6` schedule (48, 112, then every 64 mel frames). Its graph options are `linpos_cache`, `linpos_pt`, `dw_exact`, `nomask`, `pre_nomask`, and `conv_halo`; rescue and final pass are off.

Primary sources:

- `frost/stream/dual_state_live.py`
- `experiments/frost_q8a6_dual_state_preview.py`
- `experiments/frost_dual_state_live_server.py`
- `results/frost_q8a6_dual_state_preview.json`
- `docs/frost_dual_state_preview/VALIDATION_REPORT.md`

### 3.3 U24 comparison configuration

The same-screen U24 control uses Q16/A24, E40, zero convolution right-padding, L128/W128, aligned running normalization, and incremental greedy TDT. Q8/A6 uses mean halo. Thus the current comparison changes **both geometry and halo**; it does not isolate A24 as the sole cause of the accuracy difference.

The older U24 ecosystem includes:

- Z1 speech-active zero-token/collapse detection;
- rewind rescue with snapshot/restore and mean-halo quarantine;
- whole-file fallback and zero-output guard;
- stop-time final-pass modes (`off`, `auto`, `always`, `smart`, `digit`);
- explicit streaming-final versus refined-final events in the older live server.

Those mechanisms are evidence and reusable design knowledge, not proof that the new Q8/A6 worker already has them.

The older M8/U8 provisional-display system used a separate display-only encoder stream on the same ORT session. The current dual-state design is materially different: it reuses the six E14 lookahead rows and therefore avoids that extra preview encode.

### 3.4 Frontend and current browser risks

The current browser/server path deserves an accuracy audit before exotic model surgery:

- Browser capture may run at 44.1 or 48 kHz even when 16 kHz is requested; the actual context rate is transmitted.
- The server resamples requests independently. Stateless short-request `resample_poly` can differ from a stateful stream or whole-file reference at boundaries.
- A linear-interpolation fallback can alias and must not silently count as equivalent operation.
- AudioWorklet, ScriptProcessor fallback, and file playback currently select channel 0. Right-channel-only speech can be lost; naïve downmixing can cancel out-of-phase speech.
- The worklet-failure microphone fallback may reacquire with different browser processing defaults. Echo cancellation, noise suppression, AGC, device, sample rate, and channel count must be logged from actual `MediaTrackSettings`.

Relevant files:

- `web_ui/dual_state_live.js`
- `web_ui/frost-capture.worklet.js`
- `experiments/frost_dual_state_live_server.py`
- `scripts/mic_client.py`

An informal local diagnostic illustrates why ingestion must be checked first: `C:\\Users\\Keshav suthar\\Downloads\\Prajwal audio.wav` is **41.8987 s, stereo, 48 kHz**, while the problematic earlier session processed **117.9 s**. Controlled replay finished at **41.9 s** with plausible file content. That earlier session is not clean evidence for a numeric-recognition defect; additional or different audio was present. This is not a `dev_screen` accuracy result. Do not silently turn “corrode/corro” into “crore” without acoustic evidence.

---

## 4. Current measured baseline

### 4.1 Same-screen Q8/A6 versus U24

**Dataset:** the same 30 `dev_screen` clips, **239.86 s**, **640 reference words**. Two ORT threads. Primary accuracy is official pooled OASR WER.

| Metric | Q8/A6 | U24 control |
|---|---:|---:|
| Geometry | Q8/A6, E14 | Q16/A24, E40 |
| Halo | Mean | Zero-pad |
| **Official OASR WER** | **4.0625%** | **1.5625%** |
| Total word edits | **26** | **10** |
| Substitutions / deletions / insertions | 14 / 11 / 1 | 8 / 1 / 1 |
| **`frost.wer` CER, recomputed** | **2.398362%** | **0.526470%** |
| `frost.wer` WER, diagnostic only | 4.9922% | 2.340094% |
| Empty outputs | 0 | 0 |
| Loop-4-gram detections | 0 | 0 |
| Confirmed Z1/collapse rows | **2** | **0** |
| Compute RTF in this Step-3 control | **0.21565** | **0.31145** |
| Pacing | Unpaced | Unpaced |
| Comparable wall/acoustic word latency | **Not measured** | **Not measured** |

Source: `results/wave17_step3_small_e_baseline.json`.

The CER values were recomputed from saved references and hypotheses with `frost.wer.corpus_cer`; they are not official OASR CER fields. The OASR gap is **16 edits = 2.5 percentage points**. Ten extra deletions and six extra substitutions explain the gap; insertions are equal. One reference word on this set is **0.15625 percentage points**, so one- or two-edit changes are weak evidence.

The split is 20 test-clean clips / 439 OASR words and 10 test-other clips / 201 words:

| Subset | Q8/A6 edits / WER | U24 edits / WER |
|---|---:|---:|
| Clean | 14 / **3.18907%** | 5 / **1.13895%** |
| Other | 12 / **5.97015%** | 5 / **2.48756%** |

The errors are highly concentrated:

| Clip | Q8/A6 edits | U24 edits | Safety evidence |
|---|---:|---:|---|
| `test-clean:1460` | **9** (2S/7D) | 3 | Confirmed Z1 alert; partially truncated/substituted, not empty |
| `test-other:656` | **5** (3S/1D/1I) | 4 | Not flagged |
| `test-other:550` | **3** (2S/1D) | 0 | Not flagged |
| `test-other:534` | **2** (1S/1D) | 0 | Confirmed Z1 alert; partially truncated/substituted, not empty |

The top three rows contain **17/26 = 65.4%** of Q8/A6 edits. The two confirmed Z1 rows (`1460`, `534`) contain **11/26 = 42.3%**. Both ran with rescue/final pass off. Replacing only those two Q8/A6 hypotheses with the saved U24-control hypotheses would leave **18/640 edits = 2.8125%**, a **DERIVED oracle projection**, not a measured refinement result.

Q8/A6 4.0625% OASR is **not a gate pass**: it was a diagnostic configuration, `feasible_candidate_found=false`, and it was not selection/locked-eval allowed. The old ≤4% target belonged to a different legacy scorer, under which Q8/A6 was 5.0%.

The compute RTF values belong to this unpaced control. They do not supply a real-time latency comparison and should not be mixed with different full-Libri or paced harnesses. In particular, Step 3 was assembled from checkpoint rows with `runtime.ort_version=null` and `heavy_lock_asserted_for_all_ort_phases=false`; its row timings are host/load-affected. **Do not use 0.21565 versus 0.31145 as a clean Q8/A6-versus-U24 speed ratio or as current production speed.** Use the paced Q8/A6 artifact for its ORT/lock/pacing provenance; no equivalent same-screen paced U24 latency artifact exists.

### 4.2 Q8/A6 stable and preview measurements

| Measurement | Saved Q8/A6 paced baseline | Current dual-state run |
|---|---:|---:|
| Official OASR WER | 4.0625% | 4.0625% |
| Compute RTF | 0.141553 | 0.133607 |
| Paced wall/audio ratio including sleeps | 1.022868 | Not the same measurement |
| Stable model-clock lag p50 | 0.806 s | **0.805 s** |
| Stable model-clock lag p95 | 1.11645 s | **1.115 s** |
| Final text/token/frame identity | Reference | **30/30 exact** |

The small timing differences are separate-run variation, **not a preview-caused speedup**.

Current preview diagnostics:

| Metric | Result |
|---|---:|
| Preview lag p50 / p95, model clock | **0.313 / 0.48865 s** |
| Preview events / tokens | 386 / 888 |
| Empty preview events | 42 |
| Actual next-core frame coverage | **2107/2774 = 75.955%** |
| LCS token survival against later committed tokens | **743/888 = 83.67%** |
| Changed visible snapshots | 343/386 |
| Retracted visible words | 386 across 5,803 previous changed-snapshot words |
| Visible-word retraction rate | **6.65%** |
| Preview-word WER | **Null—not measured** |

Supplementary recomputation from the event records using the repository's linear percentile helper:

| First non-empty token per clip | p50 | p95 |
|---|---:|---:|
| First preview token | 0.148 s | 0.243 s |
| First committed token | 0.627 s | 0.72355 s |

These are model-clock event diagnostics, not acoustic or browser-visible latency.

### 4.3 Horizon tradeoff

Horizon 0 is closest to the unreliable right edge; horizon 5 is furthest from it. Survival at row `h` is reported cumulatively for tokens at horizon ≥ h.

| Exact horizon | Tokens | Preview lag p50 | Preview lag p95 | Survival at horizon ≥ h |
|---:|---:|---:|---:|---:|
| 0 | 101 | 0.085 s | 0.119 s | 83.67% |
| 1 | 135 | 0.164 s | 0.202 s | 87.17% |
| 2 | 159 | 0.244 s | 0.281 s | 90.18% |
| 3 | 168 | 0.324 s | 0.360 s | 93.71% |
| 4 | 171 | 0.405 s | 0.4395 s | 95.69% |
| 5 | 154 | 0.484 s | 0.5197 s | 96.75% |

This table does **not** justify silently dropping low-horizon tokens and calling the result the same preview. Filtering changes coverage, timing, and revision behavior. Horizon-5 survival is based on only 154 tokens and is not WER.

Sources:

- `results/wave17_step3_q8a6_paced.json`
- `results/frost_q8a6_dual_state_preview.json`
- `docs/frost_dual_state_preview/VALIDATION_REPORT.md`

### 4.4 Robustness warning from the Q8/A6 canary harness

On a separate historical 12-clip collapse-heavy canary harness, using a different legacy WER/scoring protocol:

| Arm | WER | Collapse detections |
|---|---:|---:|
| Q8/A6 zero-pad | 41.59% | 9/12 |
| Q8/A6 mean-halo | **7.94%** | **5/12** |

Mean halo dramatically improved token WER but did not solve collapse behavior. Do not compare 7.94% numerically with 4.0625% OASR on dev-screen; the datasets and metrics differ. The transferable conclusion is that **30 ordinary dev-screen clips do not establish long-form Q8/A6 safety**.

Source: `docs/wave15_sprint/exp2e_results.md`, `results/exp2e_tiny_canaries.json`.

### 4.5 Larger U24 and same-model reference evidence

These results are included to understand Frost's mature accuracy/recovery mechanisms. They are **not same-screen Q8/A6 numbers**.

#### Full LibriSpeech U24, 5,559 utterances, 10.745 hours

Historical full-set runs used true chunked streaming, running normalization, two threads, and collapse fallback. The following WER/CER values are **legacy Whisper-normalized pooled metrics**, not the dev-screen OASR metric. **No full-LibriSpeech streaming OASR rescore is available**; the full-set OASR value below applies only to the separate same-model offline reference. Libri90/180 and many Wave-9–11 subsets instead used utterance normalization, so subset and full-set values must retain their protocol labels.

| Output | Clean WER | Other WER | Combined WER | Combined CER |
|---|---:|---:|---:|---:|
| Baseline effective text, including fallback | 1.866% | 3.596% | **2.730%** | 0.996% |
| Pure streaming before fallback | 2.436% | 3.885% | **3.159%** | 1.447% |
| `final_pass="smart"` effective | 1.726% | 3.346% | **2.535%** | 0.902% |

Additional measured facts:

- Baseline end-to-end RTF **0.1460**, encoder RTF **0.1339**, decoder RTF **0.0035**.
- Baseline model/token-lag diagnostic p50/p95 approximately **2.25/3.05 s**; this is not a same-screen U24 measurement or independent acoustic alignment.
- A separate paced 22-utterance U24 run measured TTFT p50/p95 **3.391/3.620 s**, token lag **2.585/3.284 s**, and compute RTF **0.1763**. It is a different subset/protocol.
- Smart refinement helped 274 utterances (−388 edits), hurt 133 (+182), and left 2,063 neutral: net −206 edits. Refinement is not uniformly beneficial.
- Full-Libri `rescue=auto` later completed with **31 rescued utterances, zero whole-file fallbacks, and zero text changes on 5,528 non-fallback utterances**. Effective combined Whisper WER was **2.73429%**. Its RTF 0.19374 came from a different/host-affected run and is not a clean rescue speed delta.

Sources:

- `docs/LIBRI_FULL_BENCH_REPORT.md`
- `docs/LIBRI_FULL_BENCH_SMART_REPORT.md`
- `docs/LATENCY_SWEEP_REPORT.md`
- `docs/wave15_sprint/paced_results.md`
- `results/libri_full_bench_fixed.json`
- `results/libri_full_bench_smart.json`
- `results/libri_full_rescue.json`
- `results/libri_full_rescue_verify.json`
- `docs/wave15_sprint/WAVE15_STATUS_REPORT.md`

#### Same-model whole-utterance int8 reference

A full-Libri single-shot encode + batch TDT reference with utterance normalization measured:

| Metric | Clean | Other | Combined |
|---|---:|---:|---:|
| Whisper-normalized WER | 1.6943% | 3.2021% | **2.4471%** |
| Whisper-normalized CER | 0.5070% | 1.1910% | **0.8434%** |
| Official OASR-component WER | 1.3472% | 2.8141% | **2.0795%** |

RTF was **0.0634** in that offline batch-like whole-utterance protocol. This is an accuracy/reference ceiling for a different output path, not a streaming latency result and not a dev-screen Q8/A6 result.

Sources: `results/libri_full_offline_int8.json`, `results/libri_full_offline_int8_verify.json`, `docs/wave15_sprint/task02_offline_libri.md`, and `docs/wave15_sprint/WAVE15_STATUS_REPORT.md` §2.

#### Earnings22 final-pass evidence

On 341 long/noisy finance chunks from six parents, official OASR pooled/duration-weighted results included:

| Path | OASR pooled / duration-weighted WER | Interpretation |
|---|---:|---|
| U24 baseline effective | 7.645 / 7.663% | Fallback-based baseline |
| Same-model whole-chunk offline | 7.281 / 7.294% | Helps overall but can hurt a parent |
| `final_pass="digit"` | **7.184 / 7.203%** | Selective refinement beat always-refine |
| Digit + display text views | 7.112 / 7.130% | Includes post-processing; not pure acoustic gain |

The digit gate improved every parent in the reported rescore. A paired 40-chunk/two-repetition timing check measured RTF **0.15781 → 0.19356**, +22.66% wall, for digit refinement. The combined text views are presentation/post-processing and must not satisfy an acoustic-improvement gate.

Sources:

- `results/earnings22_digit_bench.json`
- `results/earnings22_digit_official.json`
- `results/earnings22_digit_views_official.json`
- `results/earnings22_digit_paired_timing.json`
- `docs/EARNINGS22_AA_REPORT.md`
- `docs/wave15_sprint/WAVE15_STATUS_REPORT.md` §2

**Research implication:** delayed same-model refinement has real Frost precedent, but trigger choice and per-domain regret matter more than the naive statement “offline is always better.”

---

## 5. Why accuracy is lost at E14

### 5.1 Missing right context is not a decoder-formatting problem

A6 supplies 0.48 s of right acoustic context; A24 supplies 1.92 s. Words whose identity depends on later coarticulation, following phonemes, pauses, or syntactic context can be fundamentally ambiguous at the earlier cutoff. Once stable text is immutably committed, later evidence cannot correct it without a revision contract.

Confidence estimation can indicate uncertainty; it cannot reconstruct the missing signal.

### 5.2 Convolution right-edge corruption

Historical component analysis found:

- The FastConformer depthwise convolution has kernel 31; in the streaming graph, each chunk's right edge supplies four zero-padded future taps per layer.
- Across 24 layers, the contaminated suffix grows approximately `4 × (layer_index + 1)` frames.
- Exact convolution-cone coverage would require A96, although the later A96 experiment still did **not** prove exact offline hidden/token identity.
- Historical contamination estimates were 87.5% of core-row/layer pairs at A6 versus 68.8% at A24. U24 works because corruption is attenuated, not because it is absent.
- Mean halo reduced activation error relative to zero fill (MSE ratio about 0.637) and rescued some collapse probes, but WER-optimal is not MSE-optimal. Always-on halo regressed effective Earnings22 accuracy, and Q8/A6 mean-halo still had 5/12 canary collapses.

Sources: `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` §5.1–§5.4; `docs/wave13_research/02_component_layer_math_model.md`; `docs/wave13_research/05_500ms_latency_frontier.md`; `docs/wave15_sprint/exp3a_q32_q24_results.md`; `docs/wave15_sprint/exp3a_q16a96_results.md`.

### 5.3 Attention also wants future context

The historical head analysis reported 162/192 heads with far-right attention reach (`R98 ≥25` frames) and substantial future-attention mass across layers. Masking or truncating right context therefore changes encoder representations, not merely the time at which an otherwise identical token is displayed.

Re-decoding E14 activations cannot recreate E40 activations. Nor can a virtual mean key be assumed to replace missing attention content: the virtual Mean-KV route was structurally blocked, and PC-Softmax/Mean-Field failed its accuracy gate.

### 5.4 Recursive state and cascade effects

Low-lookahead streaming writes convolution and KV state that later chunks consume. A locally helpful retry can therefore change subsequent non-retried chunks. Wave-10 measured exactly this problem:

- Offline chunk-splice estimates differed from actual integrated runs for 13/90 utterances.
- Some non-retried chunks changed after earlier retries.
- One causal A20→A24 router introduced a new long-clip collapse.
- Chunk-level causal feature CV AUC was only about 0.61, and neither selected router reached U24 parity.

Therefore **offline splicing is not evidence of integrated rescue safety**. Every candidate must be tested in its real stateful stream, with exact identity on non-triggered paths.

Source: `docs/WAVE10_SELECTIVE_REPORT.md` §2.3–§3.

### 5.5 Normalization is a second independent variable

Running block-Welford and whole-utterance normalization are different input transforms. Final refinement often changes both geometry and normalization, so its gain or regression cannot automatically be attributed to longer context alone.

Historical facts:

- Per-frame Welford caused catastrophic empty outputs and was replaced by aligned block-causal Welford.
- Leading silence can materially change running normalization.
- BO-CMVN as implemented failed its gate.
- Full-Libri smart refinement had 133 regressions, motivating normalizer-aware refinement research.

Any rescue oracle must pin and report the normalizer, mel schedule, halo, geometry, graph options, and TDT state contract.

### 5.6 TDT duration confidence does not create acoustics

TDT predicts token and duration distributions. Durations control frame skipping/alignment; they do not encode unheard future audio. Historical duration-head confidence was high, and a corrected frame-synchronous beam implementation still saved at most one edit in its gate. Duration/token entropy may still be useful as a **risk feature**, but calibration must be measured rather than assumed.

**Code/prose correction:** the compendium describes advancing by `(1+d)`, but the current `IncrementalTDT.feed`/`batch_tdt` code uses `skip = argmax(duration_logits)` directly (0..4); blank with skip 0 is forced to 1, while nonblank skip 0 permits same-frame repeats up to five tokens. Treat the stored duration histogram as a skip-index histogram unless a separate paper-level encoding is established.

### 5.7 Immutable commitment is an information contract

There are three different goals:

1. **Same preview, better final:** feasible through delayed refinement; preview remains early and revisable.
2. **Same preview, better stable before commitment:** requires useful information already in E14, or holding the stable word while waiting/recomputing; the latter worsens stable latency.
3. **U24-quality immutable words at preview time:** no current evidence supports this and missing future acoustics make a general guarantee implausible.

The dual-state product is precisely the honest escape from conflating these goals.

---

## 6. Frost research history: what is proven, conditional, or closed

### 6.1 Later results override the older frontier plan

`docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md` is a valuable historical design document, but many of its numbers were explicitly `DERIVED` or `HYPOTHESIS`. Waves 15–17 subsequently measured several proposals. Do not quote the older plan's projected RTF, TTFT, WER, or “breakthrough” language as a result.

### 6.2 High-value historical outcomes

| Direction | Measured outcome | Current research consequence |
|---|---|---|
| **Free U24 lookahead-row preview** | Libri90 h6 preview WER 16.73%, token survival 0.800; h16 WER 5.06%; speculative decode 5.61 ms/chunk | Early preview can be useful, but h6 is not near-final accuracy; current Q8 preview survival likewise is not WER |
| **MT-KV clean spine + ephemeral preview** | Committed spine bit-exact to U24 on 192/192 rows; optimized RTF 0.45436; later paced baseline mutable lag 1.5235 s p50, TTFT 3.344 s, compute RTF 0.4504; VAD/energy gating was slower at 0.5039 | Correctness mechanism worked; compute/latency product goal did not. Do not confuse it with current no-extra-encoder Q8 preview |
| **RelPos single-max cache** | 726/726 ORT chunks bit-exact; 99.78% prefix misses removed; MT-KV wall reduced, with small-T caveats | Useful exact compute optimization, not an accuracy mechanism |
| **Tail-pad zoo** | Eight variants failed: best about −0.51 pp, worst −1.72 pp; flicker worsened, longer pads added collapses | Closed unchanged |
| **PC-Softmax / Mean-Field** | Baseline h6 15.5837%; v0 15.9287%; mean-field 15.2961%, far short of ≥2 pp gate; only 1/11 collapse rescue for mean-field | Closed without a fundamentally new mechanism |
| **Q8/A6 mean halo** | Canary token WER 7.94% versus 41.59% zero-pad, but 5/12 collapses | Helps representations/tokens, not robust enough alone |
| **H14 chunk-0 ramp** | Libri90 Whisper WER 2.3577% vs U24 2.5302%, 0/90 collapse; canaries 2/12 and long-47 1/47 | Interesting opt-in U24-family result, not a Q8/A6 fix and not full-set/production proof |
| **Q32/A96 exact-cone attempt** | Best mixed-set stream WER 2.2940%, enc RTF 0.1734 vs U24 0.1499; hidden/token exactness gate failed | More context helps, but A96 is not “exact offline”; far too much context for fast stable output |
| **Corrected TDT beam H15** | ≤1 edit saved, zero on whole117 after fixing nine implementation defects | Do not repeat beam without a genuinely new ingredient such as explicitly authorized LM fusion |
| **A20→A24 selective chunk routers** | Weak causal separation, no U24 parity, integrated cascade differences and a new collapse | Prefer EOS/pause oracle first; any online rescue needs integrated cascade validation |
| **Wave-14 rewind rescue** | Full-Libri 31/31 rescued, zero fallback, zero non-fallback changes; Earnings22 pause chunks made effective WER worse than fallback | Rescue is valuable but pause/domain aware; not universally accuracy improving |
| **RTS Q5/E7 and Q6/E9** | Disabled by measured timing gates before accuracy evaluation | Do not call them accuracy failures; reopen only with a new timing mechanism |

### 6.3 Exact RTS timing facts

From `results/wave17_step5_rts.json` and `results/wave17_step3_small_e_baseline.json`:

| Candidate | Measured small-E T p50/p95 | Hop | Encoder RTF p50/p95 | Projected total compute RTF p50/p95 | Lag lower bound p50 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Q5/E7 | 75.2028 / 92.0727 ms | 0.40 s | 0.188007 / 0.230182 | 0.208567 / 0.250742 | 0.483427 s | RTF FAIL; disabled |
| Q6/E9 | 78.926 / 119.5873 ms | 0.48 s | 0.164429 / 0.249140 | 0.184989 / 0.269700 | 0.568795 s | RTF fits p50 but lag FAIL; disabled |

These candidates have **no dev-screen accuracy result**. The old affine `T(E)` fit was measured on larger E and could not be extrapolated to E7/E9; direct small-E timing was necessary.

### 6.4 Consolidated do-not-retry register

Do not spend new compute on these unchanged configurations. A reopening requires the named new ingredient and a fresh falsification hypothesis.

| Closed or restricted direction | Evidence/reason |
|---|---|
| FFN lookahead skip/freeze, dead-unit pruning | Accuracy regressions/collapses or negligible actual compute benefit |
| Halo-pyramid windows, two-block wavefront, naïve chunk reuse | WER regressions and/or new collapses |
| Static/envelope DQL, SmoothQuant, residual quantization, fp16-KV/KV codecs | No accuracy gain; some loops/regressions; quantization is not the established residual error source |
| Decoder/joiner fp32 precision upgrade | Zero word edits in the diagnostic at roughly 3× cost |
| Attention sink `sink16` | Oldest-key mass was tiny; zero edits and same collapses |
| Naïve and corrected TDT beam without LM | Corrected H15 still failed its accuracy gate |
| Greedy blank/duration biases and predictor resets as general collapse fix | Regressions or incomplete/joint-state failure mechanism |
| Rare-word canonicalization, boundary dedup, ROVER/medoid/agreement-as-accuracy | Harmful/neutral; legitimate repetitions and acoustics are not fixed by consensus text |
| Unanchored ridge/diagonal maps/logit-bias maps | Increased activation error or WER |
| Bare recent-2/recent-4/persistence conv fill | Worse activation MSE than window mean |
| Always-on mean halo or always-on IAR | Effective-WER regressions despite targeted benefits |
| A16 zero-pad or naïve small-Q defaults | Long-clip collapse/accuracy failures |
| PC-Softmax, Mean-Field, virtual Mean-KV | Accuracy gate failed or graph semantics structurally invalid |
| Tail pads/fade/noise-floor pads | Full pre-registered kill; worse flicker and added collapses |
| BO-CMVN as implemented | Failed silence/other-speech gates |
| Static LM/predictor discount as a collapse fix | External evidence and Frost mechanism argue against global discounting |
| ITN/punctuation/casing as acoustic-WER improvement | Presentation transform, not missing acoustic evidence |
| Second-model speculative ASR | Violates the current one-ASR/no-teacher constraint and is a speed rather than accuracy method |

Conditional rather than permanently impossible:

- Beam with external LM/hotwords: only if an extra static runtime LM/lexicon is explicitly permitted and independently validated. This is not the current default.
- IAR/mean-shift: targeted late-layer/collapse use only; always-on rejected.
- Layer-restricted tail-logit penalty or temperature: same-pass graph probe only, low priority, exact-off parity and collapse gates required.
- FMT/JAW/output transport: secondary oracle research only; does not solve missing encoder context and carries teacher-forced/off-policy risk.
- RTS: only with a new measured timing mechanism; previous candidates were not accuracy evaluated.
- Cache-aware Unified/Nemotron/alternative checkpoints: different-model track, outside this task.

Primary negative-evidence sources:

- `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` §5–§6
- `docs/wave15_sprint/WAVE15_STATUS_REPORT.md`
- `docs/wave15_sprint/exp1a_results.md`
- `docs/wave15_sprint/exp2e_results.md`
- `docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md`
- `docs/wave16_single_model/exp13_pc_softmax_results.md`
- `docs/WAVE10_SELECTIVE_REPORT.md`
- `docs/WAVE14_RESCUE_REPORT.md`
- `results/exp2a_tailpad.json`
- `results/wave17_step5_rts.json`

### 6.5 Additional recent closures and measurement boundaries

| Direction | Measured result | Correct interpretation |
|---|---|---|
| **Sliding prefix + LocalAgreement-2** | Interim WER 3.27–5.63% at 320–480 ms horizons, but committed-text WER 40.4–53.9%, 828 EOS conflicts, RTF 0.548–0.668, unpaced | Positive interim/re-encode oracle plus a severe commit/EOS integration failure; not a shippable accuracy result and not proof that all tail refresh is acoustically impossible |
| **Minimum-phase DWConv causalization** | Causal/offline controls were 97–100% WER; best hybrid low-layer arms remained 30.53%/24.84% at A4/A6, with extensive channel-polarity mismatch | **KILL**; magnitude matching did not preserve model behavior |
| **Wave-17 JMT-FIR (`fir_r32`)** | Free-running OASR **18.59375%** versus raw Q5/A4 15.46875% and pointwise 14.84375%; one empty output. Teacher-forced KL improved 3.627→2.436 while free-running output worsened | **KILL**; teacher-forced fit did not survive free-running state trajectories |
| **Tiny Causal-CORP calibration** | Exact 2-train+1-dev configuration produced 108–117% causal WER and bad offline controls; later unconfounded two-clip control gave OASR 0% versus the old confounded 83.33% | Close the exact tiny fit, not every conceivable calibration method; do not cite the confounded control as model evidence |
| **M8/U8 confidence-gated immutable commit** | Joiner margin/token/blank confidence AUC about 0.48–0.55; gates changed few chunks and could increase WER | Confidence-as-correctness is locally falsified; confidence remains only a candidate risk feature |
| **H01 onset repair / H04 selector** | H01 oracle replay was worse (57 versus 54 edits) with poor precision; H04 best AUC remained below its 0.70 gate and was not integrated | H01 closed, H04 partial; H02 was not run and must not be described as failed |

Primary artifacts: `results/wave17_step1_exp11_replay.json`, `results/wave17_step2_corp_control.json`, `results/wave17_step4_jmt_fir_probe.json`, `docs/wave16_single_model/exp12_results.md`, `docs/WAVE9_SPEC_REPORT.md`, and `docs/wave13_sprint/h01_report.md` / `h04_selector.md`.

### 6.6 Alternative-checkpoint controls—outside the one-model task

These are included only to prevent unsupported “just switch the model” claims:

| Native streaming comparator | Local measured result | Why it is not a Frost Q8/A6 solution |
|---|---|---|
| Nemotron 160 ms | Whisper WER 4.945%, RTF 0.870, paced lag 0.456 s; OASR 4.600% | Low lag exists, but local accuracy/compute targets fail |
| Nemotron 560 ms | Whisper WER 5.520%, RTF 0.224, lag 0.739 s; OASR 5.405% | Misses the local accuracy target; configuration anomaly should not be hidden |
| Unified 560 ms | Whisper WER 2.645%, RTF 2.337, unpaced; OASR 2.415% | Accuracy is promising but buffered left-context recomputation is prohibitive |

Sources: `docs/wave16_single_model/m5_benchmark.md` and `results/wave17_historical_oasr_rescore.json`. Different checkpoints/models are out of scope even when their token IDs or tensor shapes appear compatible.

---

## 7. Ranked research directions

### 7.1 Decision matrix

| Priority | Direction | Tier | Accuracy target | Preview effect | Main cost/risk | Recommendation |
|---:|---|---|---|---|---|---|
| 0 | Artifact/error/clock audit | Zero-ORT | Diagnosis | None | Exposes false assumptions | **Do first** |
| 1 | Preview-to-stable rescue oracle | A / zero-ORT | Stable/final | Exact preview preserved | May have little headroom | **Do before inference** |
| 2 | Frontend/resampling/stereo/browser-DSP qualification | A infrastructure | Live stable/final | Can preserve algorithm | Device-dependent; signal tests needed | **High practical value** |
| 3 | EOS all-U24 and whole-utterance refinement oracles | B control | Final | Exact preview preserved if scheduled after EOS | EOS-to-final delay/compute | **Highest-confidence final-accuracy route** |
| 4 | Confirmed-Z1-only final refinement | B | Final on two flagged rows | Unchanged if final-only | Actual refinement may differ from U24-substitution oracle; committed UI cannot silently retract | **Simplest selective candidate; 28 other rows must stay exact** |
| 5 | Broader frozen selective EOS refinement | B | Final | Unchanged | Missed/false triggers; per-clip regret | Only after oracle and Z1-only controls |
| 6 | Pause-anchored refinement + VAD | B | Mid-call final | Unchanged if preview-first | Cut words, pause confusion, backlog | Promising with acoustic boundary tests |
| 7 | Online adaptive lookahead / stable rescue | B | Stable before commit | Preview can remain fast | Stable holdback + acoustic wait + cascade | Only if stable—not merely final—must improve |
| 8 | Confidence/duration/entropy calibration | A instrumentation → B trigger | Detection, not accuracy alone | None if logging only | Overconfidence, false flags | Required supporting work |
| 9 | Cached-frame LocalAgreement / anti-flicker | A controller | Stability, not new acoustics | More stable text but possible commit delay | Added decode/confirmation wait | UX/stability experiment, not WER headline |
| 10 | Same-pass boundary graph surgery | A | Stable and possibly preview | May change preview tokens/timing | Prior negatives; collapse risk | Low-priority bounded probe |
| 11 | Beam search on cached frames | A decoder | Final/stable | Decoder cost; no encoder cost | Prior corrected beam found ≈0 upside | Do not repeat unchanged |
| 12 | Q8 preview plus separate U24 stable spine on same model/session | B architecture | U24-like stable/final | Fast preview may contend with continuous U24 work | Continuous extra encode; stable lag remains high; total RTF/memory | Secondary architecture branch, not same-pass efficiency |
| 13 | Trained cache-aware/dual-mode/cascade/second pass | Out of scope | Potential larger gains | Architecture dependent | Training/new models | Literature only unless constraints change |

### 7.2 Tier A: zero-extra-encoder possibilities

#### A1. Reuse information already present in preview

The current path decodes 888 preview tokens that are later discarded for stable-state purposes. Some may contain a correct token omitted by stable output. A deterministic, provenance-aware reconciliation could theoretically recover deletions without new encoding.

But there are three constraints:

- preview-only tokens may be insertions rather than missing stable words;
- token survival is not reference correctness;
- an oracle that chooses text using references is not deployable.

Therefore measure the oracle ceiling first. If fewer than four correct edits are recoverable on dev-screen, close this direction instead of building a complicated merger.

#### A2. Repair the real input path

Live accuracy can differ from file-benchmark accuracy because of request-boundary resampling, sample-clock drift, channel loss, browser processing, clipping, Bluetooth profile changes, or dropped packets. These fixes can improve recognition without touching E14 and are among the few genuinely “free” accuracy opportunities.

Use impulse/ramp/multitone tests and direct 16 kHz mono controls before comparing WER. No live-mic accuracy claim is currently established by silence/lifecycle smoke tests.

#### A3. Confidence and disagreement instrumentation

Log from existing computations:

- token top-1 probability, margin, entropy, and word-level aggregates;
- TDT duration top-1, margin, entropy, and long-duration blank statistics;
- speech-active token rate and blank-run length;
- preview/core longest-common-prefix and revision statistics;
- frontend energy, clipping, resampler, channel, and device-quality features.

Measure calibration and error-detection AUC by domain. Raw RNNT/TDT softmax confidence may be overconfident. This caution is already local, not merely theoretical: M8/U8 joiner confidence predicted U24 agreement at only about **0.48–0.55 AUC**, essentially chance, and all-or-nothing confidence gates worsened immutable WER. Wave-10 chunk routers reached only about 0.61 CV AUC. Confidence is a trigger feature, not an accuracy improvement by itself.

#### A4. LocalAgreement and anti-flicker control

Agreement between consecutive decoder updates on cached frames can reduce unstable suffix commitment. It cannot create correct acoustics and usually buys stability with delay. Keep the fast preview visible; measure time-to-stable, coverage, retraction, and whether disagreement predicts rescue headroom.

The existing `frost/stream/local_agreement.py` has controller tests, but parameter choices are not validated accuracy results.

#### A5. VAD/reset/collapse safeguards

Silero VAD is a lightweight segmenter, not a second ASR teacher. VAD gating can prevent silence/music hallucination and define safe refinement boundaries. However:

- fluent speech may see little WER gain and extra endpoint delay;
- pause-heavy audio may benefit substantially;
- incorrect cuts destroy words;
- Wave-14 showed that pause-triggered rescue can worsen effective text relative to fallback.

VAD is part of the accuracy/state system, not merely a stop button. **The current Parakeet-TDT U24/Q8/A6 path has no VAD-segment long-form benchmark.** Early IndicConformer results are mechanism warnings only: on `long10_hi`, VAD pad 0.4 improved WER to 12.36% versus 19.1% for the best static window, while on `long_hi3` VAD pad 0.4 produced 18.99% versus 6.33% for a context window that covered most of the file. Frame-level VAD hybrids also lost. These old results support careful segmentation tests, not a claimed Parakeet gain (`docs/CONTEXT_WINDOW.md`, `docs/FROST_COMPLETE.md`).

### 7.3 Tier B: conditional same-model longer-context recovery

#### B1. EOS refinement oracle

Run the ordinary preview to completion, then refine with:

1. exact U24 streaming geometry as the saved control; and/or
2. same-model whole-utterance offline encoding with the declared final-pass normalizer.

The U24 all-rescue control must reproduce the saved **10-edit / 1.5625% OASR** dev-screen output exactly before any selective trigger is considered. If it does not, debug geometry, halo, normalization, state restoration, or segmentation.

This would demonstrate final-accuracy headroom while preserving every earlier preview event. It would not improve stable mid-utterance text and would add EOS-to-final delay.

#### B2. Selective final refinement

Start with the existing causal **confirmed-Z1-only** rule, not a new learned router. On dev-screen it selects exactly `test-clean:1460` and `test-other:534`, which account for 11/26 edits. U24 substitution on those two rows gives the derived 18-edit ceiling, but the experiment must run the actual chosen refinement and score it. The other 28 clips must remain text/token/frame identical. Because stable text has already been displayed, perform this as final-only refinement unless an explicit revision event is added; do not silently retract append-only committed text.

After the all-rescue and Z1-only controls, freeze any broader causal trigger using only pre-refinement features. Candidate features include utterance ambiguity count, token log-likelihood summaries, preview/core disagreement, low speech-active token rate, duration confidence, and frontend quality.

Report:

- trigger rate and refined-audio fraction;
- number of the 16 excess edits caught;
- improved/worsened/equal clips;
- per-clip regret and largest regression;
- final WER and EOS-to-final p50/p95/max;
- additional encoder seconds and peak memory;
- exact preview identity and zero growing backlog.

Do not use agreement with U24/offline text as a runtime feature unless that output is actually computed by the candidate refinement; never use references to select the winner.

#### B3. Pause-anchored refinement

Refining at validated pauses can improve final text before EOS while leaving the preview path intact. Feed VAD and ASR the same mono samples/sample counter. Freeze thresholds and measure onset/offset clipping against an independent acoustic timeline.

Compare normalizer reset versus carry and bound segment length. Pause work must run after due preview work; a low average RTF does not prove deadline safety.

#### B4. Online adaptive lookahead/stable rescue

For an uncertain region:

1. Emit the normal preview first.
2. Hold the corresponding stable word/chunk.
3. Wait for `r` additional real encoder rows.
4. Recompute a same-model ephemeral refinement with snapshot/rollback.
5. Commit only after deterministic safety validation.
6. Preserve exact state on every non-triggered path.

This can improve stable accuracy only by paying additional acoustic wait (`r × 80 ms`), compute, and holdback. If the stable word was already committed, the operation is final correction, not immutable stable improvement.

Prior Wave-10 failures mean this route needs an all-A24 local-rescue oracle and actual integrated testing, not offline chunk splices.

#### B5. Fast Q8 preview with a separate U24 stable spine

A more expensive architecture can retain Q8/A6 for visible preview while running a separate U24 state trajectory for stable/final text with the same frozen weights and ORT session. This is one ASR model, but it is continuous additional encoder work, not Tier A and not a no-extra-pass system. It could recover U24-like stable accuracy only if the integrated run actually reproduces U24; stable words would still arrive on U24's slower timeline.

The older U24+M8/U8 provisional system preserved commit identity but cost roughly 0.348–0.384 total RTF in its six-clip protocol, and agreement-based immutable commit failed. The specific Q8-preview + U24-stable combination is unmeasured. Treat it as a secondary architecture branch with strict one-session memory, total-RTF, preview-deadline, and state-contamination gates—not as an efficiency improvement.

---

## 8. External research evidence

### 8.1 Transfer rules

- External numbers below belong to different models, datasets, training regimes, and hardware. They establish mechanisms and cautionary bounds, **not projected Frost WER**.
- Recent 2026 preprints are explicitly directional.
- No direct published study was found for freeze-only uncertainty-triggered re-encoding of Parakeet-TDT at E14.
- No direct TDT duration-confidence calibration result was found; it is a plausible free feature, not a validated trigger.
- No official NeMo/Riva evidence was found that makes Parakeet-TDT-0.6B-v2 a validated cache-aware 1.12 s streaming model by configuration alone.

### 8.2 Adaptive context, deferral, and cache-aware streaming

| Method/source | Core evidence | Frost fit and limitation |
|---|---|---|
| **TDT**, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795) | Token+duration prediction, up to 2.82× inference speed in the paper; strong repeated-digit robustness in its stress evaluation | Explains Frost's decoder and free duration features. It does not provide a calibrated streaming deferral rule or future acoustics |
| **Stateful/cache-aware FastConformer**, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279) | Trained cache-aware streaming matches constrained training context. LibriSpeech test-other hybrid RNNT examples improve from 9.5 WER at 0 ms lookahead to 6.3 at 1360 ms, with offline 5.0 | Strong evidence that right context matters and that even trained streaming retains an offline gap. Not a frozen Parakeet conversion result |
| **NeMo cache-aware streaming docs**, [official documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html#cache-aware-streaming-conformer) | Recommends chunk-aware lookahead; warns that limited-context inference on full-context checkpoints is not generally good; export needs cache support | Do not claim Parakeet-TDT-v2 has a validated free cache-aware mode. Check checkpoint/training configuration |
| **ANCAT**, [arXiv:2305.04159](https://arxiv.org/abs/2305.04159) | Trained per-frame adaptive noncausal attention; reports about 5% relative WER gains at matched latency in several comparisons | Design precedent for adaptive context, but trained architecture—not an inference wrapper |
| **Selective Lookahead**, [arXiv:2609.37611](https://arxiv.org/abs/2609.37611) | Trained attention/CTC system; reports best-static 6.5% test-clean WER at 306 ms median versus 860 ms static, with a wait budget controlling tail latency | Recent preprint. Useful calibrated trigger/wait-budget concept; not directly deployable on frozen TDT |
| **DACS**, [arXiv:2011.13834](https://arxiv.org/abs/2011.13834); **Amortized Neural Networks**, [arXiv:2108.01553](https://arxiv.org/abs/2108.01553); **X2Streaming**, [arXiv:2609.08672](https://arxiv.org/abs/2609.08672) | Learned confidence/emit/arbitration policies trade compute and latency dynamically | Require training or multiple trained branches. Compare their complexity against a simple frozen threshold rather than copying them |
| **DCTX-Conformer**, [arXiv:2306.08175](https://arxiv.org/abs/2306.08175) | Trained context carry-over reports 25% relative improvement over a prior unified system | Out of scope as training; motivates testing left pre-roll in Tier-B rescue windows |

### 8.3 Confidence, search, and commit policies

| Method/source | Evidence | Frost implication |
|---|---|---|
| **RNN-T emission-time confidence**, [arXiv:2110.15222](https://arxiv.org/abs/2110.15222) | Trained word-confidence model; emission times improve detection metrics, but streaming confidence is weaker than non-streaming | Useful feature-design evidence; trained confidence head is not Tier A |
| **Entropy-based ASR confidence**, [arXiv:2212.08703](https://arxiv.org/abs/2212.08703) | Non-trainable entropy measures improve incorrect-word detection 1.5–4× over max probability; noise filtering can remove hallucinations at a correct-word cost | Tier-A instrumentation. Measure false-flag rate and TDT transfer; do not equate detection AUC with WER gain |
| **ALSD++/AES++ beam**, [arXiv:2506.00185](https://arxiv.org/abs/2506.00185) | Optimized transducer/TDT beam can be fast in batched GPU settings; only minor WER gains without external LM. Larger gains use LM fusion | Consistent with Frost H15's near-zero beam upside. External LM is a separate policy decision, not a free accuracy guarantee |
| **Token-wise beam**, [arXiv:2302.14357](https://arxiv.org/abs/2302.14357) | 20–96% decoding-throughput improvement at unchanged beam accuracy in its experiments | Possible implementation optimization if beam is ever reopened; not a new accuracy mechanism |
| **sherpa-onnx hotwords**, [official docs](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html) | Transducer hotword biasing requires modified beam search; greedy search does not support it | Possible domain-bias experiment if runtime/policy permits; docs provide no Frost accuracy gain and distractor risk must be measured |
| **LocalAgreement**, [Interspeech 2020](https://doi.org/10.21437/Interspeech.2020-2897); **Whisper-Streaming**, [arXiv:2307.14743](https://arxiv.org/abs/2307.14743); **CUNI-KIT**, [arXiv:2204.06028](https://arxiv.org/abs/2204.06028) | Commit shared prefixes across updates; improves stability, not inherent recognition. Whisper-Streaming operates around multi-second latency on a different model | Tier A only if using cached encoder frames; re-encoding a growing buffer is Tier B. Never label agreement as correctness |
| **AlignAtt**, [arXiv:2305.11408](https://arxiv.org/abs/2305.11408) | Cross-attention-based wait policy improves simultaneous translation quality/latency | Not transferable directly: TDT has no equivalent encoder–decoder cross-attention alignment head |
| **UPWR/UPSR**, [arXiv:2006.01416](https://arxiv.org/abs/2006.01416); **PWER/deflickering**, [Bruguier et al.](https://www.bruguier.com/pub/deflickering.pdf); **bounded opportunistic revision**, [ACL 2020](https://aclanthology.org/2020.acl-main.42/) | Established metrics/policies for unstable partials and revision | Use for preview quality; keep these metrics separate from final WER |

### 8.4 Long-form, VAD, collapse, and acoustic faithfulness

| Method/source | Evidence | Frost implication |
|---|---|---|
| **WhisperX VAD Cut & Merge**, [arXiv:2303.00747](https://arxiv.org/abs/2303.00747) | VAD segmentation reduces hallucination/repetition and improves long-form throughput in Whisper | Tier A only for gating/reset without re-encode; Whisper's offline batching results are not Frost preview latency |
| **VADOI**, [arXiv:2202.10593](https://arxiv.org/abs/2202.10593) | VAD-guided overlap improves long-form RNN-T WER; overlap reduces cost relative to naïve 50% overlap but still re-encodes audio | VAD-only is Tier A; overlapping inference is Tier B and should stay off the preview path |
| **E2E Segmenter**, [arXiv:2204.10749](https://arxiv.org/abs/2204.10749) | Learned semantic/acoustic segmentation reports relative WER and endpoint-latency gains over VAD | Out of scope because trained; demonstrates why fixed VAD can cut hesitations incorrectly |
| **Whisper-Streaming VAD ablations**, [arXiv:2307.14743](https://arxiv.org/abs/2307.14743) | VAD effects depend on speech style: minimal fluent-English WER change with added delay, larger gains for pause-heavy interpreting | Tune and report pause/domain behavior; no universal VAD win |
| **Long-form deletion**, [arXiv:2312.11123](https://arxiv.org/abs/2312.11123); **RNN-T OOD overfitting**, [arXiv:2005.03271](https://arxiv.org/abs/2005.03271) | Long-form blank/deletion collapse is a train–test mismatch problem; published fixes require training | Runtime detection/reset is mitigation, not a cure. Build collapse stress tests and avoid claiming immunity from TDT |
| **AdaptLMD**, [arXiv:2203.02317](https://arxiv.org/abs/2203.02317) | Adaptive implicit-LM discount helps code-mixed/rare words; static discount worsens WER; training component required | Do not apply a global predictor discount. Counterfactual predictor-history diagnostics are research only |
| **Acoustic LookAhead**, [arXiv:2307.05006](https://arxiv.org/abs/2307.05006) | Trained acoustic grounding of predictor representations reports 5–20% relative WER gains | Out of scope; useful error-analysis lens for rare-word and hallucinated acoustics |

### 8.5 Frontend and enhancement

| Source | Evidence | Frost implication |
|---|---|---|
| **Riva ASR pipeline docs**, [configuration](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/asr/asr-pipeline-configuration.html), [overview](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/asr/asr-overview.html) | Streaming examples disable utterance-level norm parameters; chunk/padding increases accuracy at input-compute/concurrency cost; endpointing/VAD options have latency effects | Match normalization deliberately. Riva's overlapping buffered inference is not a free no-extra-encode method and not a Parakeet-TDT E14 benchmark |
| **Enhancement artifact tradeoffs**, [arXiv:2311.11599](https://arxiv.org/abs/2311.11599); **SNRi training**, [arXiv:2111.00764](https://arxiv.org/abs/2111.00764); **universal frontend**, [arXiv:2209.06410](https://arxiv.org/abs/2209.06410) | Enhancement can trade artifacts against residual noise; learned frontends can improve noisy ASR | Do not insert a newly trained enhancer under frozen constraints. Test mild deterministic frontend changes on clean and noisy slices because enhancement can hurt |

### 8.6 Second-pass/cascade methods—useful evidence, currently disallowed

| Method/source | Reported mechanism/evidence | Why not a current candidate |
|---|---|---|
| **Two-Pass E2E ASR**, [arXiv:1908.10992](https://arxiv.org/abs/1908.10992) | Streaming RNN-T plus trained LAS second pass; about 15% relative improvement on shorter utterances in its task, with long-utterance caveats | Second trained decoder/pass; outside current constraints |
| **Cascaded encoders**, [arXiv:2010.14606](https://arxiv.org/abs/2010.14606) | Nonstreaming second encoder improves 10–27% relative in nonstreaming mode | Requires another trained encoder |
| **Fast–slow cascaded encoders**, [arXiv:2203.15773](https://arxiv.org/abs/2203.15773) | Up to 20% WER reduction with a slow encoder correcting a fast one | Architectural analogy only; Tier B must reuse the same frozen encoder |
| **SpecASR**, [arXiv:2507.18181](https://arxiv.org/abs/2507.18181) | Draft/target speculative ASR for speed | Second ASR model, prohibited; not a final-accuracy mechanism |

The smaller reported gains expected from Tier B relative to these papers are a deliberate consequence of restricting refinement to the same frozen model.

### 8.7 Quantization and compute evidence

**Terminology guard again:** Frost A6 is six lookahead frames, not 6-bit activation quantization.

| Source | Evidence | Appropriate use |
|---|---|---|
| **Low-bit RNN-T**, [arXiv:2108.12074](https://arxiv.org/abs/2108.12074) | INT8 matched FP32 in its LSTM RNN-T setting; naïve INT4 caused substantial degradation | General quantization caution only; no direct Parakeet/A6-frame mapping |
| **Edge-ASR**, [arXiv:2507.07877](https://arxiv.org/abs/2507.07877) | W8A8 was robust across its tested Whisper/Moonshine models; lower-bit weights could hurt smaller models | Does not establish a Frost accuracy fix |
| **On-device streaming benchmark**, [arXiv:2604.14493](https://arxiv.org/abs/2604.14493) | Recent compression study on a different streaming model | Directional only |
| **Data Scale, Not Latency**, [arXiv:2606.24169](https://arxiv.org/abs/2606.24169) | Trained cache-aware FastConformer multilingual/data/quantization sweep; weight-only INT4, not six-frame lookahead | Do not transfer its absolute WER or interpret A6 as activation bits |
| **Parakeet-TDT production inference**, [arXiv:2611.36848](https://arxiv.org/abs/2611.36848) | Offline H100 serving with FP8/fusion/pruning and a 0.20-point held-out WER gate; very high batch throughput | Adopt the accuracy-gating/frame-alignment protocol, not the H100 throughput claim |

Frost's own historical diagnostics found no meaningful accuracy upside in many int8 requantization/precision alternatives. Compute optimization should fund measured refinement only after exactness and WER gates, not be advertised as an accuracy method.

### 8.8 Fenced training and alternative-checkpoint literature

If the owner later changes the constraints, the Wave-16 synthesis ranks cache-aware TDT/self-distillation and cache-consistent Unified fine-tuning above more exotic conversion ideas:

- **Parakeet Unified**, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079), [model card](https://huggingface.co/nvidia/parakeet-unified-en-0.6b): jointly trains chunked attention/dynamic convolution; ordinary chunking or cache rewriting is not equivalent.
- **FastEmit**, [arXiv:2010.11148](https://arxiv.org/abs/2010.11148): emission regularization is training-side evidence, not a frozen emission fix.
- **CUSIDE**, [arXiv:2203.16758](https://arxiv.org/abs/2203.16758): learned future simulation requires training.
- **Spiralformer**, [arXiv:2510.00982](https://arxiv.org/abs/2510.00982): possible compute research after a valid short-horizon accuracy point exists.
- **SVD-LLM**, [arXiv:2403.07378](https://arxiv.org/abs/2403.07378), **ASVD**, [arXiv:2312.05821](https://arxiv.org/abs/2312.05821): compression precedents in other model families, not validated Parakeet accuracy.

These are not recommendations to train or switch models in the present task.

---

## 9. Pre-registered experiment program

All gates in this section are **PROPOSED for the next research round**, not results already achieved.

### 9.1 Proposed gate definitions

- **G-PRE:** For stable/final-only methods, exact existing preview token IDs, frames, order, and event coverage; model-clock lag no worse than 0.313 s p50 / 0.48865 s p95. For model-changing arms, coverage ≥75.955%, survival ≥83.67%, retraction ≤6.65%, and no preview-WER regression once a valid preview-WER metric exists.
- **G-WALL:** In paired paced/browser tests, visible-lag point estimates no worse than the same-run Q8/A6 control and zero growing backlog. An underpowered noninferiority interval is inconclusive, not a pass.
- **G-SAFE:** No new empty output, loop-4-gram, speech-active collapse, duplicate/lost segment, unbounded memory, or unbounded backlog.
- **G-IDENT:** Non-triggered clips/chunks retain exact stable token IDs, frames, and text; speculation never contaminates stable state.
- **G-ACC:** At least **4 fewer edits** than Q8/A6 on dev-screen, with paired evidence rather than only a one-edit point fluctuation.
- **G-GAP50:** Final WER ≤**2.8125%** (≤18 edits), closing at least half the 16-edit gap to U24.
- **G-U24:** Final WER ≤**1.5625%** (≤10 edits) on dev-screen. This is a screen milestone, not population-level U24 parity or production validation.

### 9.2 Experiment matrix

| ID | Experiment | Variables | Controls | Advance/kill rule |
|---|---|---|---|---|
| **P0** | Artifact/error/clock audit | Per-key S/D/I, chunk/frame, clean/other, preview horizon, stable-preview disagreement | Saved Q8/A6, U24, preview artifacts; no inference | Produce paired 30-row atlas. Missing provenance/scorer match stops claims |
| **P1** | Preview→stable zero-ORT headroom | Source horizon h={2,3,4,5}; confirmation={none,next preview,next core}; action={oracle,insertion-only,deterministic reconciliation} | Actual visible snapshots and stable trace; U24/offline only as diagnostic ceilings | If oracle recovers <4 correct edits, kill text-reuse direction. Candidate must pass G-ACC/G-PRE/G-IDENT/G-SAFE |
| **P2** | Frontend qualification | Stateful vs per-request vs whole-file resampling; 16/44.1/48 kHz; 64/100/320 ms and randomized chunks; left/right/downmix; browser DSP on/off | Direct 16 kHz mono PCM; whole-file reference; transformed dev-screen | Direct path bit-identical; no channel loss, sample drift, silent linear fallback, WER regression, or preview deadline failure |
| **P3A** | EOS U24 all-refine oracle | Exact U24 refinement after last preview/EOS | Q8/A6 final-off; saved U24 10-edit control | Must reproduce U24 text/token/frame identity and 10 edits; otherwise debug harness, not router |
| **P3B** | EOS whole-utterance oracle | Same-model offline whole utterance; running-mel versus declared final-pass utterance norm as separately labeled controls | Q8/A6 and U24 controls | Measure ceiling and per-clip regret; never select arms using references at runtime |
| **P3Z** | Confirmed-Z1-only final refinement | Existing confirmed-Z1 trigger; fixed U24 or fixed whole-utterance refinement per arm; final-only unless revision contract added | Q8/A6 no-refine; derived two-row U24-substitution oracle (18 edits); all-refine control | Actual candidate must satisfy G-ACC and all preview/safety gates; all 28 non-flagged rows exact. The 18-edit substitution is not a measured result |
| **P3C** | Broader frozen selective final refinement | Ambiguity, preview/core disagreement, token/duration confidence, frontend-quality trigger; fixed U24 or fixed offline refinement per arm | All-refine oracle, Z1-only, and no-refine baseline | Advance at G-GAP50 plus all preview/safety gates; stretch G-U24. Report trigger rate and regret |
| **P4** | Pause refinement/VAD | VAD off/EOS versus Silero; one-factor gap sweep such as 0.5/0.8/1.2 s; normalizer reset/carry; bounded segment length | EOS refinement; continuous concatenated dev-screen with acoustic boundaries | No missing/duplicate/clipped words beyond annotation tolerance; no >2-edit regression versus EOS control; bounded finalization |
| **P5** | Online adaptive lookahead | Extra rows r={6,12,18} giving A12/A18/A24; confidence/disagreement/token-rate triggers; hold last word/current chunk | No-rescue Q8/A6; all-A24 local-rescue oracle; real integrated stream | Oracle should show ≥50% gap-closure potential. Candidate must pass accuracy/identity/safety/preview gates; report stable lag increase of at least r×80 ms plus compute |
| **P6** | Same-pass boundary surgery | Tail-4 logit penalty at L18–23; late-layer temperature at L19–20; no broad factorial initially | Exact-off Q8/A6 graph | Only G-ACC with exact-off parity and zero new collapse justifies continuation; low priority |
| **P7** | Stress/promotion gate | Unique-clip concatenation; pauses 0/0.3/0.8/2 s; gain/clipping/noise; jitter/dropouts; long operational soak; real wired/USB/Bluetooth where available | Same transformed audio through baseline and candidate; source-clip-clustered scoring | Zero new collapse/loop/empty/seam duplication, bounded RSS/backlog, G-PRE/G-WALL. Repeated-audio soak is not a population WER estimate |

Recommended order:

```text
P0 → P1 → P2 → P3A/P3B oracle → P3Z confirmed-Z1-only → P3C broader frozen router
   → P4 if mid-call final refinement is needed
   → P5 only if stable mid-utterance accuracy must improve
   → P6 only as a bounded low-priority probe
   → P7 after one configuration is frozen
```

### 9.3 P1 exact zero-ORT analysis

For every stable error:

1. Align stable and preview tokens by token ID, source chunk, frame, and horizon.
2. Mark reference-correct preview tokens absent from stable output.
3. Mark preview-only incorrect tokens that would become insertions.
4. Separate tokenization/punctuation differences from acoustic word differences.
5. Mark correct words absent from both states; these cannot be rescued by text reuse.
6. Report an oracle ceiling and a separate causal deterministic-policy result.
7. Preserve monotonic frame order and provenance. Do not minimize edit distance against references at runtime.

A negative oracle closes the cheapest Tier-A route without another ASR run.

### 9.4 P3 exact oracle/router separation

**Stage A—control only:**

- Finish all ordinary Q8/A6 preview events.
- Run exact U24 or declared whole-utterance refinement.
- Verify output identity against the saved control where available.
- Measure compute, peak RSS, and EOS-to-final separately from preview timing.

**Stage B—deployable candidate:**

- Run the existing confirmed-Z1-only arm before inventing a broader trigger; require exact identity on all 28 non-flagged clips and treat the two-row U24 substitution only as an oracle.
- Freeze any additional causal trigger before examining final candidate WER.
- Use no reference words or oracle-selected transcript.
- Apply one fixed refinement target per arm; do not dynamically choose whichever output looks better without a separately validated selector.
- Publish every improved, worsened, and unchanged clip.

Wave-10's weak chunk routers and Wave-14's pause trap are direct warnings against skipping this separation.

---

## 10. Measurement and statistical protocol

### 10.1 Data discipline

- Default new screen inference: the declared 30-clip `dev_screen` only.
- Do not run locked sets in this research task.
- Repeated threshold tuning on dev-screen makes it a development set, not independent confirmation.
- If already-declared calibration splits are used, identify them explicitly and freeze the rule before dev-screen confirmation. If the instruction is strictly dev-screen-only, use a pre-registered fixed rule and label the result exploratory.
- Deterministic transformations/concatenations of dev-screen may be stress tests, reported separately. They do not create independent speakers or domains.
- One preselected confirmatory configuration is required before any future separately authorized locked evaluation.

### 10.2 Accuracy analysis

For each candidate, store raw references/hypotheses and report:

- official pooled OASR `(S+D+I)/N` and exact edit counts;
- per-clip paired edit deltas;
- improved/worsened/equal clip counts;
- clean/other or domain breakdown where metadata exists;
- exact paired sign test or sign-flip randomization where meaningful;
- clip-cluster bootstrap 95% CI for pooled edit-rate delta;
- largest single-clip regression;
- fallback/refinement counts and text source.

The clip—not token, event, or tick—is the unit of independence. Cluster by speaker/parent where metadata permits. Use Holm correction for screen families when appropriate, but do not select the best of many arms and quote its uncorrected CI as confirmation.

### 10.3 Required acoustic alignment

Before acoustic preview/stable scoring:

1. Freeze a candidate-independent reference-word timeline before inspecting candidate outputs.
2. Prefer independently double-annotated word endpoints or an independent offline forced aligner used strictly for evaluation.
3. If a second ASR/aligner is disallowed even offline, use manual timestamps; otherwise acoustic WER/lag remains null.
4. Never derive the reference timeline from a candidate's own TDT frames or future transcript.
5. Record annotation uncertainty and independently adjudicate a subset.

For browser visibility, timestamp:

```text
audio capture/batch creation
→ server receipt
→ stable decode completion
→ preview decode completion
→ SSE emission
→ browser receipt
→ actual DOM update
```

`event_wall_s` after decoding is not, by itself, visible acoustic word-end latency.

### 10.4 Preview and stable metrics

Report separately:

- model-clock preview/stable p50/p95/max;
- acoustic word-end lag when valid;
- actual DOM-visible lag under paced capture;
- `Cov(τ)`, with never-committed reference words in the denominator;
- TTFT, stable coverage at the declared deadline, EOS/VAD-to-final;
- preview-frame/token coverage and empty-event counts;
- actual visible-prefix WER when a valid timeline exists;
- PWER, token survival, visible retraction, UPWR/UPSR where implemented;
- revisions per displayed preview word;
- trigger-conditional stable lag for adaptive rescue, not only pooled lag.

Score visible prefixes only against reference words due at the cutoff. Never use the full future reference for mid-utterance WER.

### 10.5 Compute and scheduling

For every arm, include all work:

- encoder, stable decoder, speculative decoder, refinement, VAD, resampling, controller, Python, SSE, and browser cost as applicable;
- compute RTF and paced wall/audio ratio;
- chunk/refinement p50/p95/max;
- trigger rate and refined-audio fraction;
- peak/steady RSS and cold start;
- backlog growth and missed preview deadlines;
- contention flag and paired alternating timing repetitions.

Use at least 10 paired AB/BA repetitions for timing screens, with a larger predeclared count for any production claim. Randomize run order and hold model/graph hashes, ORT version, thread count, and host conditions fixed.

### 10.6 Execution safety

- One encoder ORT session at a time on the 8 GB reference host.
- Two ORT threads; memory-only graphs unless an exact disk-cache path is intentionally part of the experiment.
- Acquire `%LOCALAPPDATA%\\Temp\\opencode\\heavy_eval.lock` for authorized heavy work. This packet does not authorize locked evaluation, whether or not the heavy lock is held.
- Pin the validated ORT runtime; do not silently upgrade and compare timing across versions.
- Preserve raw artifacts and negative results with the same provenance as positive results.

---

## 11. Risk register

| Risk | Severity | Consequence | Required control |
|---|---|---|---|
| Dev-screen overfitting / only 640 reference words | High | One-edit noise presented as a breakthrough | Paired CIs, exact edits, pre-registration, one confirmatory arm |
| Q8/A6 collapse risk | Critical | Good average WER with catastrophic long-form failures | Any new collapse kills; stress gate before promotion |
| Model-clock substituted for acoustic lag | High | Unsupported sub-second user-latency claim | Independent timeline and DOM timing; otherwise null |
| Survival/ITN presented as accuracy | High | False improvement narrative | OASR on raw stored text; separate stability/formatting metrics |
| Oracle leakage | Critical | Reference/U24-selected candidate appears artificially strong | `CONTROL_ONLY` labels and causal runtime features |
| Rescue/cache cascade | Critical | New errors after a locally good retry | Actual integrated runs; non-trigger identity and subsequent-chunk audit |
| Preview deadline collision | High | p95 regression despite low mean RTF | Preview-first scheduler and paced worst-case tests |
| VAD pause confusion | High | Cut speech, false rescue, normalization reset errors | Acoustic boundary metrics and pause-aware triggers |
| Resampling/chunk artifacts | High | Live WER differs from file benchmark | Stateful reference, signal tests, randomized chunking |
| Stereo loss/cancellation | High | Missing speech on real devices | Explicit channel tests and frozen deterministic policy |
| Browser fallback changes DSP | Medium | Device-dependent irreproducible accuracy | Log actual capture settings; test fallback separately |
| Geometry/normalizer confound | Medium | Refined output worse on some domains | Exact U24 control, separate normalization diagnostics, per-clip regret |
| Silent committed-text rewrite | High | “Stable” contract becomes meaningless | Explicit pending/revised/final events |
| Memory/snapshot growth | Medium | 8 GB pressure or long-session degradation | Bounded ring, RSS and soak measurements |
| Hardware/runtime drift | Medium | Timing does not transfer | Same-host paired controls and pinned ORT/config hashes |
| Numeric formatting mistaken for recognition | Medium | “corrode/corro” silently rewritten to intended “crore” | Preserve raw ASR; separate conservative ITN with acoustic evidence |

---

## 12. Required experiment artifact schema

Every new experiment should emit enough information for another model to reproduce the claim without rerunning inference unnecessarily.

```json
{
  "experiment_id": "P3C_example",
  "evidence_label": "MEASURED | RECOMPUTED | DERIVED | HYPOTHESIS",
  "parent_commit": "...",
  "code_hash": "...",
  "model": {
    "name": "parakeet06b-v2",
    "weight_hashes": {},
    "graph_hash": "...",
    "ort_version": "1.22.0",
    "threads": 2
  },
  "dataset": {
    "name": "dev_screen",
    "keys_hash": "...",
    "locked": false,
    "clips": 30,
    "audio_s": 239.86,
    "reference_words": 640
  },
  "config": {
    "Q": 8,
    "A": 6,
    "L": 128,
    "W": 128,
    "halo": "mean",
    "normalizer": "running",
    "preview_contract": "...",
    "refinement_contract": "...",
    "trigger": "frozen causal rule or CONTROL_ONLY"
  },
  "accuracy": {
    "scorer": "official_oasr",
    "edits": null,
    "substitutions": null,
    "deletions": null,
    "insertions": null,
    "wer_percent": null,
    "other_scorers_separate": {}
  },
  "preview": {
    "alignment_clock": "model_clock | acoustic_forced | manual | null",
    "lag_p50_s": null,
    "lag_p95_s": null,
    "coverage": null,
    "token_survival": null,
    "visible_retraction": null,
    "preview_wer": null,
    "preview_wer_null_reason": null
  },
  "stable_and_final": {
    "stable_lag": {},
    "final_lag": {},
    "eos_to_final_s": {},
    "identity_to_control": {}
  },
  "compute": {
    "paced": null,
    "encoder_s": null,
    "stable_decode_s": null,
    "preview_decode_s": null,
    "refinement_s": null,
    "compute_rtf": null,
    "wall_audio_ratio": null,
    "peak_rss_mb": null,
    "backlog": null,
    "contention_flag": null
  },
  "safety": {
    "empty_outputs": null,
    "loop_4gram": null,
    "collapse_rows": null,
    "new_collapses": null,
    "duplicate_or_lost_segments": null
  },
  "trigger": {
    "rate": null,
    "refined_audio_fraction": null,
    "missed_rescues": null,
    "false_rescues": null
  },
  "per_clip": [],
  "failures": [],
  "verdict": "PASS | FAIL | INCONCLUSIVE | CONTROL_ONLY"
}
```

---

## 13. Final decision logic for the research model

### Continue Tier A text reuse only if

- the zero-ORT oracle finds at least four genuinely recoverable edits; and
- a frozen causal policy realizes a meaningful fraction without new insertions, preview changes, or state contamination.

### Continue final refinement only if

- the all-U24 control reproduces its saved dev-screen output exactly;
- the preview remains unchanged;
- the confirmed-Z1-only arm improves actual final text while preserving all 28 non-flagged rows, rather than merely matching the derived substitution oracle on paper;
- final improvement justifies EOS/pause finalization cost;
- any broader selective trigger catches enough errors without unacceptable regret.

### Continue online adaptive lookahead only if

- final-only refinement is insufficient for the product requirement;
- the all-A24 local-rescue oracle shows substantial headroom;
- stable holdback and additional acoustic wait are explicitly acceptable;
- integrated state/cascade and preview-deadline tests pass.

### Stop and report the limit if

- errors are absent from both preview and stable E14 outputs and Tier B is not permitted;
- triggers cannot distinguish rescue-worthy spans at an acceptable false-positive rate;
- refinement regressions erase pooled gains;
- extra work violates preview p95/backlog requirements;
- collapse or state-identity failures appear.

A well-supported negative result is a successful research outcome.

---

## 14. Local Frost source and artifact manifest

### 14.1 Current Q8/A6 dual-state system—read first

| Path | What it proves/provides |
|---|---|
| `PRODUCT.md` | Current product contract and evidence anchors |
| `docs/superpowers/specs/2026-12-28-frost-dual-state-streaming-design.md` | Preview design, non-goals, and validation contract |
| `results/frost_q8a6_dual_state_preview.json` | Current 30-clip preview/stable events, WER, RTF, lag, survival, coverage, horizon, identity gates |
| `results/frost_dual_state_live_server_smoke.json` | Silence lifecycle smoke only; no speech accuracy or acoustic-latency evidence |
| `results/wave17_step3_q8a6_paced.json` | Paced Q8/A6 baseline compute and model-clock stable lag |
| `results/wave17_step3_small_e_baseline.json` | Same-screen Q8/A6/U24 references, hypotheses, OASR edits, unpaced compute controls |
| `docs/frost_dual_state_preview/VALIDATION_REPORT.md` | Reviewed current gates, horizon table, interpretation, limitations |
| `docs/frost_dual_state_preview/LIVE_SERVER.md` | Current developer-server launch/API and validation boundaries |
| `frost/stream/dual_state_live.py` | Raw preview/commit/final event generation and state separation |
| `frost/stream/lookahead_preview.py` | Speculative TDT decode, preview event/survival, and final-identity helpers |
| `experiments/exp1a_lookahead.py` | `LookaheadEncoder` capture lineage for already-computed lookahead rows |
| `experiments/frost_q8a6_dual_state_preview.py` | Current evaluation harness |
| `experiments/frost_dual_state_live_server.py` | Current Q8/A6 live worker and final-pass-off behavior |
| `web_ui/dual_state_live.js` | Capture, resampling metadata, SSE/visible-state handling |
| `web_ui/frost-capture.worklet.js` | Actual channel-0 capture path |
| `tests/test_frost_dual_state_preview.py` | State isolation/identity and preview contract tests |
| `tests/test_wave17_step3_small_e_baseline.py` | Small-E baseline/control tests |

The preserved `results/frost_q8a6_dual_state_preview_smoke_initial_failure.json` is a failed initial attempt and must not be cited as passing evidence. The passing smoke and full artifacts are the valid ones.

### 14.2 Evaluation and current engine

| Path | Purpose |
|---|---|
| `docs/wave17_research/EVALUATION_CONTRACT.md` | Official OASR protocol, pacing, preview scoring, locked-eval rules |
| `experiments/wave17_eval_contract.py` | OASR and raw-HF scorer implementations |
| `experiments/whisper_normalizer/` | Vendored normalizer provenance |
| `frost/wer.py` | Internal WER/CER implementation used for recomputed dev-screen CER |
| `frost/stream/stateful_encoder.py` | U24/Q8 geometries, caches, normalizer, TDT, collapse/rescue/final-pass machinery |
| `frost/stream/local_agreement.py` | Controller-only anti-flicker mechanism; parameters not validated as accuracy gains |
| `frost/stream/feature_dump.py` | Existing join/feature logging lineage |
| `frost/stream/relpos_slice_cache.py` | Exact relative-position compute optimization |
| `experiments/stateful_live_server.py` | Older U24 live/final-pass behavior; not the current Q8 worker |
| `scripts/mic_client.py` | Microphone/resampling cautions |

### 14.3 Historical syntheses—use with snapshot labels

| Path | Role |
|---|---|
| `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` | Broad Frost architecture, waves 1–14, mechanisms, full-set tables, negative ledger; later Wave-15/16/17 and dual-state results supersede stale pending/projection statements |
| `docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md` | Historical hypotheses and protocols; projected numbers are not results |
| `docs/wave15_sprint/WAVE15_STATUS_REPORT.md` | Measured Phase 0–3 results, offline anchor, full rescue, MT-KV, tail pads, H14, A96, paced U24 |
| `docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md` | Seven-track synthesis, RTS/FMT/JAW/controllers, alternative-model and fenced-training map |
| `docs/wave16_single_model/RESEARCH_EVALUATION_PROTOCOL.md` | Research/evaluation discipline |
| `docs/wave16_single_model/research/` | Adversarial architecture, causalization, component, decoding, FMT, memory/compute reviews; hypotheses require primary-result verification |

### 14.4 Full-set, rescue, refinement, and latency evidence

| Path | Evidence |
|---|---|
| `docs/LIBRI_FULL_BENCH_REPORT.md` | Full-Libri U24 accuracy/RTF/lag and metric definitions |
| `docs/LIBRI_FULL_BENCH_SMART_REPORT.md` | Smart final-pass gains/regressions/cost |
| `docs/LATENCY_SWEEP_REPORT.md` | U24 subset accuracy and model-clock latency lineage |
| `results/libri_full_bench_fixed.json` | Corrected U24 full-set baseline |
| `results/libri_full_bench_smart.json` | Full-set smart refinement |
| `results/libri_full_offline_int8.json` | Same-model offline int8 anchor |
| `results/libri_full_offline_int8_verify.json` | Offline verification |
| `results/libri_full_rescue.json` | Completed full-Libri rescue run |
| `results/libri_full_rescue_verify.json` | Rescue identity/verification |
| `docs/WAVE14_RESCUE_REPORT.md` | Rescue algorithm, sample282/T1-A validation, Earnings22 pause trap |
| `docs/EARNINGS22_AA_REPORT.md` | Earnings22 domain/rescue/offline evidence |
| `results/earnings22_digit_bench.json` | End-to-end digit-gate run |
| `results/earnings22_digit_official.json` | Official OASR digit-gate rescore |
| `results/earnings22_digit_views_official.json` | Post-processing views, separately labeled |
| `results/earnings22_digit_paired_timing.json` | Paired final-pass cost |
| `results/paced_token_latency_u24.json` | Paced U24 subset latency |
| `results/paced_token_latency_u24h14.json` | Paced H14 comparison |

### 14.5 Low-latency and failed-direction evidence

| Path | Evidence |
|---|---|
| `results/exp1a_lookahead.json`, `results/exp1a_lookahead_by_dataset.json` | U24 lookahead preview WER(h), survival, decode cost |
| `docs/wave15_sprint/exp1a_results.md` | Interpretation and h6 NO-GO |
| `results/mtkv_canaries.json`, `results/mtkv_libri90.json`, `results/mtkv_libri90_single_max.json` | MT-KV parity and compute |
| `docs/wave15_sprint/mtkv_results.md`, `docs/wave15_sprint/mtkv_single_max_results.md` | MT-KV limitations |
| `results/exp1d_relpos_parity.json` | RelPos parity/compute |
| `results/exp2a_tailpad.json` | Tail-pad kill |
| `results/exp2b_pad_zoo.json` | Halo/pad diagnostics and blocked variants |
| `results/exp2e_tiny_canaries.json`, `results/exp2e_h14_canaries.json` | Q8/A6 collapse/halo and H14 evidence |
| `docs/wave15_sprint/exp2e_results.md` | Canary interpretation |
| `docs/wave15_sprint/h14_results.md`, `docs/wave15_sprint/h14_integration.md` | H14 status and limits |
| `results/exp3a_cone_*.json`, `docs/wave15_sprint/exp3a_*.md` | A96/A48 exact-cone experiments and failed exactness gate |
| `docs/wave16_single_model/exp13_pc_softmax_results.md` | PC-Softmax/Mean-Field kill |
| `results/wave16_exp13_pc_softmax.json` | Primary PC-Softmax measurements |
| `docs/WAVE10_SELECTIVE_REPORT.md` | Adaptive chunk routers, oracle versus actual cascade |
| `docs/wave16_single_model/exp11_results.md`, `docs/wave16_single_model/exp12_results.md` | Sliding-prefix/component results; read with Wave-17 replay labels |
| `results/wave17_step1_exp11_replay.json` | Zero-ORT replay under current scorer/contract |
| `results/wave17_step2_corp_control.json` | CORP control status |
| `results/wave17_step4_jmt_fir_probe.json` | JMT-FIR KILL: teacher-forced KL improved while free-running OASR worsened |
| `results/wave17_step5_rts.json` | RTS graph controls and timing-gate disablement |
| `results/wave17_step5_rts_invalid_decode_schedule.json` | Preserved invalid attempt; not passing evidence |
| `results/wave17_historical_oasr_rescore.json` | Historical scorer alignment; use raw stored texts and exact labels |

### 14.6 Mechanism sources

The seven `docs/wave13_research/*` paths below are cited by the compendium but are **absent from this worktree**. Treat their detailed numbers as compendium-carried historical evidence until the original documents are retrieved; do not tell the frontier model that they were independently opened here.

| Path | Evidence |
|---|---|
| `docs/wave13_research/02_component_layer_math_model.md` — cited, absent locally | Convolution/attention/component math and corrected parameter accounting |
| `docs/wave13_research/04_negative_results_ledger.md` — cited, absent locally | Original consolidated negative ledger |
| `docs/wave13_research/05_500ms_latency_frontier.md` — cited, absent locally | Why fast immutable text is structurally different from preview |
| `docs/wave13_research/07_tdt_emission_beam.md` — cited, absent locally | TDT beam defects and duration behavior |
| `docs/wave13_research/08_exact_compute_runtime_hardware.md` — cited, absent locally | Measured compute fit and hardware boundaries |
| `docs/wave13_research/09_int8_frontier_feature_alignment.md` — cited, absent locally | Quantization/normalizer diagnostics |
| `docs/wave13_research/10_collapse_dynamics.md` — cited, absent locally | Collapse mechanism |
| `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` §5–§6 | Locally available synthesis of those mechanisms and the negative ledger; primary-artifact verification is still required for load-bearing reuse |
| `docs/WAVE9_SPEC_REPORT.md`, `docs/WAVE9_ACCURACY_REPORT.md` | Provisional confidence/early-commit negatives and accuracy frontier |
| `docs/WAVE10_HALO_REPORT.md`, `docs/WAVE10_SELECTIVE_REPORT.md` | Halo/collapse and selective-routing primary reports |
| `docs/WAVE11_COLLAPSE_REPORT.md`, `docs/WAVE11_TINY_REPORT.md` | Collapse lock-on/predictor fixed point and halo variants |
| `docs/WAVE11_QUANT_REPORT.md`, `docs/WAVE11_ATTN_REPORT.md` | Quantization and attention diagnostics |
| `docs/STATEFUL_VALIDATION_REPORT.md`, `docs/STATEFUL_FIX_REPORT.md`, `docs/STATEFUL_HARDEN_REPORT.md` | TDT parity, collapse root cause, detector/fallback validation |
| `docs/wave13_sprint/h15_tdt_beam.md`, `docs/wave13_sprint/h01_report.md`, `docs/wave13_sprint/h04_selector.md` | Corrected beam, onset-repair kill, and partial rescue selector |
| `docs/wave13_sprint/bo_cmvn_screen.md`, `docs/wave13_sprint/e22_gate_official.md` | Normalizer failure and Earnings22 official gate |
| `docs/CONTEXT_WINDOW.md`, `docs/FROST_COMPLETE.md` | Early non-Parakeet VAD/context-window evidence; do not transfer as current-model proof |
| `docs/wave16_single_model/exp12_results.md`, `docs/wave16_single_model/exp13_mtkv_results.md` | Minimum-phase kill and MT-KV optimization/lag results |
| `docs/wave16_single_model/m5_benchmark.md` | Native alternative-checkpoint controls |
| `docs/WAVE11_KV_REPORT.md` | KV/memory facts |
| `docs/WAVE9_WAVEFRONT_REPORT.md` | U24 parity and earlier wavefront results |

### 14.7 Provenance cautions

- Some historical artifacts and checkpoints live under `%LOCALAPPDATA%\\Temp\\opencode` and are non-archival. Do not claim to have independently reverified a trace if only the durable gate in a results JSON remains.
- `docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md` is referenced by Step-3/4/5 artifacts but is absent from this worktree. Use the local implementations and results, not the missing plan, as the available evidence.
- Current preview final-identity verification used the saved baseline checkpoint; the durable repo artifact records the 30/30 gate.
- Test counts vary by date/suite. Name the exact command/date rather than quoting a single timeless suite size.
- Full rescue RTF was affected by a feature-dump/different host conditions; use its accuracy/identity results, not a naïve speed comparison.
- No valid same-screen paced U24 wall/acoustic latency artifact was found. Keep it null rather than importing a different dataset's 2.25/3.05 s values into the dev-screen table.
- `wave17_historical_oasr_rescore.json` U24 15.4705% is a collapse-heavy 12-canary + 10-Libri90 mixture, not a 90-clip or full-set score. TV is one clip (about 0.61 pp/word), Monsoon6 about 1.06 pp/word, and Libri90 roughly 0.06–0.07 pp/word; small-set changes need exact edit counts.

---

## 15. Copy-ready kickoff prompt

The following is a condensed instruction, but it should be used **with the full packet above**, not as a replacement for the evidence.

```text
Act as an adversarial senior streaming-ASR researcher. Use the attached Frost research packet and repository.

Goal: improve Q8/A6 stable/final accuracy while preserving the current fast revisable preview (E14=1.12 s; model-clock preview lag 0.313 s p50 / 0.48865 s p95). Current same-screen OASR WER is Q8/A6 4.0625% (26 edits) versus U24 1.5625% (10 edits). Preview survival 83.67% is not preview WER.

Hard defaults: no training, no second ASR/runtime teacher, no extra encoder pass for preview, no locked evaluation, no production/acoustic-latency claims. Q8/A6 means 8 core + 6 lookahead frames, not quantization bit widths.

Work in stages:
1. Verify the packet against primary artifacts and correct any errors with citations.
2. Produce the paired 30-clip error atlas and identify error concentration/mechanisms.
3. Using only saved traces, compute the oracle headroom for rescuing stable errors from existing preview tokens. Separate oracle ceiling from a causal policy.
4. Audit live resampling/channel/browser-DSP risks and propose deterministic signal-level controls.
5. Design Tier-B all-U24 EOS and same-model whole-utterance refinement controls. Require the U24 all-refine control to reproduce the saved 10-edit output before selective refinement. Then test confirmed-Z1-only final refinement: its two rows hold 11/26 edits; U24 substitution gives only a derived 18-edit oracle, and all 28 non-flagged rows must remain exact.
6. Rank Tier A and Tier B options by measured headroom, preview nonregression, stable/final latency, compute, collapse risk, and evidence strength.
7. Pre-register exact experiments, controls, data keys, statistical tests, stop rules, and artifact schema before requesting inference.
8. Include contrarian evidence and closed Frost negatives. Do not retry PC-Softmax, tail pads, naïve/corrected TDT beam, JMT-FIR, minimum-phase DWConv, static DQL variants, always-on halo/IAR, or A20→A24 chunk-splice routers without a genuinely new ingredient.
9. Keep preview, stable, and final outputs separate. Never use references or oracle transcripts in a runtime trigger. Never call ITN acoustic accuracy.
10. Return a cited research report with MEASURED/RECOMPUTED/DERIVED/HYPOTHESIS/PROPOSED labels, per-clip regret, negative results, and an explicit continue/stop recommendation.

Start read-only and zero-ORT. Ask before any ASR inference or evaluation outside dev_screen. Do not merely summarize the packet: produce new verification, oracle analysis, and a defensible research decision.
```

---

## 16. Bottom line

The current Q8/A6 system has already proven a useful engineering result: **fast revisable words without another encoder pass and without changing the stable baseline**. It has not proven fast final-quality recognition.

The best research strategy is not another optimistic boundary trick. It is:

1. quantify what the existing preview can rescue for free;
2. repair real frontend/live-input losses;
3. prove delayed same-model refinement as an all-rescue control;
4. test confirmed-Z1-only final refinement before any broader router, preserving all non-flagged rows;
5. add broader selective refinement only with causal triggers and per-clip safety analysis;
6. use online adaptive lookahead only if stable—not just final—accuracy must improve and additional stable wait is acceptable.

That program can preserve the fast visible preview while honestly improving final accuracy. It cannot guarantee identical accuracy and identical immutable-word latency at E14, and no result in this packet should be presented as production evidence without independent acoustic alignment, robust long-form/live tests, and separately authorized frozen evaluation.
