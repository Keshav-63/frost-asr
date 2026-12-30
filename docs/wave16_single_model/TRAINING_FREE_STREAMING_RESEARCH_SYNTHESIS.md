# Training-Free Word-Level Streaming ASR — Seven-Track Research Synthesis

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Top line:** None of the seven research tracks found a validated training-free route to append-only,
near-offline text at 0.30–0.56 s lag while also meeting the i3 compute target. The highest-value
untested v2-derived path is **deadline-correct measurement + fused tail-refresh sliding prefix (RTS)**;
FMT/JAW are secondary output-space diagnostics, G4 is the leading alternative-checkpoint fallback, and
cache-aware distillation remains the strongest fenced training route.

## 1. Scope and decision rules

The target is one approximately 0.6B-or-smaller encoder + decoder + joiner at inference, no runtime
teacher or ASR sidecar, 0.30–0.56 s steady word lag, Libri90 Whisper-normalized WER <=4% (ideally near
2.53%), and practical operation on i3-1115G4 / 2 threads / 8 GB RAM with an E2E RTF target <=0.20.
Closed-form calibration is allowed; no laptop gradient training is allowed.

The primary metric is the **combined** result: final WER, irreversible commit error, deadline coverage,
p50/p95 committed-word lag, total RTF, peak RSS, and canary reliability in the same run. Mutable preview
metrics are reported separately and never relabeled as committed-text results.

Sources below distinguish local measurements, external primary evidence, derived arithmetic, and
untested hypotheses. Full reports are indexed in §11.

## 2. What the local evidence actually establishes

| Result | Correct interpretation |
|---|---|
| U24: Libri90 WER about 2.53%, lag p50 2.585 s, RTF about 0.176 | Strong accuracy/compute baseline; latency is the problem |
| Sliding prefix: final/interim WER 3.27–5.63% at 320–480 ms horizons | Positive accuracy oracle only; `paced=false`, prefix-local normalization, no deadline-lag measurement |
| Sliding-prefix commit WER 40–54%, 828 EOS conflicts | Substantially a commit/EOS integration failure; not proof that the encoder cannot support streaming |
| Sliding-prefix RTF about 0.55–0.67, worse on long clips | Whole-prefix re-encoding is the primary compute blocker |
| MT-KV: mutable lag 1.5235 s, exact 22/22 committed spine, RTF 0.450 | Correctness mechanism works; target lag and compute do not |
| Nemotron 160: lag 0.456 s, WER 4.945%, RTF 0.870 | Native low lag exists but misses local accuracy and compute |
| Nemotron 560: lag 0.739 s, WER 5.520%, RTF 0.224 | Misses all three targets; WER anomaly vs 160 needs configuration audit |
| Unified 560: WER 2.645%, RTF 2.337 | Accuracy is promising; buffered left-context recompute is prohibitive |
| Tiny Causal-CORP: held-out causal WER 108–117%, bad offline controls | Exact 2+1-clip fit rejected; not a proof that every behavior-level or larger calibration is impossible |
| Min-phase, PC-Softmax, direct weight merging | Closed; do not rerun unchanged |

The official Unified work also shows why ordinary chunking is insufficient: it jointly trains chunked
attention and Dynamic Chunk Convolution rather than treating streaming as a mask rewrite
([paper](https://arxiv.org/abs/2604.19079), [model card](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)).
TDT supplies token and duration distributions, but durations describe alignment and frame skips—not
unheard future acoustics ([TDT paper](https://arxiv.org/abs/2304.06795)).

## 3. Complete direction map

| Direction | Status | Research decision |
|---|---|---|
| Static masks / small-A cache-only conversion | **Closed for accuracy** | Small lookahead loses future attention and conv context; no exact R<=7 conversion exists |
| Min-phase causal DWConv | **Closed** | Magnitude matching did not preserve model behavior |
| PC-Softmax / Mean-Field / virtual Mean-KV | **Closed** | Generic background mass or mean future K/V did not repair WER/collapses |
| Independent tiny Causal-CORP | **Closed configuration** | Do not repeat the 2+1-clip fit; broader calibration is low priority |
| Direct Parakeet/Unified merging | **Closed** | Tokenizer, latent-lineage, and weight-basin incompatibility |
| Whole sliding-prefix re-encode | **Accuracy oracle; compute-blocked** | Preserve as teacher/reference for RTS, not as the runtime design |
| **Fused tail-refresh sliding prefix (RTS)** | **OPEN — lead v2-derived experiment** | Share old prefix state and refresh only a short real contiguous tail in one weight stream |
| Deadline word clock / EOS flush | **OPEN — mandatory** | Fix measurement and commitment before judging RTS or preview accuracy |
| APCC adaptive aligned consensus | **OPEN, controller-only** | May reduce irreversible errors; cannot solve encoder compute by itself |
| AWKR adaptive wait + bounded retraction | **OPEN, preview/controller** | Honest stable-preview mechanism; committed coverage must still pass |
| Top-slice wide refresh | **CONDITIONAL** | Only if RTS is close on WER but needs a longer effective refresh horizon |
| Closed-form FFN pruning | **CONDITIONAL** | Only if RTS meets WER but narrowly misses RTF/RSS |
| **FMT joiner-behavior transport** | **OPEN — secondary oracle** | Novel output-space mechanism; does not solve prefix recompute |
| JAW joiner-Jacobian calibration | **OPEN — cheaper secondary** | Behavior-weighted but teacher-forced/off-policy risk; below FMT |
| DRT shared nonlinear residual transport | **LOW PRIORITY** | Still activation reconstruction; require a large screening gain over CORP |
| VKV/VFK virtual future K/V | **HOLD / trained sidecar** | Closed-route overlap and non-causal-conv premise; no immediate ORT work |
| G4 cache-aware Unified | **OPEN — alternative checkpoint** | Strongest non-v2-derived fallback; frozen cache is approximate, not exact |
| Unified ↔ Nemotron RNNT head diagnostic | **LOW-PRIORITY DIAGNOSTIC** | Exact token IDs make it clean; it does not improve encoder RTF or lag |
| Nemotron encoder → Parakeet TDT head | **HIGH-RISK HYBRID** | Shape-compatible but latent/duration/compute ceilings unresolved |
| Native smaller streaming models | **SHADOW ONLY** | No verified local Pareto winner; published WER is not Libri90-comparable |
| Cache-aware TDT / Unified fine-tuning | **FENCED GPU TRACK** | Highest-probability architecture if training is later authorized |
| Stable preview + delayed final text | **HONEST PRODUCT FALLBACK** | Useful single-model product, but not a claim of 0.56 s final commitment |

## 4. Lead proposal — Fused Tail-Refresh Sliding Prefix

### 4.1 Mechanism

Keep the accurate sliding-prefix principle: decode a recent tail with real bidirectional context rather
than pretending stale causal states contain future information. Remove its whole-prefix cost:

1. Freeze old prefix K/V and convolution state at a word-boundary anchor.
2. At each 400–480 ms hop, process **new frames plus a short contiguous old-tail refresh**.
3. Evaluate all queries layer-by-layer in **one call**, so encoder weights stream once.
4. Decode the refreshed tail and commit words with a deadline/word-clock rule; newer words remain
   mutable preview.

The initial geometry is Q5/E7 or Q6/E9 only as a hypothesis. `T(E)=50.43+3.143E ms` was measured on
E=24..40; extrapolating it to E=5..9 is not evidence. The first timing experiment decides whether any
RTS accuracy run is justified.

### 4.2 Technical invariants

- Full-layer refresh starts with a **contiguous tail**. Arbitrary TDT-visited frame gathering changes
  DWConv and relative-position semantics.
- Rewind/rebuild tail conv state, K/V, relative positions, quantization ranges, and cache indices at
  every layer. No stale tail state may be presented as refreshed.
- New and refresh queries share one layer-by-layer call. A second full-depth call pays the fixed weight
  stream again and is likely infeasible.
- TDT timestamps are decoder predictions, not ground-truth lag. Use independent alignment for true
  reference word-end lag, or label the result explicitly as model-clock lag.
- Every preview, refresh, verification, fallback, and controller cost belongs in total RTF.

### 4.3 Falsification gates

- **Timing kill:** measured small-E cost leaves no room for decoder/front-end overhead at the required
  Q hop and <=0.20 RTF.
- **Graph kill:** full-window/offline control does not reproduce the reference behavior, or cache
  rewinds create state mismatches.
- **Accuracy screen:** raw/no-refresh control, contiguous RTS, and whole-prefix oracle are compared on
  the same clips. Empty/gibberish output or new canary collapse stops the run.
- **Libri90 gate:** final committed WER <=4.0% for promotion consideration, zero new collapses, total
  RTF <=0.20, and measured deadline lag within target. A diagnostic 4–6% result may justify top-slice
  research but is not a product pass.

## 5. Commitment and measurement must be repaired first

### 5.1 Metric repair

Replay saved sliding-prefix ticks with an explicit commit/flush policy. Report:

- final committed WER, including every uncommitted/deleted word;
- irreversible commit error against the offline transcript;
- deadline coverage `Cov(0.56 s)` and p50/p95 commit lag;
- preview WER/PWER separately;
- UPWR, UPSR, and retraction rate;
- every encoder/decoder/control second in total RTF.

LocalAgreement-2 confirms a matching prefix in two updates and never revises it
([paper](https://arxiv.org/abs/2307.14743), [official implementation](https://github.com/ufal/whisper_streaming)).
It does not establish that the shared word is correct. The 828 EOS conflicts must be fixed rather than
used as evidence against the encoder.

Independent reference word-end alignment is currently a gap. If it is unavailable, report sequence
WER under forced deadline/flush rules and separately label TDT-derived “model-clock” timing; do not
call the latter reference-acoustic lag.

### 5.2 Controller order

1. **Forced deadline + EOS flush:** simplest correct baseline; no confidence model.
2. **APCC:** aligned support across 2–4 decodes, horizon coverage, drift detection, and risk-dependent
   required agreement. One repeated error is not enough for a high-risk word.
3. **AWKR:** adaptive per-word wait with a bounded retractable preview tail. Later preview words may be
   shown while an earlier word is withheld, but committed text remains a contiguous append-only prefix.
4. TDT duration/entropy risk features only after replay shows they separate stable from unstable words.
   Softmax confidence is not assumed calibrated.

Stability metrics follow established streaming-ASR work: UPWR/UPSR measure unstable prefixes and revised
segments, and lower flicker generally costs additional delay
([Shangguan et al.](https://arxiv.org/abs/2006.01416)). Same-model preview reranking can reduce flicker
without changing final recognition, but it is not an accuracy mechanism
([Bruguier et al.](https://www.bruguier.com/pub/deflickering.pdf)). Explicit bounded retraction follows
the opportunistic-decoding principle of revising only the provisional tail
([Zheng et al.](https://aclanthology.org/2020.acl-main.42/)).

## 6. Conditional amplifiers

### 6.1 Top-slice wide refresh

If contiguous RTS reaches roughly 4–6% WER with acceptable RTF/lag, test only the last 2–3 layers over
a wider visited context. This targets late layers' greater future sensitivity without paying another
full 24-layer weight stream. Its fixed-cost scaling is unmeasured; bottom-layer staleness may make it
useless. Require at least 0.3 pp improvement to justify the added graph complexity and <=4% final WER
for promotion.

### 6.2 Closed-form FFN-width pruning

For a kept FFN channel set `K`, refit `W2` from calibration activations by ridge and remove the unused
rows/columns. This preserves a single ordinary encoder graph with smaller MatMuls and no runtime
adapter. Activation-aware low-rank compression has post-training precedent in other model families
([SVD-LLM](https://arxiv.org/abs/2403.07378), [ASVD](https://arxiv.org/abs/2312.05821)), but not verified
accuracy on this ASR model.

Start at 12.5% width reduction, with an unpruned re-quantized control and disjoint calibration. Use it
only when RTS meets accuracy but narrowly misses RTF/RSS. Parameter/MAC reductions are not measured
wall-clock gains, and smaller MatMuls are not guaranteed faster on two cores.

## 7. Secondary output-space research — FMT and JAW

### 7.1 FMT

Future-Marginalized TDT Transport fits state-conditioned closed-form corrections to causal joiner token
and duration behavior, using three residual experts and a mode posterior mixed inside the existing TDT
head. The proposed adapter is about 468k parameters and requires no teacher at runtime. It is not the
closed global logit bias: it depends on current joiner/encoder/predictor features and models duration
as well as tokens.

Its name is a hypothesis: mixing empirical residual modes is not proof of a true posterior over future
audio. Its initially projected encoder RTF uses an invalid small-E extrapolation, and FMT does not solve
whole-prefix recompute. Initial use would be mutable preview only.

The correct first test is the **same-state oracle**: at an exactly aligned acoustic frame and predictor
state, replace the causal joiner output with the offline joiner output and follow the resulting complete
TDT trajectory. If even true teacher logits recover little of the sequence gap, close the output-space
family before fitting anything. If the oracle passes, compare one deterministic residual expert against
the three-mode mixture; a mixture that does not beat the deterministic baseline kills the claimed
future-posterior mechanism.

### 7.2 JAW

Joiner-Jacobian behavior calibration weights a final-hidden correction by the frozen joiner's local
sensitivity. A pointwise version can fold into an existing projection with zero added FLOPs, but it is
close to the linear IAR ceiling and teacher-forced gains may vanish under free-running histories. It is
a cheaper secondary experiment after the same-state oracle, not a replacement for RTS.

### 7.3 DRT and virtual K/V

Shared low-rank nonlinear residual transport is an activation-space ablation only. It must beat CORP
and its linear-only control by a large margin before any graph build. Virtual future K/V proposals are
held: they overlap closed virtual-Mean-KV/forecasting, and the architecture version incorrectly assumes
a causal-convolution backbone that frozen Parakeet does not have.

## 8. Component replacement and smaller models

### 8.1 G4 cache-aware Unified

Unified is the best alternative-checkpoint seed because its accuracy is already close to Parakeet and
its failure is buffered recomputation. Official sources describe cache passing as future work and warn
that cached decoding changes the training match; a frozen cache rewrite is approximate. Third-party
cache-aware implementations make local evaluation worthwhile, but their numbers are not Libri90/i3
proof. G4 must be labeled a different-checkpoint product path and still pass WER <=4%, real wall lag,
RTF <=0.20, and RSS gates.

### 8.2 Head/encoder hybrids

Parakeet-v2 and Unified/Nemotron do not have an exact vocabulary permutation: only 675/1,024 token
strings overlap and 20 nonblank IDs match. Unified and Nemotron, however, share token IDs, making their
RNNT head pair the cleanest latent-alignment diagnostic.

A Nemotron encoder → ridge → Parakeet-TDT head is graph-feasible because d_model and frame rate match,
but shape compatibility does not solve latent semantics or TDT durations. More importantly, the head
swap does not improve Nemotron's measured encoder RTF or wall lag. Audit the anomalous Nemotron-560
configuration first; then use the exact-ID Unified-RNNT diagnostic before considering a TDT bridge.

### 8.3 Native smaller alternatives

Moonshine v2 Small Streaming (123M) and NVIDIA FastConformer Hybrid Large Streaming (114M) are possible
shadow benchmarks, not verified replacements. Published full-LibriSpeech/test-other figures cannot be
compared directly with Libri90. Moonshine's broader-domain average and autoregressive decoder are risks
([Moonshine v2 paper](https://download.moonshine.ai/docs/moonshine_streaming_paper.pdf)); the NVIDIA
model's published test-other WER suggests a likely accuracy regression
([model card](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)).

## 9. Fenced training routes

If cloud GPU training is later authorized, the order changes:

1. **Cache-aware TDT/self-distillation with causal conv and a shared chunk boundary.** This addresses
   attention, convolution, and emission behavior jointly and has the strongest architectural precedent.
   Stateful cache-aware exactness comes from training the same bounded-context graph, not from caching a
   full-context model ([Stateful Conformer](https://arxiv.org/abs/2312.17279)).
2. **Cache-consistent Unified fine-tuning.** Start from the accurate Unified checkpoint and train the
   actual cache-passing schedule.
3. **VFK sidecar only after a valid oracle and a causal-conv solution.** A learned future simulator is a
   training method, not a training-free fix ([CUSIDE](https://arxiv.org/abs/2203.16758)).
4. **Spiralformer-style depth rotation** as a compute optimization after the short-horizon accuracy
   ceiling passes ([Spiralformer](https://arxiv.org/abs/2510.00982)).

FastEmit/emission regularization is also training-side evidence, not proof that a frozen model can emit
early final words ([FastEmit](https://arxiv.org/abs/2010.11148)). No laptop training is proposed.

## 10. Ranked execution plan

| Order | Work | Cost character | Decision unlocked |
|---:|---|---|---|
| **0** | Saved-tick EOS/deadline metric replay; document alignment gap | Minimal/no ORT | Real sliding-prefix committed accuracy ceiling |
| **1** | Measure E=5,6,7,8,9,12 warm/cold small-E timing and RSS | Short ORT microbench | Whether any RTS/FMT small-chunk budget is credible |
| **2** | Graph-correct contiguous RTS prototype and offline controls | Implementation + small screen | Whether tail refresh preserves behavior |
| **3** | RTS Libri90 + canaries with forced deadline/EOS commit | Paired full benchmark | WER/lag/RTF frontier of the lead mechanism |
| **4** | APCC/AWKR only after the forced baseline works | Trace replay then paced run | Whether adaptive commitment improves ICE/coverage |
| **5A** | Top-slice wide refresh if WER is close | Conditional | Whether late-layer context closes the remaining gap |
| **5B** | Conservative FFN pruning if only RTF/RSS misses | Conditional | Whether the same RTS point fits the laptop |
| **Secondary** | FMT same-state oracle; JAW only if oracle unlocks it | Independent diagnostic | Whether output-space transport has a real ceiling |
| **Alternative** | Local cache-aware Unified G4 benchmark | Different checkpoint | Whether an existing seed beats the v2-derived route |
| **Fallback** | Stable mutable preview + delayed authoritative commit | Product track | Useful honest system if early final text remains impossible |

**Do not run all branches.** Each row is gated by the previous evidence. The first three implementation
tasks are: (1) metric/EOS replay, (2) small-E timing, (3) contiguous RTS graph-correctness prototype.

## 11. Evidence index

Full research reports and internal reviews:

- [FMT proposal](research/FMT_KIMI_REPORT.md) · [FMT review](research/FMT_INTERNAL_REVIEW.md)
- [Closed-form causalization](research/CAUSALIZATION_MATH_REPORT.md) · [review](research/CAUSALIZATION_MATH_REVIEW.md)
- [Adversarial feasibility audit](research/ADVERSARIAL_FEASIBILITY_AUDIT.md) · [review](research/ADVERSARIAL_FEASIBILITY_REVIEW.md)
- [Architecture conversion](research/ARCHITECTURE_CONVERSION_REPORT.md) · [review](research/ARCHITECTURE_CONVERSION_REVIEW.md)
- [Memory/compute](research/MEMORY_COMPUTE_REPORT.md) · [review](research/MEMORY_COMPUTE_REVIEW.md)
- [Component surgery](research/COMPONENT_SURGERY_REPORT.md) · [review](research/COMPONENT_SURGERY_REVIEW.md)
- [Decoding algorithms](research/DECODING_ALGORITHMS_REPORT.md)
- [Common evaluation protocol](RESEARCH_EVALUATION_PROTOCOL.md)

## 12. Unresolved questions

1. What is the sliding-prefix oracle's true deadline-constrained WER and reference-aligned word lag?
2. Does small-E encoder cost leave any RTF headroom after front-end, decoder, and cache overhead?
3. Can a short contiguous RTS tail preserve <=4% WER over frozen prefix state?
4. Can late-layer-only refresh recover enough additional context without another full weight stream?
5. Do TDT duration/entropy features predict revision risk better than age/deadline alone?
6. Does the FMT same-state oracle recover a substantial sequence-level gap?
7. Can cache-aware Unified meet local WER, wall-lag, and RTF simultaneously on this i3?
8. Is the Nemotron-560 WER anomaly caused by configuration/mask/cache handling?
9. Can conservative FFN pruning preserve accuracy and actually reduce wall time rather than only size?
10. If RTS and the alternative checkpoint both fail, should the product explicitly choose stable preview
    plus delayed final text, or escalate to fenced cache-aware GPU distillation?

The honest present conclusion is therefore **not “the goal is impossible,” but “no branch has yet met
all constraints; RTS is the next cheap decisive test, with a clear fallback and no need to repeat the
closed experiments.”**
