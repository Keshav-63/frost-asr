# Independent review — Wave-17 JMT-FIR / TBC / TDT-EBD plan

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Reference: `docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md`.
Compared against `docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md`.

## Bottom line

The frontier plan is technically strong and adds three valuable things missing from the seven-track
research: exact joiner topology, additional failure forensics, and a cheap temporal joiner-hidden
correction. **JMT-FIR is the best new low-cost model experiment; RTS remains the more plausible route
to the full training-free target because it starts from real bidirectional context rather than trying
to repair a severely degraded small-lookahead encoder.**

The two approaches are complementary: RTS attacks encoder recomputation and context; JMT-FIR can attack
residual emission error with a tiny joiner-only adapter.

## Verified strengths

### 1. Exp 1.1 failure forensics are correct and immediately useful

Independent recomputation for `W4.8_hop0.48_h4_LA2HB0` confirms:

| Subset | Rows | Commit WER | Final WER |
|---|---:|---:|---:|
| No EOS conflict | 49 | **3.3688%** | 6.4716% |
| EOS conflict | 69 | **63.7448%** | 2.9564% |

The script also explicitly documents that its final tick covers the full utterance:
`final now = utterance_end + h*0.08`, with the real prefix ending at utterance end. Therefore the
frontier plan is right that the previous headline WER is not true mid-utterance deadline WER.

**Highest-ROI action:** punctuation/case-safe deterministic commit replay and correct mid-tick scoring.
The predicted <=4.5% commit WER is plausible but remains a hypothesis until replayed. Mid-utterance WER
must use the correct reference prefix/alignment, not the full future reference.

### 2. The Causal-CORP offline-control confound is real

`_build_ablation_model()` always constructs the causal-DWConv-patched model; `attention="offline"`
changes only attention evaluation. Thus the previous 83–108% “offline control” did not isolate the
W_o/FFN2 folds from causal-DWConv damage.

Restoring stock centered DWConv while retaining only the saved W_o/FFN2 folds is a cheap, high-value
diagnostic. It may change the interpretation of the tiny CORP failure, but it does **not** show that the
causal student works or justify another large calibration by itself.

### 3. JMT-FIR targets the right level with an unusually small runtime change

The joiner initializer shapes are confirmed:

- encoder projection: 1024 → 640;
- predictor projection: 640 → 640;
- output projection: 640 → 1,030 (1,025 token/blank logits + five durations).

Correcting the 640-dimensional pre-ReLU joint state is a direct behavior-level intervention. Temporal
features, uncertainty weighting, and duration-inclusive targets distinguish it from the closed global
logit bias and independent activation CORP. The encoder and decoder can remain untouched, and the
additional fp32 weights are only about 1.4 MB beyond the stock joiner.

This is simpler and cheaper than FMT's three-mode 1,030-output adapter. It has a higher chance of a
**measurable cheap improvement**, although not necessarily a higher chance of meeting the full target.

## Comparison with the seven-track conclusions

| Candidate | Main strength | Main risk | Recommended role |
|---|---|---|---|
| Punctuation-safe replay | Zero ORT; may immediately remove a large artificial commit failure | Does not improve the model or prove real word lag | **Run first** |
| Unconfounded CORP control | Separates DWConv damage from fold damage | Diagnostic only | **Run alongside replay** |
| **JMT-FIR** | Tiny temporal joiner adapter; no encoder rewrite; fast ablations from cached features | Teacher-forced/off-policy fit; raw small-A encoder may be too degraded | **Best new cheap model probe** |
| **RTS** | Uses real bidirectional context from the positive sliding-prefix oracle | Small-E cost and graph correctness unmeasured | **Best full training-free candidate** |
| FMT same-state oracle | Directly tests output-space sequence ceiling | Does not address encoder compute | Secondary diagnostic |
| q8_reuse + SC-Emit | Fixes a real bug and may improve mutable preview | Proposed 0.65 s / RTF 0.30 gates are below the hard target | Diagnostic, not a ship gate |
| G4 Unified | Existing accuracy and alternative checkpoint | Local cache/RTF still unproven | Parallel alternative-checkpoint fallback |
| **TDT-EBD + PFTA** | Trains causal conv, attention, and emission behavior jointly | GPU/data/cost; not training-free | **Best fenced full-target route** |

## Why RTS still has the stronger full-target premise

JMT-FIR starts from Q6/A4 or similar small-lookahead features. The best related small-A canary result is
still far from the desired WER, and the joiner cannot recover acoustic evidence that the encoder failed
to represent. It may fix systematic emission bias, but a 2–8+ pp repair is a substantial demand.

RTS instead recomputes a short tail with real future audio. Its starting oracle is much closer to the
accuracy target; its unsolved problem is compute. Therefore:

- **Most likely quick positive experiment:** JMT-FIR or punctuation replay.
- **Most plausible training-free path to <=4% at low lag:** RTS if small-E timing and cache correctness pass.
- **Best combined possibility:** RTS for encoder context + JMT-FIR for a residual 0.3–1 pp emission gap.

## Required corrections before executing the Wave-17 plan

### 1. Remove Stage-1 model-selection leakage

The plan says never select `λ/r/δ/τ` on Libri90, but Stage 1 screens seven ablations on 30 Libri90 rows
and then Stage 2 evaluates the winner on Libri90. That is still model selection on the evaluation set.

**Fix:** select all ranks, lags, weights, masks, and thresholds on disjoint train/dev/dev-screen clips.
Use Libri90 and canaries only after freezing the winning configuration. The deterministic punctuation
replay can be diagnostic, but any tuned SC-Emit policy must not be fitted on Exp 1.1/Exp 1A evaluation
rows and then evaluated on overlapping paced22/Libri90 rows.

### 2. Re-estimate active-ReLU masked ridge cost

For r=64 and K=7, p=452. With N≈8,000 events, each channel-specific Gram matrix costs approximately
`N*p² ≈ 1.64 billion` multiply-accumulates. Repeating that for 640 active-ReLU masks is approximately
**1.05 trillion MACs before the 640 linear solves**, with substantial repeated memory traffic. The
`<5 s` claim is not credible without a specialized shared/blocked solver.

**Fix:** Stage 0 should start with `m=1` shared-Gram Fisher/uncertainty weighting and no lag sweep.
Benchmark the solve. Add per-channel masks only after the cheap version passes, possibly at r=32 with
blocked processing. The runtime adapter remains cheap; it is the calibration estimate that is wrong.

### 3. Use wall-lag gates, not intrinsic-only lag

Q6/A4 has an intrinsic uniform mean around 0.52–0.53 s before processing. Adding an approximately
82 ms encoder call already puts the mean above 0.56 s, before arrival alignment and decoder overhead.
The proposed Q6/A4 point is a useful accuracy diagnostic, not a proven target operating point.

Include Q5/A3, Q6/A3, and Q5/A4 in the small timing/accuracy screen and report actual paced p50/p95 lag.
The alternate “or beats Nemotron-560” wording and q8_reuse's 0.65 s / RTF 0.30 gates are diagnostic
relaxations, not satisfaction of the original hard target.

### 4. Treat JMT-FIR's teacher-forced fit as off-policy until free-running decode passes

The target uses the offline teacher predictor path. A correction can reduce teacher-forced KL while
changing the student's token/duration trajectory and leaving the calibration manifold. Report:

- teacher-forced token/duration KL and agreement;
- free-running complete-sequence WER and emitting-frame recall;
- blank rate, duration histogram, loops, and empty outputs;
- punctuation-safe final committed behavior.

A KL gain without free-running improvement is a KILL, not an intermediate success.

### 5. Tighten terminology and runtime accounting

- `1 - ||p||²` is Gini-style predictive uncertainty, not the Fisher information matrix. It is a valid
  candidate weight but should be named accurately.
- The 384-dimensional nullspace follows from a 1024→640 linear projection. It does not prove that an
  r=64 projection is information-preserving; that rank reduction is an additional approximation.
- Measure actual added joiner time in ORT. FLOP estimates do not include extra graph-call/memory
  overhead, and “<0.0001 RTF” is not yet measured.

### 6. Re-budget the fenced GPU route

TDT-EBD + PFTA is scientifically coherent: progressive future-tap annealing avoids an abrupt causal
shock, and behavior/duration/blank losses target the observed failures. However, 200–960 hours of audio
plus a 0.6B teacher/student in 4–10 single-GPU hours for $3–12 is an optimistic unmeasured budget.
Keep the method, but require a small pilot to measure samples/s, memory, and expected wall time before
promising cost.

## Recommended execution order

1. **Zero-ORT punctuation-safe commit replay + true mid-tick/reference-prefix scoring.**
2. **Unconfounded stock-DWConv CORP offline control.**
3. **Small-E timing and unmodified Q/A baseline**, including the wall-lag-feasible geometries.
4. **Cheap JMT-FIR probe:** r=64 or 32, `m=1`, δ=0, uncertainty weighting; masked/lag variants only
   after a shared-solve pass.
5. **If JMT-FIR gains >=2 pp on disjoint dev-screen and survives free-running decode:** freeze the
   configuration and run Libri90 once.
6. **If the sliding-prefix replay confirms <=4.5% and small-E timing fits:** build contiguous RTS in
   parallel as the stronger full-target candidate.
7. **Combine only on evidence:** RTS + JMT-FIR if RTS needs a small emission-accuracy improvement;
   FFN pruning only if the combined mechanism needs a small RTF reduction.
8. If all training-free routes miss, choose between honest preview+delayed final, G4, and fenced
   TDT-EBD + PFTA rather than repeating closed branches.

## Final assessment

The frontier plan is worth executing in modified form. Its most valuable immediate contribution is
not a guarantee of a new model—it is the chance to recover a valid sliding-prefix committed baseline
almost for free. Its most interesting model contribution is JMT-FIR. RTS remains the highest-value
full-target experiment, and JMT-FIR may become the cheap accuracy correction that makes RTS or a
small-Q/A configuration competitive.
