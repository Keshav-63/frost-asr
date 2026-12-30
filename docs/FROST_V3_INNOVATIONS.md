# FROST v3 — Research Layer (innovations on top of the v2 shell)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: design addendum to `FROST_V2_SPEC.md`. Everything here is a **hypothesis with a kill gate**.
Nothing is a result. If an idea fails its gate, it is deleted and the failure is written up.

Read order: `FROST_V2_SPEC.md` first (shell, decoder stack, evaluation), then this file.

---

## 0. Honest framing

"Best in the STT world" is decided by measurements, not by naming things. What this document does:

1. Lists what already exists (so we do not rebuild or over-claim it).
2. Proposes six mechanisms that I could not find published *in this exact form* for a **frozen
   offline model run as a stream on a CPU**. Novelty here is "searched, not found", checked at
   abstract/snippet level. It is not a legal novelty opinion. Re-check before any paper or patent claim.
3. Gives each one an algorithm, a test, a cost, and a kill rule.

One **correction to the v2 spec** (important): v2 §4.3 listed naive posterior averaging (F1) as a
candidate. The literature says naive averaging of CTC posteriors usually fails because CTC spikes are
sparse and their timing jitters between runs (Kurata & Audhkhasi, Interspeech 2019, arXiv 1904.08311;
the Deep Speech 2 patent family says the same; the EEMMI paper reports the same failure). F1 stays
only as a **negative control**. The real candidate is I2 below (spike-aligned fusion).

---

## 1. What already exists (do not claim these)

| Topic | Existing work (found in this session) | Consequence for FROST |
|---|---|---|
| Overlapping-chunk inference of offline CTC/RNNT/TDT | NVIDIA NeMo buffered pipelines (with per-stream biasing, ITN, EoU) | Our shell is not novel by itself. Use as a reference and baseline. |
| Streaming CTC word spotting with state across chunks | arXiv 2605.18222 (extends CTC-WS, Andrusenko et al. 2406.07096) | Use it. Do not claim it. |
| TTS round-trip to mine model-specific pronunciation variants for hotwords, no adaptation | arXiv 2508.17796 (Whisper, prefix-trie biasing) | Known. We adapt it to CTC logits (I5), we do not claim it. |
| Retrieval of context for ASR (embedding or LLM based) | arXiv 2509.19567; BR-ASR 2505.19179 | Known. |
| Training-free, error-localising retrieval with a SpeechLLM | arXiv 2609.30694 | Closest to I3. Ours is CPU-only, no LLM, and has a bounded false-accept budget. |
| Commit/wait policies | LocalAgreement (Polák et al. 2022), Selective Lookahead (arXiv 2609.37611, trained), X2Streaming (arXiv 2609.08672, trained), Wait-K/Hold-N (Interspeech 2026) | Known. I1 is a different, training-free signal. |
| Online error-span localisation | Pardon (arXiv 2610.24809, trained) | Known. |
| Benchmark toolkit for biasing methods | cbias (arXiv 2612.12661) | Use it to compare. It lists CTC-WS as supported only on Parakeet-CTC-0.6B. |
| Genuinely streaming with training | Nemotron cache-aware streaming; LLM-CTC bounded-history streaming within <3% rel of offline (arXiv 2609.33645) | If you ever allow training, these beat anything frozen. Keep as Track B. |
| Failure of naive CTC posterior averaging | Kurata & Audhkhasi 2019; DS2 patents; EEMMI | Drives I2. |

---

## 2. The six mechanisms

Ranked by expected value per unit of effort for **your** failure mode (rare-word and jargon errors,
15 s commit lag, 1-core VM).

| # | Name | Targets | Expected value | Risk | Cost |
|---|---|---|---|---|---|
| I5 | Self-Confusion Lexicon (SCL) | `LED→ity`-type errors | High | Low | Low |
| I3 | Suspect-and-Resolve (SAR) | Big lexicons without false accepts | High | Medium | Medium |
| I6 | Session Entity Memory (SEM) | Repeated entities, consistency | Medium | Low | Low |
| I2 | Spike-Aligned Posterior Fusion (SAPF) | Turns window replay into a free ensemble | Medium-High | Medium | Medium |
| I1 | Counterfactual-Future Commit (CFC) | Commit lag | Medium | **High** | High compute |
| I4 | Disagreement-Driven Compute (DDC) | Accuracy per CPU-second | Medium | Medium | Medium |
| I7 | Edge Conditioning | Right-edge errors | Low-Medium | Low | Very low |

Build order: **I5 → I6 → I3 → I2 → I7 → I4 → I1.**

---

### I5 — Self-Confusion Lexicon (SCL)

**Problem.** CTC-WS can only spot a word whose token path the model gives non-negligible
probability. The model hears "el-ee-dee" and writes `ity`. A hotword entry `LED` alone may never fire.

**Mechanism.**
1. For every lexicon entry, synthesise it with ≥ 3 TTS voices/engines in several carrier sentences
   ("Start LED end.", "It has a mini LED panel.").
2. Run the **same frozen model** on the synthetic audio. Collect what it actually outputs around the
   entry (token paths, not just text), with counts.
3. Store `entry → {observed token paths + frequency}`. These become extra graph paths in CTC-WS and keys in the SAR index (I3).
4. **Risk weighting (new part):** also run TTS on frequent common words that sound similar
   (found by edit distance on the observed paths). If a path collides with a common word, lower
   its boost. Per-entry boost = `base × (1 − collision_risk)`.
5. Cache per `(model_sha, tts_engine, entry)`. Mining is offline, on the PC. Only the cache ships to Tier S.

**Prior art:** step 1–3 is arXiv 2508.17796 for Whisper. Novel here: CTC graph integration, the collision-risk weighting, and per-model caching.

**Test.** Entity recall and false-accept rate on JARGON dev: (a) plain entries, (b) + SCL variants, (c) + SCL with risk weights.
**Gate.** (b) must beat (a) by ≥ 15% rel entity recall; (c) must cut false accepts ≥ 30% rel vs (b) at equal recall (±1 pt).
**Kill.** If (b) < +5% rel, TTS variants do not transfer to real speech for this model; drop and rely on model upgrade.
Known risk: TTS is cleaner than a real YouTube voice with music. Mine with noise/music mixed in (SNR 5–20 dB) too.

---

### I6 — Session Entity Memory (SEM)

**Mechanism.** A small session cache of accepted entities with their canonical spelling.
- An entry enters when accepted with a strong margin (or supplied by the user).
- Later occurrences: lower acceptance threshold (`τ ← τ − δ·log(1+count)`), cache-LM unigram boost, and **canonical spelling**, so `Pentonic / pentonic / Pentonik` become one form.
- Applies to ghost/provisional text freely. Committed text is never rewritten.
- Optional cross-session persistence (user glossary grows). User-visible, resettable, never uploaded.

**Prior art:** cache language models and adaptive biasing exist. This is a practical combination; do not call it a discovery.
**Gate.** On clips with ≥ 3 mentions of an entity: later-mention recall ≥ first-mention recall + 10 pts, false accepts do not rise.
**Kill.** If wrong early acceptances propagate (error amplification > 2% of entities), add a revocation rule or drop it.

---

### I3 — Suspect-and-Resolve (SAR)

**Problem.** Large biasing lists (10k–100k terms) raise false accepts. Small lists need the user to know the words in advance.

**Mechanism (no training, no LLM).**
1. **Suspect detection** per decoded word using only cheap signals:
   `S = w1·LMsurprise + w2·(1 − margin) + w3·fragmentation + w4·viewDisagreement`
   - `LMsurprise`: word log-prob under the n-gram LM below a dev-set percentile, or OOV.
   - `margin`: mean (top1 − top2) probability over the word's spike frames.
   - `fragmentation`: word needs ≥ 4 subword pieces or ≥ 2 single-character pieces.
   - `viewDisagreement`: from I2/I4 (0 if unavailable).
   Weights are hand-set on dev, not learned by gradient. Suspect set = words with `S` above threshold, plus ±1 frame margin.
2. **Candidate retrieval** only for suspect spans: query a phonetic-orthographic index over the big lexicon with the span's n-best strings and the SCL paths (I5). Keys: character n-grams + a phonetic code. Keep top M ≤ 20.
3. **Resolve by CTC likelihood on the span:** for each candidate token path compute the CTC forward log-likelihood on the span logits (small: `O(M·U·T_span)`). Add LM score in context. Accept if
   `score(cand) + λ·LM(cand | context) ≥ score(greedy_span) − τ(S, prior)`.
   `τ` shrinks as suspicion rises and as the entry's prior rises.
4. Non-suspect words are **never touched**. So false accepts are bounded by the suspect rate by construction.

**Prior art:** CTC-WS (spotting), error-aware retrieval with SpeechLLM (2609.30694), post-correction methods. This is a CPU-only, LLM-free combination with an explicit false-accept budget. Moderate novelty.
**Test.** Sweep lexicon size 100 / 1k / 10k / 50k (real entries + distractors). Compare plain CTC-WS vs SAR on entity recall, false accepts, non-hotword WER, CPU ms per audio second. Also run `cbias` if it can be wired to the logits.
**Gate.** At 10k entries, SAR keeps non-hotword WER within +1% rel of no-biasing, while plain CTC-WS degrades it by ≥ 3% rel; entity recall within 10% rel of plain CTC-WS at 100 entries.
**Kill.** If the suspect detector misses > 40% of real entity errors (measured on annotated entities), SAR cannot beat a good small list; ship the small-list path.

---

### I2 — Spike-Aligned Posterior Fusion (SAPF)

**Idea.** The streaming shell already decodes each frame in several overlapping windows (replay ≈ 6–10×).
Right now that is pure cost. If the views can be fused, replay becomes a free ensemble of the *same* model under different contexts.
Naive fusion fails because spikes jitter. But same-model views differ by only 0–2 frames, so they are alignable.

**Algorithm.**
```
inputs: views i=1..n, each logp_i[T_i, V] on the global grid, edge weights w_i(f)
1. spikes_i  = contiguous nonblank runs where max nonblank prob >= 0.3  → (frame, token, prob)
2. ref       = view with the largest total weight in the region
3. for each non-ref view: monotone DP match spikes to ref
       cost = |Δframe| + λ·[token differs];  allow match only if |Δframe| <= 2; allow skips (unmatched)
4. cluster   = matched spikes. Fused spike frame f* = weighted median of member frames.
5. token distribution at the cluster = Σ_i w_i · softmax_nonblank(logp_i[f_i]) / Σ w_i
6. fused[f*] = log( [1 − p_blank_mix] · tokdist  ⊕  p_blank_mix on blank )
   neighbouring cluster frames → blank-dominant
7. unmatched spike seen by m of n views: scale its prob by (m/n)^γ  (support evidence for insertion/deletion)
8. outside clusters: log of weighted mean of probabilities (blank regions)
9. repeated identical tokens: always keep ≥ 1 blank frame between them
output: fused logp[T, V] for the decoder stack.  (v2: output a confusion network of clusters instead)
```
**Variants to compare (each on dev WER and entity F1):**
F0 newest-window centre only · F1 naive mean (negative control) · F2 word voting · **F3 SAPF**.

**Gate (H-I2).** F3 beats F0 by ≥ 2% rel WER and beats F1; no increase in deletions (deletion rate ±0.2 pt).
**Kill.** If F3 ≤ F0 + 1% rel, ship F0 and remove the fusion code. Also drop if SAPF adds > 0.05 RTF.
**Why it might not work:** a decoder that sees merged spikes may lose useful alternatives; CN output (v2) is the planned remedy.

---

### I7 — Edge Conditioning

**Problem.** `[doc]` shows right-edge frames are the least reliable (+26% to +74% rel WER when right context is cut). The encoder also sees an abrupt end (zeros) that never occurs in its training audio.
**Mechanism.** Replace the zero tail/head with a *noise-floor-matched* continuation: estimate the quietest 0.5 s spectrum in the last 10 s; generate 0.4–0.8 s of matching noise with a 20 ms fade; append (and optionally prepend at stream start).
**Compare:** zeros · matched noise · tiled background · no tail (current default).
**Metric.** Edge-reliability profile (spec §4.3 `edge_profile.py`): argmax agreement vs whole-file as a function of distance from the right edge; and boundary-WER.
**Gate.** ≥ 15% rel reduction in last-0.8-s error vs zero tail, no regression in interior WER.
**Kill.** < 5% → drop. Cost is near zero, so test early.

---

### I4 — Disagreement-Driven Compute (DDC)

**Idea.** Spend extra encoder passes only where the base views disagree, and make extra views *diverse* so errors decorrelate.
**Diverse views (each is a frozen-model pass on a short span window):**
- subsampling-phase shift: start the window +40 ms (half a frame) → different frame sampling;
- different left-context length (1 s vs 4 s);
- normalisation mode N0 vs N1;
- speed ±5% (resample);
- edge conditioning variant (I7).
**Policy.** Per second of audio, an extra-view budget `B`. Disputed spans (from SAPF cluster entropy or word disagreement) are ranked; extra views run until budget is spent; results enter SAPF as additional views.
**Gate.** On disputed spans, WER ≥ 10% rel better than base views; total RTF ≤ base + 0.1.
**Kill.** If diverse views are as correlated as plain replicas (error correlation > 0.9 on dev), drop.

---

### I1 — Counterfactual-Future Commit (CFC)

**Problem.** Commit needs right context. The v2 rule waits `R_MIN` ≈ 1.3–2 s. Confidence was useless (AUC ≤ 0.61 `[doc]`).
**Idea.** Measure directly how much a word's output depends on the future by decoding the same window under several *counterfactual futures* and checking invariance.
**Variants for a candidate word near the frontier:**
- V0 real window; V1 truncate the right edge by 0.5 s; V2 truncate by 1.0 s;
- V3 append 0.5 s zeros; V4 append 0.5 s matched noise (I7); V5 append 0.5 s tiled background.
**Stability score:** the word is reproduced (same word, start frame within ±2) in every variant, and its path posterior stays above a floor.
**Commit rule:** commit when stability = 1 and real right context ≥ `R_FLOOR` (e.g. 0.5 s, instead of 1.3–2 s).
**What it can and cannot tell you.** Synthetic tails cannot emulate real future speech. CFC measures how strongly the model leans on right context at that word, not what the next word will be. Treat it as a *predictor* and **test the predictor**, never assume it.
**Test (offline, cheap).** For every word at commit time, compute the CFC score and label it with "equals the whole-file word". Report AUC and precision at recall levels, versus (a) confidence (AUC ≤ 0.61 known), (b) fixed `R_MIN`, (c) LocalAgreement-2.
**Gate.** AUC ≥ 0.85 and ≥ 25% lower p50 lag at equal WER versus `R_MIN`.
**Kill.** AUC < 0.75 → delete. **Cost warning:** K extra tail decodes per step (3–5 s windows) can add ~0.2–0.4 RTF `[est]`; on Tier S this is the first feature to disable. Measure before enabling.

---

## 3. Compute governor (engineering, not research)

- Run encoder steps only when the last step contained speech, or the frontier has pending words. VAD is a **compute gate**, not a segment boundary.
- Elastic step: `S` grows when the step wall time exceeds 0.7×S; shrinks when slack > 50%. Log changes.
- Hard budget per second of audio for: base views, extra views (DDC), CFC variants, SAR candidates.
  When over budget: drop CFC first, then DDC, then SAR candidates, never the base views.

---

## 4. Experiment plan and ordering

| Step | Experiment | Depends on | Output |
|---|---|---|---|
| E1 | I7 edge conditioning on the edge profile | v2 P3 `edge_profile.py` | `results/edge_cond.json` |
| E2 | I5 SCL mining + CTC-WS integration | v2 P2 | `results/scl.json`, `cache/scl/` |
| E3 | I6 SEM | E2 | `results/sem.json` |
| E4 | I3 SAR lexicon-size sweep | E2 | `results/sar_sweep.json` |
| E5 | I2 SAPF vs F0/F1/F2 | v2 P3 | `results/fusion.json` |
| E6 | I4 DDC | E5, E1 | `results/ddc.json` |
| E7 | I1 CFC AUC test (offline first) | E1, E5 | `results/cfc_auc.json` |
| E8 | Combine survivors; full attribution ladder rerun on frozen test | all | `docs/V3_RESULTS.md` |

Every experiment: dev tuning only, one frozen test run, paired clustered-bootstrap CIs, solo timing, one normaliser.
Report **negative results with the same prominence as positive ones.**

---

## 5. What would make this "best in class" (honest bar)

On the frozen JARGON test set and Monsoon, on the Tier-S VM, show all of these together:
1. WER and entity F1 better than the v1 session, and better than the best *native streaming model that fits the VM* (e.g. the NeMo transducer-480 at 17.85% on Monsoon `[doc]`).
2. Committed lag p50 ≤ 3 s, p95 ≤ 6 s, zero committed revisions.
3. RTF ≤ 0.5 solo, RSS ≤ 450 MB, flat state over 30 min.
4. An error-attribution ladder that separates model, decoder and streaming error — published with the dataset and scripts.

If (1)–(3) hold, a frozen offline model run through this stack is a legitimate contribution.
If they do not, the ladder will say which layer limits it. That finding is the deliverable.
If you later accept training, use Track B (cache-aware fine-tune or LLM-CTC-style adaptation) — it is the known route to sub-second committed text.

---

## 6. References (snippet/abstract level, this session)

- Andrusenko et al., CTC-WS, arXiv 2406.07096; streaming CTC-WS, arXiv 2605.18222; WCTC-Biasing, arXiv 2506.01263.
- Kurata & Audhkhasi, *Guiding CTC Posterior Spike Timings*, arXiv 1904.08311 (posterior fusion failure and cause).
- Zero-shot biasing with TTS multi-pronunciation (Whisper), arXiv 2508.17796.
- RAG context discovery for ASR, arXiv 2509.19567; BR-ASR, arXiv 2505.19179; SpeechLLM error-aware selective retrieval, arXiv 2609.30694.
- cbias benchmark, arXiv 2612.12661.
- Selective Lookahead, arXiv 2609.37611; X2Streaming-ASR, arXiv 2609.08672; Pardon, arXiv 2610.24809.
- LLM-CTC / Pruned CTC with bounded-history streaming, arXiv 2609.33645.
- NVIDIA NeMo docs: buffered pipelines and cache-aware streaming; Nemotron streaming model card.
- Carried from your files (not re-verified): `FROST_COMPLETE.md` measurements.
