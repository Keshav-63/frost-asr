# Adversarial systems + feasibility audit

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Scope:** strict single-model `parakeet-tdt-0.6b-v2` at inference on the i3-1115G4 2C/4T, 8 GB, ORT 1.22 INT8 stack; 0.30–0.56 s word lag, Libri90 WER ≤4%, RTF ≤0.20, no runtime teacher/sidecar, training-free or closed-form only.  
**Evidence labels:** external sources are linked; local measurements are from the repo/result artifacts named below. “Fit” means the measured chunk-time fit `T(E)=50.43+3.143·E ms` from `docs/wave13_research/08_exact_compute_runtime_hardware.md`; it is not a measured Q4–Q7 point.

---

## 0. Bottom line

1. **The compute box is much narrower than “RTF ≤0.20 and 0.30–0.56 s”.** Every encoder call streams ~609.8 MB of INT8 weights and pays a measured ~50.4 ms fixed floor. That makes 160–240 ms chunks arithmetically impossible (at 160 ms the floor alone gives RTF ≥0.315; fit `T(2)=56.7 ms` → enc RTF 0.354). 320 ms is marginal and fails once e2e overhead is included (`T(4)=63.0 ms` → enc RTF 0.197, e2e ≈0.209). **Only 400–480 ms works with margin**, and even then only if refresh/recompute tokens are fused into the same encoder call. A separate second full-layer pass pays the 50.4 ms floor twice and fails.
2. **Simple cache/causalization at the target geometry is accuracy-dead.** Exact chunked equivalence needs lookahead `A=96` frames (7.68 s) for the 24-layer conv cone alone; global attention makes it unbounded. Current measurements: A0 51.82% WER; A16 zero-pad 8/27 collapses; Q8/A6 best with mean-halo 7.94% plus 3 new collapses. No A≤6 geometry is near 4%.
3. **Sliding-prefix recompute is the only measured mechanism with the right accuracy ballpark at ~0.48 s, but neither its 3.27% nor its 40–54% commit WER is the target metric.** Its 3.27–5.63% is the **final-tick `final_wer`** of an **unpaced** run, with utterance-end `+h×80 ms` future and prefix-local normalisation; latency fields are null. Its 40–54% `commit_wer` is mostly a LocalAgreement/EOS bookkeeping failure where preview words are never committed. It is an accuracy oracle whose true blocker is **RTF 0.47–0.67** (7–10× offline encoder work).
4. **The only surviving in-constraint corridor is sharing work across sliding-prefix previews:** recompute a short recent tail against frozen prefix K/V, fuse new and refresh queries into one weight stream, and commit by a TDT word clock rather than the existing LA spine. Fit-derived budget allows only ~0.56–0.72 s of full-layer refresh per hop (Q5/E7 or Q6/E9), extendable to ~3 s only through late-layer/top-slice refresh. No measurement exists; this is the cheapest decisive experiment.
5. **Everything else in the plausible classes is blocked, ineligible, or an artifact:** Causal-CORP/layer-wise ridge, logit/emission calibration, sibling grafts/merges, native Nemotron/Unified replacements, fixed cache at A≤6, and 160–320 ms chunks. G4 (cache-aware Unified) is the best out-of-box model if the “v2-derived” rule is dropped, but it is a different checkpoint and still likely misses RTF ≤0.20 at ≤0.56 s on this i3.

---

## 1. What the baseline numbers actually mean

| Point | Actual configuration / measurement | Consequence |
|---|---|---|
| **U24** | Q16/A24, L=W=128, E=40 frames per 16 committed; enc RTF 0.1339, e2e 0.146; lag p50 2.585 s / p95 3.284 s; Libri90 effective WER 2.73% | Processes **2.5 frames per committed frame**. Its RTF is not a fair compute baseline for Q5–Q7: shorter chunks amortise the 50.4 ms fixed floor over fewer frames, so a lower-latency config can have *higher* RTF than U24. |
| **Sliding prefix, W=4.8 s, hop 0.48 s, h=6** | Unpaced; `final_wer` 3.27% on Libri90, `commit_wer` 41.5%; `paced=false`, latency null; RTF median 0.47 on Libri90 rows (reported 0.55–0.67 overall/paced); h=0 final WER 3.34%; W=3.2 s gives 4.88–5.63% | Final-tick WER, not deadline-constrained streaming WER. Commit WER is missing words, not model failure. RTF fails by ~2.4–3.3×. |
| **MT-KV** | Q_tick=4, commit Q16/A24/min6; provisional lag p50 1.52 s, compute RTF 0.45, e2e 1.02, h6 preview WER 15.6% | Prefix recomputation still dominates; accuracy far from target. |
| **Nemotron160** | wall lag p50 0.456 s, Libri90 WER 4.945%, compute RTF 0.87, e2e paced 1.032 | “160 ms” is the chunk label, not lag. Still ineligible, WER misses, RTF is 4.4× over. |
| **Nemotron560** | wall lag p50 0.739 s, WER 5.52%, RTF 0.224 (Libri90 compute 0.260) | Misses lag, WER and RTF; ineligible. |
| **Unified560 (sherpa buffered)** | Libri90 WER 2.645%, compute RTF 2.337, chunk p50 397 ms | Meets WER only; buffered left-context recompute kills RTF. Different checkpoint (RNN-T, not TDT). |
| **Official Unified card, buffered v2** | Parakeet v2 OpenASR avg: offline 6.04, 2.08 s 7.99, 1.12 s 22.83, **0.56 s 69.55, 0.40 s 95.12**; Unified: 5.91 offline, 6.52 at 0.56 s | Confirms off-the-shelf chunking of v2 is not a path; the streaming-capable sibling needed joint training with chunked masks + Dynamic Chunked Convolution. |

---

## 2. Feasibility matrix by direction

**Verdict key:** **BLOCKED** = evidence/arithmetic rules it out for the target; **OPEN** = plausible and not yet tested; **UNKNOWN** = insufficient evidence / depends on a rule decision.

| Direction | Algorithmic latency lower bound | Expected runtime components | Accuracy risk | Training | Verdict |
|---|---|---|---|---|---|
| **(a1) Exact/cached chunked encoder, Q4–Q7, A0–A2, full/limited left KV** | Conv cone needs A=96 frames for exactness; global attention unbounded. No finite A is exact. | Fit `T(E)=50.4+3.14E`; e2e ≈enc+0.012. E5–9 ≈66–79 ms per 0.4–0.48 s hop → fit RTF 0.16–0.19. KV 0.19 MB/frame, 25 MB at W128, RSS 1.7–2.5 GB. Small-Q measurements are worse than fit (Q8/A24 enc 0.203–0.428 vs fit 0.236). | **Extreme.** A0 51.8%; A16 8/27 collapses; Q8/A6 best 7.94% with halo and 3 new collapses. Q4–Q7/A0–A2 unmeasured but inside the already-collapsing cone. | None | **BLOCKED** as an accuracy answer |
| **(a2) Full sliding-prefix recompute, W3.2/4.8, hop 0.48** | Hop 0.40–0.48 s + pass time ≈0.07–0.2 s → meets 0.56 s on paper. | Recomputes 4.8 s window every 0.48 s: 10× encoder work; measured RTF 0.47 median, 0.55–0.67 reported. Weights 610 MB streamed every hop. | Endpoint WER 3.27–5.63%; deadline-constrained WER unknown. Commit table is broken by LA/EOS policy. | None | **BLOCKED on compute; accuracy oracle OPEN** |
| **(a3) Fused tail-refresh / prefix-KV sharing (RTS)** | Commit newest word after Q frames + one pass; Q5/E7 lag ≈0.48–0.49 s incl. overhead; Q6/E9 ≈0.57 s (borderline). | **Mandatory single fused call:** Q new + S old-tail refresh queries, E=Q+S. Q5/E7: T=72.4 ms → e2e RTF ≈0.193. Q6/E9: T=78.7 ms → ≈0.176. Separate full refresh call doubles 50.4 ms floor → RTF ≥0.33, dead. | Unknown. Only 0.56–0.72 s full-layer tail refreshed; TDT-visited sieve can stretch to ≈0.96 s. Must beat cached A≤6 baseline, which is poor. | None | **OPEN — top experiment** |
| **(a4) Top-slice wide refresh (late layers only)** | Same commit latency as RTS; wide window only in top `L_t=2–3` layers. | Base call E5 T=66.2 ms + top-2-layer pass over ~32 old visited frames: fixed 4.2 ms + marginal ~4.2 ms → total ≈74.5 ms, e2e RTF ≈0.198. Top-3 only fits ~20-frame window. Any full-24L wide pass fails. | High: bottom 21 layers stay frozen/stale. Untested; top-2 layers only may not recover enough. | None | **UNKNOWN; second-stage bet** |
| **(b1) Causal-CORP / layer-wise closed-form ridge or Procrustes** | Cannot create future information absent from causal features; no latency change. | Fit 0.16 s/layer for 24 clips; folding full-rank maps into W_o/FFN2 requires requantisation; FFN2-only fold does not transform the residual skip path. | Tiny smoke: raw causal 100%, +FFN2 ridge 108–117% on 2 clips. Prior final-layer IAR: +0.034 pp effective; no WER rescue. Full 24-layer untested, but tiny smoke already triggered kill gate. | None, closed-form | **BLOCKED / stop** |
| **(b2) Logit/bias/temperature/duration calibration** | No latency change. | Negligible. | Prior logit bias, mean-shift, diagonal/global maps closed; calibration only fixes systematic bias, not missing context. Streaming-feature mutual information caps achievable posterior. | None | **BLOCKED** |
| **(b3) Weight merging / causal conv transplant / sibling encoder + TDT head** | N/A | N/A | Unified lineage: median weight cos ≈2.2e-5, vocab exact-ID 1.95%, shapes not all exact, no same basin, Direct G1/G2/G3 locked. Nemotron is separately trained, causal, RNN-T. | Would need joint training | **BLOCKED** (also eligibility violation) |
| **(c1) Halo / predicted-future K/V / learned forecast** | No latency change. | Halo cheap; learned forecast adds parameters. | Mean-halo rescues collapses but A≤6 still ≥7.94%; PCA/linear forecast variants failed WER; stronger predictor needs training and still cannot know future. | Strong version needs training | **BLOCKED** as accuracy lever |
| **(c2) Offline teacher → closed-form joiner/emission calibration** | Information-theoretic ceiling = accuracy of streaming features; cannot exceed it. | Fitting cheap; only scalar/linear corrections. | Can fix small systematic drift, not 40%+ encoder mismatch. Already covered by closed logit/mean/ridge tests. Legitimate use is commit-policy labels, not encoder rescue. | Closed-form | **BLOCKED for large gap** |
| **(d1) Native sibling replacement (Nemotron/ Unofficial Unified/EOU-120M)** | Leaves architecture. | See baseline table; EOU-120M dim ≈0.16–0.20 RTF. | Nemotron160 WER 4.945/RTF .87; Nemotron560 WER 5.52/RTF .224/lag .739; EOU-120M dim 5.78 Libri90, 20.7 TV; Unified560 RTF 2.337. | Already trained | **BLOCKED** (ineligible; none meets all four) |
| **(d2) Cache-aware Unified (G4, qvac-style)** | C+R; 160/320 → 0.48 s; 160/400 → 0.56 s; 560/560 → 1.12 s. | Third-party prototype: CPU 8T RTF 0.118 at 560/560; 160/320 is 3× vs 2× work and smaller chunks → likely >0.20 on 2C i3. Official sherpa export is buffered (RTF 2.337). | WER 2.68 at 560/560, 2.99 at 160/320, 8.56 at 80/240 on long clip (third-party). | Already trained | **BLOCKED strictly (different checkpoint); best rule-change fallback** |
| **(e1) LA2/strict-spine commit (40–54% WER)** | N/A | N/A | Artifact: `commit_text` misses uncommitted preview at EOS (e.g. one row: 24 final words vs 11 committed words, `eos_conflict=True`; 828 EOS conflicts across rows). Not evidence the model cannot commit. | None | **ARTIFACT — fix metric first** |
| **(e2) TDT word-clock + deadline commit** | Zero extra encoder calls. | Microseconds/ms; trace replay first. | Prior confidence AUC 0.48–0.55 and immutable-commit WER 3.28→7.66%; TDT duration features untested. Must gate with oracle deadline replay. | None/closed-form risk fit | **OPEN, cheap replay** |
| **(f1) 160–240 ms chunks** | Q2/Q3. | Floor 50.4 ms >32 ms (160 ms) and >48 ms with marginal → Q2 T=56.7 ms, enc RTF .354; Q3 T=59.9, .249. | Moot. | None | **BLOCKED by weight-stream floor** |
| **(f2) 320 ms chunks** | Q4/A0. | T=63.0 ms → enc .197, e2e ≈.209; measured small-Q penalty likely worse. | A0 ≈51.8% at U geometry; no evidence Q4/A0 is usable. | None | **BLOCKED/marginal** |
| **(f3) 400–560 ms chunks** | Q5–Q7/A0–A2. | Q5/A0 e2e .178; Q6/A0 .157; Q7/A0 .142 (fit). Lag incl. overhead ≈.40/.48/.56 s. Refresh budget tighter: see ideas. | Accuracy is the sole blocker. | None | **OPEN compute-wise; accuracy unknown** |
| **(f4) Memory / quant / threads / VAD / loader** | No latency change. | RSS 1.7–2.5 GB one session; KV 25 MB =1% RSS; direct loader saves ~0.6–0.8 GB and startup, not RTF; 4 threads on 2C unreliable; INT8 WER saturated; VAD arm +0.05 RTF in MT-KV. | No accuracy upside. Second session ~+1.9–2.4 GB and memory bandwidth; full two-pass not affordable. | None | **Not a lever** |
| **(g) Native smaller streaming replacement** | 80–560 ms. | EOU-120M dim ~.16–.20 RTF. | Fails WER; no TDT; ineligible. | Already trained | **BLOCKED** |

---

## 3. Five most dangerous ways to fool ourselves

1. **Calling the final-tick text a “0.48 s streaming WER” and the broken commit table a “model failure”.**  
   `wave16_exp11_sliding_prefix.json` reports `final_wer` after the whole active prefix (final tick at `utterance_end + h×80 ms`) and `commit_wer` from `commit_text`. For W4.8/h6: final 3.27%, commit 41.5%. `commit_text` can contain 11 words where `final_text` has 24 because EOS conflict leaves preview uncommitted. Conversely `final_wer` benefits from full-utterance prefix normalisation and h future beyond utterance end, and the run was **unpaced** (`latency_s` null). Neither is “WER of words committed within 0.56 s of their reference end”. Fix the metric before judging any branch: replay saved ticks, commit/flush with an explicit rule, count late/uncommitted words as errors, and score against reference word end times. Never let a missing EOS flush kill the sliding-prefix branch, and never let final-tick WER promote it.

2. **Using TDT durations/timestamps as lag ground truth or as an encoder speed-up.**  
   TDT emits a token at frame `t` with duration `d∈{0..4}` covering `[t, t+d×80 ms]`; the timestamp can lie up to 320 ms in the future of the current frame. Measuring lag against TDT-predicted timestamps can manufacture zero or negative lag. Use reference forced-alignment word ends. TDT durations skip **decoder** visits (~0.505 joins/frame; decoder is only 1.6% of wall), not encoder frames: the encoder must still process every frame, and skipping to 1-frame calls destroys weight amortisation (50.4 ms floor per call → RTF ≥0.31 even with 50% visited frames). TDT-visited sparsity is useful only to choose which old queries to refresh **inside an existing batched encoder call**.

3. **Ignoring chunk labels vs effective word lag and the fixed per-call cost.**  
   “Nemotron160” has wall lag p50 **0.456 s**, not 0.16 s; “Nemotron560” has 0.739 s. A 560 ms block with RTF 0.2 emits its first words at ~0.56 s + compute. Unified latency is `C+R`, so 160 ms chunk + 400 ms right context is 0.56 s latency and 3.5× encoder work, not “160 ms”. U24’s RTF 0.176 processes E=40 frames per 16 committed; comparing it directly to Q5/A0 ignores that fixed 50 ms is amortised over 1.28 s vs 0.4 s, so Q5/A0 fit RTF (0.165) is *higher* than U24 enc RTF (0.134). Every recompute, probe, failed refresh, second session, and fallback must be inside the RTF numerator; only a single fused call avoids paying the 50.4 ms floor twice.

4. **Mixing normalisers, scorers, subsets and collapse rates on a 90-utterance set.**  
   Libri90 is ~1,728 words; one edit ≈0.058 pp and one collapse can move pooled WER by >1 pp. Exp11 uses prefix-local utterance normalisation over active raw mels; U24 uses running aligned normalisation; M5 uses sherpa-onnx runtimes. Prior work measured BO-CMVN alone shifting +0.30–0.37 pp and OASR vs legacy scoring shifting 0.416 pp on Earnings22. A 3.27% prefix-local number is not comparable to the 2.53–2.73% anchor without re-scoring. Likewise, a 2-clip Causal-CORP smoke showing 100–117% WER is not a full-set result, but it is enough to trigger its own kill gate; and pooled WER hides individual collapse utterances (always report canaries and collapse counts).

5. **Eligibility laundering and “free” repeated passes.**  
   Reusing the **same frozen v2 weights** multiple times is allowed; loading a second 0.6B checkpoint, grafting Nemotron/Unified encoder weights, merging weights, or running EOU-120M as a sidecar is not. G2/G4 yield a different checkpoint even if it is “one model”; “Parakeet-family” is not “v2-derived”. Full two-pass preview+commit with the same weights is eligible but doubles compute and, with two ORT sessions, roughly doubles memory (two sessions do not fit comfortably in 8 GB; use one session/sequential passes). Closed-form does not mean free: adding fitted 1024×1024 maps or top-slice heads still changes parameters/runtime and must be counted, and a map fitted from offline teacher targets cannot add future information. A preview that is wrong and later revised is fine only if it is not scored; if word lag is measured to final commit, the preview pass is not optional UX—it consumes budget.

---

## 4. Three non-obvious combination ideas that survive the audit

All three use one frozen checkpoint, one weight stream where possible, no runtime teacher, and no new trained model. The accounting below uses the **fit** `T(E)=50.43+3.143·E ms` and e2e overhead ≈0.012 RTF; **none is a measured point**, and the first experiment must measure `T(E)` at E=5–9 because Q8/A24 measured 0.203–0.428 RTF against a 0.236 fit.

### Idea 1 — Fused Tail-Refresh Sliding Prefix (RTS)

**Idea:** keep the sliding-prefix accuracy mechanism (re-decode with fresh bidirectional context over an active window and word-boundary anchor) but stop re-encoding the whole 4.8 s window. Freeze K/V of the old prefix; each 0.4 s hop, recompute only the newest Q new frames plus S old-tail queries, **in one layer-by-layer call** so all 24 layers’ weights stream once. Commit words once they are one hop old.

```text
# one session, same weights; state = frozen-prefix KV/conv + active-tail cache
# W = 4.8 s (60 frames), Q = 5 frames (0.40 s), S = 2 old-tail frames, E = Q + S = 7
for each hop ending at p:
    # batch of E query positions: Q new frames [p-Q,p) + S most recent old frames
    queries = positions([p-E, p))
    # old prefix keys (before tail) are frozen; tail keys are refreshed inside this call
    h = encoder_24L(queries,
                    past_kv = frozen_prefix_kv,
                    tail_attn = bidirectional_within_tail,
                    conv_state = conv_state_before_tail)
    update_cache(queries)                      # refresh tail K/V + conv state
    tokens, logits = tdt_greedy(h[-Q:], committed_prefix_state)
    for words ending at or before p - Q*80ms:  # one-hop commit age
        commit(word)
    preview = words newer than commit frontier   # display only, never scored
```

**Compute accounting (fit):** Q5/E7 → `T=72.4 ms` per 0.4 s audio → e2e RTF ≈0.193; commit lag ≈0.40+0.072+overhead ≈0.485 s. Q6/E9 → `T=78.7 ms` per 0.48 s → RTF ≈0.176, lag ≈0.48+0.079+overhead ≈0.57 s (borderline against 0.56). **If the refresh is a second full 24-layer call**, total time ≈66+66=132 ms → RTF ≈0.34, dead. Max full-layer refresh window is therefore only ~0.56–0.72 s (E=7–9), not the 1.2–1.3 s one gets by forgetting the fixed floor. Memory is unchanged (~11.5 MB KV at W60); old-prefix KV can be frozen once per word-boundary anchor.

**Why it might work:** every committed word gets Q frames of true future in the refreshed tail, plus a freshly recomputed tail; this is closer to the sliding-prefix mechanism than block-causal A0, which never refreshes old keys. **Why it may fail:** 0.56–0.72 s of tail refresh may be too short to repair the conv cone / attention mismatch; old frozen keys dominate context. **Gate:** build only if Stage 2 estimate says E≤7–9 at Q5–6; test 12 canaries + Libri90; pass WER ≤4.5%, 0 new collapses, paired e2e RTF ≤0.20, deadline lag ≤0.56; kill if WER >6% or RTF >0.24.

### Idea 2 — TDT Word-Clock + Deadline-Gated Refresh (DGR)

**Idea:** replace the broken LA-spine/`commit_spine` policy with a word clock derived from TDT durations, and use that clock to refresh only frames belonging to words that can still change. This directly attacks the 40–54% commit artifact and stretches the refresh window from 0.56 s to ~0.72–0.96 s at the same effective compute by skipping unvisited frames.

```text
state: committed words; candidate words with token spans and TDT durations
each hop p (Q=5 or 6):
    decode current tail -> tokens, d_i in {0..4}, p_vocab, p_dur
    rebuild candidate word clock:
        token at frame t spans [t, t+d_i)
        word_end_clock = end of final token before space/punctuation
    # refresh old positions only if they belong to an uncommitted word
    # and were decoder-visited last tick (rho ~= 0.50)
    S = visited_old_positions_in(last R_frames, rho=0.5)   # e.g. 4 of 8 old frames
    fused_query = new Q frames + S old positions (E_eff = Q + S <= 7..9)
    run fused encoder call, update only refreshed K/V; unvisited old K/V stays cached
    for each uncommitted word w:
        if p >= w.word_end_clock + D_commit:      # D_commit = Q frames conservatively
            force-commit w.text                    # no conflict exception
        elif w.age >= D_commit and calibrated_risk(w) < tau:
            commit w.text                          # optional closed-form risk gate
    at EOS: flush every remaining preview word immediately; record its real lag
```

**Use of TDT signals:** durations give word-end scheduling and visited-frame sparsity; token/duration logits give optional risk features. They are **not** lag truth and softmax confidence is weak (prior AUC 0.48–0.55), so the default should be deadline forcing, with a closed-form risk gate only if replay proves it. Duration `d=0` and re-decoding can move word ends; recompute the clock each tick and keep a 1-frame safety margin when checking lag against external alignments.

**Compute accounting (fit):** Q5/E_eff=7 with S=4 visited old frames over an 8-frame old window → `T=72.4 ms`, e2e RTF ≈0.193, lag ≈0.485 s, refresh horizon 0.72 s at ~50% refreshed positions. Q6/E_eff=9 with S=6 visited over 12-frame window → `T=78.7 ms`, RTF ≈0.176, lag ≈0.57 s incl. overhead (borderline). The fused call constraint is unchanged; do not run the refresh as a separate pass. No extra model call; TDT decode is already ≈0.0035 RTF.

**Gate:** replay first on saved traces: compute oracle deadline-constrained WER and lag; compare forced-deadline, TDT-clock, and simple two-tick agreement rules; a risk model is allowed only on non-Libri90 calibration clips. Pass if deadline WER is within ~0.5 pp of final-tick oracle, p95 commit lag ≤0.56 s, no conflict-abort, and fewer than 5% late words.

### Idea 3 — Top-Slice Wide Refresh (TSLR-top)

**Idea:** full-layer refresh cannot afford a wide window, but top layers are the most future-heavy (future mass correlates +0.57 with depth). After the base fused call, spend the remaining ~8–10 ms on a second call that runs only the **top 2–3 layers** over a wide window, only on TDT-visited positions. This buys up to ~2–3 s of top-layer context at Q5 without violating the fixed-floor budget.

```text
per hop Q=5 (0.40 s), base call E=5 all 24 layers: T_base = 66.15 ms (fit)
decode new frames -> draft TDT tokens/durations -> visited old positions V (rho ~ 0.50)
# second, narrow-weight call: only top L_t=2..3 layers, weights ~L_t/24 of 609.8 MB
wide_targets = visited positions in [p - R_w, p) not in base call   # R_w ~ 37 frames (3.0 s)
h_bottom = cached_bottom_hidden(wide_targets, layer 21 or 22)       # frozen from last full pass
h_top = top_2_layers(h_bottom, past_kv=top_layer_kv, attn_mask=prefix+wide_tail)
update top-layer KV for wide_targets only
re-decode tail with refreshed top features; commit per DGR word clock
```

**Compute accounting (fit):** Q=5, `L_t=2`, `R_w=37` frames, ρ=0.50 → old visited targets ≈16. Second-call fixed weight stream `50.43×(2/24)=4.20 ms`; marginal `16×(2/24)×3.143=4.19 ms`; total `T=66.15+8.39=74.5 ms` per 0.4 s → e2e RTF ≈0.198; lag ≈0.40+0.075+overhead ≈0.49 s. `L_t=3` fits only ~20 total frames (~1.6 s window: fixed 6.3 ms + marginal ≈3.1 ms). `L_t=24` over a wide window fails instantly (second fixed floor 50.4 ms). Base call must be Q=5, not Q=6, or lag crosses 0.56 s after overhead.

**Why it might work:** top layers disambiguate with long-range context; bottom layers at 80 ms resolution are largely acoustic/local. **Why it may fail:** bottom 21 layers remain stale without future attention/conv refresh; TDT visited positions drift; top-2-only features may not be linearly usable without retraining. **Gate:** only test if Idea 1/2 lands in WER 4–6%; pass if it closes ≥1 pp on 12 canaries + Libri90 with 0 new collapses and paired e2e RTF ≤0.20; kill if <0.3 pp gain or any new collapse.

---

## 5. Cheapest decision tree (laptop, no downloads)

| Stage | Cost | Experiment | Pass / kill gate |
|---|---:|---|---|
| **0. Metric fix & trace replay** | 1 h, 0 ORT | Replay `wave16_exp11_sliding_prefix.json` ticks. Implement deadline-constrained WER: commit/flush words, score against reference with an independent word-end alignment; count late/uncommitted words as errors. Compute oracle ceiling for W4.8 hop0.48 h0..h6 and compare prefix-local vs running normalisation. Fix LA/EOS conflict handling. | **Kill entire sliding-prefix accuracy oracle** if oracle deadline WER at ≤0.56 s is >4.5% or cannot beat ~6%. If ≤4.0–4.5%, proceed. |
| **1. Raw small-E timing + pure cache grid** | 30–45 min ORT | Measure paired `T(E)` at E=5,6,7,8,9,12 (existing graph; no accuracy first). If fit holds, run canaries + Libri90 for Q5–Q7/A0–A2 with halo/running norm; record collapses and deadline WER. | **Kill RTS before coding** if measured `T(7)` is >~76 ms or `T(9)` >~80 ms, or if small-Q RTF leaves no room. **Kill pure cache** if all points WER >6% or any new collapse. **Pass** if any point already hits ≤4%, 0 new collapses, e2e RTF ≤0.20, deadline lag ≤0.56 s. |
| **2. RTS fused-tail prototype** | 1–3 days | Implement the fused query call (Q5/E7, optionally Q6/E9) on the stateful graph; W=4.8 s anchor, frozen prefix KV, refreshed tail; evaluate canaries + Libri90; paired RTF and paced lag. | **Pass to commit:** deadline WER ≤4.5%, 0 new collapses, e2e RTF ≤0.21, lag p95 ≤0.56 s. **Kill full-layer RTS** if WER >6% at the largest E that meets RTF/lag. Do not sweep beyond E=9: compute forbids it. |
| **3. DGR commit + TDT sieve** | 4 h–1 day | Add TDT word clock, visited-position refresh, deadline forcing, EOS flush; replay first, then one paced run. Optionally fit closed-form risk gate on non-Libri90 clips only. | **Pass:** deadline WER within 0.5 pp of oracle, fewer than 5% late words, p95 lag ≤0.56 s. **Kill:** unforced words cannot be distinguished from unstable ones or forced commits lose >0.5 pp. |
| **4. TSLR-top only if needed** | 1–2 days | Only if Stage 2/3 gives WER 4–6% with RTF/lag passing. Q5, top-2 layers over ~37-frame wide window, visited-only, halo at boundaries. | **Pass:** WER ≤4.0%, 0 new collapses, RTF ≤0.20. **Kill:** <0.3 pp gain or any new collapse. If killed, stop training-free in-constraint work. |
| **Parallel closes** | minutes | Causal-CORP: stop using tiny-smoke + info-bound evidence; only reopen if a 12-clip test gives >30% exposure-matched MSE drop and WER <10%. Sibling G1–G3: already lineage-locked; do not download. 160–240 ms: closed by floor. Native M5: benchmark only, ineligible. | **Rule-change only:** if the user will accept a different checkpoint, benchmark cache-aware Unified at 160/320 and 160/400 on the i3; do not merge/graft. One run; expect RTF >0.20 at ≤0.56 s. |

---

## 6. Primary citations, internal evidence, and unresolved facts

### External primary sources

- **Parakeet-TDT-0.6B-v2 model card** — full-attention FastConformer+TDT, up to 24-minute segments, word timestamps: [huggingface.co/nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- **Token-and-Duration Transducer paper** — joint token/duration outputs, frame-skipping greedy algorithm: [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
- **Stateful Conformer with cache-based inference** — lookahead/past constraints and activation caching; designed for training-time streaming: [arXiv:2312.17279](https://arxiv.org/abs/2312.17279)
- **Parakeet-Unified-0.6B model card** — jointly trained offline/streaming with chunked masks + Dynamic Chunked Convolution; “current inference pipeline supports only buffered streaming (left context is recomputed for each chunk)”; full WER-vs-latency table showing v2 buffered collapse (69.55% at 0.56 s): [huggingface.co/nvidia/parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)
- **Unified ASR transducer consistency-regularization paper** — L/C/R chunk-limited attention, DCConv, training recipe, C+R latency: [arXiv:2604.19079](https://arxiv.org/abs/2604.19079)
- **Nemotron Speech Streaming 0.6B model card** — cache-aware FastConformer RNNT, `att_context_size` 160/560/1120 ms configurations: [huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
- **qvac cache-aware Unified implementation** — third-party step-wise cache-aware Unified RNN-T; transcript/WER and CPU timings at 560/560 and 160/320: [PR #258](https://github.com/tetherto/qvac-fabric-speech.cpp/pull/258), [port journal](https://github.com/tetherto/qvac-fabric-speech.cpp/blob/master/engines/parakeet/docs/history/parakeet-port.md)
- **Parakeet-Realtime-EOU-120M** — 120M, 17-layer cache-aware FastConformer RNN-T, 80–160 ms: [huggingface.co/nvidia/parakeet_realtime_eou_120m-v1](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1)
- **Moonshine v2** — full-attention encoders are latency-limited; streaming-quality models use sliding-window encoders trained for it: [arXiv:2602.12241](https://arxiv.org/abs/2602.12241)
- **U2 two-pass unified streaming/non-streaming** — requires jointly trained streaming encoder/hybrid decoder: [arXiv:2012.05481](https://arxiv.org/abs/2012.05481)
- **X2Streaming-ASR** — learned uncertainty-gated wait/emit policy; not a frozen-model commit rule: [arXiv:2609.08672](https://arxiv.org/abs/2609.08672)

### Internal measured evidence

- `docs/FROST_REALTIME_LIVE_ASR_MASTER_PLAN.md` — target, M1–M5 tracks, baseline ledger.
- `docs/wave13_research/08_exact_compute_runtime_hardware.md` — `T(E)=50.43+3.143E`, 50.4 ms weight floor, offline RTF 0.0634, Q8/Q16/Q24/Q32 measurements, RSS ledger.
- `docs/wave13_research/05_500ms_latency_frontier.md`, `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` §5.1 — conv cone A=96 exactness, A0 51.82%, A16 collapses, practical A≥20.
- `results/wave16_exp11_sliding_prefix.json` — final-tick vs commit WER, JSON row definitions, unpaced `latency_s=null`, RTF median.
- `results/wave16_exp13_mtkv_opt.json`, `wave16_exp13_la_sweep.json`, `wave16_exp13_pc_softmax.json` — MT-KV lag/RTF/WER, LA conflicts, PC-softmax KILL.
- `results/wave16_lineage_parakeet-unified-en-0.6b.json` — weight cosine ≈2.2e-5, vocab exact 1.95%, G1–G3 locked, only G4 architecture unlocked.
- `results/wave16_m5_nemotron_160ms.json`, `wave16_m5_nemotron_560ms.json`, `wave16_m5_unified_560ms.json` — sibling latencies/WER/RTF.
- `results/wave16_causal_corp_tiny_smoke.json` — raw causal 100%, ridge 108–117%, kill gate triggered.

### Unresolved facts that decide the outcome

1. **True deadline-constrained WER/lag of the sliding-prefix oracle** (not final-tick WER; not broken `commit_text`). Must be computed from saved ticks with reference-aligned word ends and a defined flush-at-deadline rule.
2. **Whether `T(E)=50.43+3.143E` holds at E=5–9** on the fused query graph; Q8/A24 measured RTF spans 0.203–0.428 vs fit 0.236, so small-Q overhead could erase the entire budget.
3. **Whether refreshing only a 0.56–0.96 s tail over frozen prefix K/V preserves ≤4% WER**; no measurement exists.
4. **Whether TDT-visited positions and late-layer-only refresh add accuracy** at acceptable cost; no measurement exists.
5. **Whether TDT duration/entropy features separate unstable from stable words**; prior confidence AUC 0.48–0.55 suggests they may not.
6. **Measured RTF of cache-aware Unified on the i3 at 160/320 and 160/400**; qvac numbers are third-party CPU-8-thread long-clip results, official sherpa export is buffered, and the model is ineligible under the strict rule anyway.
