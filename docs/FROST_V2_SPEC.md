# FROST v2 — Decoupled Streaming + Accuracy Stack

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: design specification for the coding agent. Supersedes the architecture sections of
`FROST_COMPLETE.md`. Every target below is a **hypothesis with a kill gate**, not a result.
Numbers marked `[doc]` come from `FROST_COMPLETE.md`. Numbers marked `[est]` are arithmetic
from `[doc]` values and must be re-measured. Anything else is a target.

---

## 1. Verdict on v1 (why the output is bad)

Evidence used: the 43.4 s `testing_video_english_16k.wav` run and `FROST_COMPLETE.md`.

### What the run shows

| Observation in the log | What it means |
|---|---|
| `mini ity TV`, `U eyes`, `fifty word loudspeakers`, `GBDI / GBDR`, `media te pentonic se chips`, `Lomio` | All are **lexical / entity errors**: acoustically plausible spellings of rare words (LED, UIs, 50-watt, DDR, MediaTek Pentonic). This is the signature of greedy CTC with no language model and no vocabulary knowledge. |
| Same audio decoded `a number of side` (provisional) vs `a number of that` (commit) | The acoustic evidence there is ambiguous. Nothing in the pipeline resolves ambiguity with language knowledge, so it flips between spellings. |
| Commits at 11:13, 11:28, 11:46, FINAL 11:52 (realtime pacing) | Gaps of ~15 s and ~18 s. That is the `max_seg = 15 s` force-cut. In pause-free speech v1 is **batch decoding of 15 s chunks**, not streaming. |
| `Jus to the moment`, `and this happens` → next commit starts mid-thought, `apppple` | Boundary damage: hard cuts mid-word/clause, text-level append with no frame-level stitching, and unreliable right-edge frames in provisionals. |
| `sixty five inch`, `three GBDI` | No inverse text normalisation view layer. Cosmetic, but it reads as wrong. |

### Root causes, ranked

**R1 — The English path decodes at text level and cannot be improved.**
`EnglishVadSegmentSession` uses sherpa `OfflineRecognizer` on a **CTC** model with greedy search.
sherpa-onnx hotwords work only with transducer `modified_beam_search`; CTC models get no hotwords
(verified against the sherpa-onnx hotwords docs). So every decoder-side fix (LM, hotwords, beam,
word spotting) is unreachable. This is the direct cause of "ambiguous words are always wrong".

**R2 — The wrapper is not the accuracy bottleneck; the offline decode is.**
`[doc]` gate cost is 0.00 pts, and the EN VAD session is 12.18% vs offline 10.48%. The wrapper
adds ~1.7 pts. The remaining error is the offline model plus greedy decoding. Success was
defined as "FINAL == offline quality", which locks in the offline error. No amount of work on
VAD, gates or mic code can fix `ity`.

**R3 — Wrong benchmark.** Monsoon×20 is conversational Indian English. The target content is
tech/product speech with brands, acronyms, units and numbers, often with background music. There
is no entity metric, n is tiny, and int8-vs-fp32 loss on rare words was never measured.

**R4 — Not streaming where it matters.** To avoid replay cost, v1 chose "decode each segment once".
For English that cost argument is weak: offline RTF is 0.035 `[doc]`, so even 6–10× window replay
is `[est]` RTF 0.2–0.35. The Hindi `ctxwin` result (17.6–19.1% vs VAD 12.36% on long10_hi)
was written off without finding *why* it lost (see §5.7 for the ablations that were never run).

**R5 — Confidence-based commit gating is dead** (`[doc]` AUC ≤ 0.61). v1 therefore fell back to
segment ends. A better commit signal exists (right-context + multi-window agreement, §4.5).

**R6 — Hindi has a logit-level path, English does not.** The EN graph is I/O compatible with the
Hindi frame graph `[doc]`. The hard part (frontend equivalence) is already proven. It is a
parameterisation job, not research.

### What v1 got right (keep it)

Immutable committed text, the falsification record (stale-state repair, layer truncation, mel
pooling, cascade, Dolphin), `frost.wer` as the single normaliser, solo-benchmark discipline on the
shared VM, the mic client, and the telemetry mindset. Do not re-try anything in `[doc]` §3.4.

---

## 2. What is and is not achievable (the contract)

Zero training, frozen weights, global bidirectional encoder:

| Goal | Achievable? | How |
|---|---|---|
| Encode-once, bounded-state streaming that equals offline exactly | **No.** Measured in `[doc]` §3.4 and in the blueprint's §4 argument. Do not pursue. | — |
| Instant visible tokens (< 1 s) | Yes | Ghost channel from the newest window, shorter right guard |
| Bounded commit lag independent of session length | Yes | Grid windows + frontier controller (§4) |
| Committed lag p50 ≤ 3 s, p95 ≤ 6 s on pause-free speech | Target (H3) | Right guard 1.3–2 s + 2-window agreement |
| Final accuracy ≥ offline greedy | Yes, with high likelihood | Decoder-side stack (LM + hotwords + beam), §4.4 |
| Final accuracy ≥ offline *with the same decoder stack* | Target (H2): streaming tax ≤ 3% rel | Overlap fusion + edge-aware weighting |
| Sub-second **committed** text at offline accuracy | **No** without streaming-trained weights | Optional Track B only (§9) |
| Fixing rare words not in any list and not in the acoustic model's vocabulary | Only by a stronger acoustic model | Model bench, §6 |

Key reframing: **accuracy and streaming are separate problems.** Accuracy comes from the decoder
and the model. Streaming comes from windowing and commit policy. v1 fused them and solved
neither. v2 puts a clean interface between them: the **Logit Bus** (CTC log-probs on a global
frame grid).

---

## 3. v2 principles

1. **Logits are the interface.** Every component above the acoustic model consumes
   `logp[frame, vocab]` with a *global* frame index. No component above the model sees text it
   can't re-derive from logits.
2. **Decoder-side first.** The biggest error source is lexical. Fix it on whole-file logits
   (the offline ceiling) before touching streaming.
3. **Commit by evidence of context, not by VAD or confidence.** A frame commits when it has
   enough right context and enough independent windows agree.
4. **Stitch on frames, never on text.** No text-level dedupe or append.
5. **Attribute every error.** Model error vs decoder error vs streaming error are measured
   separately (the attribution ladder, §7.1). Nothing ships without it.

---

## 4. Architecture

```
PCM (any chunk size)
  → Ring buffer with global sample clock
  → Frontend: raw log-mel computed incrementally (global frame index)
  → Window Scheduler: grid-aligned windows, W seconds, step S, overlap
  → Acoustic Adapter (ORT, frozen): window → logp[T_w, V]  (+ global frame offset)
  → Logit Fuser: per-frame weighted fusion across windows covering the frame
  → Active-region decoder (from committed frontier to newest frame):
        CTC prefix beam search  (+ word n-gram LM shallow fusion)
        CTC word spotter (hotwords, stateful across steps)
  → Word aligner: words ↔ global frames
  → Frontier Controller: decides which words commit
  → Emitter:  ghost  |  provisional  |  committed (append-only)
  → View layer: ITN / casing / punctuation (derived view, never rewrites committed)
  → Telemetry (JSONL)
```

### 4.1 C1 — Global frame grid and window scheduler

- `FRAME_SAMPLES = hop_samples × subsampling` (EN: 160 × 8 = 1280 samples = 80 ms; Hindi ×4 = 640).
  **Read both from the model manifest. Never hardcode.**
- Every window start and end is a multiple of `FRAME_SAMPLES`. Then every window's encoder frames
  land on the same global grid, so fusion is index arithmetic.
- Defaults (tune on dev): `W = 12 s`, `S = 1.28 s` (16 frames), `L_CTX = 3 s` of already-committed
  audio kept at the window start as left context. Hard cap `W ≤ 20 s` (RAM thrash above 40 s `[doc]`).
- `start = floor_to_grid(max(commit_frontier_sample − L_CTX, t_end − W))`.
  The window never starts inside uncommitted speech, so there is no mid-word hard cut.
- Adaptive step: if measured step wall time > 0.7 × S, double S until it recovers (v1 already has
  `adaptive_step_s`). Log every change.

Cost estimate `[est]` from RTF 0.035: `W=12, S=1.28` → replay 9.4× → RTF ≈ 0.33 before decoder
overhead. `W=8` → ≈ 0.22. `S=0.64` → ≈ 0.66. Re-measure; ORT int8 is not exactly linear.

### 4.2 C2 — Frontend and normalisation

- Compute **raw** log-mel once per audio sample, store by global mel-frame index.
- Normalisation is a *parameter*, because v1 never ablated it. Implement all three:
  `N0` per-window per-feature stats (v1 behaviour), `N1` session running stats (EMA, seeded
  from the first 2 s), `N2` blend of window and running stats.
- Reuse the proven approach: Hindi filterbank/window tensors reproduce the EN transcript exactly
  `[doc]`. Remove hardcoded Hindi values (logit slice, blank id 256, ×4 grid) into a model manifest.
- Gain must stay constant per session (per-feature norm cancels constant gain; breaks near ×0.001 `[doc]`).

### 4.3 C3 — Logit fusion across overlapping windows

Each global frame `f` is seen by several windows. For window `i` the frame has local position `p_i`
and window length `T_i`. Weight it by distance to the nearest edge:

```
w_i(f) = ramp(min(p_i, T_i - p_i), drop=D, full=F)      # 0 below D frames from an edge, 1 above F
```

`D, F` come from the **edge-reliability profile**: measure, for each distance-from-edge, the
agreement of that window's argmax with the best available reference (whole-file decode). Do not guess.
`[doc]` shows right-edge frames are the least reliable (+26% to +74% rel WER when right context is cut).

Three fusion methods, selected by dev WER, each with a kill rule:

| ID | Method | Notes |
|---|---|---|
| F0 | Use only the newest window's centre frames | = v1 `ctxwin` logic. Baseline. |
| F1 | Weighted mean of **probabilities**, then log | **Negative control only.** Naive averaging of CTC posteriors is documented to fail because spikes are sparse and their timing jitters between runs (Kurata & Audhkhasi, arXiv 1904.08311). Expect it to lose. |
| F2 | Word-level voting (ROVER-style) over each window's own greedy/beam word hypotheses, aligned by global frame times | Immune to spike jitter. Higher cost. |
| F3 | **SAPF**: spike-aligned posterior fusion (see `FROST_V3_INNOVATIONS.md`, I2) | Aligns spikes across views before averaging. Real candidate. |

Kill rule: if neither F2 nor F3 beats F0 by ≥ 2% relative WER on dev, ship F0 and delete the rest.
This is a hypothesis (H2), not an assumption.

### 4.4 C4 — Decoder stack (the accuracy engine)

Runs on the fused logits of the **active region** (committed frontier → newest frame, ≤ 12 s,
≈ 150 frames at ×8). Skip frames where `p(blank) > 0.999` for speed.

1. **CTC prefix beam search**, beam 8–16, with **word-level n-gram LM shallow fusion**.
   Parameters `alpha` (LM weight) and `beta` (word bonus) tuned on dev only.
   LM: pruned 3-gram, ≤ 40–60 MB binary on the Tier-S VM. Build on the PC (ARPA → binary trie).
   Corpus: general English + a domain text pack (tech/product reviews, specs, units). If KenLM
   cannot be built on the VM, implement a minimal ARPA trie reader and measure RSS.
   LM initial state = the last two **committed** words, so context carries across windows.
2. **CTC word spotter (CTC-WS) for hotwords.** Method: Andrusenko et al., arXiv 2406.07096
   (Interspeech 2024). It runs a context graph (trie composed with CTC topology) over CTC
   log-probs, then replaces overlapping greedy words only if the candidate beats the greedy
   word's score (this filter is the false-accept control). NeMo ships a reference implementation and a
   tutorial (`ASR_Context_Biasing.ipynb`). A streaming variant that keeps active word-spotting
   states across chunks exists (arXiv 2605.18222) — use it so a hotword split across steps is not missed.
   A retraining-free alternative that biases an intermediate layer exists (WCTC-Biasing,
   arXiv 2506.01263); treat as a later experiment only, since it touches the encoder path.
3. **Hotword sources:** (a) static packs (tech: LED, OLED, QLED, mini LED, UI, UX, DDR, eMMC, HDMI,
   MediaTek, Pentonic, Hz, GB, watt …), (b) a per-session list supplied by the caller,
   (c) optional list proposed off-device from committed text. Every entry carries **pronunciation /
   spelling variants** (`LED`, `L E D`, `led`, `el-ee-dee`) because CTC-WS cannot spot a path the
   acoustic model gives ~zero probability to.
4. **Rescuability test (run first, Phase 0).** For each wrong entity in the log, dump top-5 tokens
   per frame around it. If the correct token path has non-negligible probability, biasing can
   recover it. If not, only a stronger acoustic model can (§6). This decides how much to expect
   from hotwords.

Important limit, stated plainly: hotwords fix words *on the list* and words the model is already
nearly producing. Open-vocabulary jargon with no list depends on the acoustic model and the LM.

### 4.5 C5 — Frontier controller (commit policy)

Replaces the VAD force-cut and the dead confidence gate.

```python
def commit_frontier(state, now):
    latest = state.newest_frame
    # 1) right-context guard: a frame needs R_MIN frames of future audio
    f_ctx = latest - R_MIN_FRAMES                      # e.g. 16-24 frames (1.3-2.0 s at x8); tune
    # 2) agreement: last K decodes (K>=2) must produce the same words up to this point
    f_agree = last_agreed_word_end_frame(state.recent_decodes, K=2)
    f = min(f_ctx, f_agree)
    # 3) pause accelerator: a blank run >= P frames is a natural boundary, commit up to its start
    #    with a smaller guard. Accelerator only, never a hard window cut.
    f = max(f, pause_start_frame(state, min_blank_frames=P, min_right=R_PAUSE_FRAMES))
    # 4) bounded lag: if nothing committed for T_FORCE, force-commit up to latest - R_FORCE
    if now - state.last_commit_time > T_FORCE:   # e.g. 6 s
        f = max(f, latest - R_FORCE_FRAMES); state.log_forced = True
    return f
```

Word rules:
- Commit only whole words whose end frame ≤ `f`, and never the last word of the active hypothesis
  (it needs a successor).
- Commit boundary must be at a blank frame after a word end; carry `prev_token` so a repeated token
  across the boundary is not wrongly collapsed.
- After commit, set `commit_frontier` and reset the CTC prefix state there; seed the LM with the last two committed words.
- Every forced commit is logged and counted. A forced-commit rate > 5% fails the lag gate.

### 4.6 C6 — Emitter (three channels)

| Channel | Source | Mutable? |
|---|---|---|
| `ghost` | newest window, small right guard (≥ 0.3 s), decoder stack | yes; render visibly distinct |
| `provisional` | active region best hypothesis (after fusion) | yes; versioned revisions |
| `committed` | frontier controller | **never** |

`ghost` exists purely for the live-token feel. It must never be scored as committed text.

### 4.7 C7 — View layer

ITN (`sixty five inch → 65-inch`, units, numbers), casing, punctuation as a **derived view** over
committed words (separate string, same word ids). It must not rewrite the committed channel.
Score WER on the normalised text with `frost.wer`, and report the raw view separately.

### 4.8 C8 — Model adapter registry

```python
class AcousticAdapter(Protocol):
    manifest: dict   # sample_rate, hop, subsampling, frame_samples, vocab, blank_id, blank_prior,
                     # frontend config, norm mode, logit slice, graph sha256, dtype
    def logp(self, raw_logmel_window: np.ndarray) -> np.ndarray:  # [T_w, V], log-softmax
        ...
```

Everything else is model-agnostic. Hindi, English, Hinglish and Tier-M models plug in here.
CTC models are first-class. Transducer/AED models participate only through window-level
hypothesis fusion (F2) and their own native hotword/prompt features.

---

## 5. Algorithms and details the agent must get right

### 5.1 Offline ceiling decoder (B0b)
Run the same decoder stack on whole-file logits. This is the upper bound for decoder-side gains and
the reference for the streaming tax. Build it before any streaming work.

### 5.2 Prefix beam with frame pruning
Per frame keep tokens with `logp > log(1e-4)` (plus blank). Skip blank-dominated frames. Cache LM
queries by `(state, word)`. Target decoder overhead ≤ 0.1 RTF on Tier S `[est — measure]`.

### 5.3 Hotword scoring guard
Accept a spotted hotword only if `score_hot − score_greedy_overlap ≥ margin` (dev-tuned). Track
**false accepts** (hotword emitted where the reference has none). Gate in §8.

### 5.4 Window/word alignment
Keep `word → (start_frame, end_frame)` from the beam path. All stitching, commit and lag
measurement use these global frames.

### 5.5 Endpointing
End of stream → flush: decode remaining active region with `R=0`, commit all, emit FINAL.
Silence endpoint (≥ 1.0 s blank run) → same flush for that region, keep the session alive.

### 5.6 Memory
State = ring buffer (≤ 30 s audio) + raw mel (≤ 30 s) + active logits + LM + hotword graph.
Must be flat from minute 1 to minute 30 (H5).

### 5.7 Ablations v1 never ran (do these before concluding windowing is worse than VAD)
`N0/N1/N2` normalisation; `L_CTX` 1/2/3/4 s; `R_MIN` sweep; F0/F1/F2; window grid-aligned vs not;
edge padding behaviour; commit at blank frames vs mid-token; Hindi `ctxwin` re-run with the new commit policy.

---

## 6. Model and tier plan

Select by **measured** entity error rate, WER, RTF and RSS on the jargon set (§7.2). Do not
select by model name or published leaderboards.

| Tier | Device target | Candidates to bench | Notes |
|---|---|---|---|
| S | 1 core, 842 MiB (your VM) | `parismita-en` (control); Parakeet TDT-CTC 110M English int8 via sherpa `nemo_ctc` export (~100 MB file; a third-party catalog lists ~190 MB RAM — re-measure); Moonshine tiny/base (not CTC: window-level only, no hotwords) | Verify which heads the exported ONNX contains; you need CTC log-probs. |
| M | 2–4 cores, ≥ 4 GB (your i3 laptop, 7.8 GB) | Parakeet TDT 0.6B v2 int8 (third-party catalog: ~460 MB file, ~690 MB RAM; another source says ~1.2 GB — measure); Whisper small.en int8 with prompt biasing (~440 MB RAM per catalog) | Does not fit Tier S; do not try. |
| L | GPU | larger models, same shell | Optional |

Also measure **fp32/fp16 vs int8** on the jargon set (on the PC) to see how much quantisation costs on rare words.

Tier S success is judged against Tier S limits only: RSS ≤ 450 MB and RTF ≤ 0.5 solo.

---

## 7. Evaluation protocol

### 7.1 Error attribution ladder (mandatory first deliverable)

Run the **same audio** through each rung and diff:

| Rung | System | Isolates |
|---|---|---|
| A0 | Current v1 session | baseline |
| A1 | Whole-file offline, sherpa greedy (v1 offline) | wrapper cost = A0 − A1 |
| A2 | Whole-file, own logit path + greedy | own frontend/decoder parity (must equal A1) |
| A3 | Whole-file, logit path + beam + LM + hotwords (**B0b**) | decoder-side gain = A2 − A3 |
| A4 | FROST v2 streaming, same decoder stack | **streaming tax** = A4 − A3 |
| A5 | Different acoustic model, same stack | model effect |

If `mini ity TV` already appears at A1, the wrapper is exonerated and the fix is A3/A5.

### 7.2 Datasets
- **JARGON set** (build this; v1 has none): ≥ 60 min, ≥ 50 clips of product/tech/review/spec speech
  with brands, acronyms, units, numbers, music beds. Hand-corrected references. Include
  `testing_video_english_16k.wav` as clip 1. Annotate every entity occurrence in each reference.
- Keep Monsoon×20 as a regression set. Add a clean-read set for sanity.
- **Dev/test split by source video/speaker.** Tune `alpha, beta, boost, margin, R_MIN, W, S, D, F`
  on dev only. Freeze, then run test once.
- Hotword lists for test clips must be built **without** looking at test references (use the static
  pack + a list written before seeing the clip). Report an oracle-list run separately, labelled as oracle.

### 7.3 Metrics
WER and CER (`frost.wer`, one normaliser); **entity recall / precision / F1**; **false-accept rate**;
**WER on non-hotword words** (biasing must not hurt it); commit lag (per word: commit wall time −
word end time) p50/p90/p95; time to first ghost / provisional / commit; forced-commit rate;
boundary WER (words within ±0.5 s of any window start or commit point) vs interior WER;
RTF solo, RSS peak, state bytes at 1/10/30 min; committed revisions (must be 0).
Paired bootstrap 95% CI over clips (cluster by source video). Median of ≥ 5 solo runs for timing.

---

## 8. Hypotheses and gates

| ID | Hypothesis | Pass | Kill / fallback |
|---|---|---|---|
| H1 | Decoder stack (beam + LM + hotwords) on whole-file logits cuts entity error | entity recall +30% rel vs A2, non-hotword WER no worse than +2% rel, false accepts ≤ 2% of hotword emissions | If entity gain < 10% rel → rescuability failed; go to model bench (§6) |
| H2 | Overlap fusion matches the whole-file stack | streaming tax A4−A3 ≤ 3% rel WER | If > 8% after §5.7 ablations → keep decoder stack, fall back to VAD-segment + pause accelerator |
| H3 | Bounded commit lag | p50 ≤ 3 s, p95 ≤ 6 s, forced-commit ≤ 5%, on pause-free speech | If p95 > 8 s → raise accelerator use or lower `R_MIN`; if still failing, report limit |
| H4 | Tier S real-time | RTF ≤ 0.5 solo, RSS ≤ 450 MB | Reduce `W`, raise `S`, shrink beam, smaller LM |
| H5 | State flat | active state at 30 min within ±5% of minute 1 | Fix leak before anything else |
| H6 | Committed immutability | 0 committed revisions in all runs | Release blocker |
| H7 | Hindi port | same shell, Hindi dev WER within +3% rel of offline Hindi stack | Keep VAD route for Hindi, document |

Do not average WER across datasets without stating weights. Do not mix normalisers.

---

## 9. Roadmap

| Phase | Deliverable | Gate |
|---|---|---|
| P0 Triage (≈1 day) | `ATTRIBUTION_REPORT.md`: A0/A1 diff on the 43.4 s wav; per-frame top-5 dump at each wrong entity (rescuability); JARGON set v0 (10 clips) with entity annotations; model shortlist loaded | Report committed before any new code |
| P1 EN logit path | Manifest-driven adapter; EN greedy output equals sherpa greedy (≥ 99.5% token match) | A2 == A1 |
| P2 Decoder stack | Beam + LM + CTC-WS + hotword packs on whole-file logits (B0b) | H1 |
| P3 Streaming shell | Grid windows, F0/F1/F2, frontier controller, emitter, telemetry | H2, H3, H5, H6 |
| P4 Model bench | Table across §6 candidates on dev, then one frozen test run | H4 |
| P5 Hindi / Hinglish port | Same shell, new manifest | H7 |
| P6 Live UX | Mic client with ghost / provisional / committed rendering, ITN view | smoke test through `mic_client.py` |
| P7 Decision | If H2/H3 fail at all budgets: write the negative result | — |

**Quick-win path:** P1 + P2 can be dropped into the *existing* VAD session by replacing its
text-level decode with logit-level decode. That alone targets the `ity / U eyes / GBDI` errors and
does not depend on the streaming shell working.

**Track B (separate, off by default):** only if H3 fails *and* the product needs sub-second
committed text. Chunk-aware fine-tune of the same checkpoint (Stateful-Conformer-style cache-aware
training) is the known route to genuine encode-once streaming. It is training and must never be labelled training-free.

---

## 10. Telemetry and tests

JSONL per step: `session, step, audio_range, window_start/end(frame), replay_frames, fused_views_per_frame,
decode_ms, lm_queries, hotword_candidates/accepted, commit_frontier, committed_words, forced, ghost/prov revisions, rss, state_bytes`.

Minimum tests: window starts/ends on grid; raw mel for a window equals full-file raw mel slice;
EN greedy parity with sherpa; fusion with one view equals that view; frontier never moves back;
committed words never change; forced commit logged; hotword split across two steps is spotted;
LM state carries across commit; two sessions never share state; 30-minute run has flat state;
end-of-stream flush emits all words; ITN view does not alter committed ids.

---

## 11. Risks

| Risk | Mitigation |
|---|---|
| Hotword path never gets probability from the acoustic model | Rescuability test first; pronunciation variants; model bench |
| Fusion deletes CTC spikes | F2 voting; F0 fallback via kill rule |
| LM/hotwords hurt unrelated words | Non-hotword WER and false-accept gates |
| LM RSS too large on Tier S | Pruned trie, smaller order, measure before building more |
| VM co-tenancy skews timing `[doc]` | Solo runs only; log load average |
| Overfit to one video | Dev/test split by source; frozen test; ≥ 50 clips |
| Claiming success on easy sets | Entity and boundary metrics are mandatory in every report |

---

## 12. Repo changes

```
frost/
  adapters/      manifest.py  ctc_adapter.py  (hi, en, hinglish manifests)
  frontend/      raw_mel.py   normalise.py    (N0/N1/N2)
  windows/       grid.py      fuse.py         (F0/F1/F2)
  decode/        prefix_beam.py  lm.py  ctc_ws.py  hotwords.py  packs/
  stream/        frontier.py  emitter.py  session_v2.py
  view/          itn.py
  telemetry.py
experiments/     attribution_ladder.py  jargon_eval.py  edge_profile.py  fusion_ablate.py
data/jargon/     manifests, references, entity annotations (no audio committed)
docs/            ATTRIBUTION_REPORT.md  V2_RESULTS.md
```
Keep v1 sessions as named baselines. Do not delete `docs/PHASE1_FALSIFICATION.md`.

---

## 13. References

Verified in this review:
- Andrusenko et al., *Fast Context-Biasing for CTC and Transducer ASR models with CTC-based Word Spotter*, arXiv 2406.07096 (NeMo implementation and tutorial).
- Streaming CTC-WS with states carried across chunks, arXiv 2605.18222.
- Nakagome & Hentschel, *WCTC-Biasing*, arXiv 2506.01263.
- sherpa-onnx hotwords docs: hotwords only for transducer `modified_beam_search`; CTC unsupported.
- NVIDIA NeMo inference docs: buffered (overlapping-chunk) pipelines for offline CTC/RNNT/TDT, plus cache-aware pipelines, per-stream biasing, ITN, EoU.

Carried from your blueprint / `FROST_COMPLETE.md` (not re-verified here): DCTX-Conformer collapse numbers
(arXiv 2306.08175), Interspeech 2026 emission policies, Stateful Conformer (arXiv 2312.17279), Simul-Whisper, WhisperRT.
