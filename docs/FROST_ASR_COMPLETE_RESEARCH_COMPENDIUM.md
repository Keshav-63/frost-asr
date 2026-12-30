---
title: "FROST-ASR — Complete Research Compendium"
subtitle: "Training-free state-cached streaming conversion of NVIDIA Parakeet-TDT-0.6B-v2 (int8 ONNX): full wave-by-wave history, exact results, adopted/rejected decisions, current architecture, benchmarks, negative ledger, and open roadmap"
snapshot_commit: "8139a4a3d596a82bd07188198ab85f6c5f1b1c6b"
snapshot_date: "2026-12-22"
base_model: "NVIDIA Parakeet-TDT-0.6B-v2, int8 ONNX (24-layer FastConformer, 1024-d, encoder frame = 80 ms)"
default_config: "U24 (Q=16 core frames = 1.28 s, A=24 lookahead frames = 1.92 s, L=128 left window, W=128 bounded KV cache)"
reference_cpu: "Intel Core i3-1115G4, 2 cores / 4 threads, 8 GB RAM, Windows, no GPU, ONNX Runtime CPU, threads=2 unless stated"
status: "Master synthesis. This file supersedes no source document; every claim cites its source path. Source docs remain authoritative where they conflict with this synthesis."
---

# FROST-ASR — Complete Research Compendium

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **One-document rule:** a reader who reads only this file must be able to reconstruct the whole project — what was tried, wave by wave; the exact measured numbers; what was adopted, rejected, or shelved, and why; the complete current architecture; the benchmark tables; the consolidated negative-results ledger; and the ranked open roadmap. Nothing in this file may be quoted as a new measurement: numbers are *carried* from the cited source documents and result JSONs, with the label that source earned.

---

## 0. How to read this compendium

### 0.1 Evidence labels (used on every quantitative claim)

| Label | Meaning |
|---|---|
| **MEASURED** | A number produced by a named harness/run in the cited source (`results/*.json`, a `docs/*.md` table with a run signature, or a temperature-work report with artifacts). Reproducible in principle by re-running that harness. |
| **DERIVED** | Arithmetic on measured numbers (differences in percentage points, projections by exact key replacement, roofline/first-principles estimates). The arithmetic is shown or named; the inputs are MEASURED. A DERIVED number is never better than its inputs. |
| **HYPOTHESIS** | A mechanism claim, prediction, or literature expectation that has **not** been decisively measured in this repo. Includes untested roadmap items (e.g. H02 per-head quarantine in §10) and external-report claims that were audited but not run. |
| **not measured** | Explicitly stated where a tempting number does not exist. Absence is information; do not fill it by analogy. |

### 0.2 The four normalizers/scorers — never mix them

FROST-ASR reports WER under several scorers that are **not interchangeable**. Every table in §4 names its scorer in the column header. The four that matter:

1. **Legacy Whisper proxy** — Whisper's `EnglishTextNormalizer` (via the Hugging Face `open_asr_leaderboard` code) + `frost.wer` Levenshtein, applied per utterance/chunk and pooled. This is the scorer of the *committed full LibriSpeech runs* (`results/libri_full_bench_fixed.json`, `results/libri_full_bench_smart.json`) and of most waveform-level wave experiments (Libri90/180, Earnings22 legacy rows). It is a *proxy*: useful for paired A/B deltas on the same audio, not an official leaderboard number. Source: `README.md`, `docs/LIBRI_FULL_BENCH_REPORT.md`, `docs/LIBRI_FULL_BENCH_SMART_REPORT.md`.
2. **Official OASR components** — the vendored `huggingface/open_asr_leaderboard@fc2f8dd5a42b` English text normalizer + evaluator (`merge_chunked_manifest`, `align_manifests` with `kaldialign`, `merge_compounds=True`), driven by `experiments/score_earnings22_official.py` → `results/earnings22_aa_rescue_official.json`. This is the scorer for the Earnings22 official table in §4.2 and for all 2026-12-22 sprint rescores. It is *official components on a non-official corpus run* — still not a submission. Source: `docs/EARNINGS22_AA_REPORT.md`, `docs/CHECKPOINT_STATE.md` (2026-12-21 update).
3. **AA methodology (Artificial Analysis Earnings22-Cleaned-AA-chunked)** — 341 chunks from 6 earnings calls (115.0 min chunk audio; 15,396 reference words), each chunk transcribed independently, concatenated per parent call by `chunk_index`, scored against the AA-cleaned parent transcripts; reported both **OASR pooled WER** and **AA-method audio-duration-weighted WER**. **No AA-WER v2.2 claim is made anywhere in this repo**: AA publishes the cleaned corpus, chunking, and duration-weighted methodology plus normalizer *rules*, but not the custom normalizer *code*; OASR-official scoring on AA's cleaned corpus with AA aggregation is explicitly *not* a verified/submitted AA-WER v2.2 leaderboard number. Source: `README.md` (Earnings22 caveat), `docs/EARNINGS22_AA_REPORT.md`.
4. **`frost.wer`** — Frost's own lightweight normalizer/WER (`frost/wer.py`). Reported alongside Whisper on LibriSpeech (e.g. committed baseline effective 2.252% / 3.932% / 3.091% clean/other/combined vs Whisper 1.866% / 3.596% / 2.730%). On Earnings22 OASR-component scoring `frost.wer` is far stricter (baseline 13.125% pooled) because it does not apply the OASR normalizer's number/compund handling — never compare a `frost.wer` number to an OASR number. Source: `results/libri_full_bench_fixed.json`, `results/earnings22_aa_rescue_official.json`.

**Micro-WER vs macro-WER.** Pooled (micro) WER = total edits / total reference words. Macro WER = unweighted mean of per-utterance WERs (committed LibriSpeech baseline combined macro 3.434% vs pooled 2.730%, `docs/CHECKPOINT_STATE.md`). Earnings22 per-parent tables (§4.2) are pooled per parent; the headline Earnings22 figure is pooled across all 15,396 words, with duration-weighted as the AA-method companion. CER is character error rate under the same normalizer as its paired WER.

**Effective vs pure-streaming text.** *Pure 1-pass streaming* (`stream_text`) is the committed-token output of the streaming pass alone. *Effective text* (`text`) is what the user would receive after the session's safety nets: collapse whole-file fallback (Z1-triggered), wave-14 online rescue, zero-output guard, and the optional stop-time `final_pass`. Every benchmark table must state whether its headline number is pure or effective — conflating them is the single most common FROST-ASR reporting error, and §9 lists the exact recommended setting per use case to prevent it.

### 0.3 Snapshot and provenance

- **Code/results snapshot:** commit `8139a4a` (`8139a4a3d596a82bd07188198ab85f6c5f1b1c6b`), 67 top-level tracked `docs/*.md` files plus `docs/wave13_research/01..13` (13 files, untracked at snapshot but treated here as source documents) and the 2026-12-22 sprint working files under `%LOCALAPPDATA%\Temp\opencode\wave13_work\`. Uncommitted working-tree changes on top of `8139a4a` (digit final-pass mode, two new ITN views, harness flags — §8) are included and labelled as such; they are **not** part of the `8139a4a` snapshot and must not be cited as committed.
- **Temp assets are not archival.** Wave-12/13/14 checkpoints, per-utterance JSONLs, and sprint scripts live under `%LOCALAPPDATA%\Temp\opencode\…` and survive only as long as the machine does. Committed anchors are `results/*.json` + `docs/*.md` in the repo. §11 distinguishes the two.
- **Errata carried forward (explicit):** the wave-13 component math model (`docs/wave13_research/02_component_layer_math_model.md`, echoed in `08_exact_compute_runtime_hardware.md` and `09_int8_frontier_feature_alignment.md`) contained parameter/MAC overstatements corrected 2026-12-22: **one FastConformer block = 605.28M parameters, not 634.4M; one chunk (T_total=168, E=40) = 24.12 GMAC, not 25.13 GMAC**. This compendium uses the corrected figures everywhere (§2.4) and flags the old ones only where quoting the errata. DERIVED ratios that used the wrong block count (per-block MAC share, total-model parameter accounting) must be recomputed from 605.28M / 24.12 GMAC before reuse.
- **Hardware labelling.** MEASURED timings are on the reference i3-1115G4 (2 ORT threads) unless a table says otherwise. Numbers for other machines (VM projections, peer-model RTFs on different hardware) are labelled DERIVED/HYPOTHESIS and never ranked against i3 measurements without the caveat in §4.5.

### 0.4 Conventions

- `pp` = percentage points (difference of two percentages). `×` = multiplicative. `RTF` = wall seconds / audio seconds (lower is faster); RTFx = 1/RTF.
- Operating-point notation: **U24** = Q16/A24/L128/W128 (`frost/stream/stateful_encoder.py`, `STREAM_CONFIGS`). `U20H/U22H/U24H` = tail-gated mean conv-halo presets at A=20/22/24; `U20M/U24M` = all-chunk mean halo. `M8/U8` = provisional display-only presets (A=8). `U16` (A=16) is legacy/experimental and unreliable (§2, §5.2).
- File citations give the repo-relative path (e.g. `docs/WAVE14_RESCUE_REPORT.md`). JSON citations give the `results/…` path; raw rows are never dumped.

---

## 1. Goal, constraints, and promotion rules

### 1.1 Goal

Convert the frozen offline **Parakeet-TDT-0.6B-v2 int8 ONNX** encoder into a true **state-cached streaming encoder** by in-memory ONNX graph surgery — **no fine-tuning, no retraining, no modification of the original weights** — that runs comfortably faster than real time on a 2-core laptop CPU and is designed for **live captions, dictation, and meeting notes** where final text arrives with roughly a 2–3 s trailing lag (`README.md`). The project's strongest claim is **accuracy per CPU cycle**, not lowest latency: it is explicitly **not** a sub-500 ms voice-agent engine (§2.7, §5.5, `docs/wave13_research/05_500ms_latency_frontier.md`).

### 1.2 Hard constraints (violating any one disqualifies a change)

1. **Training-free, frozen weights.** The int8 Parakeet-TDT-0.6B-v2 weights are never fine-tuned, retrained, pruned-with-retraining, or replaced. Graph surgery is in-memory only; the on-disk model files are unmodified (`README.md`, §2.6). Trained alternatives (Cache-Aware FastConformer, native streamers, Parakeet-TDT-0.6B-v3, Canary) were benchmarked as *comparators* (Wave-9 trained track, §3) and rejected as the production path precisely because they violate this constraint — they remain reference points, not candidates, unless the constraint itself is lifted by the project owner.
2. **Single-session CPU inference.** One ORT encoder session (plus small decoder/joiner sessions), CPU-only, `threads=2` on the reference machine; no GPU, no model parallelism tricks that would not fit an 8 GB laptop. Memory/startup budgets are part of the spec (§2.8): ~2.0–2.4 GB RSS cold, ~7–11 s cold build today; a validated-but-not-integrated stack reaches ~1.70 GB / ~3 s (`docs/WAVE11_KV_REPORT.md`, §10 H19).
3. **True streaming commit semantics.** Committed TDT tokens are append-only and never rewritten (except by the wave-14 rescue, which retracts and replays *before* the user-visible stream is treated as final — §2.5). Provisional text is display-only and never commits. The live server currently pins `rescue="off"` because its append-only browser UI cannot yet reconcile retracted tokens (`README.md`, `docs/CHECKPOINT_STATE.md`).
4. **Dual-normalizer honesty.** Streaming uses a causal running (block-Welford) normalizer; parity harnesses reproduce reported numbers with the utterance normalizer. The two give different WERs (clean/other asymmetry is quantified in §5.6) and must never be mixed in one comparison. Likewise the four scorers of §0.2 must never be mixed.
5. **No invented numbers.** Every headline claim traces to a `results/*.json` or a `docs/*.md` table with a run signature. Anything not measured is labelled unfinished, never extrapolated (the 2026-12-22 digit bench and H01 onset test have since completed — §8.1/§8.6; H02 remains untested).

### 1.3 Promotion rules (how a wave experiment earns adoption)

Distilled from nine waves of practice (`docs/WAVE9_SYNTHESIS.md`, `docs/WAVE10_INTEGRATION_REPORT.md`, `docs/CHECKPOINT_STATE.md`):

- **Accuracy-up / RTF-not-down for promotions.** A change is promoted to default only if it improves (or statistically ties) effective WER **and** does not regress RTF on the reference CPU. Bit-exact graph optimizations are exempt from the accuracy arm (identical outputs by construction, verified by hash/parity harnesses) but must still win on time/memory.
- **Paired deltas, same audio, same normalizer, same scorer.** Unpaired cross-run comparisons are indicative only (see the `smart` full-run timing-contention caveat, §4.1).
- **Full-set validation for defaults.** Subset results (Libri90/180, sample282, T1-A 500-utt) license *opt-in presets and further runs*, not new defaults. Defaults changed only on full LibriSpeech (5,559 utts) or full Earnings22 (341 chunks) evidence: `final_pass="smart"` (full Libri), wave-14 rescue default in `from_pretrained` (31/31 + 696-utt no-change validation, full-Libri run still pending — §4.1 caveat).
- **Pre-registered kill gates.** Wave-13 set explicit pass/kill thresholds before running (digit gate, H04 AUC≥0.70, H15 ≥3% relative edits, BO-CMVN gate in `bo_cmvn_screen.md`); failures close the line without threshold-shopping (§8). This is the template for §10.
- **Negatives are results.** Every wave report preserves its negative numbers; §6 consolidates them into a do-not-retry ledger. A closed item reopens only with a named new ingredient (e.g. H04 reopens only with joiner-confidence features, §10).

### 1.4 What this project is not

- Not officially ranked on the Hugging Face Open ASR Leaderboard (full multi-domain OASR evaluation has not been run; `README.md`, `docs/RANKING_AFTER_FULL_LIBRI.md`).
- Not a verified AA-WER v2.2 number (§0.2).
- Not sub-500 ms (§2.7). Not a trained streaming model. Not multi-session/server-scale serving. Not a language-model rescoring system (decoder-side LM fusion was surveyed and parked — Wave-9 accuracy track, `docs/wave13_research/11_decoder_side_accuracy.md`; the one beam attempt, H15, was killed — §8.4).

---

## 2. Current architecture (complete)

Source of truth: `frost/stream/stateful_encoder.py` (working tree on top of `8139a4a`, §8), `README.md` (Architecture), `docs/CHECKPOINT_STATE.md`. Wave histories that *produced* each piece are in §3; mechanisms are deep-dived in §5.

### 2.1 Pipeline at a glance

```
16 kHz mono audio
  │  StreamingLogMel (128-bin log-mel, 10 ms hop, Slaney; frost/frontend/)
  ▼
Block-causal Welford normalizer ("running", default)  ── boundaries 128/192/256/320 then every 128 mel frames
  │  normalized mel [128, n]        (or "utterance" normalizer for parity harnesses)
  ▼
StatefulParakeetEncoder  — ONE encoder ORT session, frozen int8 weights, graph-surgery patched in memory
  │  window per chunk = Q core frames + A lookahead frames  (U24: 16 + 24 = 40 frames = 3.2 s of encoder time)
  │  carries: per-layer conv_state [1,1024,4] · per-layer KV cache (bounded W=128) · raw-mel 8-frame cache · abs position
  ▼
IncrementalTDT — carried predictor LSTM state, greedy TDT (blank=1024, 5 durations 0..4)
  │
  ├─ committed tokens/timestamps → text, structural view (§2.9), exports
  ├─ optional provisional display stream (M8 default / U8, A=8) → earlier dim text (§2.9)
  └─ Z1 collapse detector → wave-14 rewind rescue (§2.5) → whole-file fallback / zero-output guard (backup only)
```

Entry points: `StatefulParakeetSession.from_pretrained(...)` (Python API, `README.md`), `experiments/stateful_stream_cli.py` (CLI), `experiments/stateful_live_server.py` (single-session browser server, `web_ui/`). Benchmark harnesses: `experiments/full_libri_bench.py`, `experiments/earnings22_aa_bench.py`, `experiments/score_earnings22_official.py` (§11).

### 2.2 Frontend and mel

- 16 kHz mono input; 128-bin log-mel, 10 ms hop (160 samples), Slaney mel scale (`frost/frontend/`, `StreamingLogMel`; parity vs the NeMo frontend verified in `experiments/sherpa_frontend_parity.py` lineage, `docs/ENVIRONMENT_AUDIT.md`). MECHANISM: pre-emphasis 0.97 in the frontend class (`stateful_encoder.py`).
- Subsampling: 8 mel frames → 1 encoder frame (80 ms). The encoder therefore consumes normalized mel frames; the pre-encoder (conv subsampling stack) is part of the patched ONNX graph, fed with an 8-frame raw-mel left cache so chunk boundaries are exact (§2.6).

### 2.3 Normalizer schedules (the accuracy-critical detail)

Two normalizers exist and **both are causal-capable**; they differ in statistics, not in lookahead:

- **`normalizer="running"` (live/default): block-causal aligned Welford.** Per-bin mean/variance accumulated with Welford's online algorithm, but updates are applied only at aligned block boundaries: **128, 192, 256, 320, then every 128 mel frames** (the first four boundaries align the first chunks of both U24 (320 mel = 40 enc frames × 8) and provisional M8/U8 (192 mel); `README.md`, `docs/CHECKPOINT_STATE.md`). Zero added latency; the pending block is flushed in `finish()`. This replaced a per-frame Welford that produced a catastrophic full-Libri run (48 empty outputs, other-WER 6.925% — pre-fix `results/libri_full_bench.json`, provenance only; fix commit `c6c3419`, §4.1).
- **`normalizer="utterance"` (parity harnesses):** whole-utterance per-bin mean/variance (NeMo offline statistics). Reproduces reported harness numbers exactly; not causal, hence not the live default.

Measured asymmetry (MEASURED, detailed in §5.6): running-normalizer streaming was validated end-to-end on the full LibriSpeech runs (the committed 2.730%/2.535% effective numbers *are* running-normalizer numbers), while utterance-normalized subsets (Libri180 etc.) read slightly differently — always state which normalizer a subset number used. Leading-silence sensitivity and the failed BO-CMVN replacement are in §5.6/§8.5.

### 2.4 The 24-layer block (corrected parameters — errata)

One FastConformer encoder block (d_model=1024, 8 heads × 128, relative-position attention, depthwise conv module kernel 31, FFN inner 4096×2 (two half-FFNs of 1024→4096… see source), macaron feed-forward sandwich):

| Component | Share (corrected) | Notes |
|---|---|---|
| Block total | **605.28M params** (corrected 2026-12-22; **not** 634.4M) | `docs/wave13_research/02_component_layer_math_model.md` errata, confirmed in `08`/`09` |
| FFN pair | largest single share (~55–60% of block params) | DERIVED from corrected block total; see `02` for per-tensor table |
| Self-attention (QKV+out+rel-pos proj) | ~25–30% | rel-pos projections are the graph-opt target (`linpos_cache`, §2.6) |
| Depthwise conv module | small params, outsized *accuracy* relevance | kernel 31 → 4-frame zero right-pad = collapse vector (§5.1–5.2) |
| Norms/biases/misc | remainder | — |

Chunk compute (corrected): **one U24 chunk at T_total=168, E=40 costs 24.12 GMAC, not 25.13 GMAC** (MEASURED graph accounting in `02`/`08`, errata 2026-12-22). The cost model that survives correction is the empirical latency fit (§2.7): **T(E) = 50.43 + 3.143·E ms** per chunk at E encoder frames on the reference CPU (MEASURED fit, `docs/wave13_research/08_exact_compute_runtime_hardware.md`; E=40 → ≈176 ms/chunk, consistent with the committed chunk p50 161 ms / mean 157 ms once graph opts shorten the constant). Any DERIVED per-block MAC share or total-model GMAC/s figure quoted from pre-errata `02`/`08`/`09` drafts must be recomputed; the FFN-dominance conclusion itself is unchanged (HYPOTHESIS-level robust, arithmetic-level corrected).

Model facts (MEASURED, `stateful_encoder.py` constants): NL=24 layers, ENC_DIM=1024, N_MELS=128, SUBSAMPLE=8, FRAME_S=0.08 s, VOCAB=1025 (1024 SentencePiece pieces + blank 1024), N_DUR=5 durations.

### 2.5 Streaming session: chunks, caches, detector, rescue, final pass

**Chunk geometry.** Each step advances Q=16 core encoder frames (1.28 s); the window additionally shows A=24 lookahead frames (U24). A<20 is unreliable: U16 (A=16) collapses on several 10–20 s clips even with L=128/unlimited cache (`MIN_SAFE_LOOKAHEAD=20`, live server rejects U16; §5.2). `chunk_full` mask mode: a query may attend to cached keys `k ≥ past_len − L` (L=128) plus all current-chunk keys.

**Exact state caches (no approximation):**

| Cache | Contents | Bound |
|---|---|---|
| Subsampling (raw-mel) cache | last 8 raw mel frames before the chunk | fixed 8 frames |
| Conv ring buffer | per-layer `conv_state [1,1024,4]` (depthwise conv left context, kernel 31) | fixed 4 frames/layer |
| KV cache (all 24 layers) | past keys/values per layer, `present_key_k/present_value_k` | last **W=128** frames kept (effective bound `max(W,L)` under windowed mask so slicing never drops an allowed key) |
| Relative-position (LinPos) cache | 24 per-layer rel-pos projections per T_total, pre-transposed `[1,8,128,T_rel]` (`linpos_pt`), trimmed to first `T_total+E−1` columns (`LinPosTrimmer`) | LRU tail 2 (default) |
| Absolute position counter | monotonic encoder-frame index | — |

**TDT greedy rule.** `IncrementalTDT` carries the prediction-network LSTM state across chunks; at each encoder frame it takes argmax over (blank ∪ 1024 tokens) at the joiner, and if non-blank, argmax over the 5 duration logits, advancing the frame pointer by `duration` (1+d). Duration histogram on Libri90 joins (MEASURED, H15): d0 27, d1 1161, d2 1872, d3 701, d4 218; mean E[d]=1.95 — the duration head is confident, which is why safe-skip/beam levers found nothing (§5.7, §8.4). Committed tokens are append-only.

**Collapse detector (Z1).** A chunk is *speech-active* iff its core raw-mel max > −12 dB (`GATE_RAW_MEL_MAX`). Z1 alerts at the first speech-active zero-token chunk after ≥3 prior tokens (`MIN_PRIOR_TOKENS=3`), with tail-cancellation: if `finish()` arrives with no later speech-active chunk, the alert is cancelled as a normal blank tail (978 cancelled alerts on the committed LibriSpeech run). A finish belt (trailing 4 chunks, ≥2.0 s speech, <0.3 tokens/s) flags residual trailing collapses. `feed_mel` mode has no raw mel → detector inactive. Full mechanism: §5.2; history: `docs/STATEFUL_HARDEN_REPORT.md`, `docs/WAVE9_NOVEL_REPORT.md`.

**Wave-14 online rescue (`rescue="off"|"rewind"|"auto"`, default `auto`).** On a *confirmed* Z1 alert (first zero chunk `fz` + a later speech-active chunk): restore the pre-chunk snapshot at **`fz−2`** (`RESCUE_REWIND_BACK=2`), replay the already-received normalized mel from there with **mean conv-halo** (`halo_scale=1.0`) for the rest of the utterance (quarantine mode `mean`); if the replay still emits **≥3** consecutive speech-active zero chunks, escalate once to the deep snapshot at **zero-run-start −4** (`RESCUE_DEEP_REWIND_BACK=4`, clamped to 0). Snapshots: ring of 5 pre-chunk states (~25 MB each). Post-rescue validation at `finish()` (trailing zero run ≥2 / finish belt / zero tokens) is the only path that still runs the whole-file fallback. Resolution rules (MEASURED code facts, `stateful_encoder.py`): `from_pretrained(rescue="auto")` auto-adds the `conv_halo` graph option and resolves to `rewind`; a direct-constructed session without a halo-capable encoder resolves `auto→off`; `rescue="rewind"` without the halo input raises. **Live server pins `rescue="off"`** until its append-only UI reconciles retracted tokens. Numbers: §4.1–4.2, §5.3.

**Whole-file fallback + zero-output guard (backup).** If Z1 remains confirmed at `finish()` (and rescue is off/failed), one whole-file single-shot encode (`single_shot_encode` → `batch_tdt`, utterance-normalized mel from buffered audio) replaces the streaming text (`text_source="fallback_whole"`). The zero-output guard catches utterances blank from the start. Collapse-flagged utterances refine exactly once and are never re-refined by `final_pass`.

**Final pass (`final_pass="off"|"auto"|"always"|"smart"|"digit"`, session/CLI default `off`; live page default `auto`).** Stop-time whole-file refinement on the same code path as the fallback, gated by mode (`stateful_encoder.py`):

| Mode | Refine iff | Evidence |
|---|---|---|
| `off` | never (fallback safety only) | committed LibriSpeech baseline, §4.1 |
| `auto` | collapse-flagged **or** duration ≥ 6.0 s | live-page default; Wave-10 |
| `always` | every utterance | Earnings22 offline-equivalent 7.281% OASR (§4.2) |
| `smart` | streaming text has a digit **or** duration ≥ 6.0 s (+ collapse) | full LibriSpeech 2.535% (§4.1); digits-only arm fires on just 30 LibriSpeech utts, duration does the work |
| `digit` ⭐new 2026-12-22 | streaming text contains a digit (+ collapse) | Earnings22 OASR **7.184% pooled / 7.203% dw** at 161/341 passes — beats always-refine (§8.1) |

`finish(defer_refinement=True)` + `apply_pending_refinement()` let the live server emit streaming-final first, then refine asynchronously (`final → refining → final_replace|final_confirm`). Refined text has `text_source="final_pass_whole"`; `provisional_text` keeps the streaming text; `final_pass_stats` records mode/applied/refined/reason/changed/elapsed. A latent bug fix in this sprint: `zero_output_guard` was missing from `finish()`'s refine set (§8.6).

### 2.6 Graph surgery (in-memory only, frozen weights)

Starting from unmodified `encoder.int8.onnx`, Frost patches the graph in memory (`_build_patched_encoder_bundle`, default session build). Default exact opts (`DEFAULT_GRAPH_OPTS`, all **bit-exact** vs the reference graph unless noted):

| Opt | Transform | Effect (MEASURED) |
|---|---|---|
| `linpos_cache` | cache 24 rel-pos projections per T_total (+24 graph inputs) | removes recomputation per chunk |
| `linpos_pt` | pre-transposed `[1,8,128,T_rel]`; drops 24× Reshape/Transpose | −195 nodes, −33 MB/chunk copies; requires `linpos_cache` |
| `dw_exact` | int8 depthwise `ConvInteger` → exact integer-semantics float `Conv` | same outputs; faster kernels |
| `nomask` | drop attention-mask Where/Cast (mask all-False identity) | fewer nodes/inputs |
| `pre_nomask` | drop 8 pre-encode padding-mask Muls (exact iff length == width, always true here) | −370 nodes; pre-encode sub-model 549→136 |
| `conv_halo` (opt-in/auto-added for rescue) | replace 4-frame zero right-pad of each depthwise conv with scaled window-mean halo; `halo_scale=0.0` ≡ exact legacy U24, `1.0` = mean halo | +1 scalar input; halo presets §3 (Wave-10/11) |

Also: **IOBinding** with preallocated double-buffered output OrtValues keyed by `(E, T_total)`, falling back to `session.run` on any failure. `single_shot_encode` runs the whole-file encode on the same session, bit-exact with the offline encoder (fallback/final-pass path). Bounded-KV-output graph rewriting was prototyped and **rejected** (bit-exact but ~10–14 ms/chunk slower — §6). `graph_opts=None` selects the unoptimized 77-input reference graph (parity harnesses). M8 provisional needs a mask-capable graph (no `nomask`); U8 works on the default graph (§2.9).

### 2.7 Latency model (measured fit + lag formulas)

- **Per-chunk latency:** T(E) = **50.43 + 3.143·E ms** (MEASURED linear fit over E encoder frames, reference CPU, `docs/wave13_research/08_exact_compute_runtime_hardware.md`). E=40 (U24 window) → ≈176 ms; the affine constant amortizes session/graph overhead per call — this is why *fewer, larger* chunks and *exact graph opts* (which shrink the constant) matter as much as frame count. Committed-run chunk times: mean 157.0 ms, p50 161.3 ms, p95 229.2 ms (32,995 chunks, `results/libri_full_bench_fixed.json`).
- **Token lag (DERIVED):** lag ≈ lookahead (A×0.08 s) + core-stride quantization (Q×0.08 s, token emitted at chunk end) + compute. U24: 1.92 s + up-to-1.28 s + ~0.16 s → **p50 ≈ 2.25 s, p95 ≈ 3.05 s** (MEASURED token-lag distribution, `README.md` Limitations). **500 ms is unreachable at any A that does not collapse** (A=6 would be needed for the lookahead term alone; A<20 collapses — §5.5). The honest tier is ~2–3 s trailing lag (live captions/dictation/meeting notes).
- **EOU/latency-relevant operating points** (Q/A/L/W grid, full history §3–§4): the verified point is U24; U20H/U22H (A=20/22 + halo) are the only lower-lookahead points with full-Earnings22 evidence (§4.2); nothing at A≤16 is shippable.

### 2.8 Memory and startup ledger (MEASURED)

| Item | Size | Source |
|---|---|---|
| Total RSS (cold/shipped) | ~2.0–2.4 GB (2.475 GB peak breakdown in wave-13 accounting) | `docs/WAVE11_KV_REPORT.md`, `08` |
| KV cache proper (W=128, 24 layers, fp32 K+V) | **25.17 MB ≈ 1% of RSS** | `docs/WAVE11_KV_REPORT.md` (DERIVED: 24×128×2×1024×4 B) |
| Conv state | **0.39 MB** (24×1024×4×4 B) | `docs/WAVE11_KV_REPORT.md` |
| LinPos (T_total=168) | **~240 MB** class (per-call transient + LRU; trimmed feeds) | `docs/wave13_research/08` |
| Rescue snapshot ring | 5 × ~25 MB ≈ **125 MB peak** during an utterance (rescue on) | `docs/WAVE14_RESCUE_REPORT.md` |
| Cold build | ~7–11 s (model load ~11.4 s in digit-bench log, contended host) | `README.md`, §8 logs |
| Validated-not-integrated stack | ~1.70 GB / ~3 s (prebuilt cached ONNX + IOBinding 1-slot + trimmed pos + W96) | `docs/WAVE11_KV_REPORT.md` → roadmap H19 (§10) |

Key accounting lesson (Wave-11 KV track): **the KV cache is not the memory problem** — ORT arenas, graph copies (LinPos), and session build dominate (§5.8, §6).

### 2.9 Display, structure, and live server

- **Provisional display stream** (`provisional_enabled=True`): second display-only encoder stream on the *same* ORT session (separate state + TDT + detector), A=8 on the same Q=16 grid (M8 default: lookahead keys hidden → needs mask-capable graph; U8 opt-in: visible keys → works with `nomask`). Dim tail text ~1.3 s earlier; never touches committed text/detector/fallback; `finish()` never flushes it (`docs/PROVISIONAL_DISPLAY_REPORT.md`).
- **Structural view** (`structure_enabled=True`, `frost/view/structure.py`): streaming-safe paragraphs, spoken-enumerator lists, bullets, rare headings from committed raw tokens; txt/md/srt/vtt exports; raw transcript unchanged (`docs/STRUCTURAL_LAYOUT_REPORT.md`, `docs/FORMATTING_VIEW_REPORT.md` for the formatting-view lineage).
- **ITN/post-time views** (`frost/view/itn.py`, display only, committed tokens never altered): `itn_view` (number/unit, conservative: bare pronoun "one" guarded), `finance_acronym_view` (P&L/Q&A/R&D/M&A/S&P/D&A/G&A/SG&A/AT&T allowlist), ⭐new `ticker_consensus_view` and ⭐new `chunk_boundary_view` (2026-12-22, §8.2).
- **Live server** (`experiments/stateful_live_server.py`): single active browser session, WebAudio mic capture + paced file upload, waveform, provisional dim text, structural view/exports, final-pass UI (`auto` default, async refinement). Pins `rescue="off"` (§2.5). Windows `HIGH_PRIORITY_CLASS` (disable with `--no-high-priority`). CLI (`experiments/stateful_stream_cli.py`) mirrors the session API with `--config/--json/--structure/--provisional/--final-pass/--rescue` flags (§11).

### 2.10 Cost-model summary (what to quote)

Quote these, with labels: per-chunk **T(E)=50.43+3.143E ms** (MEASURED fit, i3, 2 threads); U24 chunk ≈157–176 ms; streaming e2e **RTF 0.146** (enc 0.134, dec 0.004) committed-clean (§4.1); `smart` adds ≈+0.04–0.05 RTF average; rescue replay ≈13.6 s extra over 463 s of collapse audio (~0.0004 enc RTF corpus-wide); token lag p50/p95 ≈2.25/3.05 s. Everything else (other CPUs, VM projections) is DERIVED/HYPOTHESIS (§4.5).

---

## 3. Wave-by-wave history

For each wave: **question → method → headline MEASURED numbers → decision (adopted / rejected / shelved) → still-open**. Numbers are quoted with their era's normalizer/scorer (§0.2); early-wave Hindi/English subsets (MUCS20, Monsoon20, long10) use `frost.wer`-family marking and are **not** comparable to §4 full-set Whisper/OASR numbers — they are preserved because the *decisions* they forced still govern the shipped engine. Conflicts between eras are flagged inline and consolidated in §3.10.

### 3.1 Prehistory: environment, architecture gap, Engine v1, FROST_COMPLETE (VM era)

**Environment (`docs/ENVIRONMENT_AUDIT.md`).** Question: where can experiments run? Method: read-only audit (`scripts/audit_vm.py`). MEASURED: VM `keshav-dev-vm` = AMD EPYC 7763, **1 physical core / 2 HT, 842 MiB RAM**, 29G disk / 4.8G free, torch 2.15.0+cpu, sherpa_onnx 2.0.4, ORT 1.32.0, **NeMo not installed**, no `*.nemo` files; local i3-1115G4/7.8 GB is the driver machine only. Decision: VM = execution, local = repo/driver. Consequence preserved throughout: anything needing >842 MiB or NeMo (gated IndicConformer 523,192,320 B) could not run in the VM era; later Parakeet work ran locally. Open: disk headroom.

**Architecture gap (`docs/ARCHITECTURE_GAP.md`).** Question: why doesn't the offline Conformer stream zero-shot; what is fatal vs recoverable? Method: repo measurements + NeMo/icefall/sherpa reverse-engineering (15 agents). MEASURED/cited: Zipformer trains under its decode masks (simulated-vs-chunkwise Δ≤0.06 published) whereas every zero-shot trick on an offline Conformer is distribution shift; causal-norm substitutes cost +16–18% rel WER alone; conv right-reach = 15 layers × 17 = **255 frames**. Engine ranking by evidence: (1) context-window commit — short ≈ offline @RTF 0.09, long-form 19.1% @0.52 (W20/S4); (2) native streaming — Henil 20.3% smoke RTF 0.033; (3) **speculative cascade falsified**: draft 53.2%, verifier 49.4%, oracle-select only **47.2%** (2.2 pts headroom); (4) **E1 mixed-context surgery falsified**: deep-only attnR8 +9.7% rel, shallow +42% rel, every conv surgery 90–100% WER. Adopted next: VAD hybrid (12.36% @RTF 0.09 long10_hi vs ctxwin 19.1% @0.52, offline 9.98%). These falsifications enter the §6 ledger verbatim.

**Engine v1 (`docs/ENGINE_V1.md`).** Honest v1 API on sherpa backends (1 thread, 320 ms chunks, VM demo). MEASURED demos: Indic blackbox_window RTF 0.25; Zipformer-Transducer-B native RTF 0.038 (first commit 2.9 s fed); Zipformer2-CTC-A RTF 0.060 (first commit 1.6 s). Gate hardened after a garbage-word commit bug (`min_prefix_s=3`, `min_agree_words=3`). Decision: native/windowed modes are baselines only; **no claim** of frozen Indic/Whisper encode-once streaming.

**FROST_COMPLETE v1 (`docs/FROST_COMPLETE.md`).** Frozen-offline→streaming without training on the tiny VM. Hindi IndicConformer MEASURED: offline MUCS×20 49.44% RTF 0.093; naive-2s 84.27%, naive-4s 62.55%; sliding-6/2 55.06% RTF 0.163; ctxwin W12/S2 46.44% RTF 0.135; long10_hi ctxwin W20/S4 19.1% RTF 0.52 (offline 9.98%); **VAD pad0.4 long10_hi 12.36% RTF 0.092**; long_hi3 ctxwin 6.33% vs VAD 18.99%. Route rule adopted: ≲40 s/pause-free → ctxwin; long-with-pauses → VAD. English parismita-en: offline Monsoon×20 10.48% RTF 0.035 RSS 383 MB; EN VAD session 12.18%. Native baselines (not Frost): NeMo-480 17.85%, Zipformer-EN69 34.56%, small-CTC 35.69%. Gate cost **0.00 pts** (CandA/Henil identical with/without Frost gate). Falsified and preserved: stale repair, per-layer truncation, mel-pool ×2/×3, cascade oracle 47.2%, confidence gating AUC ≤0.61, Dolphin 82.4% @RTF 1.08. Open then: EN ctxwin port, pause-free force-cut, mic far-field cliff (WER 0.16→0.84+).

### 3.2 V2 spec and V3 innovations (design eras — hypotheses, not results)

**FROST_V2_SPEC (`docs/FROST_V2_SPEC.md`).** Decouples accuracy (decoder) from streaming (windowing) after v1 English failures (`mini ity TV`, `U eyes`…). Contract stated plainly: encode-once = offline exactly **No**; sub-second committed at offline accuracy **No** without training; bounded lag + decoder stack final ≥ offline greedy = target. Architecture adopted for Phases 0–6: Logit Bus, grid windows (W=12 s, S=1.28 s, cap W≤20 s), N0/N1/N2 norms, F0 newest-centre / F1 prob-mean (negative control only) / F2 word voting / F3 SAPF, prefix beam + LM + CTC-WS hotwords, frontier controller (right-guard + K=2 agreement). Gates H1–H7 pre-registered (entity recall, streaming tax ≤3% rel kill >8%, lag, Tier-S RTF/RSS, flat-state soak, 0 revisions, Hindi +3% rel). Every target is HYPOTHESIS with a kill gate — the template §10 inherits.

**FROST_V3_INNOVATIONS (`docs/FROST_V3_INNOVATIONS.md`).** "Nothing is a result." Correction: F1 naive posterior averaging demoted to negative control (spike jitter). Proposed in build order I5→I6→I3→I2→I7→I4→I1 (Self-Confusion Lexicon, Session Entity Memory, Suspect-and-Resolve, SAPF fusion, Edge Conditioning, Disagreement-Driven Compute, Counterfactual-Future Commit), each with numeric pass/kill gates. **None adopted**; P8 later blocked on the Phase-3 shell verdict (§3.4). These remain the design ancestor of Wave-9/11 novelty tracks — and mostly-unrun.

### 3.3 Phase-1 falsification (early wave) + tail recompute

**PHASE1_FALSIFICATION (`docs/PHASE1_FALSIFICATION.md`).** Question: can frozen encoders stream by caching + selective repair/change-aware recompute? Pre-registered kills: density >80% @ε=1%, stale rel-WER >50%, >40% repair for +10%, offline RTF ≥1. MEASURED: Indic black-box MUCS×20 offline 49.44% RTF 0.0929 (naive/sliding as §3.1); Whisper density probe — base deepest all-history frac>1% **96.8%**, >5% 42.3%, tiny 99.7% → **strict sparse repair dead**; stale-horizon assembly (Whisper-tiny): H100 13.56% (+3% rel vs offline 13.14%) but Indic replica H100 43.4% (**+20% rel, fails +10% gate @4 s**); norm ablation on the replica: per_feature 36.0%, none 100%, frozen-2s 41.9% (+16%), causal-running 42.7% (+18%); E1 truncation (base 34.44%): attnR8-deep 37.8% (+9.7%, best), shallow +42%, conv causal/truncation 90–100%. Decision: **frozen Indic streaming falsified on three grounds** (norm, density, truncation); bounded-horizon assembly survives only as a Whisper-tiny curiosity. All three grounds reappear as §6 ledger entries.

**PHASE3_TAIL_RECOMPUTE (`docs/PHASE3_TAIL_RECOMPUTE.md`).** Per-layer tail recompute vs assembly freezing (Whisper-tiny/base replica; H=None reproduces stock **bit-for-bit, maxdiff 0.0**). MEASURED tiny Monsoon×10: offline 13.14%; H0 69.92% collapse; H50/H100/H250 16.95%/17.37%/16.95% (+29–32%) — **fails the +10% gate at every H**; base assembly n=5 matches offline from H25 (7.61–8.70% vs offline 8.70%). Decision: **state consistency, not horizon length, is operative**; per-layer freezing rejected; any implementable engine must recompute a consistent window. This sentence is the intellectual root of the shipped state-cached design (§2.5).

### 3.4 Phases 0–6 (V2 execution) + attribution + swarm

- **P0 attribution (`docs/PHASE_0_REPORT.md`, `docs/ATTRIBUTION_REPORT.md`).** Model-vs-decoder-vs-wrapper ladder on `testing_video_english` (43.4 s) + Monsoon×10: A0 session 13.15% vs A1 offline greedy 11.74% → wrapper tax +1.41 pts in 2 clips; entities (`ity/U eyes…`) already wrong at A1. Rescuability by correct-path probability: LED 0.0003, UIs 0.0036, MediaTek ~0.0004 → **not rescuable**; Pentonic already acoustically correct (casing); Loomio 0.070 marginal. Verdict: **model error ≫ wrapper error**; hotword expectations lowered. Open: clip1 human reference (ref=null).
- **P1 English logit-frontend path (`docs/PHASE_1_REPORT.md` — distinct from §3.3 falsification).** Manifest-driven logit parity needed ≥99.5% token match (gate G1). MEASURED: smoke text exactly equals sherpa on long_en3; parity 0.9558 aggregate (exact 8/20 clips); sherpa greedy 10.48% vs ORT-direct 12.46% (**Δ+1.98 pts**). Verdict: G1 **FAIL strict**, pass via documented-difference clause; attributed to kaldi-native vs NeMo-torch frontend flipping ~4.4% near-tie tokens. **Conflict (unresolved in docs):** Wave-6 later exonerates the frontend at ~98% weighted match (§3.4 swarm) — both attributions are preserved in §3.10; relative decoder gains within one frontend remain valid either way.
- **P2 decoder stack B0b (`docs/PHASE_2_REPORT.md`).** Prefix beam + trigram LM (vocab 1569) + TECH_PACK hotwords + CTC-WS on whole-file logits. MEASURED dev/test: greedy 14.81/12.88%; beam α0 11.11/12.88% (gain did not replicate, n=5); beam+LM α0.3/0.7/1.0 dev 14.81%/25.93%/62.96% (LM **failed/disabled**, α>0 rejected); CTC-WS boost5: entities 3/6, FA 0 (narrow H1 pass); boost20 catastrophic (82.72%, FA 58). Quick-win Parakeet-110M logit VAD 9.63% measured **worse** than sherpa-text 7.93% (frontend-parity debt, see P1 conflict).
- **P3 streaming shell (`docs/PHASE_3_REPORT.md`).** Grid windows + F0/F1 fusion + frontier (`StreamSessionV2`). MEASURED Monsoon×20 F0/N0 11.33% RTF 0.287 (after fixing a ghost-in-fuser bug, 14.45%→11.33%); long10_en F0/N0 10.0% vs EN VAD 3.60% (=offline). Gates: H2 **FAIL** (+8.1% rel Monsoon, +144% rel long10 vs A1; kill >8%) → production stays EN VAD; v2 shell experimental only. H5 soak NOT RUN.
- **P4 model bench (`docs/PHASE_4_REPORT.md`).** Tier-S selection MEASURED on Monsoon×20: parismita-en 10.48% RTF 0.035; **Parakeet TDT-CTC-110M int8 offline 8.50% RTF 0.038 RSS 343 MB** (LED/UIs/DDR/Pentonic ✓); Frost EN-VAD+110M session 7.93% RTF 0.163 RSS 496 MB. Decision: switch Tier-S EN to Parakeet-110M (H4 RSS session FAIL strict >450 MB; fits the VM).
- **P5 Hindi port (`docs/PHASE_5_REPORT.md`).** Same shell on Hindi: MUCS×20 46.07% (short parity OK) but long10_hi 25.84% RTF 1.15 → H7 **FAIL long-form** (+159% rel vs offline). Hindi stays VAD-long / ctxwin-short.
- **P6 live UX (`docs/PHASE_6_REPORT.md`).** Smoke PASS: FINAL entities `mini LED/UIs/DDR/Pentonic` correct (v1 had `mini ity/U eyes/Lomio`); ITN view `65-inch`, `64-GB DDR` (committed unchanged). Open: segment-bound lag on VAD route; 30-min soak still queued.
- **P7 decision (`docs/V2_RESULTS.md`).** The era's epitaph, quoted because §3.5 overturns its premise by changing the model: *"sub-second committed text at offline accuracy was NOT reached, and will not be reached without training."* Ladder A0–A5 ends at Parakeet-110M 8.50/7.93%. Production: EN VAD+110M; HI VAD/ctxwin. P8 innovations blocked, none started.
- **Swarm consolidation (`docs/SWARM_RESULTS.md`).** Repo-backed headlines: Parakeet-0.6B-v2 offline Monsoon20 **6.80%**, Frost EN-VAD gated6/LA3 **6.23%** — the first sighting of the 0.6B-v2 model that §3.5 makes the engine. Fixes preserved: VAD drain pop-then-read bug (testing-video → 4.27%/3.66% post-fix), transport quanta (os.read ≤100 ms), force-cut grid (TV max_seg 8→20 s: 6.10→1.83%), unconditional 660 ms tail pad, thread scaling (t=2 long-clip outlier discarded), mic gain (per-feature norm cancels level). Explicitly **[agent report]-only, no backing file**: fp32 rejection, denoiser rejection, Q4 catalog, RMS-gated tail-pad, full threads×RTF curve — carried in §3.10/§6 as unverified, never quoted as measured. Open carried forward: H5 soak, kaldi-exact frontend, decoder drop-in, EN ctxwin port.

### 3.5 The Parakeet pivot: conv/subsampling cache → KV cache → combined streaming (Waves 7/8 lineage)

- **Conv+subsampling cache (`docs/CONVSUB_CACHE_REPORT.md`).** Question: slice pre-encode by `sub_start`, carry 4-frame depthwise-conv left cache/layer — exact streaming? MEASURED float64 subsampling: Q=1,2,4,8,16 all **543/543 exact** (max 6.1e-4); conv float64 single-shot/interior/final-end **0.0 on all 24 layers**, but non-final right-edge errors 0.06 (L22) to **54.87 (L0)** — the first quantitative sighting of the right-edge corruption that §5.1 makes the collapse mechanism. Full encoder: patched single-shot vs original **0.0 bit-exact**; chunked-without-KV final cos only 0.322 (Q8) / 0.547 (Q16) — needs KV. Protocol adopted: 8-frame mel cache, never zero-pad the tail at chunk0 (bias ~294).
- **Layer-0 KV spec (`docs/KV_CACHE_SPEC.md`).** Rel-pos KV surgery on L0 (sinusoidal table (1,9999,1024), rewired to `T_total`/present K/V): one-shot **0.0 bit-exact**; float32 chunked **0.0**; int8 chunked drift only from per-chunk DQL scales (**fixed-DQL int8 chunked = 0.0**). Decision input: attention surgery is exact; drift lives elsewhere.
- **All-24 KV (`docs/KV_CACHE_ALL_LAYERS_REPORT.md`).** Scaled surgery exact (one-shot/masked-window **0.0**; fixed-DQL causal chunked **0.0**, present K/V 0.0/layer). Negatives preserved: default-DQL drift 4.69% peak; **raw-audio chunked L32R16 does NOT match** (T64 max_abs 0.828 = 117% peak) from four named causes — (1) ConvModule k9 uncached, (2) pre-encode subsampling uncached (features Δ up to 22.3%), (3) R>0 lookahead keys absent at chunk time, (4) DQL. Chunked was also *slower* than whole at T_new=16 pre-graph-opts (0.517 vs 0.384 s).
- **Combined streaming (`docs/COMBINED_STREAMING_REPORT.md`).** Merged convsub+KV (77-in/74-out, single-shot **0.0 bit-exact**): PRIMARY FAILURE MEASURED — Q16L32 dynamic **46.28% clean / 48.43% other**; Q8 86.68/92.26%; static-DQL variants no better (48.38/51.07%) → **not DQL**. Hidden-lookahead bonus: LK4 11.57/11.37%, **LK8 5.00/5.77%**. Diagnosis adopted: dominant term = per-layer depthwise right-edge (last 4 frames vs zero pad; corrupted fraction 4/Q — Q16 25%, Q8 50%); attention pattern alone mild (block-mask one-shot 3.33/5.44%).
- **Combined sweep R2 (`docs/COMBINED_STREAMING_SWEEP_REPORT.md`).** Lookahead grid (M=hidden, U=visible): whole 2.54/2.31%; M8 5.00/5.77%, M24 3.86/6.75% (other *degrades* monotonically with hidden lookahead); U8 7.54/7.41%, U16 3.77/3.29%, **U24 2.63/2.97% @enc RTF 0.213/0.222** (≈whole at ~2.4× cost); Q8 configs dominated. Then-recommendation U16-default/U24-parity was **superseded in §3.6** when A=16 collapses on long clips were measured — an evolution, not an error (§3.10).
- **Static DQL (`docs/STATIC_DQL_REPORT.md`).** Fixing all 223 DQL scales: chunk-exactness **0.0 in 9/9** L0 comparisons; whole-file parity exact; but range risk MEASURED (one node ranges 41.11 on Monsoon vs 0.566 on TV → ~5.6 bits/clipping; mixed calibration degrades Monsoon6 6.38→7.45%). Decision: static-DQL is an exactness tool, **not required** for the runner fix and **not sufficient** for collapses (proven in §3.6). → §6.

### 3.6 Stateful validation → fix (L128/W128) → harden (detector+fallback): the shipped engine core

- **Validation (`docs/STATEFUL_VALIDATION_REPORT.md`).** Cross-dataset U24/U16 (then L32): TV U24 3.66% (enc RTF 0.361), Monsoon6 U24 6.38% = direct; Libri180 U24 3.80/4.06% with truncations (idx1008 72.1%); duration buckets <5 s 1.79% vs ≥15 s 10.21%. Causal-norm ablation on Libri60+30 U24: cumulative Welford **identical to whole Δ0.00/0.00 pp** → cumulative Welford adopted; fixed constants unsafe cross-domain (fixed_tv Monsoon6 39.36%). Paced latency: U24 window lag p50/p95 2.32/3.04 s, no backlog growth. Diagnosis: incremental==batch TDT 10/10 and whole-file recovers → **streaming-encoder blank-run failure, not a decoder bug**.
- **Fix (`docs/STATEFUL_FIX_REPORT.md`).** Controlled sweeps on the 5 known failures + probes. Root causes MEASURED: (1) **L32 too short** — idx1008 bit-identical L32↔L64 for chunks 0–2, diverges chunk 3, tokens stop chunk 4 (L32 72.1% → L64/128/unlimited 2.3%); (2) **A16 too short** — idx1533/1701/567/1029 fail at *every* L; **A20 recovers all** (91.7→0.0, 66.7→0.0, 33.3→0.0, 45.8→16.7%); (3) static-DQL rescues 2/5, worsens one — not the fix; tail-pad rejected (no change). KV slice W: transcript-identical, TV chunk 423→278 ms. **L64 trap:** fixes the five, creates a *new* collapse idx258 (L64 65.22% vs L32 0.0%, L128 0.0%) — intermediate windows are not monotone-safe. Residuals: row1455 collapses even at L128/A24; A28 rescues it but re-breaks idx1008; blank-reset guard rescues some, hurts idx1029 (45.8→70.8%) → **not adopted**. Adopted fix: **L=128 chunk_full + KV slice W=128 + A=24 (U24)**, runner-only. Before/after MEASURED: Libri180 U24 3.80/4.06% → **2.46/3.31%**, 0 truncations on-set; TV/Monsoon6 unchanged.
- **Harden (`docs/STATEFUL_HARDEN_REPORT.md`).** Out-of-set ≥9 s pool (40 clips): collapse rate **1/40 = 2.5%** (Wilson 0.4–12.9%); with prior-known 2/47 = 4.3%. Detector **Z_K2** (speech-active raw-mel max >−12 dB + 2 consecutive zero-token chunks + ≥3 cumulative tokens): **TPR 2/2, FP 0/93 good speech, 0/6 nonspeech**, flags +2.56 s after onset. Blank-confidence alone **rejected** (15/93 FP; 16/93 good clips end in p≈1.0 blank tails). Whole-file fallback adopted (long40 4.09/2.13% → 2.81/0.80%; alt re-stream configs inconsistent per-clip → rejected). This is the detector still shipped (§2.5), with the tail-cancel refinement added later.

*Waves 7/8 in the topic naming of later docs are the combined-streaming/stateful lineage above (`docs/CONTEXT_WINDOW.md`, `docs/CONVSUB_CACHE_REPORT.md`, `docs/KV_CACHE_*.md`, `docs/COMBINED_STREAMING*.md`, `docs/STATEFUL_*.md`); Wave-9 begins the five-track program of §3.7.*

---

### 3.7 Graph optimization, inference engineering, latency sweep (the speed stack)

All timing on the contended 2-core i3: absolute RTF/ms drift ±15–40% across windows; **paired/interleaved deltas and bit-exactness are the reliable claims** (B-summary global caveat, applies to all of §3.7–3.8).

- **Graph optimizations (`docs/GRAPH_OPTIMIZATION_REPORT.md`, `docs/GRAPH_OPT_INTEGRATION_REPORT.md`).** MEASURED (SHA-256 parity, 74 outputs × 15 geometries): `linpos_cache` −27…−56 ms steady-chunk; `dw_exact` −61…−82 ms; `nomask` ~0…−6 ms; combined **−29…−35%** (integrated A/B 346.2→224.2 ms, 1.54× that window; e2e Libri90 enc RTF 0.2176→0.1563, long-27 0.2551→0.1678, **90/90 + 27/27 transcripts identical**). Adopted as defaults (§2.6; later +`linpos_pt`/`pre_nomask` in Wave-9/10, nodes 5579→5384→5007). *Rejected:* depthwise fp32 Conv (not exact, cos 0.9879); in-graph bounded-KV output (bit-exact, −23.8% bytes but **+10…+14 ms slower** → §6). Integration measured RSS 1.98–2.01 GB after load, 2.35–2.36 GB after cache fill, transient ~2.55 GB; startup 6.5–8.0 s quiet.
- **Inference engineering (`docs/INFERENCE_ENG_REPORT.md`).** SessionOptions matrix: fastest config is the existing baseline (EP CPU, intra=2, inter=1, sequential, arena+mem_pattern ON); **every variant bit-identical, no reliable speedup**; arena-off +37–40%, `ORT_DISABLE_ALL` ~+70% slower; threads=1 ≈0.67–0.74×, threads=4 unreliable. IOBinding: −7–8% in *one* quiet window, slower in two noisy — **unconfirmed** (later rounds mixed; parity always exact). HIGH priority helps only under contention. Profile (pre-opt): depthwise conv 103.5 ms/run (21%), FFN DQMM 21.9%, Python/KV overhead ~3.4 ms/chunk (~1%). Q-feasibility pre-opt: Q12 safe, Q8 feasible on a clean box, Q4 ~13 ms headroom — **not reliably feasible** (compute only; Wave-9 post-opt fit revises Q4 compute to ~138 ms vs 320 ms cadence, accuracy at Q4 never evaluated — §3.10-era conflict carried in §3.8 register). OpenVINO/DirectML full-graph **never tested** (disk; tiny-op probes non-exact: DirectML 2.2e-4, OpenVINO CPU 9.9e-5/GPU 0.277).
- **Latency sweep (`docs/LATENCY_SWEEP_REPORT.md`).** Q16A20: Libri90 2.89/3.95 (+0.26/+0.82 pp) but **0 new collapses, rescues 1790**, lag p50/p95 1.99/2.73 s — only non-regressing robustness candidate (later superseded as *default* by halo A20 evidence, §3.8). Q16A22: closest WER but **new collapse 1533** → reject. Q12A24: +0.66 pp other (CI excludes 0), 1790 insertion-loop 28.1% → reject. Q8A24: 3 new collapses, enc +111–133% → reject. Q8A20: 6.22/4.94% → reject. Decision: **U24 kept**; smaller-Q paths closed as defaults (§6 C-14).

### 3.8 Waves 9–12 + 14, display/formatting/structure, rankings

**Wave-9 (five tracks + synthesis, `docs/WAVE9_SYNTHESIS.md` … `WAVE9_TRAINED_REPORT.md`).** No engine code changed; subset anchors Libri180 2.46/3.31, TV 3.66, Monsoon6 6.38. *Benchmark:* honest subset table (sherpa-direct Libri60+30 2.45/2.80) + external context (Unified 1.78/3.54 @1.12 s; Nemotron 2.32/4.84 @1.12 s; offline v2 1.69/3.19); gaps then: no full-set, detector on 2 positives. *Accuracy:* 11 decoder tweaks — **none improves**; KV-slice/quant not causal (fake-int8 KV 7/7 identical); only clear gain = stop-time refinement (Libri60+30 2.803→2.460%, TV 3.66→1.22) at +38% enc time always-on; confidence-picking no better than always (42 vs 43 edits). *Engine round-2:* `linpos_pt` + `pre_nomask` recommended (74/74×3 SHA-identical; pre-encode sub-model 549→136 nodes, 50.05→33.10 ms); quiet E=40 fit **172.3 ms** (50.4+3.14E vs unoptimized 35.9+6.91E); explicit-DQL FFN **0.5× slower** → reject. *Wavefront:* reuse r=4/r=8 **negative** — +0.17/+1.31 pp clean and **3 new long-27 collapses** (r8 also collapses Libri90 `1247`) → reject (§6 C-03/C-04). *Speculative:* **no lossless early-commit exists** — immutable gating +4.38 pp, consensus +2.2…+11.0 pp, TDT confidence AUC 0.48–0.55 → reject as commit mechanism (display-only survives, §2.9). *Novel:* Z1 probe-verified (TP 2/2, FP 0/91+0/8); halo MSE 0.64–0.73× zero-pad, VAR extrapolation falsified; halo-pyramid later catastrophic. *Trained comparators:* Kroko dim cascade 89.7% recall/68% chunk-exact; p110 tail-draft first dim 1.337 s; zipformer-20m garbage (22.96/29.82%) reject; **no plug-in weights exist for Parakeet-TDT-v2; local adapter training infeasible** (no GPU/RAM/disk) — the factual basis of §1.2 constraint 1. *SOTA survey:* frozen-v2 naive streaming cliff **7.99 @2.08 s → 22.83 @1.12 s → 69.55 @0.56 s** vs Frost surgery — the cleanest single evidence that graph surgery, not chunking, is the contribution.

**Wave-10 (`docs/WAVE10_*.md`).** *Integration:* shipped Wave-9 P0 (`DEFAULT_GRAPH_OPTS` 5-tuple, IOBinding double-buffered, HIGH priority server, Z1, `final_pass` off/auto/always async, provisional selectors); 150 tests; SHA parity 490/490; IOBinding speed rounds −3.2%/−1.5%/+23.2% (noise — parity exact, speed unproven here). *Halo:* mean-halo = robustness win (all configs **0/27 collapses**; long raw 6.94→2.26–2.52%) but other-set **+0.49 pp** consistently; best Pareto then A20+halo. **Halo-pyramid REJECTED** (`m_cone0` 53.3/57.7%, 25/27 collapses; exact cone needs E≥112). **2-block wavefront rejected** (`m_e8_lfull` new collapse 567; math correction R1=8+R2=24 ⇒ A=32 not 24). *Selective:* burst ramp first-token 4.04→2.77 s but **2 new collapses** (1008/1533) → do not ship; A32 steady rescues 1455, other −0.17 pp, +0.64 s lag (burst-mode only); chunk router honest negative (CV AUC 0.612, real gated run creates collapse 354). *FFN diet:* **complete negative** — speeds real (ffn_both_all −29% ms) but no variant preserves U24 (mildest +0.17/+0.33 pp at 75/90 exact; freezes catastrophic to 48.64/50.74%) → §6 C-01/C-25. *DQL envelope:* no as principled fix (held-out Libri90 all 10 schemes +1…+3 edits; salvage only `env_c150_m25` as long-clip guard concept). Warm-restart TV 1.22% but Monsoon 7.45% (“No expedient”). *Realtime EOU:* Parakeet-Realtime-EOU-120M int8 — committed **NO** (Libri60+30 3.86/9.39%, TV 20.73%, worse than U24 everywhere); dim-candidate YES (wall ~0.20/0.27–0.29 s); EOU endpointing YES with guard (trailing 90/90 Libri90; premature 3/116). Co-load with U24 **never measured** (RAM) — §10 rank 9 context.

**Wave-11 (`docs/WAVE11_*.md`).** *Collapse:* decisive root-cause study (§5.2 — 56 counterfactuals + predictor injection proof). Fix validation: `halo_tailgate_all_mean` long-47 **0/47**, Libri90 2.72/3.62, TV 2.44; `mask_tail4_L18_23` 0/47, Libri90 3.07/3.95 (one outlier drives gap). Neither WER-neutral → halo opt-in at the time (Wave-14 quarantine-only use is the shipped compromise). *Tiny:* learned PCA-VAR halo (3.96M params) MSE 0.550 vs mean 0.690 (−20%), 24/24 layers, but other-set **+0.49 pp persists in every learned config**; **best overall = training-free tail-gated mean halo A20: Libri 2.28/3.46 (overall 2.69 vs U24 2.80), 61/90 exact, 0/27 collapses, Monsoon6 word-identical** — note tailgate benefit is A20-specific (A24 tailgate 2.72/3.62 in Collapse track; do not conflate). Future-predictor module falsified (TV 1.019× worse); frame-map module negative (ridge 1.19–1.40× worse than identity). *Attention:* diffuse/global, **no sink** (oldest key 0.35%); future mass 30.8%, 162/192 heads R98≥25; head masks: dense ORT gain **0 ms** (ideal sparse bound 0.8% of chunk) → no wavefront; left-window the only free sparsity. *KV/memory:* steady RSS **2.475 GB** breakdown (§2.8); zero-accuracy stack (direct-path cache 8.14→2.99–3.33 s startup, IOBinding 1×1, LRU1, trimmed buffer) → **~1.70 GB / ~3 s, validated, not integrated** (→ H19). **W96 accuracy-preserving** (Libri WER identical, 0 word edits, 87/90 exact strings — 3 punctuation-only diffs; cf. Wave-12 “90/90” summary — detail wins, §3.10 register). **fp16-KV rejected** (other +0.16 pp, 26.7–39.2 ms codec cost, 86-token loop); Python KV codecs 79–131 ms/chunk dead. *Quant:* geometry dominates not DQL (static rel-L2 0.404 vs dynamic 0.392); SmoothQuant +4/+3 edits reject; `resid:all` 2.2× slower, identical hyps → **keep dynamic DQL** (§5.8). *ExtComp:* Moonshine-Streaming **REJECT** (Tiny 6.22/16.15%, TV RTF 1.145 O(T²)); EOU+VAD turn machine replay-validated (0 missed with +0.8 s backstop, p50 0.485 s; TEN vs Silero legal/perf open); p110 router AUC 0.898 Libri90-only (τ=0.05 → always-refine WER at 29% refine — **not shipped-validated**); ROVER/medoid **fails** (best pool 2.632% vs always 2.460%). *Literature (58 sources, no runs):* R1–R13 proposals — all hypotheses except where later tracks tested them (R1→Tiny, R7→Wave-12/15, R8→ExtComp).

**Wave-12 (`docs/WAVE12_RESEARCH_REPORT.md`, 27-agent working report).** Reality-check section supersedes its early claims: naive rewind+halo succeeds utterance-norm (long47 5.41→2.73% frost) but **fails running-norm** (sample282 2.94% vs 2.416% effective, **2 new collapses** 1630/2702) → needs causal trigger + fallback backup (Wave-14 is the fixed version, §5.3). Q32/A24 running-norm **+0.56 pp** reject-as-default. `weight_hard` other +0.59 pp reject; `cum_prior` clean +0.47 pp reject. IAR production: eff 2.450% vs 2.416% (+0.034 pp, fb 31→9, pure 10.105→3.092%) — research only. Pre-encode cache −8.6% enc but **new collapse 319** → rejected (conditional R-03). Integrated then: rel-pos trim (−1.7…−3.3%), aligned U20H/U22H Welford schedules (−0.32/−0.16 s first-chunk delay, 0 WER change), `final_pass="smart"`, `finance_acronym_view` (−0.032 pp legacy, 0 Libri fires). Earnings router numbers here are **legacy-scale** (digit 7.525%, digit|fast 7.440% vs always 7.579% legacy) — OASR-rescored in §8.1, do not mix.

**Wave-14 rescue (`docs/WAVE14_RESCUE_REPORT.md`).** Integrated `rescue="off|rewind|auto"` (§2.5/§5.3) fixing Wave-12's failures via causal Z1-confirm trigger, snapshot ring (5×~25 MB), escalation, and hard post-rescue validation. MEASURED: sample282 **31/31, fb 31→0, 0 false, 251/251 identical** (Δ vs fallback +0.084 pp, CI [−0.034,+0.238], p=0.69); T1-A same 31/31, **696 distinct non-fallback bit-identical across both**; chunked-100 ms ≡ one-shot. Full-Libri **not re-run** (projection §4.1). Earnings full run: 44/20, effective +0.117 pp worse (§5.3) → domain-conditional default (§9). Tests 162 passed at integration.

**Display/formatting/structure tracks.** *Provisional* (`docs/PROVISIONAL_DISPLAY_REPORT.md`): committed/grid **100% identical** 6/6; first visual M8 2.225 s / U8 2.174 s vs 3.367 s committed-only; cost M8 total RTF 0.348 (extra +0.139); dim churns by design (exact-match commits only 27.1% M8 / 13.6% U8); **ordering flip preserved**: 6-clip M8 10.58% (empty on 2.1 s clip) vs U8 3.65% here, opposite in the 90-utt sweep → **default M8 on stability**, U8 opt-in; A0 51.82% reject, M4 16.06% reject. *Formatting* (`docs/FORMATTING_VIEW_REPORT.md`): native Parakeet punctuation already strong (42/42 TV+mic terminal); **neural punctuation rejected** (rewrites 28/158 TV words, capitalizes `Inch/Watt`); derived Python view sub-ms (p50 425 µs), typography-only WER-invariant 90/90, full-ITN raises shadow WER → **score WER on raw only**. *Structural* (`docs/STRUCTURAL_LAYOUT_REPORT.md`): real data has **0 true enumerations/headings** in 268 sentences (35.1% ≤8 words — naive heuristics over-format); paragraph threshold 0.8 s; prototype 157/157 valid, 0 stable rewrites; long-session O(n²) recompute (2.26 s/3200 words) must cache finalized sentences in production.

**Rankings (`docs/MODEL_RANKING.md`, `docs/RANKING_AFTER_FULL_LIBRI.md`, `docs/GLOBAL_RANKING_EXTERNAL_ASSESSMENT.md`).** VM-era ranking (1-core/842 MiB, `frost.wer`) is a **different track — never compare to i3/U24 numbers**: Henil best pure-Hindi streaming there; Dolphin 82.4% @RTF 1.08 dead; Nemotron-3.5 RTF 26–32 on that VM. Post-full-Libri honest position (primary-checked): Frost effective 1.866/3.596 (#2 by two-split average among checked strict open streaming systems, 0.07 pp behind Parakeet-Unified-en-0.6B @1.12 s; ahead of Moonshine-Medium, Confucius, Nemotron streaming points); **official OASR rank: none** (2 of 7 columns); latency Pareto **not #1** (1.92 s lookahead vs 0.08–1.12 s peers). Strongest honest claim: best accuracy-per-CPU among verified peers (RTF 0.146, 2 threads, zero retraining). Pre-full-set external opinions (“not top-10”, “unranked”) are recorded as superseded on LibriSpeech, still standing on OASR/multi-domain. Peer numbers vary by source/config (Confucius 2.13/4.88 vs 1.91/4.12) — never mix (§3.10 register below).

Waves 9–14 conflict register (addendum to §3.10): timing windows (quote set+window, paired deltas only); IOBinding speed unproven at integration (−9.7% clean round vs mixed rounds; parity exact always); Q4 compute-feasible post-opt but accuracy never evaluated; M8/U8 ordering flips by set; halo variants not interchangeable (cite A + gating: all-chunk A24 vs tailgate A24 vs tailgate A20 vs Earnings presets); static-DQL/1455 calibration roulette (clip150 leaves collapsed, `mse_tvlib` rescues — chaotic single-clip flip, not a fix); W96 87/90-exact-strings (detail) vs “90/90” summary; Wave-12 rewind utterance-success → running-failure → Wave-14 conditional success (all three true, normalizer/domain-conditional); Earnings legacy (8.061%) ≠ OASR (7.645%) — Wave-12 router gains are legacy-scale; `smart` JSON `fallback_elapsed_s` mislabels final-pass time (report's 32.5 s correct); Wave-11 Attn subset WERs (2.61/4.33 screen) ≠ Libri90 (2.63/3.13); MODEL_RANKING VM numbers ≠ i3 numbers.

---



### 3.9 Wave-13 research program (R1: docs 01–03; R2–R6: docs 04–13)

Wave-13 was a read-only synthesis + stored-checkpoint arithmetic program (no new engine runs except where noted), executed after the external audit. Per-doc: question → headline MEASURED/DERIVED numbers → decision. Sprint *execution* results are in §8; this subsection records the research findings that rank the roadmap.

- **01_error_anatomy** (*where do U24 errors live?*). Pure streaming 3,344 edits/105,841 words = 3.159% (S 67.3% / D 23.6% / I 9.1%). Exclusive families: function words 543 edits (0.513 pp), collapse tails 478 (0.452 pp), name variants 441, compound boundaries 407 (0.385 pp). Paired streaming-vs-whole tax +206 edits (+0.283 pp on 72,887 words; top-1% utts hold 35% of net tax, 83.5% neutral); onset-concentrated (first-3-words 28.6% of tax; **no 1.28 s phase effect**). Hyp-only glue rules harmful (−30); symmetric compound rules +186/+235 edits *as scorer-matching* (Whisper 3.159→2.984) — scorer effects, not accuracy. **Only 14–20/206 tax edits are text-touchable** → text rules cannot fix ≥90% of the streaming tax. Earnings22: +121 non-fallback tax edits *all* in ≥15 s chunks. Decision: ceilings are collapse/onset/function/name — motivates §10 ranks 3–6, not more text rules.
- **02_component_layer_math_model** (*exact surgery, approximate schedule?*). Errata-confirmed parameters (§2.4/§5.1: block 605.28M, chunk 24.12 GMAC; FFN 16.11 GMAC = 66.8%, rel-pos 0.20 GMAC = 0.83%). Cone math A=96 exact; T(E)=50.43+3.143E; latency lag range [1.92, 3.12] s (mean 2.52); KV 25.17 MB (1.0% RSS), conv 0.39 MB, rel-pos cache 240 MB; 90.5% of KV output discarded per chunk. New DERIVED: RunningNormalizer block alignment delays Q=8/12/20/24 geometries by mean (128−gcd(8Q,128))×5 ms, up to 0.96 s (→ aligned schedules, R-06). Decision: U24 works by attenuation not exactness; halo is LS-optimal fill, not WER-optimal.
- **03_connections_meta_analysis** (C-01…C-24, the cross-wave synergy map). Load-bearing connections: **C-01** hazard peaks chunks 5–8 (0.51%/chunk vs 0.12%/0.06%); **C-02** Earnings22 “collapses” are mostly pauses (58/64 ≥85% retention) → pause-aware Z1 could cut fallbacks ≥60%; **C-03** final pass changes geometry *and* normalizer (norm arm clean −0.44/other +0.38) → normalizer-aware refinement could remove part of the 133 hurts (+182 edits); **C-05** anchored maps work (IAR −20.7% MSE) where unanchored fail (1.19–1.40×); **C-06** onset signature one chunk pre-zero (norm ratio 1.77/1.49) → 1.28 s earlier composite detector; **C-09** W96+A32 untested (−25% KV); **C-10** pre-encode cache −8.6% enc but new collapse 319 via 6 DQL scales; **C-11** recurring canaries (319/1008/1533/567/354/2702) → standing 12-clip gate <1 min; **C-13** routers exist (p110 AUC 0.898) → hold −0.195 pp at 10–20% less audio; **C-14** digit gate is domain-dependent (Earnings gain vs Libri +4 harmful); **C-16** normalizer second knife-edge (per-frame Welford catastrophe lineage; silence 1.96→3.10/4.05%); **C-23** cross-turn Welford carry is zero-compute (prod `reset()` recreates the silence weakness). Full C-01…C-24 table is in `03`; §10 ranks derive from EV/ES/CC/NV scores over these connections.
- **04_negative_results_ledger** — consolidated in §6 above (25 closed / 14 conditional / 13 open at writing; sprint since closed beam + BO-CMVN + rare-word/dedup).
- **05_500ms_latency_frontier** — §5.5 above (committed frontier 1.6–1.9 s; 500 ms display-only or trained; Q4/A4–A6 never run).
- **06_streaming_without_training_literature** (38 verified refs). Five routes mapped; Frost's niche = *weight-frozen surgery* (no verified prior paper for full-context Parakeet-TDT-class conversion; community prior art is window-re-encode or local-attention hacks at ~4 s / ±256-frame). DEVL-style draft+verify can make finals greedy-exact (95–100% byte-identical) — a wrapper route Frost does not need. Novelty claims that survive (N1/N3/N5/N9): first documented weight-frozen state-cached conversion with exactness ledger; tail-key lock-on mechanism; scoped rewind rescue (31/31 Libri, Earnings-conditional); mechanism not Parakeet-specific. Explicitly **not** claimed: “first training-free streaming.”
- **07_tdt_emission_beam** — §5.7 above (D1–D9; corrected-beam test assigned to H15 → killed §8.4).
- **08_exact_compute_runtime_hardware** — §2.7/§2.8/§5.8 above (fit T(E); RSS 2.475 GB ledger; build peak 3.5–3.8 GB; exact wins remaining = memory/startup only; VM HYPOTHESIS: 4 true cores 1.25–1.38× → enc 0.091–0.108; **ORT 1.25–1.27 ~1.75× slower INT8 — pin ORT 1.22.0/1.24.4**, pyproject currently unpinned). Body MAC formula still carries pre-errata coefficients — superseded by its line-3 errata (§2.4 rule).
- **09_int8_frontier_feature_alignment** — §5.6/§5.8 above (int8 saturated; normalizer asymmetry; IAR numbers; fp16-KV loop).
- **10_collapse_dynamics** — §5.2/§5.3 above (hazard, onset signature, rescue pause-trap anatomy; ideal detector = composite onset p_blank+norm-dip+token-ratio at chunks ≥4, precision ≥95/recall ≥85 target).
- **11_decoder_side_accuracy** — final-pass/postprocess headroom map: Libri `smart` −0.195 pp (gates stricter than ≥6 s are cost-only); Earnings digit-family gates (→§8.1 sprint); beam/ROVER/confidence/canonicalization all negative (§6); OASR-vs-legacy scorer contract (−0.416 pp is scorer, not accuracy). Roadmap #1 (E22 gate OASR+LOPO) executed §8.1 ✓; #8/#9 (acronym/boundary audits) ✓ §8.2; #5 (beam) killed §8.4; #2/#3/#4/#6/#7/#10 (dual-domain gate, native router, normalizer-aware pass, entity bias, LM fusion, segment-wise) → §10.
- **12_sota_landscape_honest_ranking** (live re-verified 2026-12-21; OASR v1.20.0, vendored normalizer SHA-identical to upstream `fc2f8dd5a42b`). Frost modes never collapsed into one number: Libri legacy pure 3.159 / strict+fb 2.730 / rescue-PROJECTION 2.734 / smart-hybrid 2.535; Earnings OASR eff 7.645 (64 fb) / rescue 7.762 (20 fb) / offline 7.281. Position: behind Parakeet-Unified @1.12 s by 0.09/0.06 pp (clean/other), ahead of Nemotron-Streaming @1.12 s and Moonshine-Medium. **Cannot claim OASR rank/average or AA-WER** (1/7 public columns, no submission, AA normalizer unpublished). Rules R1–R10 in `12` govern any Frost-vs-field table.
- **13_novel_mechanisms_lab** (H01–H19, stored-checkpoint arithmetic, EV/ES/CC/NV scored). Headlines: H01+H02 most publishable (onset-gated halo; head quarantine); H04/H05 attack the Earnings +0.117 pp regression (44 accepted differ from offline by 153 edits); H15 cleanest decoder test (→ killed); H10 −6–8.6% enc if canary 319 fixed; H19 memory stack 2.475→~1.70 GB. Two-clock display truth: M8 first visual 2.173 s vs 3.560 s committed, yet 118/514 provisional tokens (22.96%) are edited at commit. Base-model note: Parakeet-v3 is *worse* on English in cited OASR (6.34 vs 6.05 avg; E22 11.42 vs 11.15) and Unified/Nemotron-Streaming are track changes (§1.2), not upgrades. Full H01–H19 table → §10 ranks 1–10.

The two external reports that provoked Wave-13 are audited in §7; the sprint that executed Wave-13's top ranks is §8.

---

### 3.10 Conflict register (eras 0–8) — preserved, not resolved by fiat

1. **Frontend-tax attribution flips.** `docs/PHASE_1_REPORT.md` attributes +1.98 pts (95.58% token match) to kaldi-vs-torch frontend; `docs/SWARM_RESULTS.md` Wave-6 later reports ~98% match and "frontend exonerated" (integration dropped). Both cannot be final; within-frontend relative comparisons remain valid either way. Status: **unresolved in docs; do not cite either number as the frontend tax without the other.**
2. **Pre-fix empty count:** `README.md` says 48 empty outputs; `results/libri_full_bench.json` shows 9+40=**49** empty hyps, 45 fallbacks. Immaterial (provenance run), recorded for exactness.
3. **`smart` JSON fallback-timing field** (`fallback_elapsed_s` 1166.93/972.92/2139.85 s) conflicts with docs' "same 31 utts, unchanged" (32.5 s in fixed run) and the 2,102.79 s final-pass total — treat that field as mislabelled/contended; WER/count fields agree everywhere (§4.1 warning stands).
4. **Earnings22 legacy pure-streaming:** 8.879% (`README.md` table, `docs/CHECKPOINT_STATE.md`) vs 8.885% (`README.md` prose). Effective values agree; use 8.879%.
5. **CandA 46.4% vs 56.55%:** 46.4% cites a prior matra-stripping normalizer; same-normalizer value is **56.55% direct = through-Frost (gate cost 0.00)**. Always use 56.55% for gate-cost claims.
6. **U16-default → U24-default** is a superseded decision (§3.5→§3.6), not an inconsistency to "fix" retroactively.
7. **Static-DQL transfer** is config-dependent (whole-file Monsoon6-identical vs streaming 7.45%) — §6 entry carries both.
8. **Trailing-window comment (8 s) vs shipped cap (12.0 s)** mismatch carried open since the swarm (`docs/SWARM_RESULTS.md`).
9. **Test-count expectation** in `docs/CHECKPOINT_STATE.md` (≥151) is stale vs shipped 162 passed.
10. **Assembly vs per-layer freezing** numbers (Whisper-tiny H100 +3% vs per-layer H100 +32% vs Indic assembly +20%) are different mechanisms/models — not comparable (§3.3).

Agent-report-only claims flagged in `docs/SWARM_RESULTS.md` (fp32 rejection, denoiser rejection, Q4 catalog, RMS-gated tail-pad, full thread curve, post-fix transport ms table) have **no backing result file** and are treated throughout this compendium as HYPOTHESIS/unverified (§6), never as MEASURED.

---

## 4. Benchmark master tables

Rules for this section: every number names its scorer (§0.2), its text (pure vs effective, §0.2), its normalizer (running vs utterance), and its hardware. Timing under host contention is flagged, never silently ranked. "Legacy proxy" = Whisper-normalizer pooled WER unless labelled OASR-official.

### 4.1 LibriSpeech full set (test-clean + test-other, 5,559 utts, 10.745 h = 38,682 s)

Harness `experiments/full_libri_bench.py`, true chunked streaming (`feed_audio`, unpaced), U24, running block-Welford normalizer, collapse fallback active, 2 threads, i3-1115G4 (MEASURED; `results/libri_full_bench_fixed.json`, `results/libri_full_bench_smart.json`, `docs/LIBRI_FULL_BENCH_REPORT.md`, `docs/LIBRI_FULL_BENCH_SMART_REPORT.md`, `docs/CHECKPOINT_STATE.md`).

| Run | Text | Whisper WER clean / other / combined | Whisper CER combined | frost.wer combined | Fallback utts | Empty hyp |
|---|---|---|---|---|---|---|
| Baseline `final_pass=off`, `rescue=off` (committed `c6c3419`) | effective | **1.866 / 3.596 / 2.730%** (2,889 edits / 105,841 words) | 0.996% | 3.091% | 31 (19+12) | 0 |
| same | pure `stream_text` | 2.436 / 3.885 / **3.159%** (3,344 edits) | 1.447% | 3.519% | — | 0 |
| `final_pass="smart"` (digit OR ≥6 s; 2,470 utts refined, 44.4% utts / 69.0% audio) | effective | **1.726 / 3.346 / 2.535%** (2,683 edits) | 0.902% | 2.784% | 31 (same set/text) | 0 |
| same | pure `stream_text` | identical to baseline pure on all 5,559 utts (0 diffs) | — | — | — | 0 |
| Wave-14 rescue projection (DERIVED exact key replacement, full run pending) | effective≡streaming | clean 1.874% (993/53,000), other 3.598% (1,901/52,841), **combined 2.734%** (2,894/105,841) | — | — | **0 projected** | 0 |
| Wave-14 rescue + `smart` projection | effective | ≈2.535–2.536% combined (DERIVED) | — | — | 0 projected | — |

Smart-refinement anatomy (MEASURED): 274 utts helped (−388 edits), 133 hurt (+182), 2,063 neutral → net −206 edits (−0.195 pp combined). The digit arm alone fires on only 30 non-fallback LibriSpeech utts (−4 edits; digit-only projection 2.7296%→2.7258%, §8.1) — duration ≥6 s does the Libri work; digits matter on Earnings22 (§4.2).

**Timing (MEASURED, with contention caveat).** Baseline quiet run: **e2e RTF 0.1460** (6.85× RT), enc 0.1339, dec 0.0035; 32,995 chunks, mean 157.0 / p50 161.3 / p95 229.2 ms; wall 94.1 min feed. `smart` full run wall was host-contended (total RTF 0.2445, streaming-only 0.1902, enc 0.1735, final-pass 35.0 min) and is **not** comparable to 0.1460; clean slices give enc RTF 0.127–0.135, streaming-only 0.138–0.146; paired 120-utt alternating check: smart/off total = 0.2256/0.1775 = **1.27×**; refinement cost 0.079 RTF of refined audio (0.054 over all audio) ≈ +0.04–0.05 average RTF (≈0.19–0.20 total). Quote `smart` speed only with the paired/clean-slice figures, never the contended 0.2445.

**Pre-fix provenance (do not use as baseline).** `results/libri_full_bench.json`: 2.915 / 6.925 / 4.917% with 48 empty outputs — per-frame normalizer bug, fixed by block-causal aligned Welford + zero-output guard (`c6c3419`).

**Rescue validation anchors (MEASURED, `docs/WAVE14_RESCUE_REPORT.md`).** sample282 (31 collapse + 251 non-fallback, running norm): 31/31 rescued (30 one-stage, 1 two-stage `1630`), 0 fallbacks, 0 changes on 251 non-fallback; collapse-key edits pure 478 → rescue 28 (fallback 23). T1-A (500-utt fixed-hash subset incl. the 31 + 469 non-fallback): 31/31, 0 fallbacks, 0 changes on 469. Across both: **696 distinct non-fallback utts bit-identical, 0 false triggers**. Paired stats vs fallback-effective: sample282 Δ+0.084 pp (95% CI [−0.034,+0.238], p=0.69); T1-A Δ+0.049 pp (CI [−0.020,+0.136], p=0.69); vs pure Δ−7.604 pp (p=9.3e-10). Rescue cost: replay ≈13.6 s extra encoder time over the 31 utts' 463 s audio (~2.9% on those utts, ≈0.0004 enc RTF corpus-wide). **Full-Libri rescue run has not been executed** — the 2.7343% figure is a DERIVED projection (exact replacement of the same 31 keys), gated in §10.

### 4.2 Earnings22-Cleaned-AA-chunked (341 chunks, 6 parents, 15,396 ref words, 6,900.94 s chunk audio)

Harnesses `experiments/earnings22_aa_bench.py` + `experiments/score_earnings22_official.py`; official table `results/earnings22_aa_rescue_official.json`; legacy/native runs `results/earnings22_aa_bench{,_offline,_u20h,_u22h}.json`, `results/earnings22_aa_rescue_v1.json` (MEASURED; `docs/EARNINGS22_AA_REPORT.md`, `docs/CHECKPOINT_STATE.md` 2026-12-21).

| Run (U24 unless noted) | OASR pooled / dw % (official components) | OASR edits | Legacy Whisper pooled % | Fallback chunks | e2e RTF |
|---|---|---|---|---|---|
| **Baseline `rescue=off` (effective) — best effective** | **7.645 / 7.663** | 1177 (ins 159 / del 323 / sub 695) | 8.061 | 64 | 0.1556 |
| Baseline pure streaming (`stream_text`) | 8.496 / 8.519 | 1308 | 8.879 | — | — |
| Wave-14 rescue `auto` (effective) | 7.762 / 7.792 | 1195 | 8.164 | **20** (44 accepted: 41×1-stage + 3×2-stage; 0 false triggers) | 0.1726* |
| Same-model offline per-chunk (whole-file, utterance norm) | 7.281 / 7.294 | 1121 | 7.573 | 0 | 0.0692 |
| `U20H` old (tail-gated halo A=20, effective) | 7.924 / 7.947 | 1220 | 8.258 (weighted) | 65 | 0.1508 |
| `U22H` old (A=22, effective) | 7.872 / 7.892 | 1212 | 8.253 (weighted) | 63 | 0.1405 |
| `final_pass="digit"` on baseline (⭐2026-12-22, §8.1) | **7.184 / 7.203** | 1106 | 7.521 | 64 (+97 digit refines = 161 passes) | not e2e-measured† |
| digit OR top-50% token-rate (rescore) | 7.171 / 7.180 | 1104 | 7.437 | 239 passes | not measured† |
| Always-refine (rescore ≡ offline text) | 7.281 / 7.294 | 1121 | 7.573 | 341 passes | offline RTF above |
| Baseline + combined text views (⭐§8.2) | 7.573 / 7.590 | 1166 (−11) | — | 64 | post-time, ~0 |

\* rescue e2e RTF from `earnings22_aa_rescue_v1.json` timing (contended host; compare within-run only). † digit-gate figures are zero-ORT checkpoint rescores (`e22_gate_official.md`); the end-to-end digit bench was still running at compendium write time (§8.1) — its RTF is **not measured** and must not be quoted.

Reading the table correctly:

- **Effective-accuracy ranking (OASR):** digit-gate 7.184 < always/offline 7.281 < baseline-fallback 7.645 < rescue-streaming 7.762. The digit gate *beats refining everything* because whole-file refinement hurts some parents (always-refine worsens parent `4471586` by +10 edits while digit improves every parent — §8.1 per-parent table). This is the single most important Earnings22 result after the scores themselves.
- **Streaming-purity ranking:** rescue (7.762, 20 fallbacks) ≫ pure baseline (8.496) and the rescue run's streaming error improves −0.734 pp vs pure, but its *effective* text is +0.117 pp pooled (+0.129 pp dw) **worse** than simply falling back whole-file on those 64 hard 20–30 s chunks. Regression concentrated in parent `4474955` (8.726%→9.424%). Hence: **`rescue="off"` for Earnings22 effective accuracy; rescue remains the fallback-free streaming option** (§9). The H04 selector (§8.3) was the attempt to get both — partial, not integrated.
- **Halo presets:** U20H/U22H improve *pure* streaming (legacy pure 8.570%/8.353% vs U24 8.885%) and speed, but effective OASR is worse than U24 baseline (7.92/7.87 vs 7.645) — much of the streaming gain lands on chunks the fallback replaces anyway, and halo drift costs edits elsewhere. **U24 stays default**; halo stays opt-in (§3 Wave-10/11, §5.4). A full-LibriSpeech halo run has **not** been run (**not measured**).
- Gap to own-offline: baseline effective is +0.364 pp pooled / +0.369 pp dw over offline per-chunk in OASR terms (legacy +0.488 pp). Digit gate closes the gap and passes it (−0.097 pp vs offline).

**Per-parent OASR (baseline effective; MEASURED, `earnings22_aa_rescue_official.json`):** `4468919_trimmed` 148 edits / 6.955% (2,128 ref); `4471586` 206 / 7.779% (2,648); `4474955` 150 / 8.726% (1,719-class ref, see JSON); `4475604` 52 / 1.80% (cleanest parent); `4482968` 299 / 8.97%; `4483046` 322 / 11.98% (hardest). Digit-gate per-parent deltas (edits): −22, −3, −7, −5, −17, −17 (all improve; §8.1). Always-refine worsens `4471586` (+10). Rescue regression concentrates in `4474955`. Always quote Earnings22 with its per-parent spread: the headline 7.645% averages a 1.8% parent with a 12.0% parent.

### 4.3 Operating points (Q/A/L/W) and latency/RTF

| Point | Q/A/L/W | Status | Headline evidence |
|---|---|---|---|
| **U24 (default)** | 16/24/128/128 | shipped default | §4.1 full sets; chunk 157 ms mean |
| U24H / U20H / U22H | +tail-gated mean halo, A=24/20/22 | opt-in presets | Earnings22 §4.2 (effective worse, pure better); Wave-11 subsets §3 |
| U24M / U20M | all-chunk mean halo | opt-in | Wave-10/11 subsets; no full-set run (**not measured** full) |
| U16 | 16/16/128/128 | legacy, warns, server rejects | collapses on long clips (§5.2) |
| M8 / U8 (provisional) | 16/8/128/128 display-only | display only | ~1.3 s earlier dim text; never commits (§2.9) |
| W96 (memory stack) | L/W=96 variant | validated subset, not integrated | H19 roadmap (§10) |

Latency/RTF at shipped points (MEASURED, i3): U24 streaming e2e RTF 0.146 (Libri) / 0.156 (Earnings22 chunks, longer utterances); enc RTF 0.13–0.15; token lag p50/p95 ≈2.25/3.05 s. U22H Earnings22 e2e 0.1405, U20H 0.1508 (same-protocol comparisons valid; cross-host not). `smart` ≈ +0.04–0.05 RTF average (paired). Rescue ≈ +0.0004 enc RTF corpus-wide on LibriSpeech audio share. Offline whole-file per-chunk RTF 0.069 (Earnings22) — the speed price of streaming chunking is ~2.2× vs offline, the accuracy price at U24+fallback is +0.36 pp OASR, closed by the digit gate at stop-time (§5.5).

### 4.4 Subset anchors (for reading wave reports in §3)

Wave reports use fixed subsets; quoting them against §4.1/4.2 without the subset label is an error. Libri90 (90 utts), Libri180 (180), sample282, T1-A (500-utt fixed-hash incl. the 31 collapses), TV/Monsoon long-clip sets, sil24/other30 (BO-CMVN screen). Their greedy anchors recur in §3/§5/§8 (e.g. Libri90 greedy 42 edits, whole117 greedy 63 edits — H15).

### 4.5 Hardware scaling notes

- **MEASURED:** i3-1115G4 only (2 threads). All RTF/latency above is i3.
- **DERIVED/HYPOTHESIS:** peer-model RTFs on other CPUs/GPUs (Wave-9 benchmark track) and any "on an M-series / server CPU it would be…" scaling are extrapolations of the T(E) fit (compute-bound, ~linear in threads to 2–4) — label them projections. VM-host numbers in early waves were explicitly flagged as unreliable proxies and ignored for decisions (`docs/ENVIRONMENT_AUDIT.md` lineage; §6). Single-sentence rule: *rank accuracy across papers freely; rank speed only within the same machine/protocol table.*

---

## 5. Mechanism deep-dives

### 5.1 Conv cone math: why A=96 would be exact, and why U24 works anyway

Each FastConformer layer's depthwise conv (kernel 31) reaches 4 frames into the future (`K=31`, symmetric pad 15, left context cached, **right 4 frames zero-padded at every chunk edge**). Stacking 24 layers, the corrupted suffix grows by 4 frames/layer: **suffix = 4(l+1)** frames at layer l. A core frame is therefore exactly clean only if the lookahead covers the full cone: **A = 96 frames (E = 112, ≈402 ms/chunk, first token 8.96 s)** — measured arithmetic consistent across `docs/wave13_research/02_component_layer_math_model.md`, `05_500ms_latency_frontier.md`, `10_collapse_dynamics.md`. At U24 (A=24), rows 12–15 are already contaminated from L6 and *all* core rows from L9 (MEASURED contamination onset, `02`). U24 nevertheless works because the corruption is **attenuated**, not absent: the zero-padded tail carries on average **36% of the signal power** (MSE ratio mean-fill/zero-fill 0.637; per-layer 0.498–0.793, `02`), and late-layer attention mostly has other keys to attend to — until, rarely, it locks onto the corrupted tail (§5.2). Contamination fractions: A24 68.8% of rows have some corrupted future tap, A6 87.5% (`05`). The exactness ledger (`02` §2): subsampling cache float-exact (543/543, max 6.1e-4; int8 cos 0.9995), KV/rel-pos machinery exact (0.0 under fixed-DQL), conv *left* exact, conv *right* the single dominant approximation, int8 DQL contributing only 1.8% of chunk time and <0.85% step-size jitter (§5.8).

### 5.2 Collapse chain: zero-pad → L19/L20 lock-on → blank fixed point

The rare long-clip greedy-TDT collapse (31/5,559 LibriSpeech utts = 0.558%; 31/32,995 chunks = 0.094%; Earnings22 64/341 chunks triggered, mostly pauses — §5.3) has a fully traced causal chain (`docs/wave11_collapse`, consolidated in `docs/wave13_research/10_collapse_dynamics.md`, `02`):

1. **Trigger surface:** every streaming window zero-pads the 4 future taps of each layer's depthwise conv. The corrupted keys sit at the chunk-right edge (tail-4).
2. **Lock-on:** late attention — specifically **L19/L20** — attends to those corrupted tail keys: measured logit advantage **+2.8 mean / +5.1 peak** for last-4 keys at L20, L19 sharpest (2.37 nats entropy loss), hijacked heads ≈ {L19h2/h7, L20h0/h7 (+h3/h4)} (C-07). Counterfactuals MEASURED: masking tail-4 at L18–23 rescues both probe clips; onset halo rescues, halo-at-fz (too late) does not; halo→zero after onset never re-triggers.
3. **Under-emission signature (one chunk *before* the first zero chunk `fz`):** tokens 1 vs 7–8 (then 2 vs 8), core-frame L2 norm ratio **1.77 / 1.49** vs median-of-prior, cos to prior 0.677/0.354 — the onset detector H01 (§10) is built on exactly this.
4. **Fixed point:** the TDT predictor, fed blank after blank, reaches **p_blank 0.994–1.000** and stays there even though encoder frames remain speech-like; whole-file predictor injection recovers (107/102 and 80/73 tokens on probes) while reset-to-blank fails (39/32) — proving the trap is *joint* encoder-state × predictor-state, not either alone. Hence detector-side blank guards fail and encoder-side halo at onset works.
5. **Hazard shape (MEASURED):** per-chunk hazard in ≥10-chunk utts: chunks 1–4 **0.12%**, **chunks 5–8 0.51%**, 9+ 0.06% (C-01); by duration: <6 s 0.033%, 6–12 s 0.460%, ≥12 s 2.910% of files. A<20 sits inside the hazard amplifier: A16 zero-pad collapses 8/27 long clips; A20 recovers the known failure set (§3.6).

### 5.3 Rescue: Z1, rewind fz−2, deep fz−4, validation — and the Earnings22 pause trap

Algorithm in §2.5. Validation (MEASURED, `docs/WAVE14_RESCUE_REPORT.md`, `10`): LibriSpeech **31/31 rescued, 0 fallbacks, 0/696 false triggers** (sample282 148 vs 143 fallback edits; T1-A 297 vs 292) — parity with whole-file fallback on true collapses. Earnings22 (MEASURED, full run): triggered on **exactly the 64 baseline chunks, 0 false**; **44 accepted** (41 one-stage + 3 two-stage), **20 failed validation → whole-file fallback** (trailing zero runs 2×14, 3×1, 4×3, 6×1, 7×1). Fallbacks 64→20, pure-streaming OASR 8.496%→7.762%, but **effective +0.117 pp worse** (7.645%→7.762%) because **37/44 accepted rescues are ≥95%-retention pause chunks** (58/64 triggers retain ≥85% of words; only ~3–6 truly truncate): replacing an offline fallback with rescued streaming text on a *pause* costs +0.41 edits/accepted chunk (vs +0.20 non-fallback average). Failure anatomy: no-runway (acceptance 28.6% with ≤4 chunks left vs 80% ≥5), re-collapse (11 escalations: 3 accepted/8 failed), thin prefix (stage-2 rescues 60.1 vs 110.2 tokens). This is why the same mechanism is a LibriSpeech win (true truncations) and an Earnings22 effective loss (pauses) — **pause-aware Z1 gating is the named fix** (C-02, §10 H01/H04 family), and until it lands, `rescue="off"` is the Earnings22-effective recommendation (§9).

### 5.4 Halo: mean is the optimal constant, not the optimal WER

Replacing the 4 zero right-pad frames with the per-channel **window-mean** of the GLU conv input (`halo_scale=1.0`) is the MSE-optimal *constant* fill (MSE ratio 0.637 vs zero, §5.1) and removes collapses on probes (2/27→0/27, 2/47→0/47). But WER-optimal ≠ MSE-optimal: all-chunk mean halo (`U24M`) and tail-gated mean halo (`U24H/U20H/U22H`: halo on full-lookahead chunks, zero on truncated tail windows) cost effective WER on Earnings22 (+0.19/+0.20 pp legacy; OASR U20H 7.924/U22H 7.872 vs U24 7.645) while improving pure streaming and speed (§4.2). Tail-gate detail MEASURED: tail-gated A20 Libri90 2.28/3.46% (61/90 exact) is the best subset point; learned (PCA) halo at A24 2.37/3.62% (41/90 exact); the two never combined (C-18 → §10 target ≤12 edits, 0/47 collapses). Layer-restricted halo (L6–11 rescues both probes; late-only fails 1455) and head-targeted quarantine (H02) are the surgical descendants. **Default remains `halo=none` (§2.5); halo's shipped roles are (a) opt-in presets and (b) rescue quarantine**, where its job is to break the lock-on, not to score WER.

### 5.5 The 500 ms frontier (closed for committed text)

Definitions first (`docs/wave13_research/05_500ms_latency_frontier.md`): Frost *trailing lag* (lookahead + stride + compute, mid-speech) ≠ AA *Time-to-Final* (SileroVAD EOS-anchored, network included) ≠ OASR (batch only, no streaming latency). U24 mid-speech lag p50/p95 2.25/3.05 s intrinsic (2.52/3.33 paced); first token 3.46/4.10 s. DERIVED aligned-geometry points (quiet fit): Q2/A4 mean 0.49 s but p95 0.58/first 0.61 (only the mean dips under 500 ms; floor 0.486+0.069+0.004=0.56 s pre-tick — **no A≥4, Q≥2 point has p95 ≤500 ms**); Q4/A4 p95 0.75 s; Q16/A6 p95 ~1.9 s. And accuracy collapses with A long before latency qualifies: A16 8/27 collapses, M8/U8 dim text 10.58/3.65% on 6 clips (first visual 2.17 s — display trick, not 500 ms), M4 16.06%, A0 51.82%. The cone math (§5.1) makes it structural: exactness needs A=96; practical accuracy needs A≥20 (1.6 s lookahead → committed frontier **1.6–1.9 s** at U20H/U22H). The only MEASURED sub-500 ms partial result in evidence is an *external trained* EOU-120M sidecar (dim WER 5.78% Libri90) — a track change, not a Frost setting. **Never claim:** committed ≤500 ms, "500 ms at U24 accuracy", Q4/A4 measured, dim=final, any latency without definition/tick/normalizer. Ladder in §10.

### 5.6 Normalizer: running vs utterance, leading silence, BO-CMVN

**Running-vs-utterance asymmetry (MEASURED, 90-utt paired):** clean 2.66% (running) vs 2.22% (utterance) **+0.44**; other 2.56% vs 2.94% **−0.38** (`docs/wave13_research/09_int8_frontier_feature_alignment.md`). The final pass therefore turns *two* knobs at once (geometry + normalizer): clean −0.44 (norm) −0.15 (geom) = −0.59 gained; other +0.38 −0.19 = **+0.19 net worse** from the normalizer arm alone — the mechanistic reason normalizer-aware refinement is roadmap H16 (§10) and why 133 LibriSpeech `smart` refinements hurt (§4.1). Cumulative-Welford identity on Libri60+30 (§3.6) showed the *block* schedule (128/192/256/320/+128) is safe; per-frame Welford was catastrophic (2.915/6.925, 48–49 empties — the pre-fix run). **Leading silence:** prepended silence degrades running-norm WER 1.96% → sil3 3.10% → sil6 4.05% (sil24 suite, §8.5); block-gating (skip all-silent blocks) recovers sil6 to 3.59%; fixed cross-domain constants are unsafe (fixed_tv Monsoon6 39.36%). **BO-CMVN** (mixture/borrowed-occupancy normalizer, the external audit's one new lead) **failed its pre-registered gate** on 2026-12-22 (§8.5): exact-mixture reconstruction collapses algebraically to stock Welford, so gains must come from priors — and the tested priors/gates regress test-other. Closed as implemented; a noise-robust soft gate is a *new* item, not a retry (§6/§10).

### 5.7 TDT decoding: greedy rule, duration confidence, beam defects D1–D9, H15 kill

Greedy (§2.5): independent argmax over 1,025 joiner tokens and 5 durations; duration top-1 probability 0.898 mean, histogram d0 1.1% / d1 19.7% / d2 50.3% / d3 21.3% / d4 7.7% (whole-file joins, `07`). The decoder is *duration-confident* — the empirical root of every decoder-side negative: corrected frame-synchronous beam (H15, §8.4) saves ≤1 edit; TDT-SAFE forced-safe arms change 0 utts. The earlier Wave-12 beam "failure" (raw 7.07%, guarded 4.89%, α=1 6.38% vs greedy 2.42%) was **not** a falsification of beam search but of a defective implementation — defects **D1–D9** (`docs/wave13_research/07_tdt_emission_beam.md`): D1 max-merge instead of logsumexp; D2 durations never searched (`nonblank_durs=1`); D3 forced-advance score mismatch; D4 hybrid skip marginal/argmax; D5 length-normalized pruning bias; D6 nonempty guard picking "with love." (+43 edits on one utt = the entire raw regression); D7 no greedy anchor; D8 no threshold (30.8× predictor calls, 0.42% cache hit); D9 no timestamps/state in output (unaligned to chunks/Z1/rescue). H15 fixed all nine and *still* failed its gate — the honest conclusion is that beam upside on high-resource in-domain TDT is ≈0 (§8.4); literature's 14–30% beam gains live in low-resource/new-domain + LM settings that Frost does not have. Cost floor if ever revisited: predictor is 94% of expansion cost (~989.6 µs/expansion at k=3).

### 5.8 Attention/KV/relpos/int8 statistics (mostly negative knowledge)

- **No attention sink:** oldest-key mass mean **0.35%** (max 2.19%); a synthetic sink term is *contradicted* (C-08). The real sink is the *right-edge* junk: tail-4 keys take 27–30% argmax share when corrupted. `sink16_W128` intervention: 0 edits, same collapses. 162/192 heads have R98 ≥25 frames; future mass 20.9–43.5% by layer; **W96 is text-identical on 90/90** despite 21.8% mass beyond −64 (C-09) — KV *delivery* is not the bottleneck anywhere.
- **Rel-pos identity:** `bd[i,j] = q·P[j+E−1−i]` depends only on distance (MEASURED, `02`); trim to `M=T+E−1` (207 vs 335 cols shipped). Rel-pos recompute would be 30.1–95.6% of MACs if uncached (external monograph counterfactual) but is **already solved**: cached+pre-transposed+trimmed cost is 0.20 GMAC = **0.83% of the 24.12 GMAC chunk** (~2.6% wall). Quote the solved number, never the counterfactual (§7).
- **IAR / mean-shift (anchored linear maps):** anchored per-layer linear correction (1024×1024, 4.19 MB) reduces activation MSE −20.7%/−19.7% and rescues long clips (long27 6.522%→2.174%) but *always-on* it worsens full-set effective slightly (sample282 eff 2.416%→2.450%, +0.034 pp; fb 31→9) vs rescue's 31→0 at parity. Unanchored ridge maps *increase* MSE 1.19–1.40× (C-05). Verdict: gated mean-shift is a legitimate *targeted* tool (collapse-adjacent, bit-exact elsewhere); always-on is rejected; rescue supersedes it for the collapse job (§6).
- **Int8/DQL saturated:** `resid:all` (≈220× lower activation-quantization error, 2.2× slower) produces **identical hypotheses** (TV 3.66%, Monsoon6 6.38%, collapse 1455 unchanged); stream-vs-whole activation rel-L2 0.392 (dynamic) vs 0.404 (static) — static is *not* closer to whole-file. DQL chunk steps are 0.67–0.89× whole-file steps (finer lattice, CV 5–22%) and account for ~1.8% of chunk time. Decoder/joiner per-column/fp32 variants: **0 word edits / 24 rows** at ~3× cost. SmoothQuant/rotations/codecs/fp16-KV: all negative (fp16-KV induces an 86-token insertion loop invisible to Z1, C-15). **Conclusion: no accuracy lives in int8 requantization; remaining error is geometry + normalizer + collapse (§3.9 error anatomy: only 14–20 of 206 streaming-tax edits are text-touchable).**

---

## 6. Negative-results ledger (consolidated — the definitive do-not-retry list)

Consolidated from `docs/wave13_research/04_negative_results_ledger.md` (25 CLOSED / 14 CONDITIONAL / 13 OPEN at its writing), `09` §7, `11` §12, and the 2026-12-22 sprint outcomes (§8), which *closed* two conditionals (frame-sync beam, BO-CMVN-as-implemented) and *kept* one conditional (H04 selector). One-line evidence each; full numbers in §3/§5/§8. **A closed item reopens only with the named new ingredient in the right-hand column of §10 — never by re-running the same config.**

### 6.1 CLOSED — do not re-test as defaults (25)

| # | Item | One-line evidence (MEASURED) |
|---|---|---|
| C-01 | FFN lookahead skip/freeze | lightest `ffn2_late6` +0.17/+0.33 pp, freeze-16 collapse-class (24/21.9%) |
| C-02 | Halo-pyramid windows | `m_cone0` 53/57%, 25/27 collapses |
| C-03 | Wavefront / two-block streaming | `m_e8_lfull` +0.33 pp other, *new* collapse 567 |
| C-04 | Chunk reuse r8 (stride-8 replay) | 20 edits, new collapses 1533/319 (r4 conditional only with rescue) |
| C-05 | Static-DQL as accuracy fix | Libri90 +0.09/+0.17 pp; canary `319` 5.6%→63.9% |
| C-06 | Envelope DQL | +1..+3 edits everywhere, no wins |
| C-07 | SmoothQuant / residual-quant / mixed precision | identical hyps at 220× lower quant error; SmoothQuant +4/+3 edits |
| C-08 | fp16-KV / KV codecs / sink-16 | fp16-KV +0.16 pp + 86-token loop (1790); sink16 0 edits |
| C-09 | Decoder/joiner precision upgrades | 0 word edits / 24 rows, fp32 ~3.24× slower |
| C-10 | TDT predictor resets as collapse fix | partial/clip-asymmetric; superseded by wave-14 rescue |
| C-11 | Greedy tweaks (blank/duration bias) | neg-duration +0.33 pp other; frame-sync variant 14.72% clean |
| C-12 | Naive TDT beam (Wave-12 implementation) | defects D1–D9 (§5.7); corrected beam also killed by H15 (§8.4) |
| C-13 | Wider context as default (L256/unbounded) | TV 6.71%, no gain; L32/L64 collapse traps (§3.6) |
| C-14 | Latency geometries as default (Q8/Q12 sheds) | Q8/A20 6.22/4.94%; Q12 collapse 28.1% on 1790 |
| C-15 | A16 operating point (zero-pad or halo) | 8/27 collapses zero-pad; halo other +1.15 pp |
| C-16 | Per-head lookahead caps | +0.5–1.0 pp other, ~0 ms dense gain |
| C-17 | Rare-word canonicalization / text memory | +1..+15 edits; oracle headroom 41 edits (0.27 pp) unreachable |
| C-18 | Boundary dedup / duplicate-collapse | harmful/neutral; legitimate repeats hit (`Thank you.`×2) |
| C-19 | ROVER / medoid / agreement gates as accuracy | E22 triple 8.113 vs 8.061; Libri medoid 2.632 vs 2.460; gates +0.36..+4.38 pp |
| C-20 | External models as committed-stream defaults | Moonshine/EOU/Kroko/p110/Zipformer all worse on TV/Monsoon probes |
| C-21 | Strict ≤500 ms committed text (training-free) | §5.5: structural (cone A=96 exact; A≥20 practical) |
| C-22 | Exact warm-start / incremental-state shortcuts | 0/24 layers benefit |
| C-23 | Unanchored linear forecasts/maps; logit-bias | ridge MSE 1.19–1.40×; diag map creates canary 319; logit-bias +0.66 pp other |
| C-24 | "DQL is the root cause" | fixed-DQL chunked = 0.0 yet raw chunked mismatches 117% peak (§3.5) |
| C-25 | Dead-FFN pruning for speed | 3.4–4.0% ≈ 1% chunk time |

Plus decoder-side (11 §12): naive beam, confidence-gated commitment as accuracy, canonicalisation/dedup/Missus-ITN (+26 edits), ITN/punct/casing *as WER*, LocalAgreement-as-accuracy, tail-only refinement, ungated normalization/TTA. Plus int8-side (09 §7): all DQL alternatives, smoothing/rotation/QDQ/per-group schemes, fp32 encoder (2.2 GB), global normalizer defaults, always-on maps.

### 6.2 CONDITIONAL — only with the named new ingredient

| # | Item | Required new ingredient / status after 2026-12-22 |
|---|---|---|
| R-01 | Rewind+halo rescue | **DONE as Wave-14** (§5.3); remaining = full-Libri run O-01 (§10) |
| R-02 | IAR / mean-shift | gated/late-layer only; always-on rejected (§5.8) |
| R-03 | Pre-encode cache (−8.6% enc) | only with 6-node utterance-level DQL rule; kill on canary 319 |
| R-04 | Reuse r4 | only aligned Q16 stride + rescue armed |
| R-05 | Q32/A24 | only with rescue (H-R +0.56 pp was no-rescue/oversampled) |
| R-06 | Q24/Q20 aligned blocks | only with normalizer-aligned boundaries (stock waits +0.32/0.48 s mean) |
| R-07 | W96 window | 90/90 identical; needs T1-A/full-set timing+accuracy gate |
| R-08 | Halo presets as latency points | only via U22H+smart/rescue with OASR eff ≤7.65% gate |
| R-09 | Normalizer-aware / segment / native-router final pass | `smart`/`digit` shipped subsets; full form = H16 (§10) |
| R-10 | Silence-gated normalizer | only gated on ≥2 s leading silence (global variants rejected) |
| R-11 | Frame-sync beam | **CLOSED by H15 (§8.4)** — reopens only with LM fusion evidence |
| R-12 | Chunk0 ramp+halo | untested combo; kill on canaries 1008/1533 (H14) |
| R-13 | Learned + tail-gated halo | never combined; target ≤12 edits, 0/47 collapses |
| R-14 | E22 rescue-vs-fallback selector | **PARTIAL (§8.3)** — reopens only with joiner-confidence features |

### 6.3 OPEN (not closed, not adopted — see §10 roadmap for protocols)

Full-Libri `rescue="auto"` run (O-01); normalizer-aware + segment-wise refinement (O-02); native/domain router (O-03/O-04); acoustic/lexicon bias within the 41-edit oracle (O-05); per-head left-KV (O-06); cross-turn Welford carry (O-07, zero-compute); dual-Q/aligned Q24-Q20 (O-09); W96+A32 and full-set halo incl. U24H-E22 (O-10); layer-restricted halo L6–11 (O-11); EOU+VAD display sidecar (O-12). Sprint-closed since the ledger was written: H15 beam (R-11→closed), BO-CMVN-as-implemented (§8.5), rare-word consensus + boundary dedup (§8.2). **Unverified agent-report claims** (fp32/denoiser/Q4/RMS-gated tail-pad/thread curve, §3.4) sit outside this ledger until a result file exists.

---

## 7. External reports audit summary

Source: `docs/FROST_ASR_EXTERNAL_RESEARCH_AUDIT.md` (2026-12-22), auditing **Report 1** = `docs/FROST_ASR_DEEP_RESEARCH_MONOGRAPH.md` (external deep-research monograph; agent had only an archive manifest, commit `64ad9a4`, 634 entries — **not** inner docs/code/results; zero repo WER/RTF fabricated; §4 analytical/synthetic by its own §1.1) and **Report 2** = `docs/FROST_ASR_INVENTIONS_RESEARCH_DIGEST.md` (12 mechanisms, all synthetic toy numbers — a hypothesis generator, not evidence).

### 7.1 Report 1: right / wrong / already-solved

- **Right (verified):** corpus forensics (66 docs ≈1.60 MB, Waves 9+10+11 = 57.0% of bytes; `stateful_encoder.py` = 49.41% of `frost/`); **parameter model 605.28M, FFN 66.58%, conv 3.17M/layer** — which *caught our* 634.4M error (ONNX `pointwise_conv2` is 1024→1024 post-GLU); KV 0.1875 MiB/frame → W128 = 25.17 MB = **1.0% of 2.475 GB RSS**; TDT background; normalizer-drift warning (same hyps: 8.061% legacy vs 7.645% OASR pooled — scorer effect −0.416 pp, not accuracy).
- **Wrong/outdated:** "134 trailing results files" (actual 68 after `wave10_sel_protocol_table.json`; 257 files/39.2 MB total); "no Wave13" (13 files ≈508 KB post-snapshot); conv state 0.75 MiB (actual **0.39 MB**, 4-frame GLU cache not 8); roofline 300 GOP/s optimistic (actual fit T(E)=50.43+3.143E; fixed 50.4 ms ≈ 609.8 MB @12.1 GB/s; shipped p50 161.3 ms); attention-sink +135% synthetic (**contradicted**: oldest key 0.35% mean); INT8 QuaRot toy 39.66 dB (**toy-only/closed**: resid-all identical hyps, §5.8).
- **Already solved (the audit's central catch):** the "rel-pos recomputation = 30.1–95.6% of MACs" headline bottleneck — `linpos_cache+linpos_pt`+trim already reduce it to **0.20 GMAC = 0.83% of 24.12 GMAC** (~2.6% wall); even uncached U24 ≈5.21 GMAC ≈18%. Likewise the "ridge adaptation 76.1 s" proposal already exists as shipped-experiment IAR (§5.8). **Rule: never quote Report-1 counterfactuals as current costs.**

### 7.2 Report 2: mechanism-by-mechanism

Usable/correctly-targeted: **BO-CMVN** (the audit's *only* new bounded lead — mixture normalizer whose identity-collapse caveat the audit itself derived; sprint-tested **FAIL**, §8.5); TDT-SAFE (free diagnostic only → 0 edits, §8.4). Already-tested class: learned halo (CC-WCF ≈ PCA-VAR/Wave-14), CORP-Stream (≈IAR, and IAR beats its Procrustes variant MSE 0.793/0.803 vs 0.959–0.984). Wrong model: QZ-Softmax (no sink), LogKV-LSE (KV is 1% RSS; W96 text-identical; its NumPy check is off by ~70×: MAE 2.44/2.52 nats vs claimed 0.035). Overkill/low-value: WnW (no decoder prefill exists; entity oracle 41 edits), ASEF-Unmerge (FFN floor ~33 ms, max saving ~23 ms/chunk), AST-DW wavefront (**rejected empirically** as C-03). Closed for WER: Split-FWHT (int8 saturated). Outside scope: PG-LA/tilt/EL-LA (500 ms committed closed, §5.5); M-VISH/BaLEEN overlaps H17 and BaLEEN is a *trained* hypernetwork (violates §1.2 if adopted as-is).

### 7.3 Citation defects (do not propagate)

Hybrid-Decoding 14.55% is draft-alone (hybrid K=3 = 10.07%); H2O row cites a blog not the paper; Attention-Gate is under-review/anonymous; one reference URL 404s and 33 equations are base64 PNGs; QED42 aggregator numbers contradict NVIDIA's card (LS-other 3.19 vs 3.70; E22 11.15 vs 6.52); BaLEEN −14.3% in digest vs −8.7% rel / WER −21% / CER −28% in its abstract. Any of these numbers reappearing in a Frost doc without re-verification is a defect (§11 provenance rule).

---

## 8. 2026-12-22 sprint outcomes + code changes

Evidence-ranked execution of the Wave-13 roadmap after the external audit (`docs/FROST_ASR_EXTERNAL_RESEARCH_AUDIT.md` §4 priority: P0 E22 gate → P1 H04 → P2 H01/H02 → P3 H15 → P4 BO-CMVN → P5 H17). Zero-ORT rescores use the official OASR-component scorer unless labelled legacy. Working artifacts: `%LOCALAPPDATA%\Temp\opencode\wave13_work\` (`WAVE13_WORK_REPORT_DRAFT.md`, `e22_gate_official.md`, `h04_selector.md`, `h15_tdt_beam.md`, `h17_text_audits.md`, `bo_cmvn_screen.md`). **Uncommitted working-tree state on top of `8139a4a`** — the integrations below are *present in the tree* (`git status` shows `stateful_encoder.py`, `itn.py`, both benches, both test files modified) but are **not yet committed**; do not cite them as `8139a4a` behaviour.

### 8.1 Earnings22 digit gate — PASS, integrated as `final_pass="digit"` (opt-in)

Text-rescore on stored checkpoints (341 chunks/6 parents/15,396 words; MEASURED, `e22_gate_official.md`):

| Gate | OASR pooled/dw % | Edits | Passes | Audio refined |
|---|---:|---:|---|---|
| Baseline effective (`rescue=off`) | 7.645 / 7.663 | 1177 | 64/341 fallback | 22.1% |
| Always refine | 7.281 / 7.294 | 1121 | 341/341 | 100% |
| **Digit-only ⭐** | **7.184 / 7.203** | **1106** | **161/341 (47.2%)** | **54.6%** |
| Digit OR top-50% token-rate (≥5.172 tok/s) | 7.171 / 7.180 | 1104 | 239/341 (70.1%) | 73.8% |
| LOPO digit+rate (optimized thresholds) | 7.216 / 7.234 | 1111 | 189/341 (55.4%) | 61.2% |

All six parents improve under digit (per-parent edit deltas −22/−3/−7/−5/−17/−17); LOPO within 0.045 pp of the full gate; digit-only captures 1106 vs 1104 edits at far fewer passes and **beats always-refine** (which worsens parent `4471586` +10). One-chunk doc discrepancy reconciled: inclusive `≥median` (175 non-fb/239 passes/73.8% audio, legacy 7.437) vs strict `>` (174/238/69.8%/7.4435) — primary uses inclusive. On full LibriSpeech stored rows digit-only fires on 30 non-fallback utts (−4 edits, 2.7296%→2.7258%) — a safe no-op there, so `smart` remains the Libri profile and `digit` the finance/long-chunk profile (§9).

**End-to-end digit bench: measured (2026-12-22).** Full run `experiments/earnings22_aa_bench.py --threads 2 --rescue off --final-pass digit` (fresh checkpoint `earnings22_digit_ckpt`; first attempt OOM-killed at model build under concurrent load, second attempt killed by the 600 s shell cap at 137/341 and resumed detached to completion): legacy Whisper pooled/dw **7.521/7.529%** (1158 edits), official OASR **7.184/7.203% (1106 edits)** — bit-identical to the checkpoint rescore above. Text sources: streaming 180, `final_pass_whole` 97 (digit refinements), `fallback_whole` 64. Timing (host-contended, within-run only): wall 1588 s, e2e RTF **0.2301**, enc RTF 0.1685, refinement elapsed 322.7 s over 97 chunks; pure streaming unchanged (legacy dw 8.885%). Artifacts: `results/earnings22_aa_digit_v1.json`, `results/earnings22_aa_digit_official.json`.

### 8.2 Stop-time text post-processing — PASS (small), integrated as views

Official OASR on baseline chunks (1177 edits / 7.645%, MEASURED, `h17_text_audits.md`):

| Rule | OASR pooled/dw % | Δ edits | Fires | LibriSpeech |
|---|---:|---:|---|---|
| `finance_acronym_view` (pre-existing) | 7.612 / 7.630 | −5 | 3 chunks | 0 / 5,559 |
| `ticker_consensus_view` ⭐new | 7.625 / 7.643 | −3 | 3 (`HDDIN/HDDN→HDD`) | 0 |
| `chunk_boundary_view` decimal join ⭐new | 7.625 / 7.643 | −3 | 1 | n/a (pair rule) |
| **Combined** | **7.573 / 7.590** | **−11 (1166)** | 7 chunks | **0** |

Rare-word consensus variants (+2..+6 edits, wrong majorities e.g. `Negra→Negre`) and boundary duplicate-removal (+2/0, hits legitimate repeats): **KILL, closed** (§6 C-17/C-18). New pure functions in `frost/view/itn.py` (`ticker_consensus_view`: ALL-CAPS len≥3, count≤25, 1-edit components, unique majority ≥2, ties skipped; `chunk_boundary_view`: `points.`-tail + number-word-next → decimal join) + tests. Stop-time views over finished chunk texts; streaming decode untouched. Bench `--postprocess` wiring is an optional follow-up, not done.

### 8.3 H04 rescue-vs-whole-file selector — PARTIAL, not integrated

Anchors (MEASURED): baseline 7.645% (1177, 0R/64W); Wave-14 rescue 7.762% (1195, 44R/20W); all-R 7.879% (1213); offline 7.281% (1121). Oracle 7.405% (1140 edits, 21R/43W). Best LOPO models (`len_diff_raw` OLS and L8 OLS) both reach **7.560% pooled / 1164 edits** but **fail the pre-registered AUCneg ≥0.70 gate** (0.647 / 0.566), L8 worsens 2/6 parents, and `len_diff_raw` keeps only 17/64 streaming (buys accuracy by spending the fallback pass) (`h04_selector.md`). Verdict: text-only features on 6 parents are insufficient; next step *requires* joiner-confidence features (token logprob/blank margin, trailing-zero/token-rate from the actual decode) captured during a rescue run, then a frozen ≤4-feature selector with AUCneg ≥0.70 and no parent worse. Until then `rescue="off"` remains the Earnings22-effective recommendation (§9).

### 8.4 H15 corrected TDT beam + TDT-SAFE — KILL

Stored-frame decoder-only experiment (MEASURED, `h15_tdt_beam.md`): greedy anchors Libri90 **42 edits / 1739 words (2.415%)**, whole117 **63 / 2889 (2.181%)**; B=1 argmax-d parity exact 90/90. Semi-Markov beam (topk=2, τ=0.001): B=2 saves **1 edit Libri90 (2.38% rel < 3% gate), 0 whole117**; B=4/8 regress with raw empty winners (`1720`/`2813` raw-empty beats greedy-finished). Walls ~52/76/156 s vs greedy 1.78 s (threads=1, contended). TDT-SAFE forced arms: triggers 0.68%/0.78% of joins, **0 utts changed, 0 edits**. Verdict: **beam line closed** (reopens only with LM-fusion evidence, §6 R-11); no integration. This also retroactively settles the Wave-12 beam question (defects D1–D9, §5.7): the implementation was broken *and* the corrected ceiling is ~zero on this model/domain.

### 8.5 BO-CMVN leading-silence normalizer — FAIL, not integrated

ORT screen (MEASURED, `bo_cmvn_screen.md`; one OOM abort recovered by resume): sil24 mean WER — baseline clean 1.963 / sil3 3.096 / sil6 4.047; gated (skip silent blocks) 1.963/3.040/3.594; trim 2.124/2.663/2.663; **`bo_hard_prior` 1.963/2.936/2.649** (sil6 gain +0.945 pp vs gated, sil3 only +0.104, ≤2.3% target missed); `bo_soft_occ` 1.676/3.110/2.649; **`bo_lead` 8.565/8.168 catastrophic**. other30: both BO variants regress test-other (+0.370/+0.303 pp mean; +0.169 pooled) — the hard/soft gate misfires on other-speech (same family as the earlier `weight_hard` +0.60 pp failure). Pre-registered gate (≥0.5 pp over gated at *both* sil3 and sil6, no clean/other regression): **FAIL both variants**; no T1-A run. Interpretation: with exact components/occupancy the mixture reconstruction *is* stock Welford, so all gains must come from priors — the tested priors help only long-silence. Closed as implemented (§6); the audit lead is thereby *answered*, not left open.

### 8.6 H01/H02 onset repair — H01 KILL, H02 not run

**H01 Stage A (frozen detector on sample282, 282 utts):** gate `r_t<0.85`, tokens ≤0.5×prior median, ≥5 prior tokens, chunks 3–9 → TP exact **5/31**, ±1 **11/31**, any-fire **15/31**, FN exact 26/31, FP utts **40/251**. Fails the pre-registered recall ≥26 / kill <22 and FP ≤2 gate. FP replay on 8 sampled false triggers was edit-neutral (sum delta 0) but wastes compute.

**H01 Stage B (oracle onset map on 31 keys, 1139 ref words):** onset-chunk−1 pre-emptive halo replay = **57 edits** (mean2; 30/31 tzr<2, 21/31 strict, 2 collision flags), 59 (tailgate2), 64 (tailgate rest), versus **54 edits** for the Wave-14-style Z1 rewind R2 rest-mean reference (30/31, 22/31, 2 flags). Even with a perfect detector it is worse than waiting for Z1 — **no integration**.

**H02:** not run (worker stopped; prior all-head `mask_tail4_L18_23` rescues 0/47 existed). Per-head quarantine `{L19h2,h7; L20h0,h7}` rescue-only remains untested; low priority because Wave-14 rescue already gives 31/31 + 0 fallbacks on Libri. Details: `h01_report.md/json`, `h01_feature_dump.json`, `h01_replay_*.json` (temp).

### 8.7 Code changes in this sprint (working tree, uncommitted)

- `frost/stream/stateful_encoder.py`: `final_pass="digit"` mode (`digit_gate`/`digit_skip` reasons); latent bug fix — `zero_output_guard` added to `finish()`'s refine set (`collapse_fallback, zero_output_guard, auto_duration, always, smart_digit, digit_gate`). Defaults unchanged: `final_pass=off`, `rescue=auto`, 5 exact graph opts (+auto `conv_halo` when rescue needs it).
- `frost/view/itn.py`: `ticker_consensus_view`, `chunk_boundary_view` (pure views, §8.2); `finance_acronym_view` verified under official OASR.
- `experiments/earnings22_aa_bench.py`: `--final-pass` flag (choices incl. `digit`) + run-signature field; `--rescue` default `auto` (accuracy recommendation remains `--rescue off`, §9). `experiments/full_libri_bench.py`: `--final-pass` choices incl. `digit`. `experiments/stateful_stream_cli.py`: `--final-pass` default `off`, no `--rescue` flag (→ `from_pretrained` default `auto`). `experiments/stateful_live_server.py`: unchanged pin **`rescue="off"`**, live `final_pass="auto"`.
- Tests: digit-gate normalization/reasons; ITN ticker/boundary tests (`tests/test_itn.py`, `tests/test_stateful_encoder.py` modified in tree). Full-suite run after the sprint: **160 passed**, 3 `TestConvHaloModel` tests errored/needed rerun and **passed individually** in fresh processes, and 1 `TestGraphTransformsStructure::test_linpos_pt_and_pre_nomask_transform_graphs` still fails with `MemoryError` at `m_mc.SerializeToString()` with ~3.5 GB host physical memory free (reproduced in isolation; graph-transform code untouched by this sprint). Shipped suite before the sprint was 162 passed at `8139a4a`.

---

## 9. Current defaults & claim boundaries

Exact recommended settings (MEASURED evidence in §4; code facts §2/§8.7). "Effective" always names its safety net.

| Use | Settings | Expected (cite scorer!) |
|---|---|---|
| **Strict streaming (fallback-free claim)** | U24, `normalizer="running"`, `final_pass="off"`, `rescue="auto"` (from_pretrained) | LibriSpeech projected Whisper eff≡stream **2.7343%** (DERIVED, full run pending); pure-without-rescue 3.159% |
| **Strict streaming + safety net (committed baseline)** | U24, running, `final_pass="off"`, `rescue="off"` | LibriSpeech eff Whisper **2.730%** (31 fallbacks, 0.56%); Earnings22 OASR eff **7.645/7.663%** (64 fb) — **best Earnings22 effective** |
| **Smart hybrid (LibriSpeech accuracy)** | + `final_pass="smart"` (digit OR ≥6 s) | LibriSpeech eff **2.535%** (+~0.04–0.05 RTF; paired timing only, §4.1) |
| **Digit finance / Earnings22** | U24, running, `rescue="off"`, `final_pass="digit"` (+ optional §8.2 views) | Earnings22 **OASR 7.184/7.203%** (1106 edits; e2e bench confirmed §8.1; legacy 7.521/7.529%); +acronym/ticker/boundary views on baseline chunks → 7.573% (digit+views combined **not measured**, do not add deltas) |
| **Live server (current)** | `rescue="off"` (pinned), `final_pass="auto"`, provisional M8/U8 optional | UI cannot yet reconcile rescue retractions; flip only with retraction handling + revalidation |

**Defaults in code (do not conflate):** session `final_pass="off"` / `rescue="auto"`→rewind via `from_pretrained` (direct constructor resolves `auto→off` without halo graph); CLI rescue auto / final off; live server rescue **off** / final **auto**; graph opts = `linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask` (+`conv_halo` auto-added for rescue); config U24 Q16/A24/L128/W128; normalizer running block-causal (128/192/256/320/+128).

**Must never be claimed:** ≤500 ms committed latency or voice-agent tier (§5.5); any OASR rank/average or AA-WER v2.2 number (§0.2, §7 — 1 of 7 public OASR columns scored, no submission, AA normalizer unpublished); mixed-normalizer or mixed-scorer comparisons (legacy↔OASR↔`frost.wer`; running↔utterance); `smart` contended RTF 0.2445 as its speed; rescue as *effective-accuracy* win on Earnings22 (it is a streaming-purity win, +0.117 pp effective cost); digit+views combined delta (unmeasured sum); Report-1 counterfactual costs as current (§7.1); agent-report-only swarm claims (§3.4) as measured.

---

## 10. Open roadmap (ranked, with pass/kill one-liners)

Ranking principle (Wave-13 `13_novel_mechanisms_lab.md` EV/ES/CC/NV scores, updated by sprint outcomes §8): cheapest decisive test first; every item names its protocol and its kill criterion *before* running. H-numbers are the wave-13 lab IDs.

| Rank | Item | Protocol (one line) | Pass / kill |
|---|---|---|---|
| 1 | **Sprint bookkeeping — DONE** | e2e digit bench ✓ (OASR 7.184/7.203% live, §8.1); H01 e2e ✓ (detector FAIL 5 exact/15 any-fire TP, 40 FP; oracle replay 57 vs 54 edits, KILL §8.6); H04 partial; H15 kill; BO-CMVN fail; H17 views pass | — |
| 2 | **O-01 full-Libri `rescue="auto"` run** (~95 min) | `full_libri_bench.py --final-pass off --rescue auto`, fresh ckpt | Pass: fb ≤1, eff ≤2.75% Whisper (projection 2.7343%); kill: >5 fallbacks or eff >2.80% |
| 3 | **H02 per-head quarantine (rescue-only, optional)** | H02 head-quarantine {L19h2/h7,L20h0/h7(+h3/h4)} on rescue replay only | H02: 23–27 edits/31 keys, no new collapse — kill any new collapse. Low priority: Wave-14 rescue already 31/31 |
| 4 | **H04 + confidence features** | Rescue run dumping joiner logprob/blank-margin + trailing-zero/token-rate; frozen ≤4-feat selector, LOPO | Pass: held-out OASR <7.70% (ideally <7.645%), AUCneg ≥0.70, no parent worse; kill: AUCneg <0.70 again → keep `rescue=off` for E22 permanently |
| 5 | **H16 router / segment-wise final pass** | Normalizer-aware refine (separate norm vs geometry arms) or 10–15 s segment pass; native-streamer disagreement feature (AUC 0.789–0.898 priors) | Pass: ≥15% less refined audio at equal WER *or* +0.03 pp at equal audio; kill: <5% audio saving |
| 6 | **H14 ramp+halo / U22H+smart** | Chunk0 ramp (A16 burst 4.04→2.77 s donor) + halo; U22H + `smart`/`digit` OASR on E22 | Pass: first-token ≤2.82 s class, Libri90 ≤+0.1 pp, E22 eff ≤7.65% OASR; kill: canaries 1008/1533 collapse |
| 7 | **H19 memory/startup stack** | Prebuilt cached ONNX + IOBinding 1-slot + trimmed pos + ring snapshots (H06: 25 MB vs 125 MB) | Pass: ~1.70 GB / ~3 s bit-exact; kill: any hash diff on golden set |
| 8 | **W96 T1-A gate** (+H10 pre-encode 6-node DQL, H18 exact stack) | W96 paired on T1-A; pre-encode cache only with 6-node rule; Q24/A24 aligned variant | Pass: text-identical subset + enc −6–8.6%; kill: canary 319 collapse (H10) |
| 9 | **Native-streamer comparison track** (context, not product) | Same-protocol local runs: Parakeet-Unified/Nemotron-Streaming-class and trained EOU sidecar on identical subsets/hardware | Purpose: honest frontier bookkeeping (§5.5); no adoption without lifting §1.2 constraint 1 |
| 10 | Parked unless new evidence | H03 adaptive halo α_t (needs AUC≥0.95), H05 multi-attempt ladder (20→≤10 fails), H07 predictor re-anchoring, H08 gated IAR (superseded by rescue), H09 taps decomposition, H11 boundary holdback, H12 two-clock promotion, H13 agreement router, LM-fusion beam (only beam reopening), cross-turn Welford carry O-07 (zero-compute, do when touching `reset()`) | Each carries its lab kill criterion (`13_novel_mechanisms_lab.md`); 500 ms committed stays closed (§5.5) |

Sprint-order note: the 2026-12-22 sprint executed all planned items (digit gate ✓ e2e + integrated, H17 views ✓, H04 partial, H15 killed, BO-CMVN failed, H01 tested and killed, H02 not run). O-13 dual-phase TTA is explicitly **do-not** (dominated, unmeasured on Parakeet).

---

## 11. Artifact index

**Committed sources (cite these):** `README.md`; `docs/CHECKPOINT_STATE.md`; all 67 tracked `docs/*.md` at `8139a4a` — architecture/spec (`ARCHITECTURE_GAP`, `ENGINE_V1`, `ENVIRONMENT_AUDIT`, `FROST_COMPLETE`, `FROST_V2_SPEC`, `FROST_V3_INNOVATIONS`), phases (`PHASE_0..6_REPORT`, `PHASE1_FALSIFICATION`, `PHASE3_TAIL_RECOMPUTE`, `ATTRIBUTION_REPORT`, `V2_RESULTS`, `SWARM_RESULTS`), engine lineage (`CONTEXT_WINDOW`, `CONVSUB_CACHE_REPORT`, `KV_CACHE_SPEC`, `KV_CACHE_ALL_LAYERS_REPORT`, `STATEFUL_FIX/HARDEN/VALIDATION_REPORT`, `STATIC_DQL_REPORT`, `COMBINED_STREAMING(+SWEEP)_REPORT`, `GRAPH_OPTIMIZATION_REPORT`, `GRAPH_OPT_INTEGRATION_REPORT`, `INFERENCE_ENG_REPORT`, `LATENCY_SWEEP_REPORT`), benchmarks/rankings (`LIBRI_FULL_BENCH(+SMART)_REPORT`, `EARNINGS22_AA_REPORT`, `MODEL_RANKING`, `RANKING_AFTER_FULL_LIBRI`, `GLOBAL_RANKING_EXTERNAL_ASSESSMENT`), display/view (`PROVISIONAL_DISPLAY_REPORT`, `FORMATTING_VIEW_REPORT`, `STRUCTURAL_LAYOUT_REPORT`), waves (`WAVE9_*` ×9, `WAVE10_*` ×6, `WAVE11_*` ×7, `WAVE12_RESEARCH_REPORT`, `WAVE14_RESCUE_REPORT`), and the three big syntheses (`FROST_ASR_DEEP_RESEARCH_MONOGRAPH`, `FROST_ASR_EXTERNAL_RESEARCH_AUDIT`, `FROST_ASR_INVENTIONS_RESEARCH_DIGEST`). Wave-13 research: `docs/wave13_research/01_error_anatomy.md` … `13_novel_mechanisms_lab.md` (13 files; untracked at snapshot, treated as sources).

**Results JSON (headline anchors):** `results/libri_full_bench_fixed.json` (committed baseline), `results/libri_full_bench_smart.json`, `results/libri_full_bench.json` (pre-fix provenance only), `results/earnings22_aa_bench.json`, `results/earnings22_aa_bench_offline.json`, `results/earnings22_aa_bench_u20h.json`, `results/earnings22_aa_bench_u22h.json`, `results/earnings22_aa_rescue_v1.json`, `results/earnings22_aa_rescue_official.json`, **`results/earnings22_aa_digit_v1.json`**, **`results/earnings22_aa_digit_official.json`**, plus wave tables (`results/wave9_*`, `wave10_*`, `wave11_*`, `latency_sweep_*`, `combined_stream_eval_*`, `dql_static_*`, `kvcache_*` families) — §3 cites the specific file per number.

**Code:** `frost/stream/stateful_encoder.py` (engine; defaults §2/§8.7), `frost/view/itn.py`, `frost/view/structure.py`, `frost/frontend/`, `frost/wer.py`; harnesses `experiments/full_libri_bench.py`, `experiments/earnings22_aa_bench.py`, `experiments/earnings22_aa_offline_baseline.py`, `experiments/score_earnings22_official.py`, `experiments/stateful_stream_cli.py`, `experiments/stateful_live_server.py` (+ `web_ui/`); tests `tests/` (shipped suite 162 passed at `8139a4a`; post-sprint: 160 passed in the full run, 3 model tests passed individually after memory errors, 1 graph-transform SerializeToString MemoryError under 3.5 GB free host RAM — see §8.7). Model weights are **not** in the repo (`models-native/parakeet06b-v2/`, git-ignored).

**Temp (non-archival, machine-local):** `%LOCALAPPDATA%\Temp\opencode\wave13_work\` (raw sprint scripts/results/parts incl. digit ckpt/logs; durable report + summary JSON copies are committed under `docs/wave13_sprint/`; scripts under `experiments/wave13_sprint/`), `wave14_*` rescue artifacts, per-utterance regression JSONLs (`results/regression/…` committed copies where they exist), Wave-12 `wave12/` harness primitives referenced by H01. Anything only in temp must be re-run to be re-cited after a machine reset.

---

## 12. Glossary + sources

**Glossary.** *A* lookahead frames; *Q* core (committed) frames/chunk; *L* left attention window; *W* bounded KV-cache window; *E* window frames = Q+A. *U24/U20H/…* named operating points (§2.5/§4.3). *Z1* tail-cancelled speech-active zero-token collapse detector. *fz* first zero chunk of a collapse. *QUARANTINE* post-rescue mean-halo replay mode. *DQL* dynamic quantization levels (per-chunk int8 scales). *LinPos* relative-position projections (cached/pre-transposed/trimmed by graph opts). *IAR* anchored per-layer linear activation correction. *OASR* Open ASR (HF) official components; *dw* duration-weighted (AA method). *pp* percentage points. *T1-A* 500-utt fixed-hash LibriSpeech subset incl. all 31 collapses. *sample282* 31 collapses + 251 non-fallback. *LOPO* leave-one-parent-out (Earnings22 parents). *RTF* wall/audio seconds (lower faster).

**Primary sources for this compendium** (every quantitative claim above traces to one of these; see §0.1 labels): `README.md`; `docs/CHECKPOINT_STATE.md`; `docs/FROST_ASR_EXTERNAL_RESEARCH_AUDIT.md`; `docs/FROST_ASR_DEEP_RESEARCH_MONOGRAPH.md` (Report 1, audited — §7); `docs/FROST_ASR_INVENTIONS_RESEARCH_DIGEST.md` (Report 2); `docs/wave13_research/01..13`; wave reports `docs/WAVE9_*.md`…`WAVE14_RESCUE_REPORT.md`; engine lineage in §11; `results/libri_full_bench_fixed.json`, `results/libri_full_bench_smart.json`, `results/earnings22_aa_rescue_official.json` and siblings; sprint reports under `%LOCALAPPDATA%\Temp\opencode\wave13_work\` (§8); code `frost/stream/stateful_encoder.py`, `frost/view/itn.py`, harnesses in §11. Literature cited inside sources (Cache-Aware FastConformer arXiv:2312.17279; TDT arXiv:2304.06795; Nemotron streaming; DEVL; StreamingLLM/H2O) is *reported via* those sources and was not independently re-verified here except where the audit live-checked it (§7.3).

---

## Appendix A. Assembly status (2026-12-22, final check)

This compendium was assembled read-only from the sources in §12 plus the sprint artifacts in §11; no benchmark/inference was run for its initial assembly, and no tracked file was modified for its production. Final update (2026-12-22): the end-to-end Earnings22 digit bench (§8.1) completed with official OASR **7.184/7.203%** (1106 edits, legacy 7.521%), and H01 (§8.6) completed with detector FAIL (5 exact/15 any-fire TP, 40 FP) and oracle replay worse than Wave-14 rescue (57 vs 54 edits) → killed; H02 was not run. No placeholders remain. Reports: `docs/WAVE13_WORK_REPORT.md`; temp artifacts `%LOCALAPPDATA%\Temp\opencode\wave13_work\`.

---

## Appendix B. Wave-15 execution addendum (2026-12-23, in progress)

Execution of `docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md`. Commits: `a47ad26` (Task 0.5 + Task 0.1 views), `93bb891` (Phase 0 anchors + scaffolds), `a12b489` (Task 0.3 + Exp 1C), `b764f34`/`09c2f61` (timing harness + Exp 1D.1 cache, default-off). Reports: `docs/wave15_sprint/`.

**B.1 Task 0.1 — Earnings22 official scores (MEASURED).** Digit final pass: OASR **7.184/7.203%** (1106 edits). Digit + `finance_acronym_view` + `ticker_consensus_view` + `chunk_boundary_view`: **7.112/7.130%** (1095 edits), no parent worse, 12 chunk-level view fires (3 acronym / 8 ticker / 1 boundary, 0 overlap) (`results/earnings22_digit_views_official.json`). Baseline 7.645/7.663% → digit+views is **−0.533 pp pooled** (DERIVED). Paired timing (MEASURED, 40 chunks × 2 reps, 80 pairs): **digit +719.4 ms/chunk mean (+22.66%)**, RTF off 0.15781 → digit 0.19356; digit transcripts identical to the archived bench (`results/earnings22_digit_paired_timing.json`). Phase 0 complete.

**B.2 Task 0.2 — TRUE same-model int8 offline ceiling on full LibriSpeech (MEASURED).** `experiments/offline_libri_bench.py` → `results/libri_full_offline_int8.json`, 5,559/5,559 utts verified (`results/libri_full_offline_int8_verify.json`), 10.745 h audio, 40.9 min model wall, RTF **0.0634** (enc 0.0581 / dec 0.0035), 0 empty hyps, 0 fallbacks. Whisper-proxy WER: **1.6943% clean / 3.2021% other / 2.4471% combined** (CER 0.8434%; macro 3.1383%); `frost.wer` **2.6766%** combined; OASR-component **2.0795%** combined (I188/D167/S1846; clean 1.3472%, other 2.8141%; not a leaderboard submission). Versus NVIDIA's published fp32 card (1.69/3.19%) the int8 penalty is within noise (DERIVED +0.004/+0.012 pp). Track A streaming gaps to this anchor (DERIVED, Whisper proxy): pure 3.1595% = **+0.7124 pp**, effective 2.7296% = **+0.2825 pp**, smart 2.5349% = **+0.0879 pp**, rescue projection 2.7343% = +0.2872 pp.

**B.3 Task 0.3 — clean test checkpoint (MEASURED).** Full `pytest tests -q`: **184 passed in 268.64 s**, 0 failures (quiet host; the earlier graph-transform `MemoryError` did not recur) (`docs/wave15_sprint/task03_pytest.md`).

**B.4 Task 0.4 / O-01 — full-Libri rescue + free feature dump (MEASURED, PASS).** `experiments/full_libri_bench.py --final-pass off --rescue auto --feature-dump …`, 5,559/5,559 utts, 129.2 min wall → `results/libri_full_rescue.json`. Combined Whisper-proxy effective **2.73429%** (2894/105,841; clean 1.87% / other 3.60%), `frost.wer` 3.0949%, RTF 0.19374 streaming-only, **0 whole-file fallbacks**, 31 rescued utts / 32 events, pure==effective on all rows. Gates all PASS: fallbacks 0 ≤1; effective ≤2.75% and exactly the 2.7343% projection; **0 regressions on all 5,528 non-fallback utts** (0 text diffs vs archived baseline; +5 edits net only on the 31 previously-fallback utts, +0.0047 pp) (`results/libri_full_rescue_verify.json`). Feature dump: **32,995 chunk rows** (13 MB temp JSONL) with real join stats, ready for Exp 3D (`docs/wave15_sprint/task04_libri_rescue.md`).

**B.5 Task 0.5 — normalizer generalization (MEASURED).** `RunningNormalizer.set_encoder_geometry` for any (Q,A), bit-exact legacy U24/U20H/U22H/M8/U8 schedules, read-only `preview_normalize(raw_mel_tail, blend_tail=False)` + `stats_snapshot()`; 5 tests (`docs/wave15_sprint/task05_normalizer.md`).

**B.6 Phase 1 first measurements.** Scaffolds as above, plus: **Exp 1A (MEASURED)** — Libri90 WER(h) = h0 15.64 / h6 **16.73** / h8 12.65 / h12 7.53 / h16 **5.06** / h20 3.28 / h23 2.93 vs committed **2.5302%**; the pre-registered free-h6-preview gate is **NO-GO**, h16 is the earliest ≤5.5% horizon; spec decode 5.61 ms/chunk (`results/exp1a_lookahead.json`, `docs/wave15_sprint/exp1a_results.md`). **Exp 1B (MEASURED)** — MT-KV committed spine **bit-exact vs U24 on 102/102 rows** (12 canaries + Libri90; maxabs 0.0, 0 token diffs, Libri90 2.5302%), 0 fallbacks/rescues/empties; **speed gate NOT met**: unoptimized probes make e2e RTF 0.6093 vs U24 ~0.19 (probe encode = 75% of encoder seconds), and paced TTFT/mutable-lag clocks are not yet measured (`results/mtkv_canaries.json`, `results/mtkv_libri90.json`, `docs/wave15_sprint/mtkv_results.md`). `frost/stream/local_agreement.py` Exp 1C policy (23 tests; parameters HYPOTHESIS). `frost/stream/relpos_slice_cache.py` + default-off `relpos_single_max` integration (8 tests) with `experiments/exp1d_parity.py` ORT gate (14 pure tests; ORT result pending at addendum update). Phase 2 harnesses pre-built: Exp 2A/2B (33 tests), Exp 2C tail-4 logit penalty + late-layer temperature transforms with virtual Mean-KV explicitly BLOCKED, Exp 2E negative control (14 tests).

**B.7 Phase 2 measurements + MT-KV speed recovery (MEASURED).** Exp 2A **KILL** (all 8 tail-pad variants worse/neutral at h6; committed spine exact) (`results/exp2a_tailpad.json`). Exp 2B DIAGNOSTIC: mean-halo 7.416% vs zero-pad 8.049% h6, 258/258 U24 parity exact; reflect/damped/per-layer variants BLOCKED with structural reasons (`results/exp2b_pad_zoo.json`). Exp 2E negative control: Q4/A4 zero-pad 82.94% WER / 11-of-12 collapse; mean-halo rescues tokens (best 7.94% Q8/A6) but not collapse tails; MT-KV h6 preview poor on canaries (27.57%) while its committed spine stays exact (`results/exp2e_tiny_canaries.json`). **H14 (chunk-0 A16+mean-halo → steady A24 zero-pad): Libri90 2.3577% vs U24 2.5302% (41 vs 44 edits, 0 collapses, PASS), long-47 2.4185% (1/47 collapse), canaries 2.8037% (0 kill-key events) — first configuration more accurate than U24 on Libri90; candidate, not promoted** (`results/exp2e_h14_*.json`, `docs/wave15_sprint/h14_results.md`). **MT-KV + relpos_single_max: RTF 0.6093 → 0.45436 (−25.4%) with 90/90 bit-exact parity**; remaining gap is probe re-encode, not position projection (`results/mtkv_libri90_single_max.json`). Exp 1D.1 ORT gate PASS: 726 chunks bit-exact, 460/461 prefix misses eliminated (`results/exp1d_relpos_parity.json`). Full pytest checkpoint after all Wave-15 harnesses: **282 passed** (2:32).

*End of compendium.*

