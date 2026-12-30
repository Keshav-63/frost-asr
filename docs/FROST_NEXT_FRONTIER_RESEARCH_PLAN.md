---
title: "FROST-ASR — Next-Frontier Research & Execution Plan"
subtitle: "Achieving Sub-Second / ~500 ms Lookahead Streaming with Offline-Equivalent Accuracy — Training-Free on Frozen Parakeet-TDT-0.6B-v2"
base_compendium: "docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md"
snapshot_commit: "8139a4a3d596a82bd07188198ab85f6c5f1b1c6b (+ uncommitted working tree as of 2026-12-22 21:40 IST)"
reference_cpu: "Intel Core i3-1115G4 (2C/4T, Tiger Lake AVX-512 VNNI), 8 GB RAM, Windows, ORT 1.22.0, threads=2"
audience: "Autonomous coding/research agent executing experiments end-to-end"
status: "Executable master plan. All projected gains and untested architectures are explicitly labelled DERIVED or HYPOTHESIS until measured."
---

# FROST-ASR — Next-Frontier Research & Execution Plan

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

> **Read this first (Agent Contract):** This document is your self-contained execution blueprint. It builds directly on [FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md) and **does not repeat closed negative experiments**. Every phase specifies: **hypothesis, exact math, exact repo files/lines, minimal implementation sketch, benchmark sets, pre-registered pass/kill gates, runtime budget, and exact JSON schema**. Never violate the hard constraints in §1, never mix scorers/normalizers (§1.2), and never claim an unmeasured projection as a result.

---

## 0. Executive Thesis — Breaking the "500 ms vs. Offline Accuracy" Trilemma

### 0.1 Why the existing roadmap hit a ceiling

The compendium and Wave-13 `05_500ms_latency_frontier.md` proved one mathematical fact:

- **Single-pass immutable commit** at `A = 6` (`480 ms` lookahead) *cannot* match offline accuracy on a frozen full-context FastConformer (`Parakeet-TDT-0.6B-v2`).
  - Depthwise conv (`k=9`, radius `4`) zero-pads 4 future taps at every layer → corrupted suffix grows `4(l+1)` frames per layer → **87.5% of `(core_row, layer)` pairs are contaminated at `A=6`** (exact conv cone requires **`A = 96` frames = `7.68 s`**).
  - Attention is global and future-seeking: **162/192 heads** have `R98 ≥ 25` frames (`2.0 s`), average future mass is **30.8%**, and **16.4%** lies beyond `+8` frames.
  - Worse, every prior low-`A` test (`Q16/A8`, `Q8/A8`, `M4`, `U8`, `Q16/A16`) **wrote corrupted `A < 24` K/V and conv states permanently into the cache** — causing recursive L0→L23 **cache poisoning** and collapse (e.g., `A16` zero-pad collapsed 8/27 long clips; `M4` hit 16.06%; `A0` hit 51.82%).

### 0.2 The overlooked architectural breakthrough

Wave-13 treated **"single-pass immutable"** and **"U24's `0.146 RTF` budget"** as fixed laws. **Neither is required by the user's goal:**

1. **Your CPU is 85.4% IDLE during real-time streaming** (`e2e RTF = 0.146` on a 2-core i3-1115G4 means 1,000 ms of wall budget uses only 146 ms of compute!).
2. **Nobody in Waves 1–14 ever decoupled the *displayed frontier horizon* (`A_min = 4–6`, `320–480 ms`) from the *committed KV/conv cache horizon* (`A_commit ≥ 24`, up to `A_commit = 96` full conv-cone exactness!).**
3. **Nobody in Waves 1–14 ever measured:**
   - **Same-model int8 offline WER on full LibriSpeech** (5,559 utts) — our true target ceiling!
   - **Horizon accuracy `WER(h)` for `h ∈ {4, 6, 8, 12, 16, 20}` under an *unpoisoned* clean spine KV cache** (no recursive cache poisoning!).
   - **`Q=32, A=96` (`E=128`)** — **100% 24-layer conv-cone exactness** at an extrapolated **enc RTF ≈ `0.177` (DERIVED)** (only ~1.32× U24, zero normalizer wait because `gcd(8×32, 128) = 128`!).
   - **Mid-utterance synthetic fade-to-noise-floor padding** past real `A=6` frames (pushing zero-pad 16–24 frames away from active speech inside ephemeral probes!).
   - **Virtual mean-key future-mass absorption / soft tail-4 logit dampening** for missing future keys at `A=6`.
   - **Mutable-Tail KV Staging (MT-KV)** — one single ORT session, **0 extra RAM**, **bit-exact U24 (or A96!) commits**, progressive self-refinement every `320 ms`, and **`~0.48–0.80 s` steady mutable lag (~`0.95 s` TTFT vs U24's `3.46 s`)** at **`~0.44–0.49 RTF` DERIVED** on the 2-core i3!
   - **Pause-anchored Rolling DEVL Exact Verification + Cross-Turn Welford Carry** — bringing final text to **100% offline-equivalent accuracy mid-call** (not only at end-of-call!).

### 0.3 Architecture overview (Target Track A System)

```text
16 kHz mono audio
  │  StreamingLogMel (128-bin, 10 ms hop, Slaney)
  ▼
Two-View Block-Causal Welford Normalizer
  ├─ Spine view (exact 128/192/256/320/+128 blocks; zero drift, bit-exact U24/Q32A96)
  └─ Ephemeral tail view (read-only copy of spine Welford stats over pending frames; zero wait!)
  ▼
ONE frozen Parakeet-TDT-0.6B-v2 int8 ONNX ORT session (in-memory graph surgery + H19 disk cache)
  ├─ Immutable Clean KV/Conv Spine [0 .. s-1]   (promoted ONLY when future >= A_commit: 24, 48, or 96)
  └─ Mutable Ephemeral Frontier [s .. now]      (Q_tick=4 = 320 ms cadence, A_min=6 = 480 ms lookahead)
       • probe ticks (E < E_commit): halo_scale=1.0 (+ best Phase-2 boundary fix), fresh z_spine fork
       • commit tick (E == E_commit): exact spine promotion (bit-exact U24 or exact-cone Q32A96!)
       • K/V and conv_state past s NEVER pollute Immutable Spine!
  ▼
Three-Clock Output Stream
  ├─ Clock 1 (Fast mutable ~0.5–0.8 s lag, TTFT ~0.8–1.0 s): progressive frontier + optional micro-agreement
  ├─ Clock 2 (Settled immutable spine ~1.9–3.1 s lag): exact U24/A96 + H01/H02/H06 collapse defense
  └─ Clock 3 (Exact-verified at VAD pause / EOS): H16 normalizer-aware DEVL pass → == offline accuracy
```

### 0.4 Fresh repo delta since the compendium snapshot (CRITICAL)

Before starting Phase 0, note what changed *right after* the compendium was written:
- `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work\earnings22_digit_bench.json` **finished at `2026-12-22 21:40:18`** (log: `earnings22_digit_detached.log`):
  - **MEASURED legacy Whisper pooled:** **`7.521%`** (`1158 / 15,396` edits) — **matches the checkpoint rescore `7.521%` to 3 decimals!**
  - **MEASURED legacy Whisper dw (AA method):** **`7.525%`** (pure streaming `8.885%`).
  - `text_source_counts`: `streaming=180`, `fallback_whole=64`, `final_pass_whole=97` (`161` passes total).
  - Contended host timing: `wall 26.5 min`, `e2e RTF 0.2301`, `enc RTF 0.1685` (do NOT quote as clean RTF — baseline was `0.1556 / 0.1330`).
  - **Still pending:** official OASR-component scoring of `earnings22_digit_bench.json` via `experiments/score_earnings22_official.py` (expected `7.184% / 7.203%` ±0.02 pp) → **Phase 0.1**.
- Uncommitted working-tree modifications exist on top of `8139a4a`: `frost/stream/stateful_encoder.py`, `frost/view/itn.py`, `experiments/earnings22_aa_bench.py`, `experiments/full_libri_bench.py`, `tests/test_itn.py`, `tests/test_stateful_encoder.py`. (Untracked: `desktop/`, `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md`, `docs/wave13_research/`.)
- Local models present in `models-native/`: `parakeet06b-v2` (int8 ONNX), `parakeet110` (int8 ONNX), `zipformer-en-20m` (int8 ONNX), `silero_vad_v5.onnx`. (`Parakeet-Unified-en-0.6B` and `Nemotron-Speech-Streaming-en-0.6B` are NOT currently downloaded.)

---

## 1. Tracks, Hard Constraints, Metrics & Guardrails

### 1.1 Track Separation (never blur claims across tracks)

| Track | Definition | Counts as "training-free conversion of frozen offline model"? |
|---|---|---|
| **Track A (Primary)** | Single frozen `Parakeet-TDT-0.6B-v2` int8 ONNX, **zero gradient updates, zero learned weights, zero extra ASR models** (Silero VAD permitted as lightweight segmenter). | **YES — primary deliverable.** |
| **Track A+ (Zero-Grad Calibration)** | Track A + closed-form linear algebra (`PCA-VAR`, `I + C_h` anchored ridge) fit on speaker-disjoint offline train activations. Zero backprop, zero GPU. | **YES, with disclosure** ("closed-form activation calibration, no gradient training"). |
| **Track B (Zero-Training Comparators)** | Multi-model (`EOU-120M` + `v2`) OR base-model swap to trained streamer (`Parakeet-Unified-en-0.6B` reverse-Frost cache surgery, `Nemotron-Streaming`). | **NO — comparator / track change.** Report separately, never merge into Track A headlines. |
| **Track C (Out of Scope)** | Minimal LoRA / causal-adapter fine-tune (like Typhoon's brief fine-tune). | **NO — forbidden unless project owner explicitly lifts the constraint after Track A gates complete.** |

### 1.2 Mandatory Metric Contract (every experiment JSON must report these)

**Never mix the 4 scorers or the 2 normalizers:**
1. **Scorers:** (a) Legacy Whisper proxy (`EnglishTextNormalizer` + `frost.wer` Levenshtein), (b) Official OASR components (`huggingface/open_asr_leaderboard@fc2f8dd5a42b` + `kaldialign`, `merge_compounds=True` via `experiments/score_earnings22_official.py`), (c) AA-method duration-weighted OASR (explicitly NOT an AA-WER v2.2 submission), (d) `frost.wer` (never compare to OASR/Whisper).
2. **Normalizers:** `running` (causal block-Welford, live/benchmark default) vs `utterance` (whole-file pop-norm, parity only). Always print which one was used.
3. **Five Latency Clocks (mandatory for any sub-second / MT-KV experiment):**
   - `ttft_s`: time from audio `t=0` to first non-empty displayed token (state tick quantum, e.g. `100 ms`).
   - `mutable_lag_p50_s` / `mutable_lag_p95_s`: wall time from spoken frame `t_s` to first display of token emitted at `t_s` (and steady-state per-token age at refresh).
   - `token_survival_rate` & `flicker_rate`: fraction of mutable tokens emitted at horizon `h` that match the settled spine/offline transcript without edit; total word-level revisions (`ins+del+sub`) per 100 finalized words.
   - `spine_lag_p50_s` / `spine_lag_p95_s`: lag of immutable committed tokens (no further streaming revisions unless rescue/DEVL).
   - `eos_finalize_s`: wall time from `finish()` (or VAD EOS) to final verified text (distinguish `final_pass=off` vs `auto`/`smart`/`digit`/pause-DEVL).
4. **Accuracy & Safety:** report `pure_streaming` WER, `effective` WER, `fallback_count`, `rescue_count`, `empty_count`, `loop_count` (repeat `n ≥ 4`-gram detector!), and `per_parent` spread on Earnings22.
5. **Compute & Memory:** `e2e_rtf`, `enc_rtf`, `dec_rtf`, `probe_rtf`, `verify_rtf`, `chunk_ms_{mean,p50,p95,max}`, `peak_rss_mb`, `steady_rss_mb`, `cold_start_s`, plus `contention_flag` (quote paired alternating deltas for speed claims, never raw contended wall RTF!).

### 1.3 Hardware, Serialization & Code Anchor Rules

- **One encoder ORT session at a time** (8 GB RAM laptop — parallel builds hit `MemoryError`, e.g., `earnings22_digit.log`). Always acquire `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir lock, 5 s poll, 30 s heartbeat, stale > 15 min break).
- **Pin ORT `1.22.0` (or `≤ 1.24.4`).** Do NOT upgrade to ORT `1.25–1.27` (~1.75× INT8 CPU regression, Wave-13 doc 08). Use `intra_op=2, inter_op=1, sequential, arena+mem_pattern ON` on the 2C/4T i3.
- **Standing 12-clip Canary Gate** (run before any full bench; ~3–4 min audio, < 2 min wall):
  - `known:1008`, `known:1533`, `known:1701`, `known:567`, `known:1029`, `known:1455`, `known:1790`, `known:258`, `test-clean_long:319`, `test-other_long:354`, `test-other:2702`, `test-clean:1630`.
  - Any **new** collapse, empty output, or 4-gram repetition loop = immediate **STOP** for that config.
- **Benchmark Pools (keep disjoint!):**
  - Canaries (12 clips) → quick gate.
  - `Libri90` (60 clean + 30 other, 626.8 s) + `long-27` / `long-47` (692.8 s) + `TV` (43.4 s) + `Monsoon6` (36.8 s) → screen.
  - `sample282` (31 collapse + 251 non-fallback) & `T1-A` (500 utts incl. all 31 collapses) → validation.
  - `Earnings22-Cleaned-AA-chunked` (341 chunks, 6 parents, 15,396 ref words, 115.0 min) → finance/noisy/long-chunk validation (always use LOPO across the 6 parents when fitting any threshold!).
  - Full `LibriSpeech` (5,559 utts, 10.745 h) → **default promotion gate ONLY**.
- **Verified code anchors in `frost/stream/stateful_encoder.py`:**
  - `MIN_SAFE_LOOKAHEAD = 20` (L308), `DEFAULT_GRAPH_OPTS` (L325), `RESCUE_*` constants (L451–457).
  - `STREAM_CONFIGS` (L506), `LinPosCache` (L986), `LinPosTrimmer` (L1136), `single_shot_encode` (L1686).
  - `IncrementalTDT` (L1810, `snapshot_state` L1840 / `restore_state` L1852).
  - `RunningNormalizer` (L2146, `set_encoder_geometry` L2185).
  - `CollapseDetector` (L2405, `snapshot_state` L2448 / `restore_state` L2457).
  - `StatefulParakeetEncoder` (L2547, `snapshot_state` L2775 / `restore_state` L2790, `feed_mel` L2829, `finish` L2846, `_run_chunk` L2950).
  - `StatefulParakeetSession` (L3183, `feed_audio` L3929, `feed_mel` L3951, `finish` L4335).
  - Views: `frost/view/itn.py`. Official OASR scorer: `experiments/score_earnings22_official.py`.
- **Evidence labelling:** tag every written claim `MEASURED`, `DERIVED`, `HYPOTHESIS`, or `not measured`. Archive winning scripts/JSONs into `experiments/` and `results/` (never leave archival results only in `%TEMP%`).

### 1.4 Absolute Do-Not-Retry Blocklist (Closed Negatives)

Do **NOT** spend compute re-testing any of these unless its exact reopening ingredient is supplied:
- FFN lookahead skip/freeze or dead-unit pruning (`C-01`, `C-25`).
- Halo-pyramid shrinking windows (`C-02`), 2-block wavefront (`C-03`), chunk reuse `r8` (`C-04`).
- Static DQL / envelope DQL / SmoothQuant / residual-quant / fp16-KV / KV codecs / decoder-joiner fp32 (`C-05`..`C-09`, `C-24`).
- Attention sink (`sink16`) — oldest key mass is 0.35% (`C-08`).
- Greedy TDT tweaks, naive beam, or **H15 corrected TDT beam** (killed: ≤1 edit saved, 0 on whole117; only reopen with external LM fusion!).
- BO-CMVN as implemented (failed sil3/sil6 gate + regressed test-other `+0.30..+0.37 pp`).
- Rare-word consensus canonicalization, boundary dedup, ROVER/medoid (`C-17`..`C-19`).
- Unanchored ridge / diagonal affine / logit-bias maps (`C-23`).
- Bare `recent-4 mean` (`0.831` MSE), `recent-2` (`0.943`), or `persistence` (`1.068`) conv pads — already proven worse than `window mean` (`0.690`).
- **Always-on** `mean halo` on Earnings22 effective WER (`+0.19..+0.28 pp` regression) or **always-on** `IAR` (`+0.034 pp`, 5/47 clips changed).
- Naive `Q16/A16` zero-pad or `Q8/A24` / `Q12/A24` as defaults (`C-14`, `C-15`).
- Reporting `smart` contended RTF `0.2445` or Report-1 uncached rel-pos counterfactuals (`30–96%` MACs — actual solved cost is `0.83%` of `24.12 GMAC`).

---

## 2. Phase 0 — Close Open Bookkeeping & Lock True Baselines

**Goal:** Eliminate every blind spot before building new architectures.
**Budget:** ~2.5–3 h wall (mostly unattended batch runs; Tasks 0.1 + 0.3 + 0.5 take < 15 min).

### Task 0.1 — Official OASR score + paired timing for finished `earnings22_digit_bench.json`
- **Action:**
  1. Run `experiments/score_earnings22_official.py` against `%LOCALAPPDATA%\Temp\opencode\wave13_work\earnings22_digit_bench.json`. Verify OASR pooled/dw against checkpoint rescore (`7.184% / 7.203%`, `1106` edits, all 6 parents improved).
  2. Score **`digit + §8.2 views`** (`finance_acronym_view` + `ticker_consensus_view` + `chunk_boundary_view`) on the *same* `earnings22_digit_bench.json` texts (previously unmeasured!). Never add deltas by hand.
  3. Run a clean **paired alternating 40-chunk timing check** (`final_pass="off"` vs `"digit"`, 2 reps, same quiet window) to measure true `digit` RTF overhead (do not quote the contended `0.2301`).
- **Pass:** OASR matches `7.184% / 7.203%` within `±0.02 pp`; archive JSON to `results/earnings22_digit_bench.json` + `results/earnings22_digit_official.json`.
- **Kill/Debug:** If OASR differs by `> 0.02 pp` from rescore, diff the 97 `final_pass_whole` texts against `earnings22_aa_offline_bench.json` to catch a normalizer/gate wiring bug.

### Task 0.2 — Measure the TRUE Same-Model Int8 Offline Ceiling on Full LibriSpeech
- **Why critical:** Today we compare Frost U24 against NVIDIA's published *fp32* offline `1.69% / 3.19%` (`~2.44%` combined). **Int8 offline on full LibriSpeech (5,559 utts) has NEVER been measured!** Every "same accuracy as offline" claim needs this exact anchor.
- **Action:** Add/run `experiments/offline_libri_bench.py` using `single_shot_encode` (exact same unmodified `encoder.int8.onnx` + `decoder/joiner.int8.onnx`, `utterance` norm AND optionally check `running`-norm whole-file on `T1-A` in Phase 3C).
  - Checkpoint per-utterance JSONL (`id, ref, hyp, wer, edits, audio_s, enc_s, dec_s`).
  - Score with **Whisper proxy**, **`frost.wer`**, and **OASR components**.
- **Budget:** ~45 min at `~0.07 RTF` on 10.745 h.
- **Output:** `results/libri_full_offline_int8.json` — defines the exact **Track A `0.00 pp` target gap**!

### Task 0.3 — Re-run full pytest suite & create clean git checkpoint
- **Action:** Run `pytest` across `tests/`, record exact pass count (replace stale `162` note), commit or branch cleanly so Phase 1–4 diffs isolate cleanly against verified baselines.

### Task 0.4 — `O-01` Full-LibriSpeech `rescue="auto"` validation (with free feature dump!)
- **Action:** Run `experiments/full_libri_bench.py --final-pass off --rescue auto` with fresh checkpoint.
  - **Free bonus:** piggyback lightweight numpy logging of per-chunk `(chunk_idx, n_tok, raw_mel_max_db, final_frame_norm_mean, joiner_p_blank_mean, token_logprob_mean)` into a sidecar JSONL (`0 ms` ORT overhead!) so Phase 3D (`H01` + `H04`) gets all **32,995 chunks** for free!
- **Budget:** ~95 min wall.
- **Pass:** `fallbacks ≤ 1`, effective Whisper `≤ 2.75%` (DERIVED projection: `2.7343%`), `0` regressions on the 5,528 non-fallback utts.
- **Kill:** `fallbacks > 5` OR effective `> 2.80%` → diagnose failed utterance(s) before promoting rescue.

### Task 0.5 — Generalize `RunningNormalizer.set_encoder_geometry(core_q, lookahead)`
- **Where:** `frost/stream/stateful_encoder.py:2185`.
- **Action:** Add **both**:
  1. General stride/first-window alignment helper for any `(Q, A)` (so `delta_norm(c) == 0` for `Q ∈ {2,4,8,12,16,20,24,32}` and any `A ∈ {4,6,8,16,20,22,24,32,48,64,96}`).
  2. **Read-only ephemeral normalization method** `preview_normalize(raw_mel_tail)` that applies the current `(count, mean, m2)` (optionally blended with `raw_mel_tail` stats without mutating `self.count / self.mean / self.m2 / self._pending`) — **this is the zero-wait, zero-drift normalizer needed by MT-KV in Phase 1B!**
- **Pass:** Unit tests prove (a) U24, U20H, U22H, M8/U8 produce **bit-identical** outputs vs before, (b) `delta_norm == 0` for all target `(Q, A)`, (c) `preview_normalize` never mutates spine state.
- **Budget:** ~10 min, zero ORT.

---

## 3. Phase 1 — BREAKTHROUGH #1: Clean-Cache Ultra-Low-Latency Streaming (`MT-KV` + Free Lookahead Decode)

**Goal:** Drop user-perceived token latency from U24's **`2.52 s` mean / `3.46 s` TTFT** down to **`~0.48–0.85 s` mutable lag / `~0.8–1.0 s` TTFT**, while keeping **0.00 pp regression (bit-exact U24/A96!)** on committed spine tokens — **zero training, single frozen int8 ONNX session, zero cache poisoning**.

### Exp 1A — Free Lookahead-Row Speculative Decode + Clean-Spine Horizon Curve (`WER(h)`)
- **Why first:** Zero encoder cost, < 15 min total, answers a question **never measured in Frost history**: *when left KV (`L=128`) and earlier uncommitted rows are clean (`A=24` spine), what is the exact accuracy of tokens emitted at lookahead `h ∈ {0, 2, 4, 6, 8, 12, 16, 20, 23}` frames (`0–1.84 s`)?*
- **Exact mechanism:**
  - In `StatefulParakeetEncoder._run_chunk` (`L2950`), `out` has shape `(1, 1024, E)` (`E=40`). Currently line 3051 slices `out[0, :, :core]` and **discards `out[0, :, 16:40]`**!
  - Expose optional `return_lookahead_frames=True` (zero extra ORT ops; slice `out[0, :, core:]`).
  - After committing core frames `0..15` with `IncrementalTDT`, snapshot `z_core = tdt.snapshot_state()`, run `tdt` speculatively over lookahead rows `16..39` (recording per-token frame index `j ∈ [16..39]` and horizon `h = 39 - j`), then `tdt.restore_state(z_core)`!
- **Eval:** `Libri90` + `long-27` + `TV` + `Monsoon6` (running norm, single U24 pass).
- **Metrics:** (1) `WER(h)` at cutoffs `j ≤ 39−h` for `h = 0, 2, 4, 6, 8, 12, 16, 20`; (2) token survival % against next chunk's committed tokens (and against whole-file offline); (3) extra decode ms/chunk (expect `< 3 ms`).
- **Pre-registered Go/No-Go:**
  - This is a diagnostic measurement + potential free feature. If tokens at `h = 6` (`480 ms`!) achieve `≤ 5.5%` WER on Libri90 **even before MT-KV**, lookahead-row decode ships immediately as a **free zero-RTF preview**! Regardless of outcome, its `WER(h)` curve directly calibrates `A_min` in Exp 1B.

### Exp 1B — Mutable-Tail KV Staging (`MT-KV`): Clean Spine + Ephemeral Frontier
- **Exact Two-Zone Cache Design:**
  - Maintain **Immutable Clean Spine** at frame index `s` (`_conv_state_spine`, `_past_key_spine`, `_past_value_spine`, `_sub_cache_spine`, `_tdt_spine`, `RunningNormalizer` spine state).
  - Advance in fine ticks of `Q_tick` frames (primary: **`Q_tick = 4` = `320 ms`**; ablations: `Q_tick = 8` = `640 ms` and `Q_tick = 2` = `160 ms`), emitting provisional tokens down to lookahead **`A_min = 6` (`480 ms`)** (sweep `A_min ∈ {4, 6, 8, 10, 12}`).
  - **Steady-state cycle for `MT-KV(Q_tick=4, Q_commit=16, A_commit=24, A_min=6)`** (period = `1.28 s`, 4 ticks):
    - Tick `t_0` (`+4` frames past `s + 24`): buffer `[s .. s+28)`, `E = 28` → **ephemeral probe** (`halo_scale = 1.0`, `mask = chunk_full`, **DO NOT update spine KV/conv/TDT!**). Read out provisional rows `[s .. s+22)` (rightmost emitted row has **`6 × 80 = 480 ms` lookahead!**).
    - Tick `t_1`: `E = 32` → ephemeral probe → provisional rows `[s .. s+26)`.
    - Tick `t_2`: `E = 36` → ephemeral probe → provisional rows `[s .. s+30)`.
    - Tick `t_3`: **`E = 40` (`== Q_commit + A_commit`)** → **COMMIT TICK!** Run with exact spine policy (`halo_scale = 0.0` for exact U24 parity). **Promote rows `[0..15]` to Immutable Spine**, update `_conv_state_spine` from `conv_state_next`, advance `s += 16`, discard mutable rows `[16..39]`, commit `IncrementalTDT` permanently on rows `[0..15]`, optionally run Exp 1A speculative tail on `[16..39]`!
  - **Warmup (`s == 0`, before first `40` frames arrive):**
    - Run ephemeral probes at `E = 10, 14, 18, 22, 26, 30, 34, 38` (`sub_start = 0`), emitting rows `[0 .. E - 6)` — **first provisional token lands at `E = 10` (`0.80 s` audio + `~0.08 s` enc + `~0.05 s` tick ≈ `~0.93 s` TTFT, 3.7× faster than U24's `3.46 s`!)**.
    - (Variant for ultra-fast TTFT: first probe at `E = 8` with `Q_first = 2` → **`~0.77 s` TTFT!**)
  - **Normalizer handling (CRITICAL — avoid `32`-mel drift on spine!):**
    - Use Task 0.5's two-view normalizer: spine commits ONLY consume exact `RunningNormalizer` finalized blocks (`128/192/256/320/+128`), ensuring **bit-exact U24 commit parity**!
    - Probe ticks take `[finalized_mel[s..b_end], preview_normalize(pending_mel[b_end..now])]` (zero wait, zero mutation of spine Welford!).
    - *Ablation:* compare `preview_normalize` using (a) frozen spine `(mean, var)` vs (b) temp-updated `(mean, var)` including `pending_mel` (copy of 2×128 float64 scalars = negligible cost!).
  - **Derived Compute Check (`T(E) = 50.43 + 3.143·E` ms, quiet i3 2T — MUST BE MEASURED!):**

    | Variant (`Q_tick / Q_commit / A_commit`) | Steady `E` sequence | Cycle ms / audio ms | DERIVED enc RTF | TTFT (`A_min=6`) | Mutable lag floor..ceil | Spine lag |
    |---|---|---:|---:|---:|---|---|
    | `U24` baseline | `40` | `176 / 1280` | `0.138` (`0.134` meas) | `3.46 s` | n/a | `1.92–3.12 s` |
    | `MT-KV (8 / 16 / 24)` | `32, 40` | `327 / 1280` | **`0.256`** | `~1.25 s` | `0.48–1.12 s` (+proc) | `1.92–3.12 s` |
    | **`MT-KV (4 / 16 / 24)` (Primary)** | `28, 32, 36, 40` | `629 / 1280` | **`0.492`** (~`0.44` real?) | **`~0.93 s`** | **`0.48–0.80 s`** (+proc) | `1.92–3.12 s` |
    | `MT-KV (4 / 16 / 20H)` | `24, 28, 32, 36` | `579 / 1280` | **`0.452`** | `~0.93 s` | `0.48–0.80 s` (+proc) | `1.60–2.80 s` |
    | `MT-KV (4 / 4 / 24)` (const shape!) | `28` | `138 / 320` | **`0.433`** | `~0.93 s` | `0.48–0.80 s` (+proc) | **`1.92–2.24 s`** |
    | `MT-KV (2 / 16 / 24)` (4-core target) | `26..40` (mean 33) | `154 / 160` | `0.963` (tight i3) | `~0.77 s` | `0.48–0.64 s` (+proc) | `1.92–3.12 s` |

  - **Implementation:** Build standalone `experiments/mtkv_proto.py` wrapping `StatefulParakeetEncoder` + `snapshot_state/restore_state` (do NOT mutate `stateful_encoder.py` defaults until gates pass!). Also note `Q_commit=4, A_commit=24` MUST pass the 12-canary collapse gate (4× more commit boundaries than `Q=16`!).
  - **NOTE on `E=28,32,36,40` LinPos & IOBinding:** preallocate 4 IOBinding slots keyed by `(E, T_total)` OR use Exp 1D's single-max RelPos slice cache. Check RSS stays `< 2.6 GB` on 8 GB laptop!
- **Eval:**
  1. **Parity check (first!):** On `12-canary + 6-clip + Libri90`, verify committed spine tokens of `MT-KV(4/16/24)` are **100.00% bit-identical** to `U24` (`0` diffs; `maxabs == 0.0` on commit-tick frames — note: check `preview_normalize` never leaked!).
  2. **Speed/Paced check:** 100 ms-tick paced run on `6-clip + TV` → measure all 5 clocks (§1.2), actual `enc_rtf`, `probe_rtf`, `chunk_ms_p95`, backlog growth (must be `0`!).
  3. **Accuracy/Survival check:** `Libri90 + long-27 + TV + Monsoon6` (running norm): measure provisional WER at `A_min ∈ {4, 6, 8, 10, 12}` **vs poisoned `Q16/A8` (`M8 5.00/5.77`, `U8 7.54/7.41`) and poisoned `Q4/A4` (Exp 2E)**!
- **Pre-registered Go/No-Go:**
  - **PASS:** Commit-tick spine **bit-exact** to `U24`; paced `enc_rtf ≤ 0.70` (i3, 2T), zero backlog; `TTFT ≤ 1.1 s`; `mutable_lag_p50 ≤ 0.85 s`; **mutable WER at `A_min = 6` beats poisoned `U8` (`7.54/7.41`) by `≥ 1.0 pp` on Libri90 OR ≥ 80% token survival by `h = 8` (`640 ms`)**!
  - **KILL (`Q_tick=4` too slow on i3):** If `enc_rtf > 0.85` paced on i3, test `Exp 1D` first; if still `> 0.80`, drop i3 default to `Q_tick = 8` (`~0.26 RTF`) and keep `Q_tick = 4` / `Q_tick = 2` for 4-core CPUs.

### Exp 1C — Progressive Commit, Micro-LocalAgreement & Anti-Flicker Policy
- **Hypothesis:** Because every MT-KV tick advances by `320 ms`, each token is evaluated repeatedly at increasing lookahead (`h = 6 → 10 → 14 → 18 → 22 → 24`). Tracking **agreement across consecutive clean-spine ticks** (`LA-2` on tick `t-1` vs `t`, only `320 ms` apart!) lets the UI distinguish **tentative (`~0.6 s`)** vs **visually-locked (`~0.9–1.2 s`, target ≥95% exact survival!)** vs **immutable spine (`1.9 s`)**!
- **Action:** Offline replay on Exp 1B's per-tick token logs (0 ORT!). Sweep:
  - Trailing holdback `k_hold ∈ {0, 1, 2}` tokens or margin threshold `δ`.
  - Consecutive-tick agreement `LA-k ∈ {1, 2, 3}` (remember: unlike Wave-9's *immutable* `LA-2` failure, here `LA-2` ONLY controls *visual lock/style* — the spine still corrects any rare flip!).
- **Pass:** Identify an operating point with **token-survival ≥ 95% at ≤ 1.3 s visual lag** AND **flicker ≤ 10 revisions per 100 words** (down from M8's `22.96%`!).

### Exp 1D — Speed Multipliers Specifically for MT-KV (`~0.49 → ~0.36–0.42 RTF`!)
- **Two exact optimizations (must verify `maxabs == 0.0` before keeping!):**
  1. **Single-Max-`T_total` RelPos Slice Cache (4× less LinPos RAM + zero cache misses across `E=28,32,36,40`!):**
     - Algebraic identity (from `docs/wave13_research/02_component_layer_math_model.md` §2(ii)): `P_T[m] = table[5000 - T_total + m]`.
     - If `P_max` is cached once for `T_max = past_len + E_max`, then for any `E ≤ E_max` (`T_total = past_len + E`), the exact trimmed slice `[0 .. T_total + E - 2]` is:
       `P_T = P_max[:, :, :, (E_max - E) : (E_max - E) + (T_total + E - 1)]` (for `linpos_pt` layout `[1, 8, 128, T_rel]`).
     - **Unit test:** Assert `np.max(np.abs(P_T - direct_compute(T_total))) == 0.0` across all `E ∈ [6..40]`, `past_len ∈ [0..128]`.
  2. **Intra-Cycle `pre_encode` Sharing (`~10%` free speedup per cycle!):**
     - Within one `Q_commit=16` cycle (`E = 28, 32, 36, 40`), ticks `t_0..t_3` share the **exact same first `28` `pre_encode` frames** (only `4` new encoder frames = `32` mel frames arrive per tick!).
     - Combine with **`H10` 6-node DQL-aligned `pre_encode` cache** (Phase 4B) — note that for *ephemeral probe ticks*, even slight DQL drift cannot poison the spine (commit tick `E=40` can still run full uncached `pre_encode` if needed to guarantee canary `319` safety!).
- **Pass:** `enc_rtf` drops `≥ 12%` relative on `MT-KV(4/16/24)`, commit-tick **bit-exact** to `U24`, 12/12 canaries pass.

---

## 4. Phase 2 — BREAKTHROUGH #2: Probe-Specific Boundary Physics at `A = 4..8` (Training-Free Accuracy Push!)

**Goal:** Attack the **residual accuracy gap of the `480 ms` (`A_min = 6`) ephemeral probe** — making the fast displayed tokens as close to "perfect" as mathematically possible without training.
**Harness:** Run ALL experiments inside the **clean-spine `MT-KV` harness from Phase 1B** (NOT poisoned KV!).
**Eval set:** `Libri90` + `12-canary` + `TV` + `Monsoon6` (~8–12 min per variant, running norm). Always report `WER(h)` at `h ∈ {4, 6, 8, 12}`, **revision/flicker rate vs spine**, and **probe-vs-whole hidden cosine / rel-L2** on 10 diagnostic clips.

### Exp 2A — Mid-Utterance Synthetic Silence / Fade-to-Noise-Floor Tail Pad (**UNTESTED!**)
- **Why novel:** `STATEFUL_FIX_REPORT.md` only tested `tail_pad_zeros=True` on the **final chunk**. Nobody ever padded **mid-utterance `A=6` probes** with a natural acoustic decay!
  - Offline Parakeet-TDT *always* ends on silence/noise-floor (where zero-pad conv is exact). Truncating mid-phoneme `480 ms` after speech creates an OOD cliff right at `E-4..E-1`.
  - Appending `P` synthetic frames after real `A_min = 6` mel pushes the conv zero-pad **`P` frames away** (`P = 16` → L0..L3 are **100% conv-clean** on every emitted core row!).
- **Variants (ephemeral probe only; never touches spine!):**
  1. `floor_const(P)`: `P ∈ {4, 8, 16, 24}` frames filled with running causal 5th-percentile frame energy (noise floor estimate, per mel bin).
  2. `exp_fade(P)`: exponential decay over `P ∈ {8, 16}` frames from `mel[:, now-1]` to noise floor (`τ = P/3` frames).
  3. `norm_zero(P)`: `P ∈ {8, 16}` frames of `0.0` in **normalized mel space** (neutral mean, zero variance spike).
- **Important:** Do NOT emit tokens on the `P` synthetic frames — slice them off before TDT decode!
- **Pass:** `≥ 0.8 pp` lower WER at `h = 4..6` vs bare `mean-halo` probe (or `≥ 5%` rel drop in flicker vs spine), no spurious EOS punctuation surge on `Libri90`, latency increase `≤ 50 ms` (`P ≤ 16`).
- **Kill:** `WER(h=6)` worsens or stays within `±0.2 pp` across all variants, OR punctuation/early-EOS errors jump `> 15%`.

### Exp 2B — Non-Trained Conv-Right-Pad Zoo & Hybrid `halo + mask_tail4` at `A = 6`
- **Variants (zero data, zero weights; compare against bare `window mean`):**
  1. `zero_pad` (negative control — measure collapse/OOD rate on ephemeral probe!).
  2. `window_mean` (existing baseline, `halo_scale = 1.0`).
  3. `reflect_pad`: `[u(E-1), u(E-2), u(E-3), u(E-4)]` (preserves local variance/energy without abrupt mean drop — note: `persistence` `[u(E-1)×4]` was bad in Wave-11 Tiny; test symmetric reflection once on `A=6` probe only, verify MSE first in numpy!).
  4. `damped_repeat`: `α_h · u(E-1) + (1 - α_h) · m_window` with `α = [0.75, 0.50, 0.25, 0.0]` (smooth transition into window mean).
  5. **`halo + mask_tail4_L18_23` (never combined!):** keep `mean halo` on conv right pad AND mask the last 4 lookahead keys at layers 18–23 inside the probe.
  6. **Layer-restricted halo (`L0..L5`, `L6..L11`, `L0..L11` vs all 24 — tests doc 02 `U2`):** keeps late-layer conv edges untouched when shallow layers alone suffice.
- **Step 1 (no ORT WER):** check numpy GLU-conv MSE ratio on saved `where_out` activations first (~10 s); only run ORT on variants with MSE `≤ 0.72×` zero-pad (except `halo + mask_tail4` and layer-restricted, which target lock-on coherence, not MSE!).
- **Pass:** `≥ 0.4 pp` better `WER(h=6)` than `window_mean` OR eliminates ephemeral probe blank-outs with `≤ 0.1 pp` drift.

### Exp 2C — Attention Future-Mass Compensation (Zero-Training Softmax Surgery at `A = 6`)
- **Math:** At `A=6`, `16.4%` of attention mass that *wanted* keys `> +8` is forced onto the remaining keys by softmax renormalization — disproportionately inflating the corrupted right-edge keys `[E-4..E-1]` and sharp L19/L20 heads (`ent = 2.37 nats`).
- **Three surgical probe-only interventions (zero weights, reversible via graph input scalars!):**
  1. **Soft tail-4 logit penalty:** subtract `λ ∈ {1.0, 2.0, 4.0}` from pre-softmax scores on `j ∈ [E-4, E-1]` (test L18–23 only vs all 24 layers). Unlike hard `-inf` masking, preserves weak local context while breaking lock-on.
  2. **Virtual Mean-KV Future Slot** (NOT `sink16` oldest key!): append 1 virtual KV pair `(k_virt, v_virt)` equal to the current window mean `(mean_k, mean_v)` (or clean-spine mean) with additive logit offset `β ∈ {-1.0, 0.0, +0.5}` (calibrated to represent ~16% missing future mass!). Softmax can route missing future mass to a neutral summary instead of hijacked edge keys.
  3. **Late-layer softmax temperature:** multiply scores by `1/τ` (`τ ∈ {1.05, 1.15, 1.25}`) at L19–L20 inside the probe only (flattens sharp hijack peaks).
- **Pass:** `≥ 0.5 pp` lower `WER(h=6)` vs Exp 2B winner **OR** `≥ 5%` relative flicker reduction, `0` new collapses/loops on canaries.
- **Kill:** No improvement `≥ 0.2 pp` across grid on `Libri90` probe rows → close softmax surgery line cleanly.

### Exp 2D — [Track A+, Zero-Gradient Closed-Form Calibration] Horizon-Anchored Ridge & Tail-Gated `50/50` PCA-VAR
- **Strict leakage rule:** Fit ONLY on speaker-disjoint LibriSpeech `train-clean-100` clips (≥ 100 clips, **0 speaker overlap** with `Libri90`, `long-27`, `T1-A`, `TV`, `Monsoon6`, `Earnings22`). Explicitly label Track A+ (closed-form regression, zero backprop!).
- **Sub-experiment 2D.1 (`R-13` — Tail-Gated `50/50` Blend PCA-VAR + Window Mean):**
  - Wave-11 Tiny measured `50/50 blend` beating *both* pure mean and pure learned on TV (`0.643` vs `0.706` / `0.678`), and `75/25` beating both on Monsoon6 (`0.582`) — **never tested with tail-gating, never tested at `A=6`!**
  - Refit PCA-VAR `(p=2, r=64, α=300)` specifically on `E=28..36` boundary conditions, evaluate `50/50` blend inside MT-KV probe (and separately test `U20H`/`U24H` tail-gated blend for `R-13` target: `≤ 12` edits Libri90, `0/47` collapses!).
- **Sub-experiment 2D.2 (Per-Horizon Identity-Anchored Probe→Whole Map `I + C_h`):**
  - For each lookahead horizon bin `h ∈ {[4,5], [6,7], [8,11], [12,15]}`, pair `H_probe(h)` (final layer output, AND ablation: L19–23 residual!) with `H_whole(t)`.
  - Fit **strictly identity-anchored** `W_h = I + C_h`, `C_h = (X_c^T X_c + αI)^{-1} X_c^T ((Y - μ_y) - X_c)` + **SVD rank-`k` truncation (`k ∈ {16, 32, 64}`)** + bias `b_h` (`α ∈ {30, 100, 300}`).
  - *Why rank-truncated + anchored?* Doc 10 proved the systematic streaming-vs-whole shift has stable rank `≈ 9.8`, while unanchored full ridge blew up MSE `1.19–1.40×` (`C-23`).
- **Pass:** Held-out **speaker-disjoint** MSE `< 0.85×` identity **AND** `WER(h=6)` improves `≥ 0.4 pp` on `Libri90` **without** regressing `TV` or `Monsoon6` by `> 0.3 pp`.
- **Kill:** MSE `≥ 0.95×` on `Monsoon6`/`TV` OR any cross-domain WER regression `> 0.5 pp` → discard Track A+ map.

### Exp 2E — Negative-Control Tiny-Q Screen (Doc 05 Steps 1–3) + Chunk-0 Ramp+Halo (`H14`)
- **Action:**
  1. Run aligned-normalizer `Q4/A4`, `Q4/A6`, `Q8/A6` (zero-pad & halo) on 12-canary + `Libri90` + `long-27` (**completes doc 05's unmeasured gap**!). Compare directly against **Exp 1B MT-KV at the exact same `480 ms` (`A=6`) horizon** — quantifies the exact accuracy value of clean-spine caching vs cache poisoning!
  2. Test **`H14` chunk-0 `A16` ramp + mean halo on chunk 0 only** (`E_0 = 32` halo → steady `E = 40` zero-pad) on 12-canary → `long-47` → `Libri90`. (Remember: burst TTFT drops `4.04 → 2.77 s`, continuous `3.39 → 2.76 s`; halo→zero never re-triggers! **Kill immediately if `1008` or `1533` collapses.**)

---

## 5. Phase 3 — BREAKTHROUGH #3: Exact 0.00 pp Offline Accuracy (Exact-Cone Spine, Pause-DEVL, Normalizer-Aware `H16`, Collapse Mastery)

**Goal:** Drive settled/final WER **all the way down to (or slightly better than!) Phase 0.2's exact same-model int8 offline ceiling**, both on read speech (LibriSpeech) AND noisy long-form meetings/calls (Earnings22 + continuous audio).

### Exp 3A — Exact 24-Layer Conv-Cone Spine: `Q=32, A=96` & `Q=16, A=96` & `Q=24, A=48` (Tests Doc 02 `U5`!)
- **The hidden gem nobody ran in Waves 1–14:**
  - Exact 24-layer conv-cone math (`4 × 24 = 96` frames = `7.68 s`) means **every core row at every layer is 100% free of zero-pad conv corruption!**
  - Extrapolated cost (`T(E) = 50.43 + 3.143·E` ms, **DERIVED — note quadratic attention overhead raises `T(128)` slightly above linear!**):
    - **`Q=32, A=96` (`E=128`, `T_total=256`):** `~453–520 ms / 2.56 s` → **enc RTF ≈ `0.177–0.203`**! Zero normalizer wait (`gcd(256,128) = 128`).
    - **`Q=16, A=96` (`E=112`, `T_total=240`):** `~402–460 ms / 1.28 s` → **enc RTF ≈ `0.314–0.360`**.
    - **`Q=24, A=48` (`E=72`, `T_total=200`):** `~277–300 ms / 1.92 s` → **enc RTF ≈ `0.144–0.156`** (aligned normalizer!).
  - **Check RAM first!** At `T_total = 256`, one `linpos_pt` tensor is `98,304 × (2×256 − 1) ≈ 50.2 MB` — use `LRU = 1` + Exp 1D single-max slice cache so RSS stays well inside 8 GB!
- **Step 1 (Doc 02 `U5` diagnostic, ~5 min):** Run `Q=16, A ∈ {24, 32, 48, 64, 96}` on `1455, 1790, TV` (+ `Q=32, A=96` timing/RSS check!). Log: L0 core rel-L2 (predict: `0.113 → ≤ 0.06`), final cos (`→ ≥ 0.96`), actual `T(E)` ms, peak RSS, collapse status (`1455, 1790`).
- **Step 2 (`Libri90` + `long-47` + `Earnings22` screen, ~25 min):** Compare `Q32/A96`, `Q24/A48`, `Q16/A32`, `U24` vs **same-model int8 offline**!
- **Killer System Test:** Does pairing **MT-KV `A_min=6` fast probe** (`~0.5–0.8 s` display) with **`Q=32, A=96` Exact-Cone Spine** eliminate collapses (`0/47`?) AND close the streaming-to-offline gap (`+0.28..+0.36 pp → ≤ +0.05 pp`) **without even needing a stop-time whole-file pass**?!
  - *(Compute check: `Q32/A96` runs once every `2.56 s` = `~480 ms`; interleaved on 1 session, wait: one `480 ms` spine call would add a `480 ms` hiccup once per `2.56 s` on the 2-core i3, so also check `Q24/A48` `~280 ms` spike AND check a **4-core** machine where `Q32/A96` drops to `~200–250 ms`!)*
- **Pass:** `U5` confirmed (`0/47` collapses, final cos `≥ 0.96`), `Q32/A96` gap to offline `≤ +0.08 pp` on Libri90 & Earnings22, `enc_rtf ≤ 0.24` on i3.

### Exp 3B — Pause-Anchored Rolling DEVL Exact Verification + Cross-Turn Welford Carry (`O-07`)
- **Why:** On continuous live meetings/dictation (minutes long), waiting for call-end `finish()` delays offline accuracy by minutes! Human speech contains natural pauses (`≥ 0.5–0.8 s`) every `3–10 s`.
- **Action:**
  1. Wire **`models-native/silero_vad_v5.onnx`** (RTF `0.012`) to detect natural speech turns/clauses (`gap ∈ {0.5, 0.8, 1.2} s`, cap max segment `20–30 s` forced at lowest-RMS frame!).
  2. At each pause, execute `single_shot_encode` on that completed clause (`~0.069 RTF` → a `6 s` clause takes `~0.41 s`, gated by `H16`!).
  3. **Test `O-07` Cross-Turn Welford Carry (zero compute!):** instead of calling `normalizer.reset()` at every pause (which resets stats and triggers the leading-silence `+1.1..+2.1 pp` degradation!), carry `(count, mean, m2)` (with optional gentle exponential decay / silence-block exclusion!) across turns!
- **Eval:** (a) **6 concatenated full Earnings22 parent calls** (continuous `~18–22 min` audio each, NOT just pre-cut 30 s chunks!), (b) **50 concatenated multi-turn LibriSpeech sessions** with `0.5–3.0 s` pauses, (c) `TV`.
- **Metrics:** onset WER (first 3 words of each turn — previously `28.6%` of streaming tax!), total WER vs offline-per-turn, `AA-style Time-to-Final`, pause-split false-end rate.
- **Pass:** `O-07` cuts onset WER `≥ 15%` rel with zero cross-turn drift; rolling pause-DEVL matches per-chunk offline within `±0.05 pp` OASR while achieving `< 0.9 s` EOS finalize time!

### Exp 3C — Normalizer-Aware `H16` Final Pass (Fixing the 133 Regressions!) + Segment-Wise Pass + `U22H+digit`
- **Core insight (Doc 09):** `final_pass="smart"` flips **both** geometry (`stream → whole`) AND normalizer (`running → utterance`). On Libri90 paired: clean gained `-0.44` from norm + `-0.15` from geometry (`-0.59 pp`), while **other LOST `+0.38` from norm** vs `-0.19` geometry (`+0.19 pp` net worse from norm!). That explains why `133` utterances regressed (`+182` edits) in full Libri `smart`!
- **Actions:**
  1. **2×2 Factorial on `T1-A` (500 utts) + `Earnings22` (341 chunks):** `{stream_U24, whole_single_shot} × {running_mel, utterance_mel}`. Quantify exact edits attributable to geometry vs normalizer per domain!
  2. **Router `H16` (≤ 6 closed-form params, LOPO on E22 / speaker-disjoint on T1-A):** features `[ln(dur), 1[digit], n_ambig, token_rate, comma_rate, mean_joiner_margin, (optional 1 - a_c agreement from MT-KV!)]`.
  3. **Segment-wise refinement** for `≥ 20 s` audio (`10–15 s` windows, `2 s` overlap stitched at lowest-RMS frame — tests if shorter DQL dynamic ranges beat whole-file `30 s`!).
  4. **`U22H + digit` and `U22H + smart` on Earnings22** (Doc 13 `H14`: pass `≤ 7.65%` OASR, `enc_rtf ≤ 0.122`).
- **Pass:** Normalizer-aware/router pass achieves **`≥ 15%` less refined audio at equal WER** OR **`≥ 0.03 pp` better WER at equal audio** vs `smart` (`2.535%`) / `digit` (`7.184%` OASR); `0` seams `> 0.5%` words.

### Exp 3D — Close `H01` + `H02` + `H04` v2 + Pause-Aware `Z1` + `H06` (Publishable Collapse Stack!)
Execute the exact unfinished items left in `wave13_work/`:
1. **`H01` Onset-Gated Pre-emptive Halo:** Run existing `wave13_work/h01_feature_dump.py` Stage A→B (gate `r_t < 0.85`, `n_t ≤ max(2, 0.5·median_prior)`, chunks 3–9, rewind `t−1`, halo 2–4 chunks) — reuse Phase 0.4's 32,995-chunk feature dump if compatible!
   - **Pass:** `≥ 26/31` recall, `FP ≤ 2`, `≤ 28` edits on 31 keys, `0` non-triggered regressions. **Kill:** recall `< 22/31` or FP `> +2` edits.
2. **`H02` Head-Targeted Tail-4 Quarantine (rescue-only):** Run/complete `wave13_work/h02_attn_test.py` masking last-4 lookahead keys ONLY on `{L19h2,h7; L20h0,h7 (+h3,h4 stage 2)}` inside rescue replay only (`0` extra compute, bit-exact non-triggered!).
   - **Pass:** `0/47` collapses, `≤ 28` edits/31 keys, E22 trigger OASR `≤` wave-14 halo.
3. **Pause-Aware `Z1` Gate (Doc 10 #2):** Confirm Z1 alert only if next speech-active chunk emits `≤ 0.33×` prior median tokens OR a 3rd zero occurs OR Silero VAD confirms active speech (margin above noise floor).
   - **Pass:** E22 triggers drop **`64 → ≤ 10`**, **3/3 genuine truncations (`rows 63, 185, 196`, retention `< 0.70`) still caught!** **Kill:** misses any `< 0.70` chunk.
4. **`H04` v2 Rescue-vs-Fallback Selector (with Joiner Confidence!):** Capture actual decode features (`token_logprob_mean`, `blank_margin_p10`, `trailing_zero_len`, `token_rate_ratio`) on the 64 E22 triggers + 31 Libri keys. Fit frozen `≤ 4`-feature LOPO logistic selector.
   - **Pass:** held-out OASR `< 7.70%` (target `< 7.645%`), **`AUCneg ≥ 0.70`**, no parent worse. **Permanent Kill:** if `AUCneg < 0.70` again → permanently keep `rescue="off"` for E22 effective accuracy (rely on Pause-Aware `Z1`).
5. **`H06` KV Row-Ring Snapshots:** Replace 5 deep copies (`125.8 MB`) with one FIFO ring of per-chunk core K/V rows (`3.146 MB/chunk`; depth `8` = `25.17 MB`, depth `12` = `37.7 MB`!).
   - **Pass:** numpy 16-chunk restore **bit-exact** (`0` diff), RSS `-90..100 MB` peak during rescue, enables deeper `H05` ladder if Pause-Aware `Z1` still leaves failures.

### Exp 3E — Cross-Geometry Agreement Router (`H13` via MT-KV!)
- **Free when MT-KV runs:** On every spine commit chunk `c`, compute `a_c = LCP(MT-KV_A6_tokens, U24_spine_tokens) / max(1, len(spine_tokens))`.
- Feed `a_c` into `H16`'s exact-verification router (`DEVL` pause/EOS pass!).
- **Hypothesis:** High `a_c` (`= 1.0`, `A=6` and `A=24` fully agree!) flags acoustically easy utterances that skip whole-file refinement, cutting refinement compute **`40–60%`** at identical offline WER.
- **Pass:** Held-out `AUC ≥ 0.80` predicting "whole-file pass changes streaming text" on `T1-A` + `Earnings22`; `≥ 15%` less refinement audio than `smart`/`digit` at equal WER. **Kill:** `AUC < 0.70`.

---

## 6. Phase 4 — Speed, Memory & Real-Time Productization

**Goal:** Maximize real-time headroom on laptop CPUs so MT-KV + Exact-Verify runs cool, quiet, and fast with minimal RSS and instant startup.

### Exp 4A — `H19` Memory & Startup Stack (+ `W96` / `P1` Hazard Falsification)
- Integrate Wave-11's already-validated **zero-accuracy** stack + `H06` + Exp 1D:
  1. **Prebuilt patched ONNX disk cache** (keyed by SHA-256 of `encoder.int8.onnx` + `graph_opts` + frost version → skips build peak `3.5–3.8 GB`, cuts cold start `7–13 s → ~3 s`!).
  2. IOBinding `1×1` slot mode (when sequential), drop protobuf copies post-build, `LinPosTrimmer` + single-max slice cache, `H06` KV row-ring.
  3. **`W96` T1-A & `P1` Hazard Test (Doc 10):** run `W96` on `T1-A` (500 utts) + the **828 Libri `≥ 10`-chunk utts** (~35 min). Does the collapse peak shift from **chunks 5–8 → chunks 3–6**? (If YES, cache-fill causes the hazard peak; if NO, boundary pauses do — huge scientific result either way!) Also check `W96 + A32` (`T_total = 144`, `-14%` attention terms, KV `18.87 MB`).
- **Pass:** Bit-exact transcripts (`0` diffs on golden set + 12 canaries), **steady RSS `≤ 1.60 GB`** (from `2.475 GB`), **cold start `≤ 3.5 s`**.

### Exp 4B — `H10` DQL-Aligned `pre_encode` Cache (`-6% to -8.6%` enc RTF)
- Reuse overlapping `pre_encode` frames (24/40 in U24; up to 28/32/36 inside MT-KV!).
- Apply monotone envelope or lazy requantization ONLY to the **6 `pre_encode` DQL nodes** (`Mul_21`, `Mul_13`, etc.; do NOT touch all 222 nodes!).
- **Pass:** 12/12 canaries (**especially `319`!**), `≥ 88/90` exact on `Libri90` (`≤ 2` edits delta), **`≥ 6%` enc RTF reduction** (paired 5-rep alternating!). **Hard kill:** canary `319` collapses or `> 2` edits.

### Exp 4C — Post-Opt Runtime Profile, ORT Pin & Alternative Exact-Weight CPU EP
1. **Pin `onnxruntime==1.22.0` (or `≤ 1.24.4`)** in `pyproject.toml` (document the `1.25–1.27` regression!).
2. Run **fresh ORT node profiler on the 5-opt graph** (existing profile in Wave-9 was pre-opt!) to locate the true current bottlenecks across FFN / pointwise conv / attention plumbing / `dw_exact` / `pre_encode`.
3. **OpenVINO CPU EP Check (Tiger Lake `AVX-512 VNNI`!):** Intel i3-1115G4 has hardware INT8 VNNI instructions. Run a single-session smoke test of the patched `encoder.int8.onnx` under `OpenVINOExecutionProvider` (CPU) — Wave-8 only ran tiny-op probes (`9.9e-5` non-exact), never full-graph!
   - **Pass:** `≥ 1.25×` faster paired chunk time vs ORT 1.22.0 **AND** `Libri90` WER within `±0.05 pp`, `0` new collapses on 12 canaries. **Kill:** build crash, higher RSS `> 3.0 GB`, or WER `> +0.10 pp`.
4. **4-Core Hardware Re-Time (optional, when available):** measure `threads=2 vs 4` on true 4+ physical cores (expect `~1.5–2.2×` lower `T(E)` → `MT-KV Q_tick=2` (`160 ms` cadence) AND `Q32/A96` exact-cone spine become effortless!).

### Exp 4D — Browser UI & Live Server Reconciliation (`stateful_live_server.py`, `web_ui/`)
- Upgrade the append-only browser protocol to handle all 3 clocks + rescue retractions cleanly:
  - Events: `provisional_replace` (updates mutable tail past `spine_end`), `spine_commit` (append-only immutable), `rescue_retract` (unlocks enabling **`rescue="auto"`** in live server!), `verify_replace` (pause/EOS exact pass).
  - Live telemetry bar: `TTFT`, `mutable lag p50/p95`, `spine lag`, `revisions/100w`, `RTF`, `RSS`, `rescues/fallbacks`.

---

## 7. Phase 5 — Track B: Zero-Training Comparators & "Reverse-Frost" Research (Strictly Fenced!)

> **Labeling mandate:** Every result in Phase 5 MUST carry the badge **`TRACK B — NOT Track A single-model offline conversion`**. Do not mix into Track A claims.

### Exp 5A — Co-Loaded Dual-Model Zero-Training Cascade (`EOU-120M` / `p110` + `Frozen-v2`)
- Benchmark **co-loaded** (previously unmeasured!) `Parakeet-Realtime-EOU-120M` int8 (`160–280 ms` wall lag, `194 MB`) as mutable display beside `U24` / `Q32A96` spine + pause-DEVL exact verifier!
- Plot the **4D Pareto frontier** (`mutable lag`, `provisional WER`, `total RTF`, `peak RSS`) comparing **Track A (`MT-KV`)** vs **Track B (`EOU-120M + v2`)** on `Libri90 + TV + Monsoon6 + 10-min continuous audio`.
- Also log `parakeet110` (already in `models-native/parakeet110/`) as an external disagreement router (`AUC 0.898` prior) vs Track A's free `MT-KV` `H13` agreement router.

### Exp 5B — Reverse-Frost Cache Surgery on `Parakeet-Unified-en-0.6B` (**High-Impact Paper Candidate!**)
- **Observation (Doc 13 §5):** `Parakeet-Unified-en-0.6B` is trained for unified offline+streaming (OASR avg: offline **`5.91%`**, `1.12 s` **`6.29%`**, **`0.56 s` `6.52%`** — beating v2 offline `6.05%` in published cards!), **but** its published/GGUF pipeline **recomputes `5.6 s` of left context every chunk**!
- **Research action:** Download/export `Parakeet-Unified-en-0.6B` to ONNX int8 (verify disk headroom & NVIDIA Open Model Licence!). Apply Frost's exact **24-layer KV + conv + subsampling + rel-pos cache surgery** to eliminate the `5.6 s` recomputation!
- **Expected payoff (HYPOTHESIS):** **True committed `0.56 s` streaming at `~0.08–0.12 RTF` on CPU, ~`6.5%` OASR avg** (or `~6.0%` with pause-DEVL!). *(Note: RNNT decoder, not TDT — TDT mechanisms don't transfer, encoder cache surgery does!)*

### Exp 5C — Multi-Domain Generalization Suite (Anti-Overfitting!)
- Stop evaluating only on LibriSpeech (clean read speech) + Earnings22 (6 calls!). Add **at least 2 out-of-distribution English test sets** scored with the **exact same official OASR components**: e.g., **AMI** (overlapping far-field meetings), **GigaSpeech** or **SPGISpeech** (spontaneous/accented), or **LibriSpeech-noisy / test-other+RIR**.
- Build one authoritative cross-system table (`Track A best` vs `U24` vs `offline int8` vs `Track B Unified/Nemotron/EOU`) with **parent/speaker-cluster bootstrap 95% CIs**.

---

## 8. Execution Schedule, Budgets & Decision Tree

### 8.1 Recommended Execution DAG (i3-1115G4, 2 threads, serialized `heavy_eval.lock`)

| Sprint | Tasks | Est. Wall Time | Key Exit Deliverable |
|---|---|---:|---|
| **S0 (Day 0)** | `0.1` + `0.3` + `0.5` → `0.2` (offline Libri) → `0.4` (`O-01` rescue+dump) | ~2.7 h (mostly unattended) | `results/earnings22_digit_official.json`, `results/libri_full_offline_int8.json`, `results/libri_full_rescue.json` + 33k-chunk feature dump |
| **S1 (Days 1–2)** | `1A` (lookahead curve) → `1B` (`MT-KV` proto + parity + `Libri90`) → `1C` (LA flicker policy) → `1D` (RelPos max-slice!) | ~2–3 h ORT + coding | First verified **`~0.5–0.8 s` mutable / `0.00 pp` spine-loss** measurements! |
| **S2 (Days 3–4)** | `2A` (fade-to-floor pad) + `2B` (pad zoo + hybrid mask) + `2C` (future-mass softmax) + `2E` (poisoned Q4/A4 control + `H14` ramp+halo) | ~2.5 h ORT | Complete **`480 ms` (`A=6`) boundary physics table** + MT-KV vs poisoned Q4/A4 proof |
| **S3 (Days 5–6)** | `2D` (Track A+: `R-13` gated 50/50 + rank-truncated `I+C_h`) + `3A` (**`Q32/A96` exact-cone spine `U5`!**) | ~2 h ORT | Exact-cone `0/47` collapse & offline-gap closure result! |
| **S4 (Days 7–9)** | `3D` (`H01`, `H02`, pause-`Z1`, `H04` v2, `H06`) + `3B` (pause-DEVL + `O-07` cross-turn carry) + `3C` (2×2 norm `H16` + `U22H+digit`) + `3E` (`H13`) | ~3–4 h ORT | Unified Track A v2 engine + E22 & continuous-call OASR breakthroughs |
| **S5 (Days 10–12)** | `4A` (`H19` + `W96` `P1`) + `4B` (`H10`) + `4C` (profile + OpenVINO VNNI!) + `4D` (live UI) → full-Libri & full-E22 promotion runs! | ~4–5 h ORT + UI | Shipped **`FROST-vNext`** + committed `results/*.json` |
| **S6 (Track B)** | `5A` (EOU+v2 Pareto) → `5B` (Reverse-Frost on Unified-0.6B) → `5C` (multi-domain OASR table) | multi-day | Honest SOTA & paper-grade Track A vs Track B comparison |

### 8.2 Stop / Pivot Decision Tree (NO endless tuning!)

```text
After S1–S3 (Track A MT-KV + Boundary Physics + Q32/A96 Spine):
 │
 ├─ Case 1: MT-KV(4/16/24) + best Phase-2 fix gives A_min=6 mutable WER <= 4.5% (Libri90)
 │          AND flicker <= 12/100w AND RTF <= 0.60 (i3) AND Q32/A96 or Pause-DEVL == offline ±0.05 pp
 │   └──► JACKPOT (pure Track A frontier!). Proceed directly to S4–S5 productization & full-set bench.
 │
 ├─ Case 2: MT-KV spine IS exact (== offline ±0.05 pp) and TTFT <= 0.95 s,
 │          BUT mutable A_min=6 WER stays 5–8% (hard physics of missing 1.5 s future attention mass!)
 │   └──► Report honestly: fast mutable preview works at ~0.5–0.8 s, stabilizes at ~0.9–1.2 s (LA-2),
 │        settles exact at ~1.9 s (spine) / pause-DEVL. Run S4–S5 AND compare Track B (Exp 5A/5B):
 │        if user needs *accurate committed <=0.56 s*, recommend Exp 5B (Reverse-Frost on Unified-0.6B)!
 │
 └─ Case 3: Owner explicitly lifts "training-free" constraint ONLY after Cases 1–2 measurements exist
     └──► Minimal Track C fallback: tiny causal/lookahead LoRA or CUSIDE-style future-frame adapter
          (<5M trainable params, frozen 0.6B backbone, distilled against offline teacher) —
          strictly NOT started without explicit owner sign-off.
```

### 8.3 Mandatory JSON Output Schema (every new harness script)

```json
{
  "experiment_id": "exp1b_mtkv_q4_c16_a24_amin6",
  "track": "A | A+ | B",
  "timestamp_iso": "2026-12-23T00:00:00+05:30",
  "git_sha": "...",
  "git_dirty": true,
  "runtime": { "ort_version": "1.22.0", "ep": "CPUExecutionProvider", "threads": 2, "cpu": "i3-1115G4", "contention_flag": false },
  "config": { "q_tick": 4, "q_commit": 16, "a_commit": 24, "a_min": 6, "L": 128, "W": 128, "normalizer": "running_two_view", "boundary_fix": "mean_halo", "rescue": "auto", "final_pass": "off" },
  "dataset": { "name": "libri90", "n_utts": 90, "audio_s": 626.8, "scorer": "whisper_proxy | oasr_official | aa_dw | frost_wer" },
  "accuracy": {
    "offline_anchor_wer": null,
    "spine_pure_wer": null,
    "spine_effective_wer": null,
    "mutable_wer_by_h": { "4": null, "6": null, "8": null, "12": null },
    "token_survival_by_h": { "4": null, "6": null, "8": null, "12": null },
    "flicker_edits_per_100w": null,
    "fallback_count": 0, "rescue_count": 0, "empty_count": 0, "loop_4gram_count": 0,
    "commit_exact_vs_u24": null
  },
  "latency_s": { "tick_s": 0.1, "ttft_p50": null, "mutable_lag_p50": null, "mutable_lag_p95": null, "spine_lag_p50": null, "spine_lag_p95": null, "eos_finalize_p50": null },
  "compute": { "e2e_rtf": null, "enc_rtf": null, "probe_rtf": null, "dec_rtf": null, "verify_rtf": null, "chunk_ms_mean": null, "chunk_ms_p50": null, "chunk_ms_p95": null, "chunk_ms_max": null, "peak_rss_mb": null, "steady_rss_mb": null, "cold_start_s": null },
  "gate_verdict": "PASS | FAIL | DIAGNOSTIC",
  "notes": ""
}
```

---

## 9. Turn-1 Agent Kickoff Checklist (First 5 Actions — Run Immediately)

1. **Read & verify live state** (no destructive edits): confirm `git status -s`, `python -c "import onnxruntime as ort; print(ort.__version__)"` (must be `1.22.0`), verify `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` is free, and confirm `earnings22_digit_bench.json` exists (`21:40:18` run).
2. **Execute Task 0.1**: run `experiments/score_earnings22_official.py` on `earnings22_digit_bench.json` (plus `digit + §8.2 views`) → confirm `7.184% / 7.203%` OASR (`±0.02 pp`) and record exact deltas.
3. **Execute Task 0.3 & 0.5**: run `pytest`, implement generalized `RunningNormalizer.set_encoder_geometry` + read-only `preview_normalize` + unit tests verifying zero diff on U24/U20H/U22H/M8/U8.
4. **Launch Task 0.2** (`offline_libri_bench.py`, ~45 min unattended) to lock the exact int8 offline ceiling on full LibriSpeech, **followed by Task 0.4** (`O-01` full-Libri `rescue="auto"` + free feature dump, ~95 min unattended).
5. **While offline planning / right after S0 finishes**, build `experiments/mtkv_proto.py` (Exp 1A + Exp 1B + Exp 1D single-max RelPos slice unit test `maxabs == 0.0`) and run the **12-canary + parity check** before scaling to `Libri90`!

---

## 10. Source Map & Honesty Footer

- Master project synthesis: [FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md)
- Key Wave-13 deep dives: [02_component_layer_math_model.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/wave13_research/02_component_layer_math_model.md), [05_500ms_latency_frontier.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/wave13_research/05_500ms_latency_frontier.md), [06_streaming_without_training_literature.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/wave13_research/06_streaming_without_training_literature.md), [10_collapse_dynamics.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/wave13_research/10_collapse_dynamics.md), [13_novel_mechanisms_lab.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/wave13_research/13_novel_mechanisms_lab.md)
- Prior empirical baselines verified for this plan: [STATEFUL_FIX_REPORT.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/STATEFUL_FIX_REPORT.md), [WAVE10_HALO_REPORT.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/WAVE10_HALO_REPORT.md), [WAVE11_TINY_REPORT.md](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/docs/WAVE11_TINY_REPORT.md), [stateful_encoder.py](file:///C:/Users/Keshav%20suthar/Desktop/frost-asr/frost/stream/stateful_encoder.py)
- Fresh completion verified live on disk (2026-12-22 21:40:18): `earnings22_digit_bench.json` & `earnings22_digit_detached.log` in `%LOCALAPPDATA%\Temp\opencode\wave13_work\`.
- **Honesty boundary:** No new ORT inference, benchmark, or training was executed while authoring this plan. All `MT-KV`, `Q32/A96`, `fade-to-floor`, `virtual mean-key`, `I + C_h`, and `Reverse-Frost` numbers above are explicitly `DERIVED` (from `T(E) = 50.43 + 3.143·E ms`, corrected `605.28M` / `24.12 GMAC`) or `HYPOTHESIS` until measured by your coding agent under §8.3.
