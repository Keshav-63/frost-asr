# Wave-9 accuracy frontier — closing the streaming-vs-offline gap (Parakeet-0.6B-v2, stateful U24)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp-only research (no repo edits). Artifacts: `%LOCALAPPDATA%\Temp\opencode\wave9_acc\` (scripts, logs, JSONs, `REPORT.md`). Heavy ORT under shared `heavy_eval.lock` (heartbeat), threads=2, model built in memory, one encoder session at a time. All numbers use `frost.wer` normaliser (marks kept), utterances normalised with whole-utterance per-feature pop-norm mel (the harness convention behind the quoted U24 numbers), incremental greedy TDT.

**Current system (quoted in brief, reproduced fresh where noted):** fixed U24 stateful streaming (Q=16 core frames, A=24 lookahead frames, L=128 left window, W=128 bounded KV slice, dynamic DQL) — Libri 60+30 clean 2.63 / other 3.13 WER (CER 1.10 / 1.08); Libri 180 clean 2.46 / other 3.31 (CER 0.96 / 1.54); TV 3.66 / 1.00; Monsoon6 6.38 / 2.43; matched whole single-shot 60+30 2.54 / 2.31, TV 1.22, Monsoon6 6.38; rare long-clip greedy-TDT collapses handled by streaming detector + whole-file fallback.

---

## TL;DR

1. **The TV "gap" is mostly word-boundary/tokenisation (spacing) flips, not acoustic error.** U24's 6 TV word edits are `TV → T V` (2 edits: "biggest T V", "Apple T V"), `Media Tech → MediaTech` (2 edits), deletion of "to" (1), deletion of "so" (1). Whole single-shot also deletes "so" and mis-recognises "register" as "just"; U24 gets "register" right. Stripping spaces (glued CER) gives **TV U24 0.63% vs whole 1.26%** — on a spacing-insensitive metric streaming U24 is *better* than whole. Four of six edits are spacing-only; the only streaming-only lexical/duration error is the dropped "to". The flips occur at/near core chunk boundaries (frames 31→34 across chunk 1|2, 511→513 across chunk 31|32; "T" vs "_T" at frame 364 in chunk 22).
2. **Lookahead A is the knob that flips these tokens, but non-monotonically and unsafely:** TV A=24 3.66%, **A=28 1.22%**, A=32 3.66% (prior A=16 6.10%); Monsoon6 1.06 pp per word (94 ref words) moves 6.38→7.45 with A=28. Prior work already showed A=28 collapses `known:1008` (72% WER) → not a safe change. L=W=256 makes TV worse (6.71%); L=32/64/128 were equal; wider left context is neutral-to-harmful. The relative-pos `linpos_cache` and graph opts are SHA-256 bit-exact (prior graph-opt report).
3. **Dynamic-DQL calibration can recover TV 2.44% without the Monsoon regression, but the gain is single-token noise.** Streaming TV/Monsoon6: dynamic 3.66/6.38; static TV 2.44/**7.45** ("No experience"→"No expedient", 1 word); static TV+25% headroom 3.66/6.38; **static clip150 (TV range +50% headroom) 2.44/6.38**; clip200 2.44/6.38; **Clip+DQL dynamic with TV-range bounds 2.44/6.38** (clip150 bounds → 3.66/7.45). Different calibration policies land on 2.44 for *different* single-word reasons (some fix `T V`, others fix `MediaTech`). Fresh Libri 60+30 test of clip150: **2.717/3.295 WER vs U24 2.629/3.130 (+0.09/+0.17 pp, +2.5 word edits; 6 word edits, 2 worse utts, 0 better; CER +0.03/+0.10)**. No systematic gain → not recommended as a production accuracy fix.
4. **No residual gradual long-audio drift after L=128:** 180-clip U24 WER by duration (clean 1.34 <5s, 3.23 5–10s, 2.42 10–15s, 2.82 ≥15s; other 2.88 / 3.75 / 3.60 / 1.72) is non-monotonic; stream-vs-whole gaps by bucket are non-monotonic too. Long-clip risk is rare greedy-TDT blank-run collapse (2/47 long probes; detector+fallback recovers long-40 4.09→2.81%, known-7 13.48→2.25%).
5. **Decoder tweaks do not help.** 11 offline greedy-TDT rule variants on 90 stored U24 frame streams: none improves 60+30; blank-bias ±0.5–1.0, duration penalties, blank-advance-1 and blank-skip veto are neutral-to-worse (other +0.16–0.33 pp or clean +0.09 pp); frame-synchronous no-skip is catastrophic (clean 14.7%).
6. **Optional end-of-utterance whole-file refinement is the only method with clear, repeatable gains where it matters** (it is the existing fallback path, run at `finish()`):
   - Libri 60+30: **2.803% → 2.460%** (−0.34 pp; clean 2.629→2.542, other 3.130→2.306; CER 1.095/1.082→0.963/0.754).
   - TV: **3.66% → 1.22%** (CER 1.00→1.13); Monsoon6 unchanged 6.38%.
   - Libri 180: **2.728% → 2.639%** (−0.09 pp; clean 2.463→2.506 slightly worse, other 3.308→2.930 better; CER 1.138→0.820; oracle 2.135%; 3 net word edits on 3372 words).
   - Long-27 (raw, with 2 collapses): 6.94% → 2.17% whole (detector+fallback alone: 2.52%).
   - **Cost:** extra single-shot encode ≈ **0.063–0.076 RTF** measured on Libri (B7 180: 0.077/0.102; long-27 0.068/0.071) ≈ **+38% of U24 streaming encoder time** when run for every utterance; added latency only at stop ≈ 0.06–0.10 × duration (≈0.9 s for a 12 s utterance). No extra model/decoder; reuses the fallback (`single_shot_encode` + `batch_tdt`).
   - **Cheaper conditional policies on 60+30:** refine if `dur ≥ 6 s` gives the same 2.460% (50% utts, 74% audio); `dur ≥ 8 s OR lowest-20% token-margin` gives 2.460% (47% utts, 63% audio); `lowest-30% token-margin` alone gives 2.574% (45 edits, 30% utts, 22% audio); `always whole` = 2.460% (43 edits). These thresholds are chosen in-sample on 6 net word edits — treat as indicative, not validated.
   - **Picking between stream and whole by confidence** (both must run, so cost = always-whole): pick whole if whole−stream mean token prob > −0.01 → 42 edits (2.403%) vs 43 for always-whole; margins pick 43. The 180 oracle (min per utt) is 2.135% vs 2.639% always-whole, so there is headroom, but joiner confidence gives almost none of it.
   - **Tail-only / overlap rescoring is not enough:** stream-vs-whole word differences are spread through utterances (15 word-diff events; median position 41% of utterance; only 4/15 within last 5 s, 8/15 within last 8 s). Whole-file (or segment-wise) rescoring is needed.
7. **Literature (2024–2026)** points the same way: train-time context consistency (stateful/cache-aware FastConformer), layer-wise percentile PTQ (StableQuant), backprop-free TTA (E-BATS), and two-pass refinement (U2/Whisper two-pass, non-intrusive refinement survey) — i.e., robust fixes need training-time lookahead/chunk-aware training or a second pass, not a runtime patch (details §5).

---

## 1. What ran fresh (and how)

| Batch | Scope | Sessions/graphs | Notes |
|---|---|---|---|
| B1 `run_b1_diag.py` → `b1_diag.json` | TV (43.4 s) + Monsoon6 (36.8 s): U24, A28, A32, L256/W256, whole single-shot | repo default optimized graph (`linpos_cache+dw_exact+nomask`), 1 build | per-token traces, chunk records, joiner confidence (`greedy_tdt(stats=True)`), frame scoring |
| B2 `run_b2_static.py` → `b2_static.json` | TV + Monsoon6: static DQL variants `tv`, `clip125`, `clip150`, `clip200` | 77-input combined graph built in memory (`combined_lib.build_bytes(static_calib=…, lookahead_q=16)`) | one build per calib; calibrations derived offline from `dql_static/perfile_stats.npz` (19 files, per-node min/max) |
| B3 `run_b3_refine.py` → `b3_refine_libri90.json`, `b3_frames_libri90.npz` | Libri 60+30 (90 utts, 626.8 s): U24 streaming with frames + joiner confidence vs matched whole single-shot | default optimized graph | reproduces U24 2.629/3.130 and whole 2.542/2.306 exactly; stores all 7880 frames (float16) for offline decoder replay |
| B6 `run_b6_static_eval.py`/`w9static.py` → `b6_static_clip150_libri90.json`, `b6_clipdyn_tvre_tvmonsoon.json`, `b6_clipdyn_clip150_tvmonsoon.json` | (a) static clip150 on Libri 60+30; (b) Clip+DQL dynamic DQL (insert 223 `Clip(x, lo, hi)` before `DynamicQuantizeLinear`, bounds from calib) on TV+Monsoon6 with TV bounds and clip150 bounds | repo optimized graph + in-memory quantization modifier (222 DQL nodes touched) | build ~12–19 s; enc RTF under contention 0.2–0.4 |
| B7 `run_b7_whole_only.py` → `b7_whole_libri180.json`, `b7_whole_long27.json` (+ `b7_whole_topup_1008.json`) | matched whole single-shot only on Libri 180 and long-27 | default optimized graph | enc RTF 0.077/0.102 (180), 0.068/0.071 (long-27) |
| B8 `run_b8_decoder.py` → `b8_decoder_sweep.json` | offline decoder-rule sweep on B3 stored streaming frames (90 utts, 7880 frames) | decoder/joiner only (tiny ORT) | base replay exact (2.629/3.130) |
| B9 `run_b9_topup.py` → `b7_whole_topup_1008.json`, `b9_kv_slice.json` | whole single-shot for missed `test-clean:1008`; 77-graph dynamic U24 sanity, W=None (unbounded KV), KV int8 fake-quant on TV+Monsoon6 | 2 short builds | W=None and fake-int8 KV: 7/7 hypotheses identical to W=128 sanity (TV 3.66, Monsoon 6.38); whole 1008 = 2.33%/0.97% (1 edit) |

Black-box caveat: some runs occurred while other wave-9 agents shared the 4-core host, so absolute enc RTF/ms in logs are noisy (some B2 enc_rtf 0.8–2.9). Accuracy numbers are unaffected; compute cost is reported from quiet-window runs (B3/B7) and structural work ratios (E=Q+A frames per chunk).

---

## 2. Diagnosis table (cause → evidence → verdict on the TV/Libri gap)

| Candidate cause | Evidence (fresh unless marked) | Verdict |
|---|---|---|
| **Word-boundary / tokenisation flips** | TV U24 6 edits = `tv→t v` (×2), `media tech→mediatech`, delete `to`, delete `so`; 4/6 are spacing-only. Glued CER (spaces stripped): TV U24 **0.63%** vs whole **1.26%**. Tokens: `▁T`@f31 (chunk 1) + `▁V`@f34 (chunk 2) vs whole's `▁T`+"V"; `▁T`@f511 (last core frame chunk 31) + `▁V`@f513 (chunk 32); `T`@f364 (chunk 22) vs `▁T` (Media Tech). On 60+30: 35 stream-vs-whole string diffs, **25 format-only** (16/19 clean, 9/16 other). | **PRIMARY cause** of TV gap (4/6 edits) and a large share of Libri string diffs; not an acoustic word error. |
| **Chunked attention lookahead A / chunk boundaries** | TV: A=16 6.10 (prior), A=24 3.66, **A=28 1.22**, A=32 3.66. A=28 Monsoon 7.45 (1 word). Prior: A=28 collapses `known:1008` (L=128) 72%; A=32 rescues `known:1455`; A=16 collapses 4 long clips. All T/V flips sit on or adjacent to chunk-boundary frames. | Explains the flips, but response is **non-monotonic single-clip noise**; no safe streaming A change (A=28 unsafe). |
| **Left window L / KV window W** | TV: L=W=128 3.66; L=W=256 **6.71**; L=unlimited 6.71 (prior); L=32/64/128 3.66 (prior). B9: W=None (unbounded KV cache) gives 7/7 identical transcripts to W=128 (TV 3.66, Monsoon 6.38). Prior: KV slice to W=128 transcript-identical on all tested clips (frame maxabs ≤0.04–0.057). | Not the cause; wider left context neutral-to-worse; W=128 slice is transcript-preserving. |
| **Relative-position cache (`linpos_cache`)** | Prior graph-opt report: optimized default graph SHA-256 identical on all 74 outputs, 15/15 chunk geometries + single-shot; 90/90 Libri, 27/27 long transcripts identical. | Not a cause (bit-exact). |
| **Dynamic DQL scales (dynamic vs static / calibrated / clipped)** | TV/Monsoon6 streaming: dyn 3.66/6.38; static TV 2.44/7.45; clip125 3.66/6.38; clip150 2.44/6.38; clip200 2.44/6.38; Clip+DQL(TV bounds) 2.44/6.38; Clip+DQL(clip150 bounds) 3.66/7.45. TV 2.44 = 4 edits (different ones per variant); Monsoon swings = 1 word ("expedient" vs "experience"). clip150 on fresh Libri 60+30: 2.717/3.295 vs 2.629/3.130 (+0.09/+0.17 pp; 6 word edits, 2 worse, 0 better). | DQL is a **perturbation knob** (~1–2 word edits TV, 1 word Monsoon, 6 edits Libri90). TV 2.44 is reachable without Monsoon regression but at a small Libri cost and for non-robust single-token reasons → **not a principled fix**. |
| **Long-audio drift (gradual degradation)** | Libri 180 fixed-U24 WER by duration (clean 1.34 / 3.23 / 2.42 / 2.82% for <5, 5–10, 10–15, ≥15 s; other 2.88 / 3.75 / 3.60 / 1.72%). Stream-vs-whole gap by bucket non-monotonic (B3 clean ≥15 s: stream 3.23 vs whole 2.51; 5–10 s: 1.86 vs 2.07; other ≥15 s: stream 2.27 vs whole 3.03). | **No residual gradual drift** after L=128; long-clip damage is rare collapse (below). |
| **Greedy TDT blank runs / collapse** | Incremental == batch TDT on streamed frames (prior 10/10; B3 stream hyps == offline batch replay exact). TV U24 errors are non-blank boundary/duration choices. Prior: fixed U24 collapses 2/47 long probes (known:1455 21.3 s, 1790 13.9 s); detector Z_K2 TPR 2/2, FPR 0/93 speech + 0/6 non-speech; fallback long-40 4.09→2.81%, known-7 13.48→2.25%; long27 raw 6.94% → detector+fallback **2.52%**. | Blank-run collapse is a **separate rare long-clip failure**, already mitigated by detector+fallback; not the source of TV/Libri residual gap. |
| **KV cache quantization** | Production stores past K/V in float32; no KV quantization in graph or runner. B9 fake-int8 KV (symmetric per-frame/head) on TV+Monsoon6: 7/7 hypotheses identical to fp32, TV 3.66, Monsoon 6.38 (§3.6). | Not a cause (not present); system tolerates fake-int8 KV on these sets (memory idea, not accuracy). |
| **Decoder rule** | 11 variants (B8, §4.3): none improves 60+30; several hurt. | Standard greedy TDT is best of tested rules. |
| **Normalisation (running vs utterance)** | All current numbers use whole-utterance pop-norm (non-causal). Prior validation (U24 L32): TV whole 3.66 vs causal `cum` 4.88 (+1.22 pp); Monsoon6 6.38 both; Libri 60+30 2.63/2.97 both (CER ±0.05); `fixed_tv` norm catastrophic on Monsoon6 (39.4%); `fixed_calib` +0.98 pp other, TV 12.2%. | Real-time `running` norm costs TV +1.22 pp vs utterance norm; not the streaming-vs-whole gap source; fixed/calibrated norms are unsafe across domains. **Production uses `running`, so live TV WER ≈ 4.88, not 3.66.** |

---

## 3. Diagnosis experiments in detail

### 3.1 TV error anatomy (U24, B1)
- U24 hypothesis edits vs TV reference (164 words, 6 edits = 3.66%): `tv→t v` (2), `media tech→mediatech` (2), delete `to` (1), delete `so` (1). CER 1.00%.
- Whole single-shot (matched harness) edits: `register→just` (1), delete `so` (1) = 1.22%, CER 1.13%. **Glued CER: U24 0.63% vs whole 1.26%.**
- Token traces (U24 vs whole, frames 0-based, core frames 16 per chunk): `▁T`@31 (last core frame of chunk 1, core 16–31) then `▁V`@34 (chunk 2, core 32–47) vs whole `▁T`@31 + `V`@34 (continuation → "TV"); `▁T`@511 (last core frame chunk 31, 496–511) + `▁V`@513 (chunk 32) vs whole `▁T`@511 + `V`@513 ("Apple TV"). At frame 364 (chunk 22, core 352–367): U24 emits `T` (no word boundary) → "MediaTech"; whole/A28 emit `▁T` → "Media Tech". Dropped "to": U24 jumps from `ter`@443 to `▁the`@445; whole emits "just to".
- Joiner confidence (mean token p): U24 0.9683, A28 0.9717, whole 0.9797 — confidence tracks the tokenisation quality but does not identify which tokens are wrong.

### 3.2 Lookahead / attention window (B1, TV + Monsoon6)

| Config | TV WER/CER | TV edits | Monsoon6 WER/CER | Cost vs U24 |
|---|---|---|---|---|
| U24 (Q16 A24 L128 W128) | 3.66 / 1.00 | tv→t v (×2), media tech→mediatech, −to, −so | 6.38 / 2.43 | — |
| A28 (E=44) | **1.22 / 0.75** | −to, −so | 7.45 / 2.84 (+1 word on monsoon:1) | +4 frames/chunk (+10% encoder work); prior: collapses known:1008 |
| A32 (E=48) | 3.66 / 1.00 | same 4 edits as U24 | 6.38 / 2.64 | +8 frames/chunk (+20%) |
| L=256 W=256 | **6.71 / 1.38** | + `tvs→t v s`, `3gb→3 gb`, media tech→mediatech, −to, −so | 6.38 / 2.43 | larger attention (W 256) |
| Whole single-shot | 1.22 / 1.13 | register→just, −so | 6.38 / 2.43 | offline reference |

Interpretation: A=28 fixes both `TV` splits (the `▁V`→`V` continuation at frames 34/513 flips) while still merging `MediaTech`; A=32 reverts; wider L hurts; TV WER moves 1.22–6.71 with 2–8 word edits as context perturbed. TV is one 43 s clip: **1 word = 0.61 pp**, so these are single-clip tokenisation flips, not a trend. A=28 is additionally rejected on robustness (prior report: `known:1008` collapses at L128).

### 3.3 DQL calibration / clipping (B2 + B6)

Calibration variants built from per-file activation min/max (`dql_static/perfile_stats.npz`: TV, 6 Monsoon, 12 Libri; 223 DQL nodes):
- `tvre` = TV range; `clip125/150/200` = TV range + 25/50/100% of TV range headroom on each side capped by all-19-file extremes (ranges ≤1.50×/1.79×/2.07× TV; 202/223 nodes changed at clip150); `tvlib`, `tvmon`, `all19`, `trim1` built but not all evaluated (TV+Monsoon streaming shown for tv/clip125/clip150/clip200; `all19`/`tvlib`/`trim1` calibration JSONs remain in temp).

| DQL variant (streaming U24; 77-graph for B2, optimized graph for clipDQL/B6) | TV WER/CER | TV edits | Monsoon6 WER/CER | Monsoon0 hyp | Notes |
|---|---|---|---|---|---|
| Dynamic DQL (U24 baseline) | 3.66 / 1.00 | tv→t v (×2), media tech→mediatech, −to, −so | 6.38 / 2.23–2.43* | No experience. | *CER differs 2.23/2.43 across 77 vs 101 graphs (punctuation only); WER identical |
| Static DQL, TV-calibrated (`tvre`) | 2.44 / 0.88 | tv→t v (×2), −to, −so | **7.45 / 3.04** | No expedient. | fixes MediaTech, loses Monsoon short clip |
| Static DQL, clip125 (TV +25%) | 3.66 / 1.00 | tv→t v, media tech→mediatech, −to, −so | 6.38 / 2.23 | No experience. | loses TV gain |
| **Static DQL, clip150 (TV +50%)** | **2.44 / 0.88** | media tech→mediatech, −to, −so | **6.38 / 2.43** | No experience. | fixes T V, keeps MediaTech; **Libri 60+30: 2.717/3.295 vs 2.629/3.130** |
| Static DQL, clip200 (TV +100%) | 2.44 / 0.88 | tv→t v (×2), −to, −so | 6.38 / 2.43 | No experience. | fixes MediaTech, keeps T V |
| **Clip+DQL dynamic, TV-range bounds** | **2.44 / 0.88** | media tech→mediatech, −to, −so | **6.38 / 2.43** | No experience. | same TV mode as clip150 without freezing scales |
| Clip+DQL dynamic, clip150 bounds | 3.66 / 1.00 | (as dynamic) | **7.45 / 3.04** | No expedient. | worse both → bounds-specific |

- Static clip150 on Libri 60+30 (fresh, B6): clean **2.717 / 1.129**, other **3.295 / 1.181** (vs U24 2.629/1.095 and 3.130/1.082) = +0.088 pp clean, +0.165 pp other; 14 string diffs, 8 format-only, 6 word edits across 6 utts, 2 WER-worsening (`test-clean:1892` 0→1 word, `known:1455` +1 word), 0 improving. So on 1748 words the perturbation is noise-level but negative; TV's −1.22 pp is 2 edits on 164 words. **Verdict:** clip150/clip200/clipDQL-tv-bounds meet the narrow "TV 2.44 without Monsoon regression" target, but TV gain is a single-token flip and not evidence of a robust quantisation fix; static/calibrated DQL is not recommended.
- Zero runtime cost for static DQL (replaces 222–223 DQL nodes with QuantizeLinear + constants, removing per-call min/max), ~no measurable change for Clip+DQL (223 Clip nodes; TV enc RTF 0.229 vs 0.229 for clip/static in adjacent contended windows).

### 3.4 Long-audio behaviour (stored fixed-U24 180 + fresh B3/B7)
- 180-clip fixed U24 (stored `stateful_fix/fixed_eval_l128.json` P4) WER by duration: clean 1.34 (<5 s, 58 utts), 3.23 (5–10 s, 36), 2.42 (10–15 s, 19), 2.82 (≥15 s, 7); other 2.88 / 3.75 / 3.60 / 1.72. No monotonic degradation.
- 60+30 fresh buckets (stream vs whole): clean ≥15 s stream 3.23 vs whole 2.51; 5–10 s stream 1.86 vs whole 2.07 (stream better); other 5–10 s stream 5.17 vs whole 3.45; ≥15 s (n=2) stream 2.27 vs whole 3.03. Gap is not duration-driven.
- Residual long-clip fragility remains rare greedy-TDT blank-run collapse (prior harden: 2/47 long probes; detector+fallback mitigates). Detector thresholds and fallback contract: see `docs/STATEFUL_HARDEN_REPORT.md` §4.

### 3.5 Decoder rule sweep (B8, offline replay of B3 streaming frames)
See §4.3 table. Base replay matched B3 exactly; no variant improves; several hurt.

### 3.6 KV cache slicing / KV quantisation (B9, fresh; 77-input dynamic graph, `b9_kv_slice.json`)

| 77-graph config (U24, dynamic DQL) | TV WER/CER | Monsoon6 WER/CER | Transcripts vs W=128 sanity | enc RTF TV / Mons (contended) |
|---|---|---|---|---|
| W=128 sanity (matches optimized-graph U24) | 3.66 / 1.00 | 6.38 / 2.43 | 7/7 identical | 0.510 / 0.569 |
| **W=None (unbounded KV cache, L=128 mask)** | 3.66 / 1.00 | 6.38 / 2.43 | **7/7 identical** | 0.573 / 0.497 |
| **W=128 + fake-int8 KV cache** (symmetric per-frame/head int8 quant of stored K/V) | 3.66 / 1.00 | 6.38 / 2.43 | **7/7 identical** | 0.500 / 0.512 |

- Unbounded cache vs W=128 slice gives identical hypotheses on TV + all 6 Monsoon clips (consistent with prior fix report: slicing preserves attended keys and relative positions; frame-level maxabs ≤0.04–0.057). Relative-position cache slicing is not a cause.
- KV cache quantisation is **not present** in the production runner (past K/V stored float32), so it cannot explain the streaming gap. As a side result, symmetric int8 fake-quantisation of cached K/V left all TV/Monsoon6 hypotheses unchanged here — interesting for memory (KV cache is ~16–25 MB/chunk copied in float32; int8 would halve it) but untested on Libri/long clips and not needed for accuracy.
- Top-up: whole single-shot for the missed `test-clean:1008` (Libri 180 clean row, 15.06 s) gives **WER 2.33% / CER 0.97%** (68 tokens, enc 1.27 s), matching the prior report's 1-word whole WER; folded into the 180 rows below (`b7_whole_topup_1008.json`).

---

## 4. Accuracy improvement experiments

### 4.1 Stop-time whole-file refinement vs streaming U24 (B3 + B7 + stored)

Matched whole single-shot (same frontend, same pop norm, batch greedy TDT) vs U24:

| Set (n) | U24 stream WER / CER | Whole WER / CER | Overall WER stream → whole | String diffs (fmt-only) | Worse / better utts | Glued CER stream → whole |
|---|---|---|---|---|---|---|
| Libri 60+30 clean (60) | 2.629 / 1.095 | 2.542 / 0.963 | 2.629 → 2.542 | 19 (16) | 2 / 1 | 1.254 → 1.112 |
| Libri 60+30 other (30) | 3.130 / 1.082 | 2.306 / 0.754 | 3.130 → 2.306 | 16 (9) | 5 / 1 | 1.254 → 0.850 |
| **Libri 60+30 all (90, 1748 w)** | — | — | **2.803 → 2.460** (49→43 edits) | 35 (25) | 7 / 2 | — |
| Libri 180 clean (120) | 2.463 / 0.958 | 2.506 / 0.694 | — | 53 (41) | 7 / 7 | 1.039 → 0.737 |
| Libri 180 other (60) | 3.308 / 1.536 | 2.930 / 1.097 | — | 24 (12) | 7 / 4 | 1.700 → 1.230 |
| **Libri 180 all (180, 3372 w)** | 2.728 / 1.138 | **2.639 / 0.820** | **2.728 → 2.639** (92→89 edits) | 77 (53) | 14 / 11 | 1.245 → 0.890 |
| TV (1, 164 w) | 3.66 / 1.00 | **1.22 / 1.13** | 3.66 → 1.22 | — | 1 / 0 | **0.63 → 1.26** |
| Monsoon6 (6, 94 w) | 6.38 / 2.43 | 6.38 / 2.43 | 6.38 → 6.38 | 0 | 0 / 0 | — |
| Long-27 raw (27, 1152 w) | 6.944 / 5.274 | 2.170 / 0.471 | 6.944 → 2.170 (80→25 edits) | 24 (15) | 7 / 2 | 5.321 → 0.496 |
| Long-27 + detector/fallback only | 2.517 (29 edits) | — | 2.517 → 2.170 with always-whole refinement | — | — | — |

All 180 figures are for n=180 (fresh `b7_whole_libri180.json` has 179 clips due to a key collision on `test-other:1008` in the whole pass; `test-clean:1008` was run separately in B9 top-up: whole 2.33%/0.97%, 1 edit; `refine_stored_libri180.json` is the 180-clip analysis including it). Stored U24 180: clean 2.46/0.96, other 3.31/1.54 (matches fresh 2.463/0.958 and 3.308/1.536).

Key observations:
- On 180 clips, whole refinement helps **other** (−0.38 pp) and **CER** (−0.32 pp: spelling/number formats) but is slightly **worse on clean WER** (+0.04 pp); overall −0.09 pp WER (3 edits). On 60+30 the gain is larger (−0.34 pp; other −0.82 pp, clean −0.09 pp) because the 6 net edits include 2425 `and→in`, 2231 `with→was`, 582/388 names; could be subset noise (the two Libri subsets overlap in only 3 clean clips).
- Confidence/selection: see §4.2.

### 4.2 Refinement policies (60+30 in-sample policies; B3 analysis) and confidence picking

| Policy (60+30, 1748 ref words) | WER % | Word edits vs ref | Utterances refined | Audio share refined |
|---|---|---|---|---|
| Stream only (U24) | 2.803 | 49 | 0 | 0% |
| Always whole refinement | **2.460** | 43 | 90/90 | 100% |
| Oracle (min WER per utt) | 2.346 | 41 | — | — |
| Refine if dur ≥ 5 s | 2.460 | 43 | 56 (62%) | 83.3% |
| Refine if dur ≥ 6 s | **2.460** | 43 | 45 (50%) | 73.9% |
| Refine if dur ≥ 7 s | 2.574 | 45 | 36 (40%) | 64.6% |
| Refine if dur ≥ 8 s | 2.517 | 44 | 26 (29%) | 52.6% |
| Refine if dur ≥ 10 s | 2.632 | 46 | 19 (21%) | 43.0% |
| Refine if dur ≥ 12 s | 2.632 | 46 | 11 (12%) | 28.7% |
| Refine if dur ≥ 15 s | 2.746 | 48 | 8 (9%) | 22.3% |
| Refine lowest 20% stream token_p | 2.689 | 47 | 18 (20%) | 12.0% |
| Refine lowest 30% stream token_p | 2.574 | 45 | 27 (30%) | 21.4% |
| Refine lowest 20% stream token-margin | 2.574 | 45 | 18 (20%) | 13.8% |
| Refine lowest 30% stream token-margin | 2.574 | 45 | 27 (30%) | 21.9% |
| Refine lowest 50% stream token-margin | 2.574 | 45 | 45 (50%) | 39.3% |
| Refine if dur ≥ 6 s OR lowest 20% margin | **2.460** | 43 | 56 (62%) | 78.5% |
| Refine if dur ≥ 8 s OR lowest 20% margin | **2.460** | 43 | 42 (47%) | 65.5% |
| Pick whole if whole−stream mean token_p > −0.01 (both run) | **2.403** | 42 | 79 (88%) | 88.2% |
| Pick whole if whole−stream mean token_p > 0.0 | 2.517 | 44 | 45 (50%) | 43.1% |
| Pick whole if whole−stream mean token_margin > any δ∈[−0.02,+0.02] | 2.460 | 43 | 55–60 (61–67%) | 60–63% |

- **All** the 60+30 gain comes from utterances of 6–15 s (plus 172/1849 at 17.5 s): 6 word-diff events are concentrated in 8 utts; refining <6 s adds zero gain. On 180 clips the pattern reverses slightly (short <5 s whole worse on clean 1.34→1.51; 5–10 equal; other <5 s whole better 2.88→2.47) — so a `dur ≥ 6 s` rule is not universally better, just cheaper.
- Confidence selection captures part of the gain cheaply: lowest-30% margin gets 4 of 6 net edits at 22% audio. The confidence-delta picker (needs both passes) gets 42 vs 43 edits; with n=6 edits this is not a reliable gain. On 180, oracle headroom is 17 edits (2.135% vs 2.639%) but streaming joiner confidence is unavailable for the stored 180 hyps and was not informative enough on 60+30.
- **Cost of always-whole:** measured whole enc RTF 0.063 (clean) / 0.076 (other) on 60+30 → whole encode total 42.0 s vs streaming encoder 110.7 s (enc RTF 0.164/0.202) = **+38% encoder compute** over all audio, all added at stop (+0.06–0.10 s per audio-second, e.g. ~0.9 s for 12 s, ~1.9 s for 22 s, ~3–4 s for 43 s TV under quiet host; B1 contended TV whole 14.3 s). No extra memory (raw audio/mel buffer already kept for fallback).
- **Two-pass/tail alternatives:** stream-vs-whole word-diff events on 60+30 are spread (15 events; median position 0.41; only 2 in last quartile; 4/15 within last 5 s, 8/15 within last 8 s; examples: `test-clean:1849` pos 0.05/0.14, `test-other:388` 0.05, `test-other:2231` 0.30, `known:1455` 0.41–0.67, `test-clean:172` 1.00). Overlap-rescoring only the tail would miss most differences; whole-file (or windowed whole) refinement is the effective two-pass. A "local window re-decode" would add complexity for a subset of the same 43-edit gain.

### 4.3 Decoder tweaks (B8, offline on 90 streaming frame streams; base replay exact)

| Variant | clean WER / CER | other WER / CER | Diffs vs base | Joins | Verdict |
|---|---|---|---|---|---|
| base greedy | 2.629 / 1.095 | 3.130 / 1.082 | 0 | 3979 | baseline |
| blank_bias −1.0 (logit) | 2.980 / 1.228 | 3.295 / 1.148 | 25 | 3989 | worse both |
| blank_bias −0.5 | 2.717 / 1.112 | 3.130 / 1.082 | 13 | 3981 | clean worse |
| blank_bias +0.5 | 2.629 / 1.095 | 3.130 / 1.082 | 23 | 3977 | identical WER |
| blank_bias +1.0 | 2.629 / 1.095 | 3.295 / 1.115 | 37 | 3979 | other worse |
| dur_bias [0,−.5,−1,−1.5,−2] | 2.629 / 1.095 | 3.460 / 1.246 | 4 | 4113 | other +0.33 pp worse |
| dur_bias [0,−.25,−.5,−.75,−1] | 2.629 / 1.095 | 3.295 / 1.148 | 1 | 4038 | other +0.16 pp worse |
| dur_bias [0,+.25,+.5,+.75,+1] | 2.629 / 1.095 | 3.130 / 1.082 | 0 | 3936 | identical |
| blank advance-1 (ignore blank duration) | 2.717 / 1.112 | 3.130 / 1.082 | 2 | 4420 | clean worse |
| veto blank skip (peek skipped frames) | 2.717 / 1.112 | 3.130 / 1.082 | 2 | 4524 | clean worse |
| no non-blank skip (frame-sync) | **14.724 / 14.008** | 6.260 / 3.870 | 21 | 5674 | catastrophic |

Prior `blank_penalty_sweep` (sherpa decoder, 4 threads) similarly found penalty 0 best (penalty ≥0.5 worsened Monsoon6 and/or TV). Context/hotword biasing was not pursued: no word list exists for TV/Libri/Monsoon; biasing cannot be evaluated reference-free here, and errors above are mostly spacing/tokenisation rather than rare-word substitutions (except names like `Estaphania`, `Arsinoe`).

---

## 5. Literature (2024–2026) and concrete ideas

| Paper / source | Core point | Concrete idea for Frost (honest status) |
|---|---|---|
| Noroozi et al., *Stateful Conformer with Cache-based Inference for Streaming ASR*, arXiv:2312.17279 (2024) (NeMo cache-aware FastConformer) | Constrain left/right context **during training** (chunk-aware lookahead) and cache activations; train/inference context consistency is what removes the offline-streaming gap; on LibriSpeech test-other 6.3% RNNT at 1.36 s vs 11.3% buffered | Our stateful runner is an inference-only retrofit on a full-context model; residual token flips/collapses are context-mismatch effects. Robust fix = fine-tune/adapt encoder with chunk-aware L=128/A=24 masks (not training-free); or use NeMo cache-aware streaming checkpoints. |
| *Beyond Fresh Starts: Stateful Inference for Streaming ASR in Conversational Voice Agents*, arXiv:2608.22101 (2026) | Limited real-time memory makes streaming models fragile to long silences/backchannels; carrying cross-utterance state (KV/history) cuts onset WER 15–21% | Cheap experiment: preserve/soft-reset encoder KV cache between utterances in a session instead of full `reset()`, to reduce turn-onset errors (needs a session-state design + onset-labelled test set). |
| *Pushing the Limits of On-Device Streaming ASR*, arXiv:2604.14493 (2026) | 50+ config benchmark; Nemotron streaming strongest on CPU; mixed-precision/k-quant + graph fusion shrink 2.47 GB model | Mixed-precision/importance-weighted quantisation for encoder (int8→FP16 for sensitive layers) could remove DQL noise without static-scale guessing — but adds model size/latency; not tested here. |
| *StableQuant: Layer Adaptive PTQ for Speech Foundation Models*, arXiv:2504.14915 (2025); *Activation Outliers in Transformer Quantization*, arXiv:2603.04308 (2026) | Percentile-based, layer-adaptive outlier removal before choosing quantisation range; outliers dominate scale choice in speech encoders | Exactly matches our diagnosis: Monsoon 0005 had a 49× outlier in `/layers.1/conv/activation/Mul_output_0` that broke mixed static calibration. A principled version of clip150 / Clip+DQL: per-layer percentile-clipped calibration (e.g. p99.9) or MSE-optimal clipping per node, then static scales. Expected realistic gain: removes DQL chunk-dependence with ≤0.1 pp WER drift; not a large WER gain (our clip150 Libri test +0.09/+0.17 pp suggests calibration must be validated on Libri held-out before adoption). |
| *E-BATS: Efficient Backpropagation-Free TTA for Speech Foundation Models*, arXiv:2506.07078 (2025/2026); *Continual TTA for End-to-End ASR*, EMNLP 2024 (aclanthology 2024.emnlp-main.1116); *Examining TTA for Personalized Child Speech Recognition*, arXiv:2409.13095 (2025) | TTA via normalisation-statistic adaptation / entropy objectives with frozen backbones, no backprop; adaptation to speaker/domain shifts | Runtime manifestation: adapt per-utterance/per-session activation ranges or normalisation statistics (EMA/running percentile calibration of DQL bounds / running mel norm) instead of fixed calibration. Our validation already shows running Welford mel norm is safe (TV +1.22 pp vs non-causal utterance norm; Libri unchanged), fixed global stats unsafe (Monsoon 39%). A running-percentile DQL bound (graph scales as inputs updated per chunk) is the natural next step; requires graph rewrite (223 scale inputs) and a probe output for activation stats, not attempted. |
| *Adapting Whisper for Streaming via Two-Pass Decoding* (U2: causal CTC first pass + full-attention decoder rerank), arXiv:2506.12154 (2025); *Non-Intrusive ASR Refinement: From Output-Level Correction to Full-Model Distillation* (survey), arXiv:2508.07285 (2025); *Joint Audio/Text Training for Transformer Rescorer of Streaming Speech*, arXiv:2211.00174; Sainath et al. two-pass arXiv:1908.10992 | Two-pass (streaming first pass + non-causal second pass) is the standard latency-neutral way to recover offline accuracy | Our "stop-time whole single-shot refinement" is the simplest two-pass (same encoder, single-shot call at `finish()`); it captures the entire measured gain (60+30 2.80→2.46, TV 3.66→1.22, 180 2.73→2.64) without a new model. Next step from the literature: confidence-gated second pass (we tested: picks 42 vs 43 edits) or a lightweight learned rescorer on hypotheses; windowed local second pass is dominated by whole-file here. |
| Xu et al., *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (TDT), ICML 2023; sherpa-onnx PR #4084 (TDT `modified_beam_search` frame-ranking fix) | TDT greedy skips frames by predicted duration; beam search with TDT must rank hypotheses at different frames correctly | Greedy duration skips can jump over short words (TV "to"). Our offline duration-bias / blank-advance / skip-veto tests did not recover net WER; a proper TDT beam (keeping hypotheses at their own frames, as PR #4084 fixes) is the remaining decoder-side option, cost ~beam× joiner calls, untested here. |
| *Efficient Streaming LLM for Speech Recognition* (SpeechLLM-XL), arXiv:2410.03752 (2024) | Limited attention window + chunking for linear-cost streaming LLM decoder; extrapolation beyond training window degrades | Caution for L/W: our L=256/unlimited TV result (worse) matches "longer context not always better" under train/inference mismatch. |

---

## 6. Recommendations

### Safe (no added latency, no accuracy regression demonstrated)
1. **Keep U24 streaming as committed** (Q=16, A=24, L=128, W=128, dynamic DQL, chunk_full mask; `DEFAULT_GRAPH_OPTS` bit-exact optimisations). No streaming-only knob tested (A, L/W, DQL calibration/clipping, decoder rules) gives a robust accuracy gain; several give small regressions or new collapses.
2. **Keep the collapse detector + whole-file fallback** (`docs/STATEFUL_HARDEN_REPORT.md` §4): 0 FP on 93 speech + 6 non-speech probes; long-40 4.09→2.81%, known-7 13.48→2.25%, long-27 6.94→2.52% (recomputed here); extra compute ~1% on long-clip sets.
3. **Do not deploy static DQL (`tvre`) or global fixed normalisation**: static TV DQL raises Monsoon6 6.38→7.45 and slightly hurts Libri 60+30; fixed TV norm gave 39.4% Monsoon WER (prior). If a calibrated-DQL build is ever wanted, use percentile-clipped per-layer ranges (StableQuant-style) validated on held-out Libri/TV/Monsoon, not raw TV ranges.
4. **Measurement hygiene:** report spacing/tokenisation-aware metrics alongside `frost.wer` (glued CER; or merge `T V` / compound splits in the normaliser) — TV U24 3.66% WER is 0.63% glued CER; 25/35 stream-vs-whole 60+30 diffs are format-only. Also note production uses causal `running` norm: live TV WER is ~4.88% vs 3.66% utterance-norm benchmark (prior validation).

### Optional end-of-utterance refinement (latency only at stop; reuses fallback code)
5. **Always run whole-file single-shot at `finish()`** (same session, `single_shot_encode` + `batch_tdt`, reuse buffered raw audio/mel) if the product accepts ~0.06–0.10 × duration added at stop:
   - Expected WER: 60+30 2.80→2.46% (clean 2.63→2.54, other 3.13→2.31); TV 3.66→1.22%; Monsoon6 unchanged 6.38%; 180 clips 2.728→2.639% (CER 1.138→0.820; clean +0.04 worse, other −0.38); long-27 post-fallback 2.52→2.17%.
   - Cost: ~+38% encoder compute over all audio (whole enc RTF 0.063–0.10 vs streaming 0.16–0.20), added only at stop; 42 s extra on 627 s Libri90; ~0.9 s for 12 s utterance; TV whole single-shot ~3–11 s depending on host (B1 contended 14.3 s).
6. **If universal whole refinement is too costly, gate it** (indicative, in-sample): `dur ≥ 6 s` (50% utts, 74% audio, same 2.460% on 60+30) or `dur ≥ 8 s OR lowest-20% token-margin` (47% utts, 65.5% audio, 2.460%), or `lowest-30% token-margin` (30% utts, 22% audio, 2.574% = 4/6 edits). Gate must still always refine detector-flagged utterances. Margin/token-p thresholds need re-tuning per normaliser and out-of-sample validation (180-clip data lacks confidence scores; oracle 2.13% shows selection headroom but confidence-pick only added 1 edit on 60+30).
7. **Skip** stream/whole confidence-delta pickers (needs both passes, +1 edit), tail-only rescoring (differences spread through utterances), and decoder tweaks (no gain). Revisit only with a trained second-pass rescorer / TDT beam search as separate projects.

---

## 7. Caveats
- **Small n / single-clip TV & Monsoon6.** TV = 1 clip, 164 words (1 word = 0.61 pp); Monsoon6 = 6 clips, 94 words (1 word = 1.06 pp). TV 2.44 vs 3.66 = 2 word edits in WER terms; DQL/A/L variants shuffle which 1–2 tokenisation flips occur. Do not over-interpret TV or Monsoon deltas. Libri 60+30 = 1748 words (1 edit = 0.057 pp), 180 = 3372 words (1 edit = 0.030 pp) — refinement deltas of 3–6 edits are small but consistent across the two disjoint subsets (60+30 −0.34 pp; 180 −0.09 pp WER / −0.32 pp CER).
- **In-sample policy thresholds.** Duration/confidence thresholds were chosen on the same 90 utts; gains beyond "always whole" are not out-of-sample validated. 180-policy numbers lack confidence gating.
- **180 artifact.** `b7_whole_libri180.json` has 179 clips (key collision overwrote `test-clean:1008` with `test-other:1008`); `test-clean:1008` was run separately in B9 (`b7_whole_topup_1008.json`) and `refine_stored_libri180.json` includes all 180. Stored U24 180 hyps lack confidence scores (no confidence-gated policy on 180).
- **B9 timing** (77-input graph without graph-opt `linpos_cache`, 4-core host shared with other agents): enc RTF 0.50–0.57, not comparable to the optimized-graph numbers.
- **Harness.** All numbers use utterance-normalised mel fed in live cadence blocks (`feed_mel`), incremental greedy TDT, `frost.wer` marks-kept. B3 stream reproduced committed U24 60+30 exactly (90/90 WER/CER) and whole reproduced 2.54/2.31. Production `running` normaliser differs (TV +1.22 pp per prior validation).
- **Timing noise.** Shared 4-core host with other wave-9 agents; B2 77-graph enc RTF was inflated 0.8–2.9×; use B3/B7 quiet-window RTFs and frame-count ratios (E=Q+A=40 per chunk; A28 E=44; whole single-shot 0.06–0.10 RTF).
- **KV quant / W=None** (§3.6) uses fake per-frame/head symmetric int8 on cached K/V in the 77-input graph; not a bit-exact int8-KV kernel.

---

## 8. Files (temp `wave9_acc/`)
- Scripts: `w9lib.py` (runners/lock/data/TDT scoring), `w9static.py` (in-memory static/clip DQL on optimized graph), `make_calib.py`, `run_b1_diag.py`, `run_b2_static.py`, `run_b3_refine.py`, `run_b6_static_eval.py`, `run_b7_whole_only.py`, `run_b8_decoder.py`, `run_b9_topup.py`, `run_chain2.py`, `analyze_b3.py`, `analyze_refine_stored.py`, `combine.py`.
- Results JSON: `b1_diag.json`, `b2_static.json`, `b3_refine_libri90.json`, `b3_refine_libri90_analysis.json`, `b6_static_clip150_libri90.json`, `b6_clipdyn_tvre_tvmonsoon.json`, `b6_clipdyn_clip150_tvmonsoon.json`, `b7_whole_libri180.json`, `b7_whole_topup_1008.json`, `b7_whole_long27.json`, `b8_decoder_sweep.json`, `b9_kv_slice.json`, `refine_stored_libri180.json`, `refine_stored_long27.json`, **`experiments.json`**, **`diagnosis.json`**.
- Offline decoder-replay frames `b3_frames_libri90.npz` (13 MB float16) were deleted after the B8 sweep (disk-tight); `b8_decoder_sweep.json` keeps all results. Logs: `b1_diag.log`, `b2_static.log`, `b3_refine_libri90.log`, `b6_*.log`, `b7_*.log`, `b8_decoder_sweep.log`, `b9_topup.log`, `chain2_stdout.log`.
- Repo untouched; no ONNX written to disk; heavy lock released.
