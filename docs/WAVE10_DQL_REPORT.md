# Wave-10 P1 — Per-utterance running-envelope static DQL calibration (I02)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19. **Temp-only dir:** `%LOCALAPPDATA%\Temp\opencode\wave10_dql\`. **Repo untouched** (no edits to `frost-asr`).
**Scope:** replace the 222 surviving `DynamicQuantizeLinear` (DQL) nodes of the frozen Parakeet-0.6B-v2 int8
encoder with runtime-fed `QuantizeLinear` scales/zero-points and drive them from a per-utterance running range
envelope (clean prior + monotone margin/headroom + optional freeze + optional chunk-0 warm restart + symmetric
max-abs variants). Evaluated with the repo `StatefulParakeetSession` (U24: Q=16, A=24, L=128, W=128,
`normalizer="utterance"`, live-cadence `feed_mel`) on TV (43.4 s), Monsoon6, Libri 60+30, long-27, plus
streaming-vs-whole-file feature comparison.

---

## 0. TL;DR / verdict

**Focus question:** *Can per-utterance adaptive DQL ranges deliver TV ≈ 2.44 % without Monsoon6 or Libri regression
(vs dynamic U24 3.66 / 6.38 / 2.63+3.13)?*

**Verdict: NO for a principled accuracy fix — TV 2.44 % is reproducible, but every envelope scheme still costs
≥ 1 word edit on held-out Libri 60+30, and TV differences are 1–4 token flips on 164 words (noise).**
- **TV + Monsoon6: conditionally YES.** Six envelope variants match TV 2.44 / Monsoon6 6.38 (`env_c150_m0`,
  `env_c150_m10`, `env_c150_m25`, `env_c150_m10_f1`, `env_c150_m25_f2`, `env_c200_m10`; prior clip150 or clip200 +
  margin 0–25 %, with/without freeze); `env_trim1_m25` reaches TV **1.83** / Monsoon6 6.38;
  `warm_c150_m25` reaches TV **1.22** (whole-file ref 1.22) but Monsoon6 7.45 ("No expedient"). Monsoon0
  ("No experience.") is decided almost entirely by the chunk-0 scale regime (the clip is 1.5 s ≈ 2 chunks):
  every clip150/clip200/trim1-prior scheme keeps it, every TV-prior (`tvre`) scheme and warm-restart-25 % flips it.
  **Nothing beats `static_c150` on TV+Monsoon** (which already gives 2.44 / 6.38).
- **Held-out Libri 90: NO.** Dynamic U24 baseline 2.629 / 3.130 (30 / 19 word edits; clean CER 1.095, other 1.082).
  All 10 envelope schemes evaluated on Libri90 have **+1 to +3 word edits** on clean and/or other:
  best are `env_trim1_m25` and `env_trim1_m25_f2` (clean **2.629 / 1.046** = dynamic WER parity and *better* CER,
  other **3.295 / 1.148** = +1 edit, +0.165 pp) and `env_c200_m10` (clean 2.629 / 1.046, other 3.624 / 1.345 = +3 edits).
  The clip150-prior envelope is **not** better than static clip150 on Libri90: `env_c150_m25` is *worse* on clean
  (2.892 vs 2.717, +3 edits) and equal on other (3.295, +1); `env_c150_m10` 2.805 / 3.295.
- **But the envelope does fix a real static-DQL failure mode on long clips:** on long-27, `static_c150` (and
  `warm_c150_m25`, `env_trim1_*_f2/m10`) cause a **partial collapse of `test-clean_long:319`** (16.3 s clip: 34 tokens,
  WER 5.6 % → **63.9 %**, −21 words). `env_c150_m25` (margin 25 %, no freeze, clip150 prior) **does not collapse it**
  (86 tokens, WER 5.6 %, identical hyp to dynamic) and on long-27 equals dynamic on known-7 and out-clean, improving
  out-other by 2 edits (13 vs 15); **zero new collapses / no low-token utterances** across all 6 long-27 schemes tested.
- **Feature drift:** streaming-vs-whole-file feature gap is dominated by streaming geometry, not DQL. Running
  envelope outputs are ~equally far from whole-file single-shot frames as dynamic/static (TV+Monsoon cos vs whole
  0.918–0.926 vs dynamic stream 0.924; rel-L2 0.34–0.36 vs 0.318). On one Libri clip the envelope is slightly closer
  to whole-file than static clip150 (cos 0.887 → 0.894–0.898, rel-L2 0.469 → 0.445–0.457; dynamic stream 0.919/0.396).
  Chunked-vs-batch drift is not materially shrunk.
- **Cost:** ~0.03–0.2 ms extra Python per chunk (total 0.3–0.5 ms/call incl. 444 scalar feeds + 444 scalar stats
  outputs, on 170–400 ms chunks = **<0.2 %**); enc RTF unchanged within contention noise; chunk-0 warm restart costs
  +1 chunk/utterance (+17 % calls on Libri90; enc RTF 0.13 → 0.17–0.20).
- **If one wanted to ship something from this line:** only `env_c150_m25` is interesting as a **long-clip collapse
  guard** (avoids static-DQL's 319 collapse, zero new collapses on long-27, neutral-or-better on long-27), but it must
  be paired with dynamic DQL for the main path because on Libri90 clean it is +3 edits. It is **not** an accuracy fix
  and **not recommended** as a replacement for dynamic DQL.

---

## 1. Implementation (temp-only, in-memory build)

**Graph patch** (`dql_env_lib.py: build_env_patched_model`): build the repo's current default optimized graph
in memory via `se._build_patched_model_ex(None, lookahead_q=16, graph_opts=DEFAULT_GRAPH_OPTS)` where
`DEFAULT_GRAPH_OPTS = (linpos_cache, linpos_pt, dw_exact, nomask, pre_nomask)`. After these opts **222** DQL nodes
remain (the `pos_enc/Slice` DQL is removed by `linpos_cache`; calibration JSONs have 223, mapped by node name).
For each DQL `x → (y, s, z)`:
- promote `s` (`float32` scalar) and `z` (`uint8` scalar) to **graph inputs** keeping their original tensor names
  (all 217 MatMulInteger / 77 ConvInteger / 294 Mul consumers unchanged; scale/zp prior values reproduce
  `calib_*.json` bit-for-bit, `max |Δscale| = 0.0`, `Δzp = 0`);
- replace the node in place with `QuantizeLinear(x, s, z) → y` (the original DQL name is kept). Implicit saturation
  of `QuantizeLinear` performs the input clamp to the effective range `[-zp·scale, (255−zp)·scale]`;
- append `ReduceMin(x)` and `ReduceMax(x)` (scalars, `keepdims=0`) as graph outputs `dqlprobe/env/<i>/{min,max}`
  so the runner observes the true (unclamped) per-chunk min/max of every DQL input.
Resulting graph: **545 inputs / 518 outputs / 5451 nodes** (was 101 / 74 / ~5007); `onnx.checker` clean;
weights untouched; external-data-free in-memory build. Session build: ~4–14 s (+ `LinPosCache` built with
`pretranspose=True` to match `linpos_pt`).

**Runner** (`dql_env_lib.py: EnvController`, `EnvSession`): a thin proxy around the ORT session that the repo
`StatefulParakeetEncoder` uses unchanged (base 101 inputs / 74 outputs visible; `use_iobinding=False` because the
proxy is not an ORT `InferenceSession`; `IOBinding` code path disabled cleanly). On every chunk it:
1. detects utterance start (`cache_len == 0` and empty KV past) → resets envelope to the configured prior;
2. computes `scale = (hi−lo)/255`, `zp = clip(rint(−lo/scale), 0, 255)` (float32, exactly `make_calib`'s formula),
   and injects 222 float32 + 222 uint8 scalar feeds;
3. runs the same ORT call, reads the 444 scalar stats outputs (vectorized `np.fromiter`), records clipping/over-width
   diagnostics, and updates the envelope for the next chunk:
   - event-driven monotone envelope: `if m < lo: lo ← m − margin·(hi−lo)`; `if M > hi: hi ← M + margin·(hi−lo)`
     (zero is always kept inside `[lo, hi]`; no update when the chunk stays inside the current range);
   - `freeze_after=k`: stop updating after the first `k` observed chunks (`f=0` = static prior, `f=1` = chunk-0-only
     static, `f=2` = first 2 chunks, `f=None` = running);
   - `sym=True`: symmetric max-abs envelope `A ← max(A, |m|, |M|)·(1+margin)`, `lo=−A, hi=A`;
   - `warm_restart=True`: chunk 0 is first run with the prior, the envelope is updated from chunk-0 stats, then
     chunk 0 is **re-run** with the new scales (costs +1 graph call per utterance).
Diagnostics per chunk: observed min/max, effective bounds, `n_clip` (nodes whose chunk min/max exceed effective
bounds by >0.2 % of that chunk's zero-included dynamic span), max clip excess, `over_bits = mean log2(our_span /
dynamic_chunk_span)`, span ratio, expansion count/growth.

**Control validation:** `static_c150` (frozen at `calib_clip150.json`) reproduces the wave-9 static-clip150
results: TV 2.44/0.88, Monsoon6 6.38/2.43; Libri90 clean 2.717/1.129, other 3.295/1.148 (WER identical to B6
2.717/3.295; 3/90 utt hyps differ from the wave-9 B6 JSON — 1 CER edit at `test-other:2813` ("Montnorris" vs B6
"Montnoris"), attributable to the repo P0 graph opts `linpos_pt/pre_nomask` integrated after wave-9; vs the stored
dynamic baseline our control changes 5 utts = B6's 6 minus 2813). `static_tvre` reproduces static TV: TV 2.44,
Monsoon6 7.45 ("No expedient").

---

## 2. Results

WER/CER are percentages (%). "Δedits" = word edits vs stored dynamic-U24 baseline for TV/Monsoon6
(`wave9_acc/b1_diag.json` U24) and Libri90 (`graph_opt/eval_libri90_base_quiet.json` baseline; **baseline caveat**
in §5). Monsoon6 CER is 2.43 for all schemes in the 101-input expanded graph (punctuation-only difference vs the
77-input graph's 2.23).

**Baselines:** dynamic U24: TV **3.66/1.00**, Monsoon6 **6.38/2.23–2.43**, Libri90 clean **2.629/1.095** (30 edits),
other **3.130/1.082** (19 edits), long-27 all **6.944/5.274** (known7 13.483/11.989, out_clean 6.636/5.413,
out_other 3.348/1.054). Static clip150 (wave-9 B6): TV **2.44/0.88**, Monsoon6 **6.38/2.43**, Libri90
**2.717/1.129** + **3.295/1.181**. Static TV (B2): TV 2.44, Monsoon6 7.45.

### 2.1 TV (43.4 s) + Monsoon6 — 24 schemes (all evaluated, `tvmon.json` + `tvmon2.json`)

| Scheme (prior, m=margin, f=freeze, warm/sym) | TV WER/CER | Monsoon6 WER/CER | Δedits TV / Mon | Envelope diag (TV unless noted) |
|---|---|---|---|---|
| *dynamic U24 baseline (stored)* | 3.66/1.00 | 6.38/2.23–2.43 | 0 / 0 | — |
| `static_c150` (clip150, f=0) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 0/34 exp; clipN 18.2, over 0.54 bits |
| `static_tvre` (tvre, f=0) | 2.44/0.88 | 7.45/3.04 | −2 / +1 | 0/34 exp (static TV; flips "No expedient") |
| `static_c200` (clip200, f=0) | 2.44/0.88 | 6.38/2.43 | −2 / 0 | 0/34 exp |
| `static_trim1` (trim1, f=0) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 0/34 exp |
| `env_tv_m0` (tvre, m=0) | 3.66/1.00 | 7.45/3.04 | 0 / +1 | 32/34 exp, 364 node-exp; over 0.38 |
| `env_tv_m10` (tvre, m=.10) | 3.66/1.00 | 7.45/3.04 | 0 / +1 | 32/34 exp, 246 node-exp; over 0.47 |
| `env_tv_m25` (tvre, m=.25) | 3.66/1.00 | 7.45/3.04 | 0 / +1 | 34/34 exp, 236 node-exp; over 0.59 |
| `env_tv_m25_f2` (tvre, m=.25, f=2) | 3.66/1.00 | 7.45/3.04 | 0 / +1 | 2/34 exp; over 0.40 |
| `env_c150_m0` (clip150, m=0) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 30/34 exp, 111 node-exp; over 0.55 |
| `env_c150_m10` (clip150, m=.10) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 29/34 exp, 80 node-exp; over 0.58 |
| `env_c150_m25` (clip150, m=.25) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 30/34 exp, 85 node-exp; over 0.63 |
| `env_c150_m50` (clip150, m=.50) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 28/34 exp; over 0.69 |
| `env_c150_m10_f1` (m=.10, f=1) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 1/34 exp (10 nodes); over 0.55 |
| `env_c150_m25_f1` (m=.25, f=1) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 1/34 exp (10 nodes); over 0.56 |
| `env_c150_m10_f2` (m=.10, f=2) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 2/34 exp (14 nodes); over 0.56 |
| `env_c150_m25_f2` (m=.25, f=2) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 2/34 exp (13 nodes); over 0.57 |
| `env_c200_m10` (clip200, m=.10) | **2.44/0.88** | **6.38/2.43** | −2 / 0 | 29/34 exp; over 0.60 |
| `env_c200_m25` (clip200, m=.25) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 29/34 exp; over 0.64 |
| `warm_c150_m25` (warm, m=.25) | **1.22/0.75** | 7.45/3.04 | −4 / +1 | 28/35 calls; +1 chunk/utt; over 0.62 |
| `warm_c150_m100` (warm, m=1.0) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 31/35 calls; over 0.80 |
| `warm_c150_m25_f2` (warm, m=.25, f=2) | **2.44/0.88** | 7.45/3.04 | −2 / +1 | 2/35 calls; over 0.57 |
| `sym_tv_m25` (tvre, sym, m=.25) | 3.66/1.00 | 7.45/3.04 | 0 / +1 | 34/34 exp; over 0.94 |
| `sym_c150_m25` (clip150, sym, m=.25) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 24/34 exp; over 1.03 |
| `env_trim1_m25` (trim1, m=.25) | **1.83/0.50** | **6.38/2.43** | −3 / 0 | 30/34 exp, 121 node-exp; over 0.62 |
| `env_trim1_m25_f2` (trim1, m=.25, f=2) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 2/34 exp; over 0.57 (from `tvmon2.json`) |
| `env_trim1_m10` (trim1, m=.10) | 3.66/1.00 | 6.38/2.43 | 0 / 0 | 33/34 exp; over 0.56 (from `tvmon2.json`) |

TV transcript edits (164 words; dynamic = `tv→t v` (2 edits) + `media tech→mediatech` (2) + −to + −so = 6 edits):
- TV 2.44 (4 edits) has two modes: `media tech→mediatech`, −to, −so (clip150 prior: static_c150, env_c150_m25), or
  `tv→t v`, −to, −so (TV-range/clip200 prior: static_tvre, env_c200_m10);
- `env_trim1_m25` TV 1.83 (3 edits): `tv→t v` (2) + −so (1) — fixes MediaTech and −to;
- `warm_c150_m25` TV 1.22 (2 edits): −to, −so only — fixes both `tv→t v` and MediaTech (= whole-file single-shot TV WER 1.22);
- TV 3.66 = same 6 edits as dynamic (all `env_tv_*` schemes; note `env_tv_*` behaves like dynamic on TV because the
  envelope immediately expands on TV — see §4).

**Monsoon6:** all schemes are either 6.38/2.43 (6 edits; hyp "No experience."), 7.45/3.04 (7 edits; "No expedient.")
— the single word flip is on clip `monsoon:0` (1.5 s audio, 19 encoder frames, 2 chunks). No other Monsoon clip
hypothesis changes across all 24 schemes. `env_c150_*`/`env_c200_*`/`env_trim1_*` keep "No experience."; `env_tv_*`,
`static_tvre`, `sym_tv_m25`, `warm_c150_m25`, `warm_c150_m25_f2` flip it.

### 2.2 Libri 60+30 (90 utts, 1141 clean / 607 other ref words) — 10 schemes (`libri90.json`, `libri90_b.json`)

Dynamic baseline: clean **2.629/1.095** (30 edits), other **3.130/1.082** (19 edits).
Static clip150 (B6 / our control): clean **2.717/1.129** (31 edits, +1), other **3.295/1.181** (20 edits, +1; our
run 1.148 because utt 2813 hyp differs by 1 char).

| Scheme | libri clean WER/CER | clean edits (Δ) | libri other WER/CER | other edits (Δ) | diff utts vs dyn | Recurring new/edit-neutral utts |
|---|---|---|---|---|---|---|
| *dynamic U24 baseline* | 2.629/1.095 | 30 | 3.130/1.082 | 19 | — | — |
| `static_c150` | 2.717/1.129 | 31 (+1) | 3.295/1.148 | 20 (+1) | clean 4, other 1 | +1: clean 1892 (mister→mr), other 1455 (and→in); neutral: 688, 2064, 2322 |
| `env_c150_m10` | 2.805/1.162 | 32 (+2) | 3.295/1.148 | 20 (+1) | clean 4, other 1 | +1: clean 1376 (in→and), 1892; other 1455; neutral 688, 2064, 2813 |
| `env_c150_m25` | 2.892/1.228 | 33 (+3) | 3.295/1.181 | 20 (+1) | clean 5, other 2 | +1: clean 946 (+yet), 1376, 1892; other 1455; neutral 688, 2064, 2813 |
| `env_c150_m25_f2` | 2.892/1.228 | 33 (+3) | 3.295/1.181 | 20 (+1) | clean 5, other 2 | same as `env_c150_m25` |
| `env_c200_m10` | **2.629/1.046** | 30 (0) | 3.624/1.345 | 22 (+3) | clean 1, other 4 | +1: other 0 (am→m), 388 (lilburn→loborne), 1455 (and→in); neutral 688, 2813 |
| `warm_c150_m25` | 2.717/1.079 | 31 (+1) | 3.295/1.148 | 20 (+1) | clean 2, other 2 | +1: clean 1376 (in→and), other 1455 (and→in); neutral 688, 2813 |
| `warm_c150_m25_f2` | 2.717/1.079 | 31 (+1) | 3.295/1.148 | 20 (+1) | clean 2, other 1 | same as `warm_c150_m25` |
| `env_trim1_m25` | **2.629/1.046** | 30 (0) | 3.295/1.148 | 20 (+1) | clean 1, other 2 | +1: other 0 (am→m); neutral 688, 2813 |
| `env_trim1_m25_f2` | **2.629/1.046** | 30 (0) | 3.295/1.148 | 20 (+1) | clean 1, other 2 | +1: other 0 (am→m); neutral 688, 2813 |
| `env_trim1_m10` | 2.717/1.062 | 31 (+1) | 3.295/1.148 | 20 (+1) | clean 2, other 2 | +1: clean 946 (grim→grimm), other 0 (am→m); neutral 688, 2813 |

- No collapses on Libri90 (no low-token utts) for any scheme.
- **No scheme achieves dynamic parity on both subsets.** The best Libri profile is `env_trim1_m25` /
  `env_trim1_m25_f2`: clean equals dynamic (30 edits; CER actually better 1.046 vs 1.095 because utt 688's
  "larksburgh" is closer than dynamic's "larksborough"), other is +1 edit (3.295 = same as static clip150 other).
  The clip150-prior envelope is *worse* than static clip150 on clean (2.892 vs 2.717) — the running expansion adds
  two new single-word errors (946, 1376) without removing any of static clip150's edits.
- The regression is the same kind seen in wave-9: 1–3 isolated word edits on 1748 words, not systematic, but
  consistent in sign across every scheme tested (0 schemes improve WER on either subset vs dynamic).

### 2.3 Long-27 (27 clips, 421.7 s: known7 / 10 out-of-set clean / 10 other) — 6 schemes (`long27.json`, `long27_b.json`)

Dynamic baseline: known7 **13.48/11.99** (36 edits), out_clean **6.64/5.41** (29 edits), out_other **3.35/1.05**
(15 edits), all 6.94/5.27.

| Scheme | known7 WER (Δedits) | out_clean WER (Δedits) | out_other WER (Δedits) | Collapses / low-token | test-clean_long:319 (16.3 s) | test-clean_long:1790 (13.9 s, known collapse) |
|---|---|---|---|---|---|---|
| *dynamic U24 baseline* | 13.48 (+0) | 6.64 (+0) | 3.35 (+0) | 0 | 86 tok, 5.6 % | 32 tok, 65.6 % |
| `env_c150_m25` | **13.48 (+0)** | **6.64 (+0)** | **2.90 (−2)** | **0** | **86 tok, 5.6 % (no collapse)** | 32 tok, 65.6 % |
| `static_c150` | 13.48 (+0) | 11.44 (+21) | 2.90 (−2) | 0* | **34 tok, 63.9 % (partial collapse)** | 32 tok, 65.6 % |
| `warm_c150_m25` | 13.48 (+0) | 11.44 (+21) | 2.90 (−2) | 0* | 34 tok, 63.9 % | 32 tok, 65.6 % |
| `env_trim1_m25` | 13.48 (+0) | 10.07 (+15) | 3.12 (−1) | 0* | 34 tok, 63.9 % | 100 tok, 46.9 % (better) |
| `env_trim1_m25_f2` | 13.48 (+0) | 11.44 (+21) | 2.90 (−2) | 0* | 34 tok, 63.9 % | 32 tok, 65.6 % |
| `env_trim1_m10` | 13.48 (+0) | 11.44 (+21) | 3.12 (−1) | 0* | 34 tok, 63.9 % | 32 tok, 65.6 % |

\* These schemes have **zero low-token utts (≤2 tokens)** and pass the collapse heuristic, but `test-clean_long:319`
is a **partial greedy-TDT collapse** (34 tokens for 16.3 s / 54-word ref, 21 consecutive words deleted, WER
5.6 % → 63.9 %). It is identical for `static_c150` and every trim1/warm/frozen scheme; only the unfrozen
clip150-envelope `env_c150_m25` avoids it (expansion on 12/13 chunks) and reproduces the dynamic hyp exactly.
- `env_c150_m25` differs from dynamic on only 1/27 long clips (`test-other_long:354`: "extracted"→"extract of",
  −2 edits); the full test-clean long set (known7 + out_clean, 17 clips) is transcript-identical to dynamic.
- `known:1455` (WER 63.3 % in both dynamic and all schemes — it is a hard clip, not a DQL collapse) and
  `test-clean_long:1790` (65.6 % in dynamic and 5/6 schemes) are unchanged; `env_trim1_m25` changes 1790's output
  (32→100 tokens, WER 0.656→0.469) but does not fix it.

### 2.4 Envelope behaviour diagnostics (`analysis_*.json`, `results_table.json`)

- **Whole-file calibration ranges do not bound chunk-streaming activations.** Even `static_c150` (frozen prior)
  shows ~18–21 nodes per chunk whose observed chunk min/max exceeds the prior bounds by >0.2 % of the chunk's
  dynamic span (TV clipN 18.2, Libri clean 20.6, Monsoon 18.9; first-chunk max excess up to 30 % on TV, 89–96 % on
  Monsoon/Libri). With dynamic upstream scales the chunk ranges differ from the whole-file dynamic calibration stats.
- Therefore **every running-envelope scheme expands on essentially every utterance and most chunks** on streaming
  data, even on TV with a TV-range prior:
  - `env_c150_m25`: TV 30/34 chunks, 85 node-expansions (max single-step width growth 1.69×); Monsoon 25/32, 100
    (max growth 24.7× on one tiny-prior outlier node); Libri90 clean 261/359 chunks, 1505 node-expansions (60/60
    utts; max single-step growth 9.3×, max ~2–3.7× on long clips); other 135/177, 761.
  - `env_trim1_m25`: clean 283/359 chunks, 2455 node-expansions (prior narrower than clip150 on TV/trimmed nodes);
    max step growth 2.56× (clean).
  - `freeze_after=2` limits expansion to first 2 observed chunks (e.g. 108/359 chunks, 908 node-expansions on Libri
    clean) — after chunk 1 the scales are fixed for the rest of the utterance.
  - `warm_c150_m25`: +1 chunk-0 call per utterance (419 vs 359 calls clean; 207 vs 177 other).
- **Width overhead vs per-call dynamic ranges** (`over_bits = mean log2(our_span / dynamic_chunk_span)`):
  static clip150 already 0.53 bits wider than dynamic chunk ranges on Libri90; running envelope 0.54–0.57 bits;
  TV-prior envelope 0.38–0.59; symmetric variants 0.94–1.03 bits (clearly over-wide → worse frames & WER).
- **Prior clipping across domains** (`prior_clip_analysis.json`, from `dql_static/perfile_stats.npz` 19 files × 223
  nodes): TV-exact prior clips 31–38 % of nodes on non-TV files (max excess ~7 % of file range; outlier node
  `/layers.1/conv/activation/Mul_output_0` grows up to 41 on Monsoon 0005); clip150 clips only 0.45 % of nodes on
  Libri files (1.2 % Monsoon, max 4.5 % on Monsoon0000: `Pre_encode/conv/Mul_3, Mul_9`), clip200 0.15 % (Libri).
  So with clip150 prior the envelope is *triggered* by streaming-range exceedances (2–9× growth on a handful of
  nodes), not by prior clipping of whole-file ranges.

### 2.5 Compute overhead

| Quantity | static prior (frozen) | running envelope | warm-restart envelope |
|---|---|---|---|
| Python setup+stats per ORT call (`ovh_ms_per_call`, quiet) | 0.25–0.30 ms | 0.28–0.48 ms (mostly 0.3–0.35) | 0.31–0.53 ms (+1 call on chunk 0) |
| Total harness Python per chunk (`py_ms/chunk`, incl. mel slicing/KV copy) | 2.9–4.0 ms (Libri90) | 2.4–3.9 ms (same window) | 2.6–3.9 ms |
| ORT calls | 536/536 chunks (Libri90) | 536/536 | +90 calls (626/536; +17 %) |
| enc RTF (quiet window; noisy under contention) | TV 0.145, Monsoon 0.126, Libri clean 0.132, other 0.132 | TV 0.14–0.17, Monsoon 0.12–0.13, Libri clean 0.13–0.15, other 0.13–0.16 | Libri clean 0.17–0.22 (warm restart), other 0.17 |

Envelope updates themselves are 2 vectorized numpy expressions over 222 nodes (~0.02 ms). The extra 444 scalar feeds
+ 444 scalar stats outputs add ≈0.03–0.15 ms per call; un-noticeable in RTF (noise is dominated by lock contention
and machine load; late runs were 0.16–0.22 RTF for all schemes).

### 2.6 Streaming-vs-whole-file feature closeness (`frames_analysis.json`, `dyn_frames.npz`)

Frames: TV (543 frames) + Monsoon6 (464 frames) = 7 clips / 1051 frames; plus one Libri90 clip (`test-clean:0`,
44 frames). Reference: unpatched optimized session, dynamic DQL, whole-file single-shot (`se.single_shot_encode`)
vs dynamic chunked streaming.

| Scheme | TV+Monsoon vs **whole-file** cos / p5 / rel-L2 / max | TV+Monsoon vs **dynamic stream** cos / rel-L2 | Libri clip vs whole cos / rel-L2 |
|---|---|---|---|
| *dynamic U24 streaming (ref)* | 0.9239 / 0.7345 / 0.3180 / 0.314 | 1.0 / 0 | 0.9192 / 0.3957 |
| `static_c150` | 0.9201 / 0.7335 / 0.3585 / 0.347 | 0.9825 / 0.1796 | 0.8874 / 0.4693 |
| `static_c200` | 0.9282 / 0.7594 / 0.3367 / 0.336 | 0.9831 / 0.1782 | — |
| `static_trim1` | 0.9216 / 0.7161 / 0.3492 / 0.335 | 0.9869 / 0.1554 | — |
| `env_c150_m0` | 0.9225 / 0.7259 / 0.3542 / 0.337 | 0.9824 / 0.1806 | — |
| `env_c150_m10` | 0.9230 / 0.7387 / 0.3528 / 0.333 | 0.9822 / 0.1828 | 0.8960 / 0.4510 |
| `env_c150_m25` | 0.9203 / 0.7241 / 0.3594 / 0.341 | 0.9837 / 0.1790 | 0.8897 / 0.4637 |
| `env_c150_m25_f2` | 0.9210 / 0.7283 / 0.3579 / 0.333 | 0.9834 / 0.1807 | 0.8897 / 0.4637 |
| `env_c200_m10` | 0.9259 / 0.7420 / 0.3438 / 0.329 | 0.9830 / 0.1809 | 0.8850 / 0.4785 |
| `warm_c150_m25` | 0.9203 / 0.7533 / 0.3608 / 0.343 | 0.9839 / 0.1764 | 0.8975 / 0.4453 |
| `env_trim1_m25` | 0.9195 / 0.7112 / 0.3536 / 0.328 | 0.9862 / 0.1618 | 0.8939 / 0.4570 |
| `env_trim1_m25_f2` | — | — | 0.8939 / 0.4570 |
| `sym_c150_m25` | 0.9088 / 0.7210 / 0.3879 / 0.372 | 0.9675 / 0.2549 | — |
| `sym_tv_m25` | 0.9054 / 0.6767 / 0.4037 / 0.350 | 0.9747 / 0.2269 | — |

TV clip alone: dynamic stream vs whole cos 0.9232 / rel 0.392; `static_c150` 0.9171 / 0.412; `env_c150_m25`
0.9164 / 0.417; `env_c150_m25` 0.9164 / 0.417; `env_trim1_m25` 0.9189 / 0.406; `env_c200_m10` 0.9171 / 0.410;
`warm_c150_m25` 0.9147 / 0.418. Dynamic streaming-vs-whole per-clip cos: TV 0.9232, Monsoon0 0.9997, Monsoon1
0.8603, Monsoon2 0.9986, Monsoon3 0.9047, Monsoon4 0.9529, Monsoon5 0.8280 (geometry/duration dominated).
- **No envelope scheme stays meaningfully closer to whole-file features than dynamic or static** on TV+Monsoon:
  all are within ±0.008 cos / ±0.045 rel-L2 of each other; the streaming gap (cos ≈0.92, rel-L2 ≈0.32–0.36) is
  geometric (lookahead recompute, chunk window, conv edges), not DQL scale jitter. Running envelope streams stay
  close to dynamic-DQL streams (cos 0.982–0.986, rel-L2 0.16–0.18, vs static clip150 0.9825/0.1796 — i.e. the
  envelope is a *small perturbation on top of streaming*, not a movement toward whole-file parity).
  Symmetric ranges are clearly worse (over-wide, 0.94–1.03 extra bits).
- On the one Libri clip the envelope is modestly closer to whole-file than static clip150 (cos 0.887 → 0.890–0.898;
  rel-L2 0.469 → 0.445–0.464), but still below dynamic streaming (0.919 / 0.396). Chunked-vs-batch drift is **not**
  shrunk toward zero by the envelope.

---

## 3. Why the idea does not deliver a clean win

1. **Static-DQL TV gains are single-token perturbation luck, not a robust mechanism.** Multiple unrelated regimes
   (static tvre, clip150, clip200, env_c150_m0/m10/m25/f1/f2, env_c200_m10, env_trim1_m25, warm_c150_m25) land on TV
   2.44 / 1.83 / 1.22 by fixing different subsets of the same 4 tokenisation flips (`T V`×2, `MediaTech`, −to, −so).
   The same axis moves Monsoon0 between "No experience" and "No expedient", and flips 1–3 words on Libri90 with no
   stable sign preference across schemes → the TV 3.66→2.44 gain (2 edits / 164 words) is not a reliable effect.
2. **Held-out Libri cost persists.** Every clip150-prior regime (static or running envelope) reshapes activations on
   60/60 Libri utterances; envelope expansion adds to, rather than removes, the static perturbation (+1…+3 clean
   edits, +1 other edit). Even the best-prior choice (`trim1`, TV ±2nd-extreme) achieves clean parity but still +1
   other edit. 1–3 edits / 1748 words is small but consistently negative; there is no held-out gain to offset TV's
   in-sample-like 2-edit gain.
3. **The running envelope is restless, not smoothing toward a per-utterance static oracle.** Whole-file calibration
   ranges are exceeded by chunk-streaming activations on ~18–21 nodes per chunk; the event-driven envelope keeps
   expanding on 70–80 % of chunks (60/60 Libri utts) with per-step growth up to 2–10× on outlier nodes. So it does
   not "converge to static"; it chases streaming outliers, and with freeze it just picks an arbitrary early range.
4. **What it does fix is a long-clip robustness bug of static DQL.** The partial collapse of
   `test-clean_long:319` under frozen clip150 scales (and frozen trim1-25 / warm-restart variants) is absent under
   `env_c150_m25` (86 vs 34 tokens, WER 5.6 % vs 63.9 %), and `env_c150_m25` matches dynamic on 26/27 long clips
   (known7 & out_clean identical, out_other −2 edits). That is a real, if narrow, robustness benefit of keeping
   scales adaptive over frozen ones — but it does not rescue dynamic DQL's own `1790`-type collapse, and it comes
   with the Libri90 +3 clean edits cost.

---

## 4. Integration sketch (if pursued, e.g. as an optional collapse-guard mode)

1. **Build-time graph patch** (post-export, temp-tested): for each remaining DQL (222 with `linpos_cache`), replace
   with `QuantizeLinear(x, s_in, z_in)`; expose `s_in`/`z_in` as graph inputs (or pack as 2 inputs `[N]` +
   `Gather` per node to cut feed-dict entries from 444 to 2; not needed for speed) and append `ReduceMin`/`ReduceMax`
   scalars per DQL input (or pack into two `[N]` outputs via `Unsqueeze`+`Concat`). Keep all tensor names, weights,
   graph I/O semantics, and `LinPosCache` (`pretranspose=True` for `linpos_pt`). No engine API change beyond the
   runner supplying scales and reading stats.
2. **Runner**: wrap the ORT session (or add a hook to `StatefulParakeetEncoder._run_chunk`):
   - per-encoder state `lo/hi` arrays `[N]` float64, `chunk_idx`, `frozen`; reset in `reset()` (and on chunk-0
     detection `cache_len==0`, empty KV past);
   - compute `scale`/`zp` with the static-calib formula; inject scalar feeds each call; parse stats outputs after;
   - update rule `if m < lo: lo = m − margin·(lo_span)` / `if M > hi: hi = M + margin·(hi−lo)`; `freeze_after`;
   - optional `warm_restart` (re-run chunk 0).
3. **Must handle the fallback / whole-file single-shot path**: `se.single_shot_encode` on the same session would use
   whatever scale is fed for a one-shot call. Either (a) feed calibrated static scales for single-shot (prior), or
   (b) keep a second unpatched encoder session in memory (too much RAM), or (c) run the same envelope on the
   single-shot call (it has only one call, so static prior — not dynamic). This needs an explicit product decision;
   it does not affect streaming-only tests here because `run_stream_mod` never triggers fallback.
4. **IOBinding**: the proxy disables IOBinding (it checks `isinstance(session, ort.InferenceSession)`); integrating
   into the real session would need IOBinding to bind the 444 scalar feed inputs / outputs too, or accept the plain
   `session.run` path. Because a proxy is not acceptable for the live server's preallocated-output path, a production
   implementation should live inside `StatefulParakeetEncoder` (using `io_binding` with extra bound inputs/outputs
   or keeping the plain path for this mode).
5. **If only the long-clip collapse-guard effect is wanted** (avoid static-DQL 319-style partial collapses without
   changing normal-clip behaviour): this still perturbs Libri90 (+1…+3 edits) because it replaces dynamic DQL on
   every chunk. A safer design would keep dynamic DQL and only switch to an envelope/static regime reactively when a
   collapse precursor fires (Z1 alert) — untested here.

---

## 5. Caveats

- **Small subsets.** TV = 1 clip / 164 words (1 word = 0.61 pp WER; 2 edits = 1.22 pp); Monsoon6 = 6 clips / 94 words
  with `monsoon:0` = 1.5 s / 2 chunks deciding the whole 6.38 vs 7.45 difference; Libri 60+30 = 1748 words
  (1 edit = 0.057 pp); long-27 = 3372 words. Do not treat 1–4 token TV/Monsoon flips as robust accuracy gains.
- **Dynamic baseline provenance.** Dynamic baselines are the stored wave-9 JSONs
  (`wave9_acc/b1_diag.json` U24 for TV/Monsoon6; `graph_opt/eval_libri90_base_quiet.json` for Libri90;
  `graph_opt/eval_long_base_quiet.json` for long27). Current repo default opts include `linpos_pt` and `pre_nomask`
  integrated after wave-9; our `static_c150` control reproduces B6 WER exactly (2.717/3.295) with 3/90 utt hyp diffs
  (1 CER edit); baseline uncertainty is therefore ±1 edit on Libri90 (~0.06–0.17 pp), the same order as the deltas
  reported. A current-repo dynamic re-run (`run_dyn_baseline.py` → `dyn_baseline.json`) was prepared and queued for
  ~15 min but cancelled due to heavy lock contention from other wave-10 agents, so it is not included; the control
  above already shows the harness and graph reproduce the wave-9 static-clip150 WERs.
- **Normalisation:** all numbers use `normalizer="utterance"` (whole-utterance pop-norm, non-causal) as in the
  wave-9 accuracy harness; production live `running` norm has different absolute WER (TV ≈ 4.88 %).
- **Contention:** machine shared with other wave-10 agents; enc RTF in later runs (12:22–12:47) is 0.16–0.22 vs
  0.13–0.15 in the quiet 02:40–02:47 window. Per-call Python overhead numbers are stable; RTF comparisons across
  schemes are within noise.
- **Frames analysis** covers TV + Monsoon6 + only 1 Libri90 clip (`test-clean:0`, 44 frames) because the planned
  Libri frame keys were not in the strided Libri90 subset.
- **Envelope clipping diagnostic** counts nodes where observed chunk min/max exceeds effective bounds by >0.2 % of
  the chunk's zero-included dynamic span; it is a range-excess proxy, not activation mass.

---

## 6. Files (temp dir `%LOCALAPPDATA%\Temp\opencode\wave10_dql\`)

- **Report / tables:** `REPORT.md`, `results_table.json` (all 26 schemes × specs, merged metrics + frames summary),
  `analysis_all.json`, `analysis_tvmon.json`, `analysis_libri90.json`, `analysis_libri90_b.json`,
  `analysis_long27.json`, `analysis_long27_b.json`, `frames_analysis.json`, `prior_clip_analysis.json`,
  `summary_table_partial.json`.
- **Eval results:** `tvmon.json`, `tvmon2.json`, `libri90.json`, `libri90_b.json`, `long27.json`, `long27_b.json`
  (per-utterance hyp/ref/WER/CER/tokens/timings + envelope diagnostics per chunk), `dyn_frames.json` / `dyn_frames.npz`
  (dynamic streaming + whole-file single-shot reference frames and hyps for TV, Monsoon6, Libri `test-clean:0`).
- **Code:** `dql_env_lib.py` (graph patch, `EnvController`, `EnvSession`, session wrapper), `run_eval.py` (scheme
  driver), `run_dyn_frames.py`, `analyze.py`, `analyze_frames.py`, `summary_table.py`, `finalize.py`,
  `prior_analysis.py`. Reuses `wave9_acc/w9lib.py` (`run_stream_mod`, TDT, WER, lock, data loaders).
- Large frame-cache npz files (`tvmon_frames.npz` etc.) were removed after `frames_analysis.json` was produced.
