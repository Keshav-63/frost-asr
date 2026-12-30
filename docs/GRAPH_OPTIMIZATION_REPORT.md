# Graph-Level Optimizations for the Stateful Streaming Encoder (U24)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp-only research (no repo edits; everything in `%LOCALAPPDATA%\Temp\opencode\graph_opt\`).
Models built in memory only (`frost.stream.stateful_encoder.build_patched_model(lookahead_q=16)` + in-memory
graph transforms; no large ONNX written to disk). All heavy ORT work ran under the shared `heavy_eval.lock`
(mkdir lock + 5 s heartbeat, stale 15 min); `threads=2`, `inter=1`, `ORT_ENABLE_ALL`, arena on, mem_pattern on,
sequential, one large encoder session at a time (`onnxruntime 1.22.0`, CPU EP). Chunk timings are `sess.run` only
unless marked end-to-end (which includes Python KV handling).

**Host-load caveat.** The laptop was shared with other agents during much of this work; long single-session runs
drifted ±20–40 % over minutes (e.g. baseline steady chunk 278 → 303 → 357 ms across windows). All *deltas* below
come from blocks measured next to baseline blocks (or averaged over interleaved baseline blocks); end-to-end runs
were taken in a quieter window at 00:00–00:08 and are cross-checked against the steady-chunk A/B results.

---

## 0. TL;DR / Verdict

| Optimization | Steady chunk ms (baseline → variant) | Gain | Outputs vs baseline | Verdict |
|---|---|---|---|---|
| **1. `linear_pos` caching** | 331.8 → 275.7 (bench_seq paired) / 353.3 → 308.7 (bench_final) / 278.3 → 251.7 (quiet smoke) | **−27 … −56 ms** (1.11–1.20×) | **bit-identical**, 74/74 outputs, 15/15 chunk geometries | **ADOPT** (+24 inputs; bounded cache ~183–240 MB; prefix ~33 ms once at T=168; model −65.5 MB) |
| **2. Depthwise conv, exact int-semantics float Conv** (`dw:exact_intconv`) | 324–345 → 239–283 (Δ −61 … −82 ms) | **−61 … −82 ms** (1.25–1.34×) | **bit-identical**, 74/74 outputs, 15/15 geometries | **ADOPT** (pure graph rewrite, no interface change) |
| 2b. Depthwise fp32 Conv (`dw:fp32_conv`) | 324.3 → 255.3 | −69 ms (1.27×) | **NOT exact**: 70/74 outputs differ; final outputs cos 0.9879, max_abs 0.0532 | **REJECT** (no faster than exact variant, loses exactness) |
| 2c. Depthwise exact 9-tap shift (`dw:exact_shift`) | 324.3 → 261.5 (smoke 301.3 → 282.1) | −19 … −63 ms | **bit-identical** 74/74, 15/15 | Fallback only (slower than `exact_intconv`) |
| **4. Remove all-False mask `Where`/`Cast`** (`nomask`) | 328–344 → 329–353 (Δ ≈ −0 … −6 ms) | ~0 … −6 ms (profile share ~2 %) | **bit-identical**, 74/74, 15/15 | **ADOPT** (free; only valid when mask is guaranteed all-False — U24 default) |
| 3. In-graph bounded KV output (`kv`) | 324.3 → 336.9; combo 224.2 → 234.4; ABBA 251.5 → 265.3 | **+10 … +14 ms slower** (0.92–0.96×) | **bit-identical** bounded KV (48/48 hash-equal slices, 15/15); bytes 33.03→25.17 MB steady (−23.8 %) | **DO NOT ADOPT for speed** (removes 1.8–4.3 ms Python copy but adds 10–14 ms ORT) |
| **COMBINED exact: linpos + nomask + dw:exact_intconv** | avg 324.4 → 224.2 (bench_seq); avg 339.6 → 240.1 (bench_final); range −69 … −111 ms | **−100 ms typical, −29 % to −31 % (1.41–1.45×)** | **bit-identical** 74/74, 15/15 geometries | **RECOMMENDED** |
| Combined + kv | 224.2 → 234.4 | +10 ms (slower) | bit-identical bounded KV | not recommended |

**End-to-end streaming (quiet window, utterance-normalized mel, incremental greedy TDT, threads=2):**

| Set | Session | enc RTF | e2e RTF | chunk ms mean / p50 / p95 | Transcripts vs committed U24 |
|---|---|---|---|---|---|
| Libri 60+30 (90 utts, 626.8 s, 536 chunks) | U24 baseline | 0.2176 | 0.2260 | 254.4 / 271.8 / 347.4 | 90/90 identical (WER/CER clean 2.63/1.10, other 3.13/1.08) |
| | **combo exact** | **0.1563** | **0.1648** | **182.8 / 196.2 / 247.0** | **90/90 identical**, WER/CER identical |
| Long-27 (10–30 s clips, 421.7 s, 341 chunks) | U24 baseline | 0.2551 | 0.2660 | 315.5 / 322.4 / 397.5 | 27/27 identical |
| | **combo exact** | **0.1678** | **0.1780** | **207.6 / 210.2 / 254.2** | **27/27 identical** |

→ **enc RTF −0.0613 (−28.2 %)** on Libri 60+30 and **−0.0873 (−34.2 %)** on long-27 (combo timing already includes
the amortized `linear_pos` prefix compute: 5.1 ms/chunk Libri-90, 7.4 ms/chunk long-27). p95 chunk ms fell 28.9 % /
36.1 %. Expected practical effect: U24 steady chunk on a quiet box drops from ~250–310 ms to **~180–220 ms**
(~−30 %), lifting Q=8/Q=12 headroom and making Q=4 far more plausible; token lag itself changes only by the
processing time saved (~0.07–0.10 s).

---

## 1. Method & Verification Protocol

* **Reference hashes** (`ref_hashes.json`, `make_ref_hashes.py`): baseline patched Q=16 graph run on 15 chunk
  geometries — steady (E=40, past=128, T_total=168), ramp (past=0,16,…,112; T_total=40,56,…,152), E=24/past=128
  (T_total=152), and tail partial chunks (T=77 core 13, T=41 core 9, T=159 core 16, T=135 core 7, T=168 core 8).
  For each output: shape + SHA-256; for `present_key/value_k` additionally the SHA-256 of the runner's bounded
  slice `[lo:hi]` (`keep=min(128, past+core)`).
* **Exactness check** (`verify_hashes.py`, `verify_hashes.json`): every exact variant produces **identical SHA-256
  digests on all 74 outputs on all 15 geometries** (max_abs_diff 0.0, cos 1.0). Note: a subtlety found and handled —
  only layer 0's `Shape_1` reads the `pos_enc` slice shape; layers 1–23 reuse those shape tensors.
* **Steady-chunk timing**: `E=40, past=128, T_total=168`, random feeds (int8/float op cost is data-independent),
  warmup 3, n=15, GC disabled during timing, previous outputs released before `t0` (same protocol as
  `inference_eng/bench_enc.py`). Sessions created one at a time (`bench_variants.py` with two concurrent sessions
  was abandoned after a `MemoryError` under 1 GB free RAM / heavy contention).
* **End-to-end eval** (`eval_combo.py`): `latency_sweep/ls_lib.py` items/harness (`run_stream_utt`: live-cadence
  `feed_mel`, utterance-normalized mel, incremental greedy TDT, `frost.wer` corpus WER/CER), `VariantEncoder`
  subclass of `StatefulParakeetEncoder` driving the variant graph and attributing first-use prefix compute to
  `enc_s`. Transcripts compared against both stored `latency_sweep/{libri90,long}_results.json` U24 baseline and a
  fresh U24 baseline run in the same quiet window.

---

## 2. Optimization 1 — `linear_pos` Projection Caching (bit-exact, −27…−56 ms)

**What the graph does.** `/pos_enc/Slice` cuts the fixed 9999×1024 sinusoidal buffer `onnx::Slice_1244` to
`[1, 2·T_total−1, 1024]` (start `5000−T_total`, end `4999+T_total`), `DynamicQuantizeLinear` quantizes it, and
**each of the 24 layers** runs its own `MatMulInteger` (1024×1024 uint8 weights, distinct per layer,
`MatMulIntegerToFloat` in the ORT profile: **42.7 ms/run**, 8.6 % of node time) → Cast → Mul(scale) →
`/layers.k/self_attn/linear_pos/MatMul_output_0` → `Reshape_3` → `Transpose_3` → relative-position score MatMul.
All of this depends **only on `T_total`** (not on audio/state) and is recomputed identically on every chunk.

**Variant (`gopt_lib.apply_linpos`).** Add 24 float graph inputs `linear_pos_k [1, T_rel, 1024]` (same layout as
the original `linear_pos/MatMul_output_0`), rewire its consumer `Reshape_3` (and layer 0's `Shape_1`) to the input,
prune the whole `pos_enc` chain + 24 projection chains. `prune_dead` also drops the 40.9 MB `Constant_2339` pos
buffer and the 24×1.05 MB projection weights → **model bytes 652.2 → 586.0 MB (−66.2 MB)**; nodes 5811 → 5699.

**Cache (`gopt_lib.LinPosCache`).** A tiny prefix ORT session built from the extracted pos buffer + 24 weight sets
computes the 24 tensors for a given `T_total` with the *same* op pattern (Slice → DQL → 24× MatMulInteger/Cast/Mul),
so outputs are **bit-identical** (never any float drift; verified 15/15 geometries). Cost: 32.9 MB per T=168 entry
(24·335·1024·4 B), 7.8 MB at T=40; measured **32.6 ms once** at T=168 (quiet), 8–16 ms at T≈40 (16–85 ms in noisy
windows). Cache policy tested:
* Unbounded: 82 distinct T_total values on Libri-90 → ~1.5 GB — unacceptable.
* LRU(10): tails evict ramp values → ramp recomputed every utterance → prefix cost 33.5 ms/chunk on long-27
  (combo enc RTF 0.2117 vs 0.1678 with pinned) — poor.
* **Pinned + tail LRU (used)**: pin "structured" ramp/steady values `T_total ∈ {40,56,72,…,168}` (9 entries,
  ≤183 MB) + LRU(2) for tails. Measured 216.8 MB (Libri-90) / 240.4 MB (long-27) total. Amortized prefix cost
  included in combo `enc_s`: **5.1 ms/chunk** (Libri-90) and **7.4 ms/chunk** (long-27); hits/misses 423/113 and
  283/58. On long steady audio (T=168 repeated) amortized cost → ~0.
* Prefix session memory ~70 MB (25 MB weights + 41 MB pos buffer). The buffer can be trimmed to 1024 rows (4.2 MB)
  for T_total ≤ 512 if the single-shot fallback (long utterances) is handled separately.

**Results** (steady chunk, threads=2): `smoke1` quiet window 278.3 → 251.7 (−26.6 ms, 1.11×); `bench_seq`
neighbours 328.1/335.4 → 275.7 (**−56 ms**, 1.20×); `bench_final` 353.3 → 308.7 (−44.6 ms, 1.14×). Profile share
8.6 % of node time (~26 ms at a 310 ms chunk) plus allocator/cache effects; **report −27…−56 ms**. All 74 outputs
SHA-256 identical on 15/15 geometries.

**Integration notes.** `build_patched_encoder_bytes(..., graph_opts=("linpos_cache", ...))`, key the cache filename
on `graph_opts` too. Build the prefix model directly from the raw ONNX constants/initializers (pos buffer
`Constant_2339`/`onnx::Slice_1244`, per-layer `linear_pos/MatMul_quant` weight/zero-point and
`MatMul_quant_scales_mul` weight scale) at session creation. `StatefulParakeetEncoder` accepts 101 inputs and adds
the 24 cached tensors to `feeds` per chunk (zero-copy OrtValue on CPU EP) and attributes cache-miss time to
`enc_s`. `single_shot_encode` must also feed `cache.get(T_new)` (T_rel = 2·T_new−1; full 9999-row pos buffer
supports T_total ≤ 5000) and relax its 77-input check.

---

## 3. Optimization 2 — Depthwise `ConvInteger` → exact integer-semantics float `Conv` (bit-exact, −61…−82 ms)

**What the graph does.** Per layer: `Concat(conv_state_k [1,1024,4], where_out [1,1024,E]) → Pad right 4 zeros →
DQL → ConvInteger(group=1024, kernel=9, uint8 weights [1024,1,9], zero points) → Cast → Mul(scale_x·scale_w) →
Add(bias)`. ORT 1.22's CPU `ConvInteger` has a slow generic grouped path: 24 nodes cost **103.5 ms/run** in the
previous profile (20.9 % of node time; 3.7–5.9 ms per layer for ~0.4 M MACs). Pad/DQL were only ~2.7 ms/run.

**Exact reformulation (`gopt_lib.apply_dw(..., "exact_intconv")`).** Keep Pad + DQL (+ the existing
`scales_mul = scale_x·scale_w` node). Replace ConvInteger→Cast→Mul→Add with:
`Cast(x_q→f32) − Cast(zp→f32) → Conv(group=1024, k=9, weights w_adj=(w_q−w_zp) as exact small-integer float32,
no bias) → Mul(acc, scales_mul) → Add(bias reshaped [1,1024,1])`.
Why it is **bit-identical**: every product is an integer ≤ 255·255 = 65025 and the 9-tap sum is ≤ 585 225 < 2²⁴, so
float32 products, sums and the Cast(int32→float) are all exact regardless of accumulation order; the following
Mul(scale) and Add(bias) are the same single float ops in the same order as the baseline. Verified: **74/74
outputs SHA-256 identical on 15/15 geometries**; also identical for `conv_state_next_k` outputs (they are slices of
the next layer's input chain, untouched). Profile of the combo graph: the 24 new float `Conv` nodes total
**4.0 ms/run profiled** (≈0.17 ms/layer) vs 64–92 ms/run profiled for the old `ConvInteger` nodes (16–22×).

**Results** (steady chunk): `smoke2b` 301.3 → 239.1 (−62.1 ms); `bench_seq` 335.4 → 253.5 (−81.9 ms, 1.32×);
`bench_final` 344.5 → 283.1 (−61.4 ms). **−61…−82 ms**, exact.

**Alternatives tested.**
* `dw:fp32_conv` — dequantized float weights + `Conv(group=1024, k=9, pads=[0,4])` directly on `conv_in`, no
  DQL/Cast/Sub. **Not exact**: removes activation uint8 quantization; on the random steady feed 70/74 outputs
  differ (final `outputs`: max_abs 0.0532, cos 0.98793; `conv_state_next_{1..3}` cos 0.998–0.9999). Timing
  255.3 ms = **no faster** than `exact_intconv` (253.5 ms) in the same window → rejected (no reason to pay any
  numeric drift). (Transcripts were not evaluated once no speed advantage was found.)
* `dw:exact_shift` — bit-exact 9-tap `Slice`+`Mul`(per-channel w_adj broadcast)+`Add` in float32 on `x_adj`
  (+~650 nodes). **Bit-identical** 15/15 geometries, timing 261.5 ms (bench_seq; smoke 282.1) — valid fallback,
  ~8–40 ms slower than `exact_intconv`.
* Padding/layout not the issue: Pad was 0.065 ms/layer; the grouped `ConvInteger` kernel itself was the hotspot.

**Integration notes.** Pure graph rewrite in `build_patched_model`/`apply_dw`; no interface/runner change; +0.6 MB
initializers (24×1024×9 float32 w_adj + bias). Same transformation applies to any depthwise int8 conv block.

---

## 4. Optimization 3 — In-Graph Bounded KV Output (bit-exact, but +10…+14 ms slower)

**Variant (`gopt_lib.apply_kv_bound`).** Add input `core_keep` (int64 scalar = runner's `core`); compute
`ends = cache_len + core_keep`, `keep = min(ends, 128)`, `starts = ends − keep`; keep the full
`Concat(past, new)` (`kvcache/k_full_k`, `v_full_k`) for attention internally and add 48 `Slice` nodes producing
`present_key_k [1,8,128,T_keep]`, `present_value_k [1,8,keep,128]` with `T_keep = min(W, cache_len+core)`.

**Exactness.** On 15/15 geometries (ramp, steady, E=24, tail partial chunks with core<Q): bounded KV outputs are
SHA-256 identical to baseline's `[lo:hi]` slice with `lo=max(0,past+core−128)`, `hi=past+core`; all 26 non-KV
outputs are bit-identical (74 outputs total). Runner can assign outputs directly (no `ascontiguousarray` copy).
Steady KV output bytes **33.03 → 25.17 MB (−23.8 %)**, total outputs 33.59 → 25.73 MB (−23.4 %); Python KV slice
copy eliminated (measured 1.79 ms/chunk Libri-90, 4.32 ms/chunk long-27, ~3.4 ms/chunk in earlier quiet report).
Model bytes unchanged (652.2 MB), 78 inputs, 5863 nodes.

**Timing.** Despite removing 25 MB of Python copies and 8 MB of outputs, `sess.run` became **slower**: `kv` alone
336.9 ms vs baseline 324.3 (bench_seq); `combo+kv` 234.4 vs `combo` 224.2 (+10.2 ms); A-B-B-A test: combo avg
251.5 vs combo+kv avg 265.3 (+13.8 ms). Profiled cost of the 48 dynamic-bound `Slice` nodes was 4.2 ms/run on a
370 ms profiled run, the remainder likely dynamic output-shape allocation/memory-pattern effects. Net wall effect
(−2…−4 ms Python + 10…+14 ms ORT) is negative → **not recommended for speed**; keep as an optional contract
simplification only if lower output bytes/KV copies matter for another reason.

---

## 5. Optimization 4 — Remove All-False Attention Mask `Where`/`Cast` (bit-exact, ~0…−6 ms)

**Variant (`gopt_lib.apply_nomask`).** For every layer rewire `Softmax` input from `Where(Cast(mask), −inf, Div)`
to `Div` and `MatMul_2` probs input from `Where_1(Cast(mask), 0, Softmax)` to `Softmax`, pruning `Where`,
`Where_1`, `Cast_1`, `Cast_2` (96 nodes; `attn_mask` input stays declared and is still fed harmlessly).
Valid whenever `attn_mask` is all-False for every chunk: with `chunk_full`, `L=128`, `W=128`,
`hide_lookahead_keys=False`, `past_len ≤ W = L` ⇒ allowed keys `k ≥ past_len − L ≤ 0` ⇒ mask always all-False for
all U24 chunks including ramp and tails. **Not valid** for `L < W`, `W > L`, `sliding`, or
`hide_lookahead_keys=True` (provisional display E=24 mask) — keep those on a masked graph or gate the flag.
Verified bit-identical 74/74 outputs on 15/15 geometries. Timing: noise-limited; profile share of self-attn
`Where`+`Where_1`+macros was ~9.5 ms on a 518 ms profiled run (~2 % → ~5–6 ms at 320 ms); measured −5.2 ms in
quiet smoke, ~0 in noisy windows. Free, keep it.

(Note: the 24 conv `Where` nodes were *not* removed — their predicate comes from `length` and can mask partial
tail frames; they were ~2.8 ms/run profiled.)

---

## 6. Combined Exact Variant — Timing, Profile, End-to-End

**Steady-chunk timing (E=40, past=128, T_total=168, threads=2, `sess.run` only):**

| Block | baseline ms (mean / median / min) | combo ms (mean / median / min) | Δ mean |
|---|---|---|---|
| bench_seq window 23:30–23:33 | 328.1 / 323.1 / 271.9; 335.4 / 336.3 / 301.8; 313.3 / 319.2 / 260.7; 321.0 / 329.5 / 265.3 → **avg 324.4** | **224.2 / 223.5 / 188.1** | **−100.2 ms (−30.9 %, 1.45×)** |
| bench_final window 00:09–00:11 | 303.2 / 297.1 / 271.5 → 353.3 / 347.0 / 320.4 → 344.5 / 342.0 / 297.2 → 357.5 / 356.8 / 315.6 → **avg 339.6** | 240.1 / 235.3 / 204.7; 234.2 / 230.6 / 208.0; 246.0 / 256.4 / 208.5 → **avg 240.1** | **−99.5 ms (−29.3 %, 1.41×)**; first block 303.2 → 237.1 (−66 ms, −22 %) before load rose |
| bench_kv_ab window 23:35–23:37 | 323.3, 376.4 (avg 349.9) | 225.1, 277.9 (avg 251.5) | −98.4 ms (−28.1 %, 1.39×) |

Combo: `linpos+nomask+dw:exact_intconv`; inputs 101, outputs 74, nodes 5579, model **586.7 MB** (vs 652.2 MB),
build 8–14 s, session create 2.8–3.8 s (baseline 4–7 s / 2.3–3.0 s).

**Residual profile of the combo graph** (profiled session mean 276 ms, 7 runs; totals over 7 runs):
`DynamicQuantizeMatMul` FFN 585.3 ms (83.6/run), pointwise `ConvInteger` conv1 90.7 (13.0/run), `Transpose_3` 65.2
(9.3/run), fp32 rel-pos `MatMul` 58.7 (8.4/run), pointwise conv2 51.4, pre-encode `conv.2` `ConvInteger` 44.8
(6.4/run), new depthwise `Conv` (24 layers) **28.3 ms total (4.0/run)**, `MatMul_1` 29.6, `MatMul_2` 35.0,
`QuickGelu` 43.7, `Cast` 50.4, `Where` (conv only) 23.5. `linear_pos` MatMulIntegerToFloat and self-attn
`Where`/`Cast` are gone. Next candidates if more speed is needed: (a) `Transpose_3` (9.3 ms/run profiled) could be
eliminated by caching `linear_pos` already in the transposed `[1,8,128,T_rel]` layout (also drops `Reshape_3`);
(b) pre-encode `conv.2` (group=256 3×3 stride-2, 6.4 ms/run); (c) FFN `DynamicQuantizeMatMul` (irreducible compute
bulk); (d) the relative-shift Pad/Slice plumbing in attention.

**End-to-end results (quiet window; baseline and combo run sequentially on the same items, one session at a time):**

| Metric | Libri 60+30 baseline | Libri 60+30 combo | Δ | Long-27 baseline | Long-27 combo | Δ |
|---|---|---|---|---|---|---|
| audio s / chunks / tokens | 626.76 / 536 / 3466 | same | | 421.74 / 341 / 2256 | same | |
| Σ enc_s (incl. prefix) | 136.38 s | **97.99 s** | −28.2 % | 107.58 s | **70.79 s** | −34.2 % |
| enc RTF | 0.2176 | **0.1563** | −0.0613 | 0.2551 | **0.1678** | −0.0873 |
| e2e RTF | 0.2260 | **0.1648** | −27.1 % | 0.2660 | **0.1780** | −33.1 % |
| chunk ms mean / p50 / p95 / max | 254.4 / 271.8 / 347.4 / 1322.2 (1 chunk >1 s) | **182.8 / 196.2 / 247.0 / 378.6** | −28.2 % mean, −28.9 % p95 | 315.5 / 322.4 / 397.5 / 577.2 | **207.6 / 210.2 / 254.2 / 292.0** | −34.2 % mean, −36.1 % p95 |
| Python ms/chunk (incl. KV slice 1.8–4.3 ms) | 4.61 | 4.75 (non-kv combo still slices) | ~0 | 7.79 | 7.41 | −0.4 |
| TDT dec ms/chunk | 5.13 | 5.12 | 0 | 5.71 | 5.18 | −0.5 |
| transcripts vs committed U24 | 90/90 identical | **90/90 identical** | 0 diffs | 27/27 identical | **27/27 identical** | 0 diffs |
| WER/CER clean & other | 2.63/1.10, 3.13/1.08 | identical | 0 | (long set WERs identical per clip) | identical | 0 |
| linpos prefix ms/chunk (included in enc_s) | – | 5.13 (total 3.25 s, 113 misses) | | – | 7.45 (total 2.18 s, 58 misses) | |
| linpos cache | – | 216.8 MB (9 pinned + 2 LRU) | | – | 240.4 MB (9 pinned + 2 LRU) | |

Both p95 and mean shift consistently; the single >1 s baseline chunk is a
host-contention burst. Baseline/combo quiet runs were taken in adjacent windows (combo 00:00–00:04, baseline
00:04–00:08); steady-chunk A/B/A blocks confirm the magnitude. Inherited host-load noise means these end-to-end numbers are best read as **−28 % to −34 % enc RTF**,
consistent with the **−29 % to −31 %** steady-chunk saving.

---

## 7. Integration Blueprint (no repo edits made)

1. **`gopt_lib.py` → `frost/stream/stateful_encoder.py`**: port `topo_sort`, `prune_dead`, `prune_dead`-based
   transforms `apply_linpos`, `apply_nomask`, `apply_dw(..., "exact_intconv")` (and `apply_kv_bound` optionally).
   Add `graph_opts: tuple[str, ...] = ()` to `build_patched_model` and `build_patched_encoder_bytes`; default
   `graph_opts=("linpos_cache","nomask","dw_exact")` for U24, and include `graph_opts` in `_cache_file(...)` name
   so existing cached patched ONNX files are not reused across variants. Recommended bundle:
   `("linpos_cache", "nomask", "dw_exact")` → 101 inputs, 74 outputs, 5579 nodes, 586.7 MB bytes, build 8–14 s,
   session create ~3 s.
2. **Prefix model + cache**: during `build_encoder_session`/`build_patched_encoder_bytes` extract from the raw ONNX
   (before release): pos buffer `Constant_2339` (`onnx::Slice_1244`, 1×9999×1024 float32, 40.9 MB) and per-layer
   `linear_pos/MatMul_quant` weight/zero-point/scale; build the tiny prefix model (`build_linpos_prefix_model`,
   ~104 nodes + 24 MatMulInteger; ORT fuses identically) and create `LinPosCache(sess, max_tail_entries=2,
   pin_base=Q+A=40, pin_mod=Q=16)`. Memory ~70 MB for the prefix session + 183 MB pinned cache (T=40…168 step 16,
   plus ≤2 tail entries; total measured 217–240 MB). Cache tensors are read-only; per-chunk feed is zero-copy.
   `LinPosCache.get(T_total)` returns the 24 `[1, 2T−1, 1024]` arrays; on a miss it runs the prefix session once
   (32.6 ms at T=168, 8–16 ms at T=40) — attribute that time to the chunk (we added it to `enc_s`).
3. **`StatefulParakeetEncoder`**: relax the `77 in / 74 out` check to `(77 or 101) in / 74 out`; store optional
   `linpos_cache`. In `_run_chunk`, if `"linear_pos_0" in self.in_names`: add `feeds[f"linear_pos_{k}"]` from
   `cache.get(T_total)` for k=0..23 (plus cache-miss time in `enc_s`). No mel/geometry/state changes.
   `nomask`: no interface change (attn_mask still declared/feed); enable only when `mask_mode=="chunk_full" and
   left_cache is not None and cache_window is not None and left_cache >= cache_window and not hide_lookahead_keys`
   (U24: 128 ≥ 128 ✓). `dw_exact`: nothing.
4. **`single_shot_encode`**: allow 101 inputs; feed `linpos` = `cache.get(T_new)` (T_rel = 2·T_new−1; full pos
   buffer supports T_total ≤ 5000, so whole-file fallback keeps working; a new T_total costs one prefix run,
   exactly what baseline would spend inside the graph). `outputs`/`encoded_lengths` checks unchanged.
5. **If `kv_bound` is ever wanted**: add `feeds["core_keep"]=np.array(core, int64)`; outputs already bounded so
   `self._past_key[k] = d[f"present_key_{k}"]` (no slice/copy); validate shapes `(1,8,128,keep)` / `(1,8,keep,128)`;
   `single_shot_encode` ignores KV outputs. Expect +10–14 ms ORT per steady chunk.
6. **Tests to add**: (a) SHA-256 parity of all 74 outputs vs baseline on the 15 geometries in `make_ref_hashes.py`
   (steady, ramp 0..112, E=24, partial tails core<Q); (b) `single_shot_encode` parity vs original encoder; (c)
   Libri 60+30 transcript parity (90/90) and long-27 (27/27); (d) guard test: `hide_lookahead_keys=True` or
   `left_cache<cache_window` must not use `nomask`.
7. **Not recommended**: `kv_bound` (slower), `dw:fp32_conv` (non-exact, no faster), unbounded/LRU(10) linpos
   cache (memory blow-up / repeated ramp recompute).

---

## 8. Artifacts (all in `%LOCALAPPDATA%\Temp\opencode\graph_opt\`; repo untouched)

| File | Contents |
|---|---|
| `REPORT.md` | this report |
| `table.json` | consolidated JSON table (steady-chunk & end-to-end numbers, per-optimization rows) |
| `gopt_lib.py` | graph transforms (`apply_linpos`, `apply_nomask`, `apply_dw`, `apply_kv_bound`), `LinPosCache`, prefix model, model assembly, hash/cmp helpers |
| `verify_hashes.json`, `ref_hashes.json` | exactness SHA-256 verification of 8 variants on 15 chunk geometries |
| `bench_seq.json`, `bench_final.json`, `bench_kv_ab.json`, `bench_final_timing.log`, `smoke1.json`, `smoke2.json` | steady-chunk timing & smoke tests (single variants, combo, kv A-B-B-A) |
| `eval_libri90_base_quiet.json`, `eval_libri90_pinned.json`, `eval_long_base_quiet.json`, `eval_long_pinned.json` | end-to-end Libri 60+30 & long-27 runs (baseline vs combo, pinned linpos cache) |
| `eval_libri90.json`, `eval_long_lru10.json` | earlier contended-window baseline + LRU(10) cache-policy comparison |
| `eval_combo.py`, `make_ref_hashes.py`, `verify_hashes.py`, `bench_seq.py`, `bench_final_timing.py`, `bench_kv_ab.py`, `make_table.py`, `profile_one.py`, `summarize_all.py` | scripts |
| `profile_one.json` | last profile (combo graph top ops/nodes) |

No large ONNX or profile JSON files remain on disk (profiles deleted after parsing). All ORT runs used
`heavy_eval.lock`; no stale lock remains.
