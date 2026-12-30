# Wave-9 — Layer-wavefront streaming & lookahead recycling (temp-only research)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Scope: training-free architecture/execution schedules for the verified U24 streaming Parakeet-0.6B-v2 encoder
(Q=16 core frames, A=24 lookahead frames, E=Q+A=40, L=128 left window, W=128 bounded KV, chunk_full mask,
attention lookahead keys visible). No repo edits. All artifacts in
`%LOCALAPPDATA%\Temp\opencode\wave9_wavefront\`. Heavy ORT runs serialized under the shared
`%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (os.makedirs/rmdir, 5 s polling, 30 s heartbeat, >15 min stale break),
threads=2, model built in memory only, one encoder session at a time.

## 0. TL;DR

* **Measured result: no strict-U24-preserving reuse schedule found.** On Libri 60+30, freezing the first r lookahead
  frames as core next chunk (fresh E=Q-r+A; r0=U24 reproduces **90/90 exact**) gives:
  **r=4** (E=36, −10% frame-layers): WER 2.80/3.29 vs 2.63/3.13 (+0.17/+0.16 pp), 83/90 exact, 5 word edits; but
  **3 new collapses on long-27** (`known:567`, `test-clean_long:319`, `test-other_long:354`), 5/27 collapsed vs U24 2/27.
  **r=8** (E=32, −20% frame-layers): clean WER 3.94% (+1.31 pp), Libri90 collapse on `1247`, new long collapses on
  `known:1533` and `test-clean_long:319`; rejected.
* **Timing caveat:** host contention made raw RTF windows incomparable (r4/r8 ran under heavier load than r0); the
  exact algorithmic cut is 10%/20% fewer frame-layers, expected ~8–10%/~16–20% quieter-host ORT reduction. Early-commit
  lag theory: mean token lag 2.52→2.20 s (r4) / 1.88 s (r8); max 3.12→2.80 / 2.48 s; first-token wait unchanged.
* **Architecture math (main positive deliverable):** U24 evaluates each frame 2.5× on average; core positions j<8 are
  evaluated 3 times, j>=8 twice. Frozen lookahead states have horizons 23-j. An equal-block **layer-wavefront** with
  B blocks and lookahead budget A gives compute ratio `(Q+A/B)/(Q+A)` at the same total latency A (B=2 → 0.70,
  B=3 → 0.60, ideal per-layer → 0.40); its open accuracy condition is whether late layers tolerate R2=16 (B=2 at A=24)
  or need R2=24 (A=32, ratio 0.80). This is the recommended next experiment, not another whole-model reuse r.

## 1. Exact dependency / receptive-field structure of U24

Let encoder frames be indexed globally by `t = 0,1,...` (one frame = 80 ms; mel frame = 10 ms; convsub stride 8).
Chunk `c` has core start `a_c = cQ` (Q=16) and window `W_c = [a_c, a_c + E)` with steady `E = Q + A = 40`.
The runner feeds normalized mel `[8 a_c - 8, 8(a_c+Q+A))` (8 raw-mel frames of cache for c>0, `sub_start=1`;
first chunk starts at mel 0, `sub_start=0`), runs all 24 layers on the E window frames, keeps outputs and KV for
the Q core frames `[a_c, a_c+Q)`, drops the A lookahead outputs/KV, and carries:

* `conv_state_l` (per layer `l`): the 4 pre-depthwise-conv (GLU) frames at global positions `a_c+Q-4 .. a_c+Q-1`
  (the core end = 4 frames immediately left of the next chunk's core start `a_c+Q`);
* `past_key_l / past_value_l`: K/V for the last `min(emitted, W=128)` core frames;
* `cache_len`/`past_len` so relative positions of cached keys and current queries are preserved with bounded W.

Per chunk `c`, within every layer `l`:

* **Attention**: every one of the E chunk queries attends to all cached keys `[max(0, a_c-L), a_c)` plus **all**
  current-chunk keys `[a_c, a_c+Q+A)` (mask all-False; `nomask` graph is valid for U24 because L>=W and lookahead keys
  are visible). At layer `l`, cached K/V were produced when those frames were core outputs of earlier chunks; the
  current-chunk K/V are produced in this same call from this layer's input.
* **Depthwise conv (k=9)**: for frame `t`, uses pre-conv activations at `t-4..t+4`. For core frames left of
  `a_c+Q`, the right neighbours lie inside the chunk (up to `a_c+Q+3`, which is within the A=24 lookahead); left
  neighbours at the core start come from `conv_state_l`. Only the last 4 frames of the whole chunk window
  (`a_c+Q+A-4..a_c+Q+A-1`) see zero right padding.
* **Residual/FFN**: pointwise in time.

### 1.1 Attention/horizon structure is exact; there is no small temporal receptive field

Because layer-0 self-attention at every chunk frame attends to all current-chunk keys (and later layers consume those
mixed states), the strict dependency cone of a final core output `y_24[t]` is the whole chunk window plus the cached
state — not a finite ±4-layers conv cone. What matters for accuracy is therefore not a small receptive field but the
**future horizon (maturity)** with which each frame's hidden state/K/V is computed:

For a frame at local position `m` in chunk `c` (global `t=a_c+m`, `0<=m<E`), the number of future chunk frames it can
attend to / propagate through conv is

```
h_c(m) = E - 1 - m = Q + A - 1 - m          (steady: 39 - m).
```

For the emitted core (`m=0..Q-1`), the horizon is `Q+A-1-i = 39-i` frames (3.12 s down to 1.92 s of future audio),
which is the intrinsic token-lag range. For the lookahead frames (`m=Q+j`, j=0..A-1), maturity is only
`A-1-j` = 23 down to 0 future frames. Only the last 4 lookahead frames also suffer zero-padded conv at layer 0; frames
with `j <= A-5 = 19` have full 4-frame conv right context at every layer (their conv itself is never right-padded),
so their immaturity is purely fewer future *attention/context* frames, not conv padding.

### 1.2 Frame evaluation multiplicity and where the 2.5x redundancy comes from

A frame with core position `j = t mod Q` (0..15) is evaluated in up to three chunks (chronological
order for j<8; for j>=8 the first does not occur):

1. chunk `c_core - 2` as lookahead at local `m = 2Q + j`, only if `2Q+j < Q+A` ⇔ `j < A-Q = 8`:
   horizon `h = 39-(32+j) = 7-j` (7..0 future frames, and the last frames also have zero-padded conv);
2. chunk `c_core - 1` as lookahead at local `m = Q + j` (always, since j<16<=A): horizon `h = 39-(16+j) = 23-j`
   (23..8 future frames; direct zero-pad at chunk end starts at m=36, so lookahead positions m=16+j<=31 never get conv padding);
3. chunk `c_core` as core at local `j`: horizon `h = 39-j` (39..24 future frames) — final output kept.

So core positions `j=0..7` are evaluated **3 times**, positions `j=8..15` **2 times**: average evaluations per
emitted frame `= (8*3 + 8*2)/16 = 2.5 = E/Q`. Each redundant evaluation refreshes a frame from an immature
lookahead context into its final core context; for `j<8` the previous best lookahead version has horizon `23-j`
(chunk c_core-1), and the older `7-j` version is always overwritten. Reuse-prefix freezes the `23-j` version for
the first r core positions and skips the final `39-j` refresh.

### 1.3 Stale vs refreshed hidden state; what a cached lookahead state means

Write `H_l(t; h)` for layer-l hidden state of frame `t` computed in a chunk where its future horizon is `h` frames
(and cache left context fixed). Refreshing a lookahead frame as core replaces `H_l(t; A-1-j)` by
`H_l(t; Q+A-1-j)` — i.e. adds `Q=16` future frames of context. Reusing the stale lookahead state/K/V instead of
refreshing freezes:

* its final-layer output at maturity `A-1-j` (j=0..r-1 → 23..24-r future frames), and
* its per-layer K/V (used as cached past by fresh frames of chunk `c+1`) at that same lower maturity.

The fresh frames still get the full U24 key window (cached `L+r` keys including the r frozen frames, plus current
`E_fresh=Q-r+A` keys = L+Q+A=168) and full fresh-batch future horizon `E_fresh-1 - pos`. In an attention-KV-cache
view this is a standard KV cache whose oldest `r` current-chunk entries were written by the previous call under its
lookahead context. Approximation error is bounded by the sensitivity of late-layer states to 16 missing future frames
for those r frames; the whole-model wave-8 result (early layers tolerate R=8, late layers need R≈32) says the
sensitivity is layer- and frame-dependent, so small `r` (few frames, still 20..23 future frames) is the safe regime.
Full stale reuse (`r=16`) would freeze horizons 23..8 (the last 8 below 16), expected to behave like U16/U8 and
trigger the known collapses.

## 2. Candidate schedules — exact math table

All steady-state (full chunks), uniform-frame theory; durations in frames × 0.08 s. "Compute ratio" = ORT
frame-layers per emitted Q core frames relative to U24 (24 layers × E; actual ORT time is not perfectly linear in E).

| Schedule | Fresh E per chunk | Frame evals / emitted frame | Compute ratio vs U24 | Latency / lag (uniform frames) | Frozen-frame horizon | Status / notes |
|---|---:|---:|---:|---|---|---|
| **U24 baseline** | 40 | 2.50 | 1.00 | lag 39..24 f = 3.12..1.92 s; mean 2.52 s; first token 40 f=3.20 s | n/a | measured reference |
| **Reuse-prefix r=4 (early commit)** | 36 | 2.25 | 0.90 | frozen 23..20 f (1.84..1.60 s) committed at chunk c-1; fresh 35..24 f (2.80..1.92 s); mean 27.5 f=2.20 s; max 2.80 s | 23..20 | primary low-risk candidate; frozen 25% of core |
| **Reuse-prefix r=8 (early commit)** | 32 | 2.00 | 0.80 | frozen 23..16 f (1.84..1.28 s); fresh 31..24 f (2.48..1.92 s); mean 23.5 f=1.88 s; max 2.48 s | 23..16 | primary aggressive candidate; frozen 50% of core, includes sub-A20 horizons 19..16 |
| Reuse-prefix r=12 | 28 | 1.75 | 0.70 | frozen 23..12 f (1.84..0.96 s); fresh 27..24 f (2.16..1.92 s); mean 19.5 f=1.56 s; max 2.16 s | 23..12 | high risk (frozen horizons <16 on 4 frames) |
| Reuse-prefix r=16 (all core frozen from prior lookahead) | 24 (lookahead only) | 1.50 | 0.60 | frozen 23..8 f (1.84..0.64 s); mean 15.5 f=1.24 s; no fresh core frames | 23..8 | expected U16/U8-like collapse; not recommended |
| 2-block layer-wavefront R1=8, R2=16 | 24 + 32 split 12+12 layers | 1.75 equiv | 0.70 | total A=R1+R2=24 f; same 3.12..1.92 s floor/range as U24 (block1 runs 16 f ahead) | block1 own conv/attn R=8 | theory + wave-8 motivation; requires split-layer graph/two ORT sessions (not measured) |
| 3-block wavefront R=8+8+8 | 24×3 over 8+8+8 layers | 1.50 equiv | 0.60 | total A=24 f, same floor/range | per-block R=8 | theory only |
| Ideal per-layer wavefront (sum R_l=24) | 16×24 | 1.00 | 0.40 | total A=24 f | per-layer R_l sum 24 | latency lower bound at fixed A if every layer finalized with its own delay |
| Q=24, A=24 (standard state-cache) | 48 | 2.00 | 0.80 | lag A..A+Q-1 = 24..47 f (1.92..3.76 s); mean 2.84 s; first-token wait 3.84 s | n/a | compute-only trade; worse latency spread; not tested here |
| Per-layer mask early R=8 / late R=24 (single E=40 graph) | 40 (no compute cut) | 2.50 | 1.00 | unchanged | early layers see ≤8 future keys | enabling simulation for wavefront; not measured here |

Notes:
* In "early commit", the r frozen frames are decoded/committed in the same call that produced them as lookahead
  (chunk c-1), not one chunk later. Frame order and TDT output are identical to late commit; only chunk timing/lag
  attribution changes. With late commit, lag stays the U24 3.12..1.92 s range; with early commit, uniform-frame mean
  lag drops by `r` frames (`0.08 r` s) and max lag drops by `r` frames (to `39-r`), because r of every Q frames shift
  earlier by Q=16 frames. Actual token-weighted p50/p95 depend on where TDT emits tokens.
* First-token audio wait: U24 first chunk needs Q+A=40 frames (3.20 s). Hybrid first chunk is still a full E=40 initial
  call (no prior cache to reuse), so first-token wait is unchanged (3.20 s continuous; burst grid unchanged).
* The reuse-prefix scheme preserves the exact **fresh** frames' U24 key window and conv left/right context; only
  1/4 (r=4) or 1/2 (r=8) of each chunk's core outputs come from frozen lookahead states.

### 2.1 Layer-wavefront pipeline: formalization, latency, compute

Let layers be partitioned into `B` blocks (earlier blocks = shallower layers), block `b` having `n_b` layers and
lookahead requirement `R_b >= 0`, with each block internally running the chunked state-cache schedule (stride Q,
own window Q+R_b, own KV/conv caches, own output lookahead dropped). A block only needs upstream (block b-1)
outputs for its batch `[F_b-Q, F_b+R_b)`; upstream finalizes Q frames per tick through `F_{b-1}`. In steady state set
audio frontier at emission tick to `F_1 + R_1` (block 1 finalizes through F_1 with own lookahead R_1). Block b's
finalized frontier is

```
F_b = F_1 - sum_{j=2..b} R_j,     with total audio lookahead A = sum_{b=1..B} R_b.
```

Block b's batch needs upstream through `F_b + R_b = F_{b-1}` so the pipeline closes exactly with a one-tick pipeline
register of R_b frames; total first-output latency is `A = sum R_b` frames (plus the usual Q for first core).
Steady-state compute per tick per emitted Q frames:

```
C = sum_b n_b * (Q + R_b)   frame-layers,   ratio to U24 = C / (24*(Q+A)).
```

For equal blocks `n_b = 24/B` and `sum R_b = A`:

```
ratio(B) = (Q + A/B) / (Q + A).
```

With Q=16,A=24: B=1 → 1.00; B=2 → 0.70 (R1+R2=24, e.g. 8+16: 12*24 + 12*32 = 672 vs 960 frame-layers);
B=3 (R=8 each) → 0.60; B=4 → 0.55; B=24 (per-layer independent delay, sum 24) → 0.40 (= ideal 16/40).
If instead late layers need R2=24 and early R1=8, total latency rises to A=32 (floor 2.56 s) and B=2 ratio becomes
12*(24+40)/960 = 0.80 (same 20% saving as reuse-prefix r=8 but 0.64 s worse latency floor).

**Conditions for wavefront to beat reuse-prefix:**
1. Per-layer/block lookahead requirements must satisfy `sum R_b = A` without accuracy loss. Wave-8 whole-model
   schedule `early8/late32` (2.89/3.29 WER, Libri60+30) vs uniform R16 (3.07/3.46) and uniform R32 (2.45/3.46)
   suggests early layers are cheap (R≈8) but *late* layers prefer R≥24–32, i.e. a 2-block schedule that keeps total
   A=24 must give late layers only R2≈16 if R1=8; that is below the wave-8 late-layer sweet spot. A 3-block split
   would give late layers even less. Whether streaming chunk-wise late layers tolerate R2=16 (as opposed to
   whole-file R=32) is untested; if late layers need 24, latency must grow to A=32 (R1=8,R2=24), eroding the
   latency gain but still giving 20% compute cut at equal compute saving to reuse-prefix r=8.
2. Block splitting must not lose ORT fusion/speed. Wave-8 reported 26 per-layer ORT sessions 1.4–2.3× slower than
   one whole graph; 2 blocks (12 layers each) would be far less overhead, but the 30% theoretical saving of B=2 at
   A=24 can easily shrink to ~15–20% after two-session overhead. Reuse-prefix needs **no layer split**: one session,
   one graph, E reduced 40→36/32, same 5579-node graph with two extra scalar inputs.
3. Pipeline state: each block needs its own KV + conv caches and a block-boundary output ring buffer of `R_b` frames
   per tick (small: R_b×1024×4 bytes ≈ 32–96 KB per tick per boundary). Memory ≈ one full model split across
   sessions (weights unchanged) + two ORT sessions' arenas/overhead; feasible on 8 GB but tight with LinPos cache.
4. Accuracy condition at block boundary: block 2 consumes early-layer outputs that were finalized with smaller
   lookahead R1; that is exactly what wave-8's early8 result tests at whole-model level, so B=2 is plausible.
   Reuse-prefix avoids the issue by keeping all 24 layers on fresh frames and only freezing whole-model lookahead
   outputs for small r.
5. Combining per-block reuse with the wavefront (block b additionally freezes `r_b` of its own lookahead frames)
   would give `C = sum_b n_b (Q + R_b - r_b)` and can reach e.g. 12*(20+28)=576 → ratio 0.60 at total A=24 with
   B=2, R1=8,R2=16,r1=r2=4, but then frozen block states have only `R_b-1-j` horizons (block1 7..4, block2 15..12),
   far below U24/U16 lookahead; this is speculative and was not tested.

## 3. Literature position

* **Stateful Conformer / FastConformer cache-based streaming** (Noroozi et al., arXiv:2312.17279) uses chunk-aware
  lookahead + per-layer cache with *no* lookahead recomputation; it notes that in regular look-ahead the effective
  look-ahead grows with depth, whereas chunk-aware look-ahead removes that depth dependency. Our U24 is a
  cache-based chunked model whose chunk window adds attention lookahead to a model not trained with chunk-aware
  masks, hence the 2.5× recompute; reuse-prefix is a training-free approximation that skips refreshing part of the
  overlap, and the layer-wavefront formalization is the middle ground (per-layer/per-block lookahead with state).
* **Adaptive / selective non-causal lookahead** (Strimel et al., ICML 2023, "Lookahead When It Matters"; selective
  lookahead for attention-based streaming ASR) allocates lookahead by token/position rather than by layer. Our
  wave-8 layer schedule + wave-9 wavefront is complementary: it allocates lookahead by depth (early layers cheap,
  late layers expensive) and recycles the lookahead-frame outputs/KV across chunks.
* **Age-versioned / selective lookahead** (arXiv:2609.37611, "Selective Lookahead for Attention-Based Streaming ASR"
  search snippet: "age-versioning trades compute and memory for the bound: training builds up to R+1 versions per chunk,
  and streaming inference re-encodes each chunk R+1 times as future chunks arrive ... a future key holds the partial
  future context it has already absorbed instead of none") is the closest conceptual relative: it also keeps future
  keys at partial maturity and pays repeated re-encoding.  It differs in requiring a **training-time** age-versioned
  encoder with dynamic per-chunk lookahead control; our reuse-prefix is **training-free**, freezes whole-model
  lookahead outputs + per-layer K/V + pre-conv state only for a prefix of each chunk, and keeps remaining fresh frames
  exactly in the U24 execution/state graph.
* **Cache-aware streaming ASR** (NVIDIA NeMo cache-aware streaming, HF blog "Scaling Real-Time Voice Agents with
  Cache-Aware Streaming ASR") eliminates overlap recomputation via cache-aware training. We do not have that
  training budget; the **novel combination here is training-free recycling of the existing lookahead-frame
  outputs + per-layer K/V + pre-conv state in the state-cached graph**, plus the wavefront placement of per-layer
  lookahead budgets.

## 4. Prototype: reuse-prefix implementation details (temp-only)

* Files: `reuse_lib.py` (model graph + runner), `proto_reuse.py` (evaluation/lock/log), `wave9_wavefront/proto_reuse_results.json` (Libri 60+30), `proto_reuse_long_results.json` (long-27), `wavefront_math.json` (schedule math), `proto_reuse.log`.
* Graph delta: same verified `linpos_cache + dw_exact + nomask` graph and weights, plus two scalar int64 graph inputs replacing the
  initializers `convsub/state_starts` / `convsub/state_ends` used by the 24 per-layer `conv_state_next_k` slices.
  Initial chunk feeds `[Q+r, Q+r+4]` (transition state for the next fresh start `s_1=Q+r`); steady fresh chunks feed
  `[Q, Q+4]` (batch stride Q).  The LinPos cache uses the same prefix ORT graph (`_build_linpos_prefix_model`) with an
  LRU(10) instead of pinned tables (identical `linear_pos_k` arrays; covers ramp+steady `T_total` values).
* Runner state: `reuse_out` = `[r,1024]` outputs from the previous fresh call at batch positions `Q-r..Q-1`;
  `past_base` = global index of first cached KV frame; `past_len = s_c - past_base`; `conv_state_l`.
  Chunk 0 runs a normal E=Q+A=40 initial window, proposes core 0..Q-1, saves the first r lookahead outputs and
  slices present KV to next past `[0, Q+r)`.
  Chunk c>=1 emits `reuse_out` as core `[a_c, a_c+r)`, then runs one fresh ORT call on `[s_c=a_c+r, e_c=min(T,a_c+Q+A))`
  (`E_fresh=Q-r+A` steady), with past KV `[max(0,a_c-L), a_c+r)` (`L+r` frames steady) and fresh batch keys
  `[a_c+r, a_c+Q+A)`; all keys are allowed (`attn_mask` all-False, `nomask` graph valid), total keys `L+Q+A=168`.
  Core continues with fresh outputs positions `0..Q-r-1`; next `reuse_out` is saved from fresh positions
  `Q-r..Q-1`; next past KV is sliced to `[max(0,a_{c+1}-L), a_{c+1}+r)`; `conv_state_l` is graph output
  `conv_state_next_l` (last 4 pre-conv frames before `s_c+Q=s_{c+1}`).
* Tail handling: when remaining core `<= r`, no fresh call runs — the saved `reuse_out[:core]` is emitted and the
  utterance ends; partial final fresh batches use `e_c=min(T, a_c+Q+A)` and `end_mel=min(T_mel,8 e_c)` (same
  subsampling alignment as the repo runner).
* Early-commit timing (not separately measured in the JSON, which decodes reused frames in chunk c): because the
  frozen frames were already computed in chunk c-1's fresh call, a production runner can feed them to the TDT
  incrementally at the end of chunk c-1 (frame order unchanged), yielding the lower lag numbers in Section 2.

## 5. Measured results (Libri 60+30 and long-27)

Host caveat: the shared 8 GB box was heavily loaded by parallel wave-9 agents throughout; ORT session builds failed
several times at low free RAM and were retried under the lock. **r0/U24 ran in a quiet window; r4/r8 ran under
heavier host load.** The raw RTF/ms columns below are therefore not a valid compute A/B (r4/r8 can look slower than
r0 despite computing 10%/20% fewer frame-layers); they are reported for completeness. All configs ran sequentially in
one process/session, threads=2, graph `linpos_cache+dw_exact+nomask`, dynamic conv-state slice inputs, prefix-ORT
LinPosCache LRU(10), same weights, utterance-normalized mel + incremental greedy TDT. The r0 run reproduces stored
U24 **90/90 transcripts and token counts** (and WER/CER 2.63/1.10 clean, 3.13/1.08 other), validating the graph and
runner against implementation drift.

### 5.1 LibriSpeech 60+30 (90 utts, 626.8 s audio, 536 chunks)

| Config | Fresh E | clean WER/CER % | other WER/CER % | dWER clean / other vs U24 | exact U24 (clean+other) | diff utts / word edits vs U24 | tokens (U24) | enc RTF clean/other* | chunk ORT ms mean / p50 / p95 clean; other* | eval s |
|---|---:|---|---|---|---|---|---:|---|---|---:|
| **U24 baseline r=0** | 40 | 2.63 / 1.10 | 3.13 / 1.08 | 0 / 0 | **90/90** | 0 / 0 | 2335+1131 (same) | 0.1600 / 0.1553 | 186.2 / 191.0 / 272.4 ; 183.4 / 187.9 / 267.9 | 103.9 |
| **Reuse-prefix r=4** | 36 | 2.80 / 1.33 | 3.29 / 1.21 | +0.17 / +0.16 pp | 56/60 + 27/30 = **83/90** | 7 utts / 5 word edits | 2332+1129 (-5) | 0.2008 / 0.1857* | 233.7 / 229.6 / 408.7 ; 219.4 / 222.8 / 341.5* | 130.4 |
| **Reuse-prefix r=8** | 32 | **3.94 / 2.41** | 3.29 / 1.21 | **+1.31 / +0.16 pp** | 47/60 + 25/30 = **72/90** | 18 utts / 20 word edits | 2302+1128 (-36) | 0.1716 / 0.1801* | 199.6 / 209.5 / 325.7 ; 212.7 / 218.0 / 347.0* | 116.5 |

\* Contended timing windows: r0 p50 191/188 ms at E=40 (quiet), r4 p50 230/223 ms at E=36, r8 p50 210/218 ms at
E=32 (both under host load). Do **not** read the RTF columns as the compute saving. The algorithmic ORT-work reduction
is exact: steady fresh frame-layers per emitted frame 864 (r4, 0.90×) and 768 (r8, 0.80×) vs 960 (U24). On a quiet host
the expected ORT reduction is roughly the same fraction of variable compute (~8–10% r4, ~16–20% r8 after fixed
per-call overheads); a clean interleaved re-timing is still needed. Chunk count is identical (536: 359 clean + 177 other).

**r4 diffs vs U24** (7 utts; 5 normalized word edits):
- clean: `test-clean:559` "under the seas" vs U24 "under the sea" → WER 0→11.1% (2 word edits, accounts for the whole clean WER increase); `516` (+1 token, 0 word edits), `1290` (-4 tokens, 0 word edits), `2322` (-1 token, 0 word edits) are punctuation/casing/tokenization-only.
- other: `582` improves WER 10.5→5.3% (Hermann→Hermon, 1 edit); `776` 0→5.9% ("Mr Huntingdon", 1 edit); `1455` 3.4→4.6% (1 edit, otherwise normal on 60+30; it is a U24 long-collapse clip on long-27).
- r4 preserves all hard U24 clean clips on 60+30 including 258, 1008, 1247, 1290, 1533, 1701, etc.

**r8 diffs vs U24** (18 utts; 20 word edits): clean `1247` collapses mid-clip: 50 vs 74 tokens, WER 34.4 vs 3.1%,
10 word edits (it loses the second half: "…Never an essential."); `559` 11.1% (2 edits), `946` 16.7 vs 8.3% (1),
`1075` 4.8 vs 0% (1), `1376` 5.3% (1), `2322` 14.8% (1) plus punctuation/token-only diffs on `258, 516, 1290, 1419,
2150, 2451, 2537`; other diffs `582` (improves), `776` (worse), `1455` (1 edit), `2813` (1 edit), `2522` token-only.
r8 is rejected on both accuracy and a new transcript collapse on Libri90 itself.

### 5.2 Long-clip robustness (long-27: known-7 + 20 out-of-set long clips, 421.7 s)

Offline collapse flags use the latency-sweep rule on the candidate's 16-frame core chunk tokens with speech-active
gates taken from the stored U24 long reference (`latency_sweep/long_results.json`), plus WER thresholds. All 27 clips
had identical chunk geometry (`geomsame 27/27`) in every config. U24 reference (stored/validated): 2 collapses
(`known:1455` 39 tok/WER 63.3%, `test-clean_long:1790` 32 tok/WER 65.6%).

| Config | collapsed | new collapses vs U24 | collapsed keys / details | other baseline collapse / degraded | exact U24 clips | token-diff clips | enc RTF* |
|---|---:|---:|---|---|---:|---:|---:|
| U24 reference | 2/27 | — | `known:1455`, `test-clean_long:1790` | — | 27/27 | 0 | — |
| **r4** | **5/27** | **3** (`known:567`, `test-clean_long:319`, `test-other_long:354`) | `known:567`: 83 tok (U24 117), WER 29.4% vs 0%, chunks `[5,9,7,8,9,7,7,1,0,0,0,1,7,9,8,5]` (ZK2 mid-stream blank run then partial recovery); `test-clean_long:319`: 34 tok (U24 86), WER 63.9 vs 5.6%, chunks `[6,7,10,7,4,0,0,0,0,0,0,0,0]` (trailing zero collapse); `test-other_long:354`: 40 tok (U24 80), WER 52.5 vs 10.0%, chunks `[7,7,8,10,7,1,0,0,0,0,0]` | `known:1455` still collapses; `1790` still collapses | 17/27 | 10 | 0.2643* |
| **r8** | **2/27 (both new)** | **2** (`known:1533`, `test-clean_long:319`) | `known:1533`: 31 tok (U24 46), WER 33.3 vs 0%, chunks `[4,5,9,3,0,0,5,5,0]` (mid-stream blank run); `test-clean_long:319`: 34 tok (U24 86), WER 63.9 vs 5.6%, trailing collapse | `known:1455` cleanly rescued (105 tok, 2.0% vs 63.3%); `test-clean_long:1790` **degraded, not cleanly rescued**: 89 tok, WER 40.6% (U24 32 tok, 65.6%) with no trailing zero-run | 14/27 | 13 | 0.2119* |

\* Contended timing windows; see caveat above. r4 111.5 s enc, r8 89.4 s enc for 421.7 s audio. r4's WER/CER on
Libri60+30 is near-U24, but **the 3 new long-clip collapses reject it under the stated robustness criterion**;
r8 is rejected on long-27 and Libri90 clean (1247, 1533, 319). r8 rescuing `known:1455` and turning `1790` into a
degraded 40.6% WER clip illustrates the chaotic fragility of this greedy-TDT boundary behavior rather than a
controlled accuracy gain.

## 6. Verdict and integration hypothesis

**Measured verdict: negative for strict U24 preservation.** Neither reuse-prefix candidate satisfies "preserve U24
accuracy (2.63/3.13 on 60+30; 90/90 exact or better; no new long-clip collapses)":

* **r=8: reject.** Clean WER 3.94% (+1.31 pp), 18/27 long-27 non-exact, new Libri90 collapse on `1247`, new long
  collapses on `known:1533` and `test-clean_long:319`. `known:1790` becomes a degraded 40.6% WER clip.
* **r=4: reject for strict/default use, keep as a near-U24 operating point only if detector+fallback is active.**
  It is very close on WER (+0.17/+0.16 pp, 7/90 utts differ, 5 word edits, all hard clean 60+30 clips pass) and gives
  a real algorithmic compute cut (E 40→36, fresh frame-layers −10%) plus (with early commit) a uniform-frame mean/max
  lag cut of 0.32 s; but long-27 shows **3 new collapses** (567, 319, 354), worse than U24's 2 total and worse than
  Q16_A20's 0 new collapses (Q16_A20 has its own +0.26/+0.82 pp WER drift, so neither dominates the other).
* **No measured timing win can be claimed from this run** because the shared host was contended during r4/r8; quiet
  re-timing (or interleaved A/B) is required. Frame-layer math and graph-op field profile predict ~8–10% / ~16–20%
  ORT reduction for r4 / r8, not more.

**Why the cliff appears:** freezing the first r=8 lookahead frames drops 8/16 emitted frames to 16–23 future-frame
horizons (including 16–19, below the empirically safe U20/U16 boundary) and writes their immature per-layer K/V into
the cache read by fresh frames. r=4 freezes only 20–23-horizon frames, which is why 60+30 stays close; but long clips
are chaotic to legitimate state/context perturbations (STATEFUL_FIX/HARDEN reports), so even 25% frozen frames
triggered 3 new collapses. The existing Z_K2 streaming collapse detector + whole-file single-shot fallback would
catch most new collapses, but r4 flags 5/27 long clips instead of 2/27 and adds ~0.10 RTF fallback on them, eroding
the ~10% compute saving.

**Recommended integration hypothesis (no repo edits made):**
1. Do **not** replace U24 defaults with r=4/r=8. If reuse-prefix is pursued, start at r=2 (and r=1) with the same
   dynamic-state-slice graph/runner and the full long-27 check; expected saving is only 5%/2.5% frame-layers — likely
   not worth the complexity unless a larger r passes robustness with a different refresh scheme (e.g. refresh only
   the last few late layers of frozen frames, which requires a split-layer graph).
2. **Layer-wavefront (B=2) is the higher-upside architecture** (30% frame-layers at same A=24 for R1=8,R2=16, or 20%
   at A=32 for R1=8,R2=24) and directly targets the late-layer lookahead sensitivity: late layers keep full 16–24
   lookahead while early layers run ahead with 8. Before building split sessions, run the cheap enabling simulation:
   patch the optimized graph with a per-layer attention mask (early 12 layers R=8, late 12 layers full A=24, no
   compute change) and evaluate on Libri90 + long-27; if that preserves U24, prototype the 2-block split with a
   shared/two-session ORT timing check. Reuse-prefix at the block boundaries can be layered on later.
3. If strict U24 is mandatory, keep U24; the only already-validated accuracy-neutral wins are graph-level (already
   integrated: enc RTF ~0.16–0.17, 90/90 identical), and latency-focused alternatives remain Q16_A20 (0 new long
   collapses, small WER drift) vs Q12/Q8 (rejected).

## 7. Artifacts (temp only)

`%LOCALAPPDATA%\Temp\opencode\wave9_wavefront\`:
* `REPORT.md` (this report)
* `proto_reuse_results.json` — Libri 60+30 per-utt transcripts, token counts, per-chunk E/ms, summaries for r4, r8, r0
* `proto_reuse_long_results.json` — long-27 per-clip chunk tokens, collapse flags, WER, token counts for r4, r8
* `wavefront_math.json` — exact maturity/evaluation math and candidate schedule table
* `summary.json` — compact rollup (generated by `summarize_results.py`)
* `reuse_lib.py`, `proto_reuse.py`, `test_fake.py`, `math_analysis.py`, `data_cache.py`, `summarize_results.py`,
  `proto_reuse.log` / `.out`, `meta_libri90.json`, `meta_long27.json` (mel `.npz` caches were deleted to save disk;
  `data_cache.py` regenerates them in ~7 s).
