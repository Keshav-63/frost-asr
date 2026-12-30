# Wave-10 P1 Halo Research — Mean-Halo Conv Right Pad, Halo-Pyramid Budgets, Per-Layer Attention-Mask Simulation

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Temp-only; no repo edits.** Directory: `%LOCALAPPDATA%\Temp\opencode\wave10_halo\`
Heavy ORT runs serialized under the shared `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir lock, 5 s poll,
30 s heartbeat, stale >15 min break), `threads=2`, graph built in memory, one encoder session at a time.
All WER/CER use the repo `frost.wer` normaliser and whole-utterance pop-norm mel (same harness as U24 references);
incremental greedy TDT. Q=16, L=128, W=128, chunk_full mask, lookahead keys visible (unmasked).

## 0. TL;DR

1. **Mean-halo right pad (Task 1) is a genuine robustness win, not an accuracy-neutral change.**
   Replacing the 4 zero frames appended at the depthwise-conv right edge of every layer with 4 copies of the
   per-channel window mean of the GLU conv input (`where_out`), tested in one runtime-selectable graph:
   * **All 8 halo configs** (full-window mean at A=16/20/22/24, recent-4 mean at A=16/20/24, 50/50 blend at A=20)
     give **0/27 long-27 collapses** vs U24 **2/27** (`known:1455` 63.3% WER, `test-clean_long:1790` 65.6%),
     zero-pad A=20 **1/27** (`1455` 55.1%) and zero-pad A=16 **8/27** (7 new collapses). Both U24 collapse clips are
     rescued to **2.0%** (`1455`, 104–106 tok) and **0.0%** (`1790`, 72–73 tok) by every halo config. Long-27 raw
     WER: U24 6.94% → halo **2.26–2.52%**; on the 25 non-collapse long clips halo is 2.33–2.61% vs U24 2.61% (no
     degradation of normal long clips).
   * **Libri 60+30** (clean / other WER): U24 2.63 / 3.13 → halo A24 **2.63 / 3.62**, A22 **2.19 / 3.62**,
     A20 **2.45 / 3.62**, A16 **2.54 / 4.28**. Clean WER is equal or better than U24 at A20/A22/A16; the other
     set is consistently **+0.49 pp** (A16 +1.15 pp). 15–24 word edits and 63–72 string diffs per 90 utts
     (many are trailing punctuation/token-count changes: total tokens drop by 20–57; same systematic flips:
     `clean:559` 0→11.11%, `other:0` 0→11.11%).
   * **vs zero-pad at the same A**: halo dominates at A=16 (clean 4.12→2.54, collapses 8→0, raw 13.45→2.34%,
     other 3.62→4.28) and at A=20 (clean 2.89→2.45, other 3.95→3.62, collapses 1→0, raw 4.51→2.34%).
   * Halo adds only tiny in-graph reductions (no algorithmic compute change; quiet-window medians at E=40 are
     indistinguishable from mask-only configs, ~155–166 ms/chunk).
   * **Best Pareto point: A20 + full-window mean halo** (clean 2.45 / other 3.62, 0/27 long collapses, raw long
     2.34%, E=36 = −10% frames and −0.32 s lookahead vs U24). At A=24 the halo is "U24 + collapse insurance" at the
     cost of +0.49 pp other-set WER and 65/90 changed strings; at A=22 it improves clean WER (2.19) with 5% fewer
     frames and 0 collapses.
2. **Halo-pyramid shrinking windows `E_l = Q + max(A_min, A0−4l)` (Task 2) are REJECTED — both mathematically and
   empirically.** The wave9_novel claim that `E_l ≥ E_{l+1}+4` holds by construction is **false at the floor**
   (after the clamp `E_l − E_{l+1} = 0`; 17 layers at the floor for A_min=0, 19 for A_min=8). Exact conv-clean
   shrinking needs `E_in = Q + A_min + 96` = 112/120 frames, impossible at E=40. Simulated with per-layer attention
   window cutoffs + conv-input zeroing: `m_cone0` → **53.3/57.7% WER**, 25/27 long collapses; `m_cone8` →
   **5.87/8.90% WER**, 8/27 collapses (6 new). Deep layers need attention lookahead; near-causal deep windows destroy
   the frozen encoder.
3. **Per-layer attention-mask simulation of a 2-block wavefront (Task 3): not accuracy-preserving; do not build the
   split-block wavefront next.** Early-12 radius 8 / late-12 full (`m_e8_lfull`, the wave9_wavefront enabling
   simulation) gives Libri **2.54/3.46** (clean −0.09, other +0.33 pp), 59/90 exact, 20 word edits; long-27 **1 new
   collapse (`known:567`)**, raw 4.95%, 13/27 exact (1455 rescued 2.0%, 1790 degraded to 28.1%). Tighter proxies
   around the true R1=8/R2=16 wavefront: `m_e8_l24r` (late radius 24 ≈ late-block average reach 23.5) **2.98/4.12**,
   0/27 collapses, raw 2.78%; `m_e8cut_lfull` (early window cutoff 24 = true block1 maturity, late full) **2.72/3.62**,
   0 new collapses but `1455` still collapses; wave8 analog `m_e8_l32` 2.45/3.95, 0 collapses; uniform radius 16
   2.80/4.45, uniform radius 32 2.72/3.62 (all 0/27 collapsed). None preserves U24 accuracy.
4. **Exact total-lookahead math:** in the block wavefront `A = Σ_b R_b`. **"early R1=8, late R2=24 at total A0=24"
   is impossible**: R1=8/R2=24 gives **A=32** (floor 2.56 s, first-token window 48 frames = 3.84 s) and compute ratio
   `12·(16+8)+12·(16+24) / 960 = 768/960 = 0.80`. Keeping A=24 with R1=8 forces late **R2=16** → ratio **0.70**
   (672/960). B=3 (R=8 each) → 0.60; B=4 → 0.55; per-layer integer ΣR_l=24 → 408/960 = 0.425 (the 0.40 figure is the
   fractional B→∞ bound).

## 1. Where the zero right pad is in the current state-cache graph (Task 1 setup)

Verified graph: `stateful_encoder._build_patched_model_ex(lookahead_q=16, graph_opts=("linpos_cache","dw_exact"))`
(masked graph) plus runtime patches in `halo_lib.py`. Control config (`ctrl_U24`, halo weights 0, all masks
all-False, conv_cut=1000) reproduces the stored U24 references exactly (90/90 Libri 60+30 transcripts, 27/27 long-27
clips); see §3.

Per encoder layer `k` (24 layers, each a Conformer block FFN1 → self-attention → conv module → FFN2):

1. Self-attention concatenates cached past K/V (`past_key_k/value_k`, up to W=128) with the current chunk's K/V for
   all E frames (`present_key_k/value_k`); the mask is all-False (U24) or per-layer in the mask simulations.
2. Conv module: LayerNorm → pointwise conv1 (int8) → GLU split/sigmoid/mul → `Where(length)` =
   `/layers.k/conv/Where_output_0` (`where_out_k`, shape `[1,1024,E]`).
3. Repo surgery builds `convsub/conv_in_k = Concat([conv_state_k [1,1024,4], where_out_k [1,1024,E]], axis=2)`
   (`[1,1024,E+4]`, global frames `[a-4, a+E)`), and redirects the original depthwise-conv `Pad` node
   (`/layers.k/conv/depthwise_conv/Pad`) to pad **4 zero frames on the right** (pads `[0,0,0, 0,0,4]`, constant 0)
   → `[1,1024,E+8]` → `DynamicQuantizeLinear` (min/max over the whole padded tensor) → depthwise conv k=9
   (radius 4; `dw_exact` rewrites `ConvInteger` bit-exactly as float `Conv`) → E outputs.
4. `conv_state_next_k = Slice(conv_in_k, starts=Q, ends=Q+4)` = last 4 pre-conv frames of the core
   (global `a+Q-4 .. a+Q-1`), carried to the next chunk.

The zero pad is therefore the 4 frames appended **after the chunk window's last frame** (global `a+E .. a+E+3`), at
**every layer**. A conv output at local index `i` reads padded positions `i..i+8` (= global `a+i-4 .. a+i+4`), so
the zero halo affects only outputs `i ≥ E-4`: the last 4 window frames = lookahead positions `Q+A-4 .. Q+A-1`.
**Core outputs `i=0..Q-1` never read the halo zeros directly** (for A ≥ 4, `Q-1+4 = 19 ≤ E-1`), but the polluted
last-4 frames at layer k feed (i) deeper layers' inputs at those positions and (ii) the current chunk's attention
K/V at layer k+1, which every query (including the 16 core queries) can see because lookahead keys are unmasked.
Through the conv-only path the perturbation grows 4 frames per layer into the window: with A=24 (E=40) core
positions 12..15 are reached from layer 6 and all core positions from layer 10; with A=16 (E=32) that boundary
arrives two layers earlier (layer 4 / layer 8). Attention mixes the polluted lookahead K/V into every query at
every layer (attenuated by attention weight).

### Mean-halo graph edit (runtime-selectable in one graph)

For every layer the `Pad` node is replaced by `Concat([conv_in_k, halo_k], axis=2)` where `halo_k` is 4 copies of

```
m_k = w_all * mean_{t in window} where_out_k(t)  +  w_rec * mean_{last min(4,E) frames} where_out_k(t)
```

(`w_all`, `w_rec` shared float graph inputs; per-channel mean over time of the GLU conv input `where_out`).
`(0,0)` = exact zero pad (control); `(1,0)` = full-window channel mean; `(0,1)` = recent-4-frame mean; `(0.5,0.5)`
= blend. The halo frames go through the same `DynamicQuantizeLinear` as the real frames, so a layer's DQL
min/max/scale can shift slightly (part of the variant). The halo is applied on every chunk including the final tail
chunk (a production build can gate it off at true utterance end with one more scalar).

## 2. Architecture math (Tasks 2 & 3)

Generated by `math_arch.py` → `math_architecture.json`.

### 2.1 Conv dependency cone vs attention dependency

* Depthwise conv radius r=4, 24 layers: the conv-only direct path from final-layer output at core index `Q-1=15`
  reaches layer-0 input index `15 + 4·24 = 111`, so zero direct-conv contamination needs `E_in ≥ Q + 96 = 112`
  frames (A=96, 7.68 s). Baseline E=40 (A=24) is far inside this cone.
* **Attention makes the full dependency cone global.** Every layer's self-attention is unmasked over the whole
  current chunk window (and cached past); a frame touching conv padding at any layer is a key for every query at
  the next layer. Strict zero contamination is impossible for any finite window (even A=96); `E_0 ≥ Q+96` is a
  conv-only statement (wave9_wavefront §1.1 says the same). What matters empirically is each query's attention
  horizon (future frames visible) and how conv-edge perturbation decays.
* Direct-conv clean prefix per layer: `C_l = max(0, min(E_l, C_{l-1} − 4))`, `C_{-1} = E_pre = 40`. For uniform
  E=40: `C = [36,32,28,24,20,16,12,8,4,0,0,...]` — the conv-only perturbation from layer-0's right edge covers the
  last `4(l+1)` frames at layer l (all 40 frames from layer 9/10 on). U24 works only through attenuation.

### 2.2 Halo-pyramid `E_l = Q + max(A_min, A0 − 4l)`: feasibility check

| A_min | E_l (l=0..23) | mean E_l | ratio vs 40 | saving | ΔE_l=E_l−E_{l+1} ≥ 4 for | first violating transition | layers at floor |
|---:|---|---:|---:|---:|---|---|---:|
| 0 | 40,36,32,28,24,20,16,16×17 | 19.50 | 0.4875 | −51.3% | l=0..5 (6 transitions) | l=6→7 | 18 (E=16) |
| 8 | 40,36,32,28,24,24×19 | 25.67 | 0.6417 | −35.8% | l=0..3 (4 transitions) | l=4→5 | 20 (E=24) |
| 12 | 40,36,32,28,28×20 | 29.00 | 0.7250 | −27.5% | l=0..2 (3 transitions) | l=3→4 | 21 (E=28) |
| 16 | 40,36,32,32×21 | **32.50** | 0.8125 | −18.75% | l=0..1 (2 transitions) | l=2→3 | 22 (E=32) |

Corrections to wave9_novel I05:

1. **`E_l ≥ E_{l+1}+4` fails at the floor**: when both terms clamp to `A_min`, the difference is 0, not 4. A_min=0:
   clean transitions only l=0..5→6; layers 7..23 (17 layers) run at E=16 and their depthwise convs see 4 zero
   right-pad taps on positions 12..15 of every deep layer. A_min=8: violation starts at l=4→5; 19 layers (5..23) at
   E=24 have a zero-pad conv right edge. The formula is not "exact conv-halo feasible by construction".
2. **Exact conv-clean shrinking from the bottom needs E_0 = Q + A_min + 92 outputs** (108 for A_min=0, 116 for
   A_min=8), window input `E_0+4 = 112 / 120` — impossible at E=40.
3. Clean interpretation before the floor: `E_l = 40 − 4l` is the direct-conv **cone trim** — the clean prefix
   `C_l = 36 − 4l` is unchanged vs uniform E=40, but the growing corrupted suffix is trimmed to 4 frames per layer
   and deep-layer attention lookahead `A_l = E_l − Q` drops 24→0 (or →8). After the floor the conv halo is lost too.
4. Arithmetic slips in wave9_novel: A_min=16 mean E is 32.5, not 32.0; the 0.40 per-layer ideal is the fractional
   lower bound (`Q/(Q+A)`), while integer `ΣR_l=24` gives 408/960 = 0.425.

Compute ratio if implemented with per-layer windows (frame-layers ∝ ΣE_l, ideal linear): A_min=0 → 468/960 =
**0.4875**; A_min=8 → 616/960 = **0.6417**; A_min=12 → 0.725; A_min=16 → 0.8125.

### 2.3 Block layer-wavefront: exact total-lookahead math

B blocks of layers; block b has `n_b` layers and lookahead `R_b` (own chunked schedule, window `Q+R_b`). Steady-state
final-layer audio horizon range is `[A, A+Q−1]` frames with

```
A = sum_b R_b          (total audio lookahead; NOT max_b R_b)
C = sum_b n_b (Q + R_b) frame-layers per emitted Q frames
ratio vs U24 = C / (24*(Q+A0)) = C / 960
```

| Schedule | Blocks (n_layers, R_b) | total A (frames / s) | frame-layers/chunk | compute ratio | saving |
|---|---|---:|---:|---:|---:|
| U24 single block | (24, 24) | 24 / 1.92 s | 960 | 1.00 | 0% |
| 2-block early R1=8, late R2=16 | (12,8)+(12,16) | **24 / 1.92 s** | 672 | **0.70** | 30% |
| 2-block early R1=8, late R2=24 | (12,8)+(12,24) | **32 / 2.56 s** | 768 | **0.80** | 20% |
| 2-block early R1=16, late R2=16 | (12,16)+(12,16) | 32 / 2.56 s | 768 | 0.80 | 20% |
| 2-block early causal R1=0, late R2=24 | (12,0)+(12,24) | 24 / 1.92 s | 672 | 0.70 | 30% |
| 3-block equal R=8 | (8,8)×3 | 24 / 1.92 s | 576 | 0.60 | 40% |
| 4-block equal R=6 | (6,6)×4 | 24 / 1.92 s | 528 | 0.55 | 45% |
| per-layer integer R_l, ΣR_l=24 (16 layers R=1 + 8 layers R=0) | (16,1)+(8,0) | 24 / 1.92 s | 408 | 0.425 | 57.5% |
| equal-block formula `(Q+A/B)/(Q+A)` | B=2 / 3 / 4 / 24 | A=24 | — | 0.70 / 0.60 / 0.55 / 0.425 | — |

**Key correction: "early R1=8, late R2=24 at total A0=24" is inconsistent.** `A = R1 + R2`: keeping A=24 with R1=8
forces late R2=16 (ratio 0.70; wave9_wavefront's "R1=8,R2=16" row). If late layers need R2=24, total lookahead is
A=32: horizon floor 2.56 s instead of 1.92 s, first-token window `Q+A = 48` frames = 3.84 s instead of 3.20 s, ratio
0.80. A 2-block split can therefore reach 0.70 at unchanged latency only with R2=16, or 0.80 at worse latency with
R2=24 — the same 20% compute saving as reuse-prefix r=8 (already rejected in wave9_wavefront) but +0.64 s latency
and two ORT sessions.

Horizon/maturity structure (B=2):

| | R1=8, R2=16 (A=24) | R1=8, R2=24 (A=32) | U24 (A=24) |
|---|---|---|---|
| block-1 (layer-12) state horizon for its core pos i1=0..15 | 23−i1 (23..8, avg 15.5) | 23−i1 | layer-12 states of core frames: 39−i (39..24, avg 31.5) |
| block-2 core-query attention right reach in its own window (pos i2=0..15) | 31−i2 (31..16, **avg 23.5**) | 39−i2 (avg 31.5) | 39−i (avg 31.5) |
| final-layer audio horizon (pos i2) | 39−i2 (39..24) | 47−i2 (47..32) | 39−i (39..24) |
| first-token wait Q+A | 40 f = 3.20 s | 48 f = 3.84 s | 40 f = 3.20 s |

So in the true R1=8/R2=16 wavefront the late-layer core queries see on average **23.5 right keys** (16..31), almost
exactly a per-query **radius-24** mask (average 24), while block-1 states entering block 2 were finalized with
horizon 23..8 — more early lookahead than a radius-8 mask gives core queries (8 flat) and equal to a window-cutoff-24
mask (23−i = 23..8). No single fixed-E=40 mask reproduces both blocks; the schedules below bracket the possibilities.

### 2.4 What the fixed-E=40 per-layer mask simulation actually tests

All mask schedules run on the **same E=40 streaming graph** (Q=16, A=24; identical 536 Libri / 341 long chunks) with
runtime mask inputs `attn_mask_l0..l23`; geometry, KV/conv state and TDT decoding are identical to U24, **compute is
unchanged (ratio 1.0)** — masks measure accuracy/collapse risk of a per-layer budget. Definitions (current-chunk keys
j=0..E−1, query i=0..E−1; past keys always allowed, L=128):

* **radius R**: disallow current-chunk key j if `j − i > R` (query sees ≤ R future frames; core average reach = R).
* **cutoff C**: disallow current-chunk key j ≥ C for every query (layer window = frames 0..C−1; core query i reach =
  C−1−i, avg C−1−7.5).
* **conv_cut[l]** (cone schedules): zero `where_out_l` at positions ≥ E_{l−1} before conv Concat/halo/DQL, modelling
  the zero conv right pad a layer sees when the previous layer's window is truncated.

| Name | Definition | Proxies |
|---|---|---|
| `m_e8_lfull` | layers 0..11 radius 8; layers 12..23 unmasked (reach 39..24) | wave9_wavefront enabling simulation (early 12 R=8, late full A=24); pessimistic early, optimistic late |
| `m_e8_l32` | layers 0..11 radius 8; layers 12..23 radius 32 | wave8 `first12 R8 / last12 R32` analog |
| `m_e8_l24r` | layers 0..11 radius 8; layers 12..23 radius 24 | pessimistic early + late reach matched to block2 R2=16 (avg 23.5) |
| `m_e8cut_lfull` | layers 0..11 cutoff C=24 (reach 23..8 = faithful block1 R1=8 maturity); layers 12..23 full | faithful early + optimistic late |
| `m_u16`, `m_u32` | every layer radius 16 / radius 32 | wave8 uniform R16/R32 references |
| `m_cone0` | cutoff E_l=16+max(0,24−4l) = [40,36,32,28,24,20,16×18]; conv_cut=[no-op,40,36,32,28,24,20,16,16,...] | halo-pyramid A_min=0 (attention windows + conv zero-pad truncation at the floor) |
| `m_cone8` | cutoff E_l=16+max(8,24−4l) = [40,36,32,28,24×20]; conv_cut=[no-op,40,36,32,28,24,24,...] | halo-pyramid A_min=8 |

Caveat: the fixed graph cannot reproduce a real variable-length tensor schedule's per-layer relative-position table
lengths or per-layer KV slicing; cone results are an accuracy-risk simulation, not a measurement of a built model.

## 3. Experimental setup and validation

* Graph (`halo_lib.HaloGraph`): repo `_build_patched_model_ex(graph_opts=("linpos_cache","dw_exact"))` (masked graph,
  101 inputs) + halo patch + 23 extra per-layer mask inputs + `conv_cut[24]` zeroing → 127 inputs, 74 outputs, 5986
  nodes, serialized in memory (`onnx.checker` OK); prefix-ORT `LinPosCache` LRU(10). 19 configs ran sequentially in
  one session (threads=2, arena on, one session at a time) on Libri 60+30 (90 utts, 536 chunks, 626.8 s) and
  long-27 (27 clips, 341 chunks, 421.7 s).
* **Validation:**
  * `ctrl_U24` (zero halo, all masks False) = U24 references exactly: Libri clean/other **2.63/3.13%** (CER
    1.10/1.08), **90/90** exact transcripts/token counts; long-27 **27/27** exact, 2/27 collapsed (`known:1455`,
    `test-clean_long:1790`), raw 6.94%.
  * `zero_A20` (A=20, zero halo) reproduces stored `latency_sweep` Q16_A20: **2.89/3.95%**, 72/90 exact, 10 word
    edits, long raw 4.51%, 1/27 collapsed (`known:1455`), 15/27 exact. This validates the A-sweep path and graph.
* **Timing caveat:** the 8 GB host was shared with parallel agents. Early configs (01:33–02:07) ran under contention
  (multi-second per-chunk spikes, mean 230–330 ms); later configs (02:07–02:33) ran quiet (median ~155–166 ms at
  E=40, enc RTF 0.131–0.146). Use medians/enc-RTF within quiet blocks, not raw means across configs.

## 4. Results

<!-- TABLE_START -->
| Variant | WER clean/other (%) | exact/diffs (of 90) | long: raw WER, collapses, new | chunk ms mean/p50/p95 (all 90) ; other mean/p95 | enc RTF clean/other | est. compute ratio | notes |
|---|---|---|---|---|---|---|---|
| ctrl_U24 | 2.63/3.13 | 90 exact / 0 diffs, 0 word edits | 6.94%, 2/27, new 0  | 248.7/201.6/676.1 ; 228.0/448.3 | 0.2225/0.193 | 1.0 | U24 zero-pad control on combined masked graph |
| halo_A24 | 2.63/3.62 | 25 exact / 65 diffs, 22 word edits | 2.43%, 0/27, new 0  | 270.4/213.3/741.8 ; 291.4/778.8 | 0.2235/0.2467 | 1.0 | mean halo, A=24 |
| halo_A20 | 2.45/3.62 | 22 exact / 68 diffs, 15 word edits | 2.34%, 0/27, new 0  | 231.7/193.2/573.5 ; 264.9/687.5 | 0.185/0.2243 | 0.9 | mean halo, A=20 (E=36) |
| halo_A16 | 2.54/4.28 | 18 exact / 72 diffs, 24 word edits | 2.34%, 0/27, new 0  | 275.2/204.4/697.7 ; 332.8/917.1 | 0.2122/0.2818 | 0.8 | mean halo, A=16 (E=32) |
| zero_A16 | 4.12/3.62 | 58 exact / 32 diffs, 36 word edits | 13.45%, 8/27, new 7 ['known:1029', 'known:1533', 'known:1701', 'test-clean_long:319', 'test-other_long:284', 'test-other_long:354', 'test-other_long:1406'] | 185.1/180.8/298.9 ; 155.9/226.2 | 0.1715/0.132 | 0.8 | zero-pad A=16 (E=32) baseline |
| m_e8_lfull | 2.54/3.46 | 59 exact / 31 diffs, 20 word edits | 4.95%, 1/27, new 1 ['known:567'] | 215.0/191.5/426.6 ; 180.6/257.5 | 0.1993/0.1529 | 0.70 if 2-block R1=8/R2=16 at A=24 (or 0.80 if late needs R2=24, A=32) | early12 radius 8, late12 full/unmasked (fixed E=40 simulation) |
| m_cone0 | 53.29/57.66 | 3 exact / 87 diffs, 944 word edits | 66.41%, 25/27, new 23 ['known:258', 'known:567', 'known:1008', 'known:1029', 'known:1533', 'known:1701', 'test-clean_long:1', 'test-clean_long:130', 'test-clean_long:245', 'test-clean_long:319', 'test-clean_long:464', 'test-clean_long:550', 'test-clean_long:1286', 'test-clean_long:1705', 'test-other_long:8', 'test-other_long:173', 'test-other_long:284', 'test-other_long:354', 'test-other_long:509', 'test-other_long:595', 'test-other_long:678', 'test-other_long:1406', 'test-other_long:2285'] | 160.4/164.8/234.0 ; 153.4/210.6 | 0.1408/0.1299 | 0.4875 | E_l=16+max(0,24-4l) window cutoff + conv_cut at previous layer window [40,36,32,28,24,20,16x18] |
| m_cone8 | 5.87/8.9 | 39 exact / 51 diffs, 90 word edits | 13.8%, 8/27, new 6 ['known:1533', 'known:1701', 'test-clean_long:1', 'test-other_long:678', 'test-other_long:1406', 'test-other_long:1586'] | 161.9/162.4/242.9 ; 155.8/223.0 | 0.1418/0.1319 | 0.6417 | E_l=16+max(8,24-4l) window cutoff + conv_cut [40,36,32,28,24,24x19] |
| m_e8_l24r | 2.98/4.12 | 51 exact / 39 diffs, 22 word edits | 2.78%, 0/27, new 0  | 164.3/164.9/265.5 ; 166.0/250.8 | 0.1405/0.1406 | 0.70 if 2-block R1=8/R2=16 at A=24 (late avg reach 23.5 ~ radius 24) | early12 radius 8, late12 radius 24 |
| halo_A22 | 2.19/3.62 | 27 exact / 63 diffs, 18 word edits | 2.26%, 0/27, new 0  | 162.0/160.9/245.0 ; 164.0/272.9 | 0.1384/0.1388 | 0.95 | mean halo, A=22 (E=38) |
| m_u16 | 2.8/4.45 | 47 exact / 43 diffs, 24 word edits | 2.6%, 0/27, new 0  | 159.0/163.4/236.1 ; 159.0/236.5 | 0.1366/0.1346 | 0.8 | uniform radius 16 in E=40 window (single-block E=32 analog) |
| m_u32 | 2.72/3.62 | 69 exact / 21 diffs, 8 word edits | 2.69%, 0/27, new 0  | 157.1/160.4/231.8 ; 154.8/217.1 | 0.136/0.1311 | 1.2 | uniform radius 32 in E=40 window (single-block E=48 analog) |
| m_e8_l32 | 2.45/3.95 | 53 exact / 37 diffs, 25 word edits | 2.78%, 0/27, new 0  | 165.9/165.3/249.9 ; 172.0/268.6 | 0.14/0.1456 | 0.80 at A=32 (2-block R1=8/R2=32) | early12 radius 8, late12 radius 32 (wave8 analog) |
| m_e8cut_lfull | 2.72/3.62 | 67 exact / 23 diffs, 14 word edits | 5.47%, 1/27, new 0  | 158.9/160.1/234.6 ; 161.0/231.7 | 0.1356/0.1364 | 0.70 if 2-block R1=8/R2=16 at A=24 (late full is optimistic) | early12 window cutoff E=24, late12 full |
| halo_A24_rec4 | 2.45/3.79 | 9 exact / 81 diffs, 13 word edits | 2.52%, 0/27, new 0  | 153.5/158.8/225.6 ; 155.1/220.2 | 0.1313/0.1313 | 1.0 | recent-4-frame mean halo, A=24 |
| zero_A20 | 2.89/3.95 | 72 exact / 18 diffs, 10 word edits | 4.51%, 1/27, new 0  | 146.4/148.4/213.6 ; 143.8/210.5 | 0.1269/0.1218 | 0.9 | zero-pad A=20 (E=36) baseline |
| halo_A20_rec4 | 2.54/3.79 | 7 exact / 83 diffs, 14 word edits | 2.26%, 0/27, new 0  | 171.8/157.4/262.2 ; 148.2/209.0 | 0.1577/0.1255 | 0.9 | recent-4-frame mean halo, A=20 |
| halo_A16_rec4 | 2.54/4.45 | 7 exact / 83 diffs, 24 word edits | 2.26%, 0/27, new 0  | 161.5/144.4/235.6 ; 139.8/202.5 | 0.148/0.1184 | 0.8 | recent-4-frame mean halo, A=16 |
| halo_A20_blend | 2.45/3.62 | 14 exact / 76 diffs, 13 word edits | 2.43%, 0/27, new 0  | 163.8/156.0/246.4 ; 194.0/463.0 | 0.1279/0.1642 | 0.9 | 50/50 all-window + recent4 blend halo, A=20 |
| stored_U24_baseline | 2.63/3.13 | 90 exact / 0 diffs, 0 word edits | 6.94%, 2/27, new 0  | n/a (stored) | 0.2032/0.2019 | 1.0 | stored latency_sweep run (older window; timing columns not directly comparable) |
| stored_Q16_A20 | 2.89/3.95 | 72 exact / 18 diffs, 10 word edits | 4.51%, 1/27, new 0  | n/a (stored) | 0.2231/0.2539 | 0.9 | stored latency_sweep run (older window; timing columns not directly comparable) |
| stored_Q16_A22 | 2.63/3.29 | 73 exact / 17 diffs, 7 word edits | 4.08%, 1/27, new 1 ['known:1533'] | n/a (stored) | 0.325/0.2172 | 0.95 | stored latency_sweep run (older window; timing columns not directly comparable) |
<!-- TABLE_END -->

Detailed per-config diffs/collapse lists are in `table_variants.json` (`libri_diffs`, `long_details` per row) and
`results_main.json` (full per-utt transcripts, chunk ms, tokens).

### 4.1 Task 1 — Mean-halo right pad

**Equivalence at zero weights / sanity of A sweep:** `ctrl_U24` = stored U24; `zero_A20` = stored Q16_A20 (see §3).
Fresh zero-pad A=16 baseline (`zero_A16`, E=32): clean/other **4.12/3.62%** (CER 1.98/1.48), 58/90 exact, 36 word
edits; long-27 raw **13.45%**, **8/27 collapsed (7 new**: `known:1029`, `known:1533`, `known:1701`,
`test-clean_long:319`, `test-other_long:284`, `test-other_long:354`, `test-other_long:1406`); note stored U16 in the
SOTA table (3.77/3.29) is from a different harness/window, the fresh same-graph number is 4.12/3.62.

**Window-mean halo (`w_all=1`):**

| Config | Libri clean/other WER | CER | exact (90) / word edits | long raw WER | long 25 non-collapse clips | 1455 → tok, WER | 1790 → tok, WER | long collapsed |
|---|---|---|---|---|---|---|---|---|
| U24 (ctrl) | 2.63 / 3.13 | 1.10 / 1.08 | 90 / 0 | 6.94% | 2.61% | 39, 63.3% | 32, 65.6% | 2/27 |
| halo A24 | 2.63 / 3.62 | 1.06 / 1.41 | 25 / 22 | 2.43% | 2.52% | 106, 2.0% | 72, 0.0% | **0/27** |
| halo A22 | **2.19** / 3.62 | 0.86 / 1.34 | 27 / 18 | 2.26% | 2.33% | 104, 2.0% | 72, 0.0% | **0/27** |
| halo A20 | 2.45 / 3.62 | 1.21 / 1.31 | 22 / 15 | 2.34% | 2.43% | 104, 2.0% | 72, 0.0% | **0/27** |
| halo A16 | 2.54 / 4.28 | 1.01 / 1.80 | 18 / 24 | 2.34% | 2.43% | 104, 2.0% | 72, 0.0% | **0/27** |
| zero A20 | 2.89 / 3.95 | 1.20 / 1.74 | 72 / 10 | 4.51% | 2.33% | 52, 55.1% (coll) | 75, 0.0% | 1/27 |
| zero A16 | 4.12 / 3.62 | 1.98 / 1.48 | 58 / 36 | 13.45% | 13.45% | 81, 22.4% (coll) | 74, 0.0% | 8/27 |

**Recent-4-frame mean halo (`w_rec=1`) and 50/50 blend (`w_all=w_rec=0.5`):** A24_rec4 → 2.45/3.79% (13 word
edits, 9/90 exact), long raw 2.52%, 0/27 collapsed, rescued both; A20_rec4 → 2.54/3.79% (14 edits), long raw 2.26%,
0/27 collapsed, rescued both; A16_rec4 → 2.54/4.45% (24 edits), long raw 2.26%, 0/27 collapsed, rescued both;
A20_blend → 2.45/3.62% (13 edits), long raw 2.43%, 0/27 collapsed, rescued both. **All 8 halo variants (A16/20/22/24
window mean, rec4, blend) give 0/27 long collapses and rescue both U24 collapse clips.** So the collapse rescue does
not depend on the exact mean window: all-window mean is slightly better on Libri other (3.62 vs 3.79) and clean at
A20 (2.45 vs 2.54); recent-4 slightly better on long raw WER at A16/A20 (2.26%).

**What actually changed in the transcripts** (halo A24/A22/A20 share most diffs):
* Many string diffs are punctuation/token-count only: exact-string match drops to 22–27/90 because total tokens fall
  by ~20–57 (e.g. trailing punctuation not emitted; WER 0 utts listed as diffs with 0 word edits). Word edits are
  the accuracy-relevant number: 15–24 across 1748 words, WER deltas −0.44…+0.00 clean and +0.49 other.
* Systematic flips across all halo configs: `clean:559` 0→11.11% ("under the seas" vs "under the sea", 2 edits),
  `other:0` 0→11.11% (1 edit), `other:776` 0→5.88%, `other:1455` 3.41→4.55–5.68%; improvements: `clean:688` 50→25%,
  `clean:172` 5.77→1.92%, `clean:1849` 9.30→6.98% (A20/A22 clean) and `other:582` 10.53→5.26%. Single-word edits on
  60+30 move WER by ~0.07–0.08 pp; +0.49 pp other = ~6 edits.
* Long-27: every halo config rescues both U24 collapse clips (`1455` → 2.0%, `1790` → 0.0%); 25 non-collapse clips
  stay at 2.33–2.52% vs U24 2.61% (no degradation). Small regressions: `test-clean_long:1705` 0→3.3% (A22/A24),
  `other_long:595` 2.2→6.7–8.9% (A24/A24_rec4, A20_rec4 unchanged 2.2%), `other_long:678` 5.1→7.7% (m_e8cut etc.).

**Timing:** halo adds no algorithmic work (same E). In quiet windows E=40 halo/mask configs have median chunk
155–166 ms and enc RTF 0.131–0.146; zero_A20 (E=36) median 148/144 ms, RTF 0.127/0.122; zero_A16 (E=32, contended)
RTF 0.172/0.132; the theoretical halo node cost (24 × two ReduceMean + Slice + 3 scalar-weight Mul/Add + Concat4 on
[1,1024,E]) is < 1 ms/chunk. No measurable halo overhead beyond host noise.

**Honest verdict on Task 1:** mean-halo does **not** make A16/A20 equal to U24 on Libri 60+30 other (3.62–4.28 vs
3.13), but it **beats zero-pad at the same A on clean WER, other WER, long raw WER and collapses** at A=20 and
clean/collapse at A=16; at A=24 it leaves clean WER unchanged, costs +0.49 pp other, and eliminates both long
collapses. It does not "improve U24" cleanly on Libri (other +0.49, 65/90 strings differ), but it is a large
robustness gain on long clips at every A.

### 4.2 Task 2 — Halo-pyramid / per-layer shrinking windows

* `m_cone0` (E_l = 16+max(0,24−4l)): Libri **53.29/57.66%** WER (CER 51.27/55.79), tokens halved (1280+591 vs
  2335+1131), 944 word edits, 3/90 exact; long raw **66.41%**, **25/27 collapsed (23 new)**, 0/27 exact.
* `m_cone8` (E_l = 16+max(8,24−4l)): Libri **5.87/8.90%** WER (CER 3.68/6.79), 90 word edits, 39/90 exact; long raw
  **13.80%**, **8/27 collapsed (6 new**: `known:1533`, `known:1701`, `test-clean_long:1`, `test-other_long:678`,
  `test-other_long:1406`, `test-other_long:1586`), 5/27 exact.
* Both fail catastrophically; deep layers (windows 16–24 frames = 0–8 lookahead) cannot represent the frozen
  encoder's full-context states, and the floor layers additionally lose their conv right halo. The expected compute
  ratios (0.4875 / 0.6417) are attractive but unrealisable at acceptable accuracy. **Reject.**

### 4.3 Task 3 — Per-layer attention-mask schedules for a 2-block wavefront

All mask schedules are fixed E=40 (A=24) runs (no compute change); the "ratio" column is the compute ratio of the
corresponding real architecture, not measured here.

| Config | Early (L0–11) / Late (L12–23) | Libri clean/other WER | CER | exact / word edits | long raw WER | 25-clip WER | long collapses (new) | rescued 1455 / 1790 | real-architecture compute ratio |
|---|---|---|---|---|---|---|---|---|---|
| U24 ctrl | full / full | 2.63 / 3.13 | 1.10 / 1.08 | 90 / 0 | 6.94% | 2.61% | 2/27 (0) | — / — | 1.00 |
| `m_e8_lfull` | radius 8 / full | 2.54 / 3.46 | 0.96 / 1.54 | 59 / 20 | 4.95% | 4.39% | **1/27 (1: known:567)** | 2.0% / **28.1%** | 0.70 (R1=8,R2=16 at A=24) or 0.80 (R2=24 at A=32) |
| `m_e8_l24r` | radius 8 / radius 24 | 2.98 / 4.12 | 1.59 / 1.77 | 51 / 22 | 2.78% | 2.89% | 0/27 (0) | 2.0% / 0.0% | 0.70 (matches late R2=16 avg reach) |
| `m_e8cut_lfull` | cutoff E=24 / full | 2.72 / 3.62 | 0.76 / 1.38 | 67 / 14 | 5.47% | 2.99% | 1/27 (0; 1455 still) | 63.3% / 0.0% | 0.70 (late full optimistic) |
| `m_e8_l32` | radius 8 / radius 32 | 2.45 / 3.95 | 0.76 / 1.77 | 53 / 25 | 2.78% | 2.89% | 0/27 (0) | 2.0% / 0.0% | 0.80 at A=32 (R1=8,R2=32) |
| `m_u16` | radius 16 / radius 16 | 2.80 / 4.45 | 1.34 / 2.26 | 47 / 24 | 2.60% | 2.71% | 0/27 (0) | 2.0% / 0.0% | 0.80 (single-block E=32 analog) |
| `m_u32` | radius 32 / radius 32 | 2.72 / 3.62 | 1.21 / 1.31 | 69 / 8 | 2.69% | 2.43% | 0/27 (0) | 10.2% / 0.0% | 1.20 (single-block E=48 analog) |

Wave8 reference (old non-stateful whole-model per-query radius masks, stored `layer_lookahead_results.json`):
first12 R8 / last12 R32 **2.89/3.29** (TV 3.05), first12 R32 / last12 R8 2.98/3.95 (TV 6.71), linear 32→8 2.72/3.46,
alternating 32/8 2.63/3.79, uniform R16 3.07/3.46, uniform R32 2.45/3.46, whole baseline 2.45/2.80. In our stateful
E=40 analog the same directions appear: `m_e8_l32` clean 2.45 / other 3.95, `m_u16` 2.80/4.45, `m_u32` 2.72/3.62,
`m_e8_lfull` 2.54/3.46.

Findings:
* **The wave9_wavefront recommended enabling simulation (`m_e8_lfull`) does NOT preserve U24**: other WER +0.33 pp,
  31/90 utts differ (20 word edits), and long-27 gets **1 new collapse (`known:567`)** while `1790` degrades to 28.1%
  WER (12 tokens? no: 92 tokens, chunk 5 emits 17 tokens — not blank-run flagged but 28.1% WER). It does rescue
  `1455` (2.0%) and has clean WER −0.09 pp. Its 25 non-collapse long WER is 4.39% vs 2.61%.
* **Closer late-block proxy (`m_e8_l24r`, late radius 24 ≈ R2=16 average reach 23.5) is worse on Libri**
  (2.98/4.12, +0.35/+0.99 pp, 22 word edits) though all 27 long clips are non-collapsed (raw 2.78%).
* **Faithful early-block proxy (`m_e8cut_lfull`, early cutoff 24) is closest to U24 on Libri** (2.72/3.62,
  +0.09/+0.49 pp, 14 edits, 0 new collapses) but `known:1455` still collapses (1/27, raw 5.47%); `1790` rescued.
* `m_e8_l32` (2.45/3.95, 0/27 collapsed) and `m_u32` (2.72/3.62, 0/27 collapsed, only 8 edits) show that relaxing
  late layers to radius ≥32 in the E=40 window is mild on Libri, but the true wavefront at A=32 with R2=32 costs
  +20% frames and +0.64 s latency (ratio 0.80 — not attractive vs reuse r=8 which was rejected).
* **Notable side observation:** all radius-mask schedules (even uniform radius 16, which is harsher on Libri other
  than U16's window) yield 0/27 long-27 collapses (except `m_e8_lfull` known:567), rescuing both U24 collapses. The
  fixed-E=40 window keeps the 4-frame lookahead conv tail and 24 lookahead positions; perturbing attention radii
  stabilises greedy-TDT long-clip behaviour. Window truncation (zero_A16 E=32, cone schedules) is what causes
  collapses. This matches wave9_wavefront's finding that whole-model reuse/window changes are chaotic on long clips.

## 5. Verdict — what (if anything) should be built in the module next

1. **Mean-halo conv right pad: BUILD as an optional graph flag (`conv_halo="mean"`, runtime scalar weights or baked
   mean) and validate wider before defaulting.** It is the only idea here with a clear, repeated, large win:
   * every window-mean/recent-4 halo config at A16/A20/A22/A24 eliminates all long-27 collapses (2/27 → 0/27;
     7 new A16 collapses and A20's `1455` collapse also disappear), with long raw WER 2.26–2.52% vs U24 6.94%
     (and 2.61→2.33–2.52% on non-collapse clips);
   * at equal A it strictly dominates zero-pad at A=20 (2.45/3.62 vs 2.89/3.95, 1→0 collapses) and A=16
     (2.54 vs 4.12 clean, 8→0 collapses);
   * cost is negligible (<1 ms) and the edit is small and local (replace the 24 right-Pad nodes with mean-Concat;
     expose one bool/scalar to disable → bit-exact zero-pad fallback).
   * Yes, be honest about the costs: other-set WER +0.49 pp (A20/A22/A24) / +1.15 pp (A16), 15–24 word edits,
     trailing-punctuation token-count drift that makes exact-string match low, and two systematic single-word
     regressions (`clean:559`, `other:0`). It is not bit-exact or accuracy-neutral at A=24.
   * Recommended candidate to prototype next: **Q=16, A=20 + window-mean halo** (E=36: −10% encoder frames, −0.32 s
     lookahead/first-token wait vs U24, clean 2.45% WER, other 3.62%, 0/27 long collapses, raw 2.34%). Also test
     gating the halo off on the final tail chunk (likely removes much of the trailing-punctuation drift) and test
     TV/Monsoon6/Libri-180/full long pool before making it a default. Keep A=24 + halo as "U24 with collapse
     insurance" alternative if other-set WER +0.49 pp is unacceptable, or simply keep U24 + Z_K2 detector/fallback.
2. **Halo-pyramid shrinking per-layer windows: DO NOT BUILD.** Catastrophic WER/collapse failure (m_cone0
   53/58%, m_cone8 5.9/8.9%); the claimed conv-halo induction is false at the floor; exact conv-clean shrinking
   needs E≥112–120 frames. Any real variable-E graph here is not worth prototyping.
3. **2-block layer-wavefront (split-layer sessions / per-layer budgets): DO NOT BUILD now.** None of the fixed-E=40
   mask proxies preserves U24 (best pair `m_e8_lfull` +0.33 pp other with 1 new collapse + 1790 degraded; `m_e8cut_lfull`
   +0.49 pp other with 1455 still collapsing; `m_e8_l24r` +0.99 pp other). The only A=24 ratio-0.70 candidate requires
   late R2=16, which is exactly what degrades accuracy; keeping late R2=24 moves to A=32 (ratio 0.80, worse latency
   than U24, same compute saving as already-rejected reuse-prefix r=8) plus two-session ORT overhead. If a
   wavefront/early-layer shortcut is still desired later, the closest-to-U24 variant is early window cutoff 24 / late
   full (ratio-0.70 only if late block R2=16 proves acceptable in a real split build — here it was approximated as
   `m_e8cut_l24r`, not run; untested).
4. Cheapest follow-ups if continuing: (a) halo tail-gating + A20 halo on TV/Monsoon6/Libri180/full long pool;
   (b) DQL-range check of halo (halo frames enter DQL; range shifts are the only numerical side channel);
   (c) halo + Q16_A20 vs halo alone at A22/A24 on the full long pool to confirm collapse rescue generalises beyond
   the two known U24 collapses.

## 6. Artifacts (all temp, `wave10_halo/`)

* `REPORT.md` (this file)
* `halo_lib.py` — combined graph builder (halo pad + per-layer mask inputs + conv_cut) and streaming runner
* `run_eval.py` — config table and evaluation driver (lock/heartbeat, incremental JSON, smoke validation)
* `results_main.json` — full per-config results (per-utt transcripts, chunk ms, tokens, long chunk tokens)
* `table_variants.json` / `table_variants.csv` / `table_variants.md` — variant table (Variant | WER clean/other |
  exact/diffs | new collapses | chunk ms/RTF | notes) with stored reference rows and per-utt diff details
* `wave10_halo_tables.json` — consolidated variants + math
* `math_arch.py` / `math_architecture.json` — conv cone, clean-prefix, halo-pyramid feasibility, block-wavefront
  compute/horizon tables, mask equivalents
* `stored_baselines_summary.json` — stored U24 / Q16_A20 / Q16_A22 Libri90+long27 under identical collapse flags, wave8 table
* `summarize_stored.py`, `build_report.py`, `finalize_report.py`, `inspect_results.py`, `inspect_stored.py`, `long25.py`, `wait_one.py`,
  `sysinfo.py`, `test_build.py`, `inspect_graph.py`, `math_arch.py`, `run_eval.log`, `run_main.out/err`
* No repo files modified; no large ONNX written to disk. Mels were regenerated in place at
  `wave9_wavefront/mels_libri90.npz` and `mels_long27.npz` (via `data_cache.py`, ~54 MB).

## 7. Caveats

* Host contention: chunk latency means/p95 are contaminated by multi-second spikes in early configs; only medians and
  quiet-window enc RTF are comparable. Accuracy/WER/collapse results are deterministic and unaffected.
* Libri 60+30 and long-27 are small subsets; single-word edits move clean/other WER by ~0.08 pp; the consistent
  +0.49 pp on `test-other` across halo configs rests on ~6–7 word edits.
* Long-27 collapse flags reuse the stored U24 `speech_active` chunk gates and WER thresholds (same protocol as
  wave9_wavefront r4/r8); "new collapse" is relative to U24's 2/27.
* Mask simulations run in a fixed E=40 graph with all layers computing all 40 frames (no real variable-E tensors,
  no split sessions); the ratio column is the ideal frame-layer math of the corresponding real architecture, not
  measured split-session timing (two ORT sessions were reported 1.4–2.3× slower per layer in wave8 for 26 sessions;
  2 sessions overhead is unknown and would reduce real gains).
* The halo was applied on tail chunks too; production should gate it off at true utterance end.
* Long-27 has only 27 clips; halo rescue of `known:1455` and `test-clean_long:1790` is 2 positives + 7 A16 collapses
  rescued, not a population estimate. Validate on the full long pool / Libri180 / TV / Monsoon6 before shipping.
