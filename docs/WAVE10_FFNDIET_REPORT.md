# Wave-10 P1 — Lookahead-token compute diet (FFN skip / freeze / asymmetric depth)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp-only research (no repo edits). All artifacts in
`%LOCALAPPDATA%\Temp\opencode\wave10_ffndiet\`. Heavy ORT ran under the shared
`heavy_eval.lock`, threads=2, in-memory model build, one encoder session at a time.
Target: `U24` (Q=16 core, A=24 lookahead, E=40, L=128/W=128, optimized graph
`linpos_cache + dw_exact + nomask`, 101-in/74-out) — baseline steady chunk
**183.3 / 184.3 ms median** (two same-protocol windows; mean 191.6 ms), Libri 60+30
**2.63 / 3.13 WER, 90/90 exact** (fresh baseline run reproduced stored U24 exactly:
clean 2.63 / other 3.13, CER 1.10 / 1.08, enc RTF 0.1367).

## 0. TL;DR / Verdict

**No training-free lookahead compute-diet variant in this family preserves U24 accuracy.**
Every variant that actually shortens the encoder (steady chunk −6% … −33%) changes WER,
breaks 90/90 exact on Libri 60+30, or collapses. The 24 lookahead frames are **not**
second-class citizens: core outputs depend on them through (a) attention K/V and (b) the
stacked depthwise-conv right halo (4 frames/layer × 24 layers = 96-frame exact cone ≫ A=24),
so pruning their FFNs or freezing their hidden states corrupts core queries. **Do not
integrate**; exclude I1 from the integration path.

| Variant (kind) | Spec | Steady ms med (ratio) | Libri WER c/o | exact/90 | edits | enc RTF (measured) | long-27 collapses / new | Verdict |
|---|---|---|---|---|---|---|---|---|
| **base (U24)** | optimized graph, fresh run | 183.3 (1.00) | **2.63 / 3.13** | **90/90** | 0 | 0.1367 | 2/27 (1455, 1790) | reference |
| V1 `ffn2_all` | skip FFN2 for j≥16, all 24 layers | (burst) — eval −14.6% | 3.33 / 3.62 | 49/90 | 22 | 0.1167 | 0/27 / **0 new** (rescues 1455, 1790) | **reject**: +0.70/+0.49 pp, 41 utts differ |
| V1 `ffn1_all` | skip FFN1 for j≥16, all layers | 148.2 (0.81) | not evaluated | – | – | – | not run | timing only; rejected by proxy |
| V1 `ffn_both_all` | skip FFN1+FFN2 for j≥16, all layers | 129.8 (0.71) | **13.50 / 21.25** | 11/90 | 258 | 0.1080 | not run (failed Libri) | **reject**: catastrophic |
| V1 `ffn_both_p24` | skip both FFNs for far lookahead j≥24 | 142.3 (0.78) | 3.77 / 4.94 | 44/90 | 45 | 0.1127 | not run (failed Libri) | **reject**: new Libri collapses (1649, 258) |
| V1 `ffn_both_p20` | skip both FFNs for j≥20 | 136.7 (0.75) | not evaluated | – | – | – | not run | timing only |
| V1 `ffn_both_p32` | skip both FFNs for far 8 frames j≥32 | 154.9 (0.85) | 2.37 / **4.12** | 57/90 | 25 | 0.1372 | 0/27 / 0 new (rescues both) | **reject**: other +0.99 pp, 1 Libri collapse |
| V1 `ffn_both_p36` | skip both FFNs for far 4 frames j≥36 | not benched | 2.54 / 3.46 | 68/90 | 8 | 0.1455* | 0/27 / 0 new (rescues both) | **reject**: other +0.33 pp, 22 utts differ |
| V1 `ffn2_late6` | skip FFN2 j≥16 in layers 18–23 | 172.4 (0.94) | 2.80 / 3.46 | 75/90 | 9 | 0.1302 | 1/27 (1455) / **0 new** (rescues 1790) | **reject** (closest light V3): +0.17/+0.33 pp |
| V1 `ffn2_late12` | skip FFN2 j≥16 in layers 12–23 | 154.6 (0.84) | 3.07 / 3.46 | 65/90 | 14 | 0.1564* | not run | **reject** |
| V1 `ffn_both_late4` | skip both FFNs j≥16 in layers 20–23 | not benched | 2.80 / 3.29 | 77/90 | 4 | 0.1676* | not run | **reject** (least-bad WER delta, still 77/90) |
| V1 `ffn_both_early12` / `late12` | skip both FFNs j≥16 in 12 layers | 150.3 (0.82) / 140.7 (0.77) | not evaluated | – | – | – | not run | timing only |
| V2 `freeze20` | freeze lookahead state after layer 20 (last 3 layers core-only) | 172.4 (0.94) | **8.68 / 10.21** | 48/90 | 124 | 0.1342 | not run | **reject** |
| V2 `freeze16` | freeze after layer 16 (last 7 layers) | 152.4 (0.83) | **24.01 / 21.91** | 19/90 | 387 | 0.1194 | not run | **reject** |
| V2 `freeze12` | freeze after layer 12 (last 11 layers) | 137.0 (0.75) | not evaluated | – | – | – | not run | timing only |
| V3 `freeze12_ffn` | FFN-skip layers 0–12 + freeze after 12 | 123.4 (0.67) | **48.64 / 50.74** | 3/90 | 845 | 0.1012 | not run | **reject**: collapse |
| V3 `freeze16_ffn` / `freeze20_ffn` | FFN-skip early + freeze late | not benched | not evaluated | – | – | – | not run | timing/spec only |

\* enc RTF/chunk ms measured while other (unlocked) agents were running ORT; use the
steady-chunk ratio (same-window A/B) as the primary speed number. `ffn2_all`'s steady
bench hit a contention burst (mean 206 / p95 337 ms); its −14.6% comes from the Libri eval
in the same lock window (0.1167 vs 0.1367 base).

**Bottom line:** the ~26–31% FFN share is real (V1 all-layers: 183.8 → 129.8 ms, −29.4%;
V3 freeze12_ffn: 123.4 ms, −32.9%) and the prototype is verified bit-identical on tail
chunks (E ≤ P), but **every accuracy-preserving condition fails**:
- Strongest V1 (both FFNs, all layers): WER 13.50/21.25, 11/90 exact.
- Mildest V1 (FFN2 only, all layers): WER 3.33/3.62 (+0.70/+0.49 pp), 49/90 exact, 22 word edits.
- Mildest V2 (freeze after layer 20, 3 layers): WER 8.68/10.21, 48/90 exact, 124 edits
  (lookahead K/V from frozen states is out-of-distribution → blank/duplicated outputs).
- Lightest schedule that still changes anything meaningful (`ffn2_late6`, −6% steady):
  WER 2.80/3.46 (+0.17/+0.33 pp), 75/90 exact, 9 edits. `ffn_both_late4` (4 layers):
  2.80/3.29, 77/90 exact, 4 edits. Neither reaches 90/90 or equal WER/CER.
- New long-27 collapses: **none** in the four variants tested on long-27 (ffn2_all,
  ffn2_late6, ffn_both_p32, ffn_both_p36); they actually *rescue* U24's two collapses
  (`known:1455`, `test-clean_long:1790`) — but at the cost of 8–16/27 altered transcripts
  (23–63 word edits) and worse Libri parity, so this is not an acceptable trade.

---

## 1. Prototype (temp graph surgery; no repo changes)

Implementation: `fd_lib.py` (`GraphPatcher`), built on
`frost.stream.stateful_encoder._build_patched_model_ex(..., graph_opts=("linpos_cache","dw_exact","nomask"))`.
Interface is **unchanged** (101 inputs / 74 outputs, same tensor names for all graph I/O),
so the standard module `StatefulParakeetEncoder` / `StatefulParakeetSession` drives every
variant with no runner changes (`_frost_core_q`, `_frost_graph_opts`,
`_frost_linpos_cache` attached as in `build_encoder_session`). 25 specs in `fd_lib.SPECS`
(17 evaluated/benched here).

### 1.1 V1 — FFN skip for lookahead (`apply_ffn_skip`, layers/which/P)
For every selected layer k and FFN block (FFN1 `/layers.k/norm_feed_forward1/...` →
`/layers.k/Add`; FFN2 `norm_feed_forward2` → `Add_3`):
- `pre = Slice(x_in, 0:P, axis=1)`, `post = Slice(x_in, P:INT64_MAX, axis=1)` (ONNX clamps
  out-of-range, so E<P works);
- LayerNorm + FFN1/FFN2 run only on `pre` (core / first P frames); residual Add becomes
  `Add(pre, scaled_ffn)`; result `core_out`;
- `Concat(core_out, post, axis=1)` reproduces the original output tensor `[1,E,1024]`;
  lookahead frames `j>=P` receive residual identity.
- `which` = `both` / `ffn1` / `ffn2`; `P=Q=16` (all lookahead) or position thresholds
  `P=20, 24, 32, 36`; `layers` any subset (early/late schedules).

### 1.2 V2 — freeze lookahead hidden state after layer k (`apply_freeze`)
`frozen = Slice(layer_k_output, Q:INT64_MAX, axis=1)`. For each layer `l > k`:
- **FFN1**: core-only (as V1) + concat `frozen` → layer residual stream `x1`;
- **self-attention**: `linear_k`/`linear_v` + all K/V cache logic still run on all E
  frames (LayerNorm/DQL on full `x1`); `linear_q` receives `Slice(q_quantized, 0:Q)` so
  the whole Q path (Reshape/Add pos bias/MatMul_1/rel-pos MatMul/Pad/Slice/Softmax/
  MatMul_2/Reshape_8/linear_out) is core-only through the existing dynamic shape ops.
  `Add_1` residual = core slice of `x1`; concat `frozen` → `x2`;
- **conv block**: norm_conv / pw1 / GLU / dw depthwise conv stay full-E (core conv outputs
  need lookahead frames as right halo; `conv_state_next_k = Slice(conv_in, [Q:Q+4])` kept
  intact); `pw2` (`pointwise_conv2/Conv_quant`) input is `Slice(act_quantized, 0:Q, axis=2)`
  → core-only; `Add_2` core residual + concat `frozen` → `x3`;
- **FFN2**: core-only + residual + concat `frozen` → `x_ffn2`;
- **norm_out**: LayerNorm on core `x_ffn2` only; concat `frozen` → layer output.
Lookahead hidden state therefore stays frozen at layer k's output for layers k+1..23;
its K/V at each later layer is `linear_k/v(norm_l(frozen))` (computed from the frozen state
with that layer's weights), and its conv halo contribution is the frozen state passed
through each layer's norm_conv/pw1/GLU/dw.

### 1.3 V3 — asymmetric schedules
Any combination: `layers=0..k` V1 FFN-skip + `freeze_after=k` (e.g. `freeze12_ffn`,
`freeze16_ffn`, `freeze20_ffn`); early/late subsets (`ffn_both_early12`, `late12`,
`ffn2_late6/12`, `ffn_both_late4`); far-lookahead thresholds (`P=20/24/32/36`).

### 1.4 Dynamic E, invariants, and the ORT buffer-reuse pitfall (important for future surgery)
- Tail chunks with `E <= P` (or `E <= Q` for V2) take the identity path: Slice returns the
  full tensor / empty tensor and Concat copies; **all 74 output SHA-256 hashes are
  bit-identical to baseline on E=13/9/7 tail geometries for every variant** (verified;
  `ffn_both_p24` is also bit-identical on the E=24 geometry since E≤P). All output/KV
  shapes match baseline on every tested geometry.
- **Pitfall found & fixed:** ONNX Runtime's static buffer-reuse planner
  (`allocation_planner.cc SameShape`) treats tensors whose static shapes share
  `dim_param` strings as "same size". After the surgery, P-wide tensors (FFN LayerNorm/DQL/
  matmuls, Q-path, pw2) inherited the 40-wide stage dim_params (`unk__176/unk__177` etc.)
  from original `value_info`, so the planner reused a freed 16/20/24-wide buffer for a
  40-wide output → runtime `Shape mismatch attempting to re-use buffer. {1,P,1024} != {1,40,1024}`
  at the next LayerNormalization. Fix (`uniquify_vi` + unique value_info on all new tensors,
  fresh tensor names with consumer rewiring, correct UINT8 value_info for quantized slices):
  give every `value_info` tensor its own unique dim_param strings for all non-static dims
  (`fdu{idx}t{i}`), so `SameShape` can only match truly static equal-size tensors. Also
  drops stale/dangling `value_info` entries for renamed tensors. Verified: 0 duplicate
  dim_params across distinct tensors; `onnx.checker` OK; 17 variants run.
- Sanity: baseline optimized graph reproduces `graph_opt/ref_hashes.json` 74/74 outputs on
  all 8 geometries; 17 variants ran without ORT errors.

---

## 2. Timing (steady chunk E=40, past=128, T_total=168, `sess.run` only, threads=2)

Same-protocol A/B bench (warmup 3, n=15, random feeds with pinned linpos cache). The host
was shared with other wave-10 agents running ORT outside the lock; burst contention moves
means/p95 by tens of ms (baseline mean 193.5 vs median 183.3; ffn2_all steady bench hit a
burst). Ratios use same-window baseline medians; medians/min are more stable than means.

| Variant | mean | **median** | min | p95 | med ratio | Δ med (ms) |
|---|---|---|---|---|---|---|
| base (window 1) | 193.49 | **183.29** | 156.11 | 238.54 | 1.000 | 0 |
| base (window 2) | 189.70 | **184.33** | 159.02 | 232.93 | 1.000 | 0 |
| ffn1_all | 157.53 | 148.22 | 136.16 | 202.71 | 0.809 | −35.1 |
| ffn2_all* | 206.11 | (183.78 burst) | 164.53 | 337.44 | eval 0.854 | −~27 (eval) |
| ffn_both_all | 141.95 | **129.79** | 120.76 | 172.92 | **0.708** | −53.5 |
| ffn_both_p20 | 139.23 | 136.66 | 123.30 | 158.36 | 0.746 | −46.6 |
| ffn_both_p24 | 143.53 | 142.30 | 127.11 | 167.90 | 0.776 | −41.0 |
| ffn_both_p32 | 155.77 | 154.90 | 139.41 | 172.85 | 0.845 | −29.4 |
| ffn2_late6 | 171.78 | 172.44 | 147.41 | 200.49 | 0.941 | −11.9 |
| ffn2_late12 | 154.16 | 154.61 | 137.51 | 168.30 | 0.844 | −29.7 |
| ffn_both_early12 | 168.29 | 150.25 | 128.08 | 219.16 | 0.820 | −33.0 |
| ffn_both_late12 | 141.45 | 140.67 | 127.41 | 158.20 | 0.768 | −42.6 |
| freeze20 | 186.85 | 172.36 | 147.50 | 256.35 | 0.940 | −12.0 |
| freeze16 | 154.14 | 152.39 | 138.22 | 172.87 | 0.831 | −30.9 |
| freeze12 | 148.15 | 137.04 | 121.27 | 180.57 | 0.748 | −46.3 |
| freeze12_ffn | 123.92 | **123.42** | 112.74 | 142.07 | **0.673** | −59.9 |

\* `ffn2_all` steady bench was hit by a host burst; its independent Libri eval chunk mean
136.5 vs base 159.9 ms (−14.6%, enc RTF 0.1167 vs 0.1367) is used.

**Libri 60+30 eval timing** (536 chunks, 626.8 s audio; windows differ in host load, so
absolute enc RTF is only roughly comparable; listed as measured):

| Variant | enc RTF | e2e RTF | chunk ms mean / p50 / p95 | ratio vs base enc RTF |
|---|---|---|---|---|
| base | 0.1367 | 0.1405 | 159.9 / 167.2 / 243.8 | 1.00 |
| ffn_both_all | 0.1080 | 0.1116 | 126.3 / 129.7 / 185.0 | 0.79 |
| ffn2_all | 0.1167 | 0.1203 | 136.5 / 144.4 / 198.0 | 0.85 |
| ffn_both_p24 | 0.1127 | 0.1162 | 131.8 / 137.4 / 190.0 | 0.82 |
| ffn_both_p32 | 0.1372 | 0.1419 | 160.5 / 155.7 / 232.2 | 1.00 (contended) |
| ffn_both_p36 | 0.1455 | 0.1500 | 170.2 / 165.1 / 258.4 | 1.06 (contended) |
| ffn2_late6 | 0.1302 | 0.1340 | 152.3 / 161.0 / 222.8 | 0.95 |
| ffn2_late12 | 0.1564 | 0.1616 | 182.8 / 166.4 / 325.5 | 1.14 (contended) |
| ffn_both_late4 | 0.1676 | 0.1726 | 196.0 / 197.3 / 297.8 | 1.23 (contended) |
| freeze20 | 0.1342 | 0.1384 | 156.9 / 158.9 / 224.4 | 0.98 (steady −6%) |
| freeze16 | 0.1194 | 0.1225 | 139.6 / 148.9 / 201.5 | 0.87 |
| freeze12_ffn | 0.1012 | 0.1036 | 118.3 / 122.0 / 167.0 | 0.74 |

Observations:
- **Real compute savings exist**: FFN skip on all lookahead frames saves −29.4% steady
  (median 183.8→129.8 ms, −54 ms); freeze16 −17%, freeze12 −25%, freeze12_ffn −33%.
  Single-FFN skip (FFN2 or FFN1) saves ~−15–19%; late-layer subsets ~−6% (6 layers) to
  −23% (12 layers).
- **Possible DQMM M-tile effect**: median vs FFN core width P is non-linear
  (P=16: 129.8, P=20: 136.7, P=24: 142.3, P=32: 154.9, P=40: 183.8 ms — the 32→40 step
  costs ~29 ms vs ~13 ms for 24→32). ORT's `DynamicQuantizeMatMul` may switch to a second
  M-panel above 32 rows; p32's eval-window enc RTF did not confirm the full gain (load
  noise), so treat as a hypothesis, not a guarantee.
- Libri eval enc RTF / chunk ms generally agree with steady ratios when taken in the same
  window (e.g. ffn2_late6 0.1302 vs 0.1367; freeze12_ffn 0.1012; ffn_both_all 0.1080);
  rows marked *contended* ran while other agents' ORT jobs were active.

---

## 3. Accuracy

### 3.1 Libri 60+30 (90 utts; 1748 words; utterance-normalized mel, incremental greedy TDT, live cadence)

| Variant | WER clean / other (%) | Δ pp vs U24 | CER clean / other (%) | exact/90 | word edits vs U24 | utts differing (format-only) | new Libri collapses | max ΔWER (pp) |
|---|---|---|---|---|---|---|---|---|
| **U24 baseline (fresh)** | **2.63 / 3.13** | 0 / 0 | 1.10 / 1.08 | **90/90** | 0 | 0 (0) | 0 | 0 |
| ffn2_all | 3.33 / 3.62 | +0.70 / +0.49 | 1.51 / 1.25 | 49/90 | 22 | 41 (22) | 0 | 11.1 |
| ffn_both_all | 13.50 / 21.25 | +10.87 / +18.12 | 8.80 / 15.84 | 11/90 | 258 | 79 (20) | 13 | 66.7 |
| ffn_both_p24 | 3.77 / 4.94 | +1.14 / +1.81 | 1.88 / 2.69 | 44/90 | 45 | 46 (24) | 2 (1649, 258) | 44.4 |
| ffn_both_p32 | 2.37 / 4.12 | −0.26 / +0.99 | 0.91 / 1.77 | 57/90 | 25 | 33 (18) | 1 (2425, 20%) | 15.0 |
| ffn_both_p36 | 2.54 / 3.46 | −0.09 / +0.33 | 1.10 / 1.31 | 68/90 | 8 | 22 (16) | 0 | 5.9 |
| ffn2_late12 | 3.07 / 3.46 | +0.44 / +0.33 | 1.46 / 1.31 | 65/90 | 14 | 25 (12) | 0 | 11.1 |
| ffn2_late6 | 2.80 / 3.46 | +0.17 / +0.33 | 1.21 / 1.28 | 75/90 | 9 | 15 (7) | 0 | 8.3 |
| ffn_both_late4 | 2.80 / 3.29 | +0.17 / +0.16 | 1.18 / 1.15 | 77/90 | 4 | 13 (9) | 0 | 8.3 |
| freeze20 | 8.68 / 10.21 | +6.05 / +7.08 | 7.78 / 9.28 | 48/90 | 124 | 42 (7) | 8 | 100.0 |
| freeze16 | 24.01 / 21.91 | +21.38 / +18.78 | 22.49 / 20.24 | 19/90 | 387 | 71 (9) | 26 | 100.0 |
| freeze12_ffn | 48.64 / 50.74 | +46.01 / +47.61 | 45.76 / 45.75 | 3/90 | 845 | 87 (11) | 60 | 100.0 |

- Many "differing" utts are **formatting/tokenisation flips only** (e.g. ffn2_all:
  `TWENTY THOUSAND → 20,000`, `MISTER W J → Mr. W. J.`, punctuation/casing) — counted as
  `word_edits=0` after normalization, so they inflate exact-diff counts but not WER edits.
  Still, every variant including the mildest has real word edits (4–9+) and does not reach
  90/90.
- V1 examples: ffn2_all worst clips `test-clean:559` 11.1% vs 0% (`TWENTY THOUSAND` →
  `20,000`), `test-clean:946` 16.7 vs 8.3; ffn_both_all worst clips `test-clean:2064`
  100% vs 33%, `test-other:2328` 72% vs 8%, `test-clean:1978` 58% vs 0%; freeze16 /
  freeze12_ffn collapse many clips to blank/truncated transcripts (e.g. `test-clean:86`
  100% vs 0%, `test-clean:1720` 100% vs 0%, `test-clean:1591` 100% vs 0%).
- `ffn_both_p24` (skipping FFN only on the farthest 16 lookahead frames) still created
  2 Libri collapses (`test-other:1649` 44.4% vs 0%; `test-clean:258` 23.9% vs 0%) —
  evidence that even "far" lookahead frames matter.
- Variants not accuracy-evaluated (`ffn1_all`, `ffn_both_p20`, `ffn_both_early12`,
  `ffn_both_late12`, `freeze12`, `freeze16_ffn`, `freeze20_ffn`) are timing/spec only;
  they are bracketed by evaluated siblings on both sides (FFN1-only between ffn2_all and
  ffn_both_all; freeze12 between freeze16/freeze20; etc.) and show the same or larger
  structural perturbation.
- **Libri 180 subset not run:** no variant was close and robust enough to justify it.

### 3.2 Long-27 collapse / diff check (27 clips, 421.7 s audio; 2 known U24 collapses)

Stored U24 reference: corpus WER **6.94%** (known7 13.48, out_clean 6.64, out_other 3.35),
collapses **2/27**: `known:1455` 63.3% (39 tok), `test-clean_long:1790` 65.6% (32 tok);
known non-collapse clips normal (`known:1008` 2.3%, `known:258` 0%, `known:1029` 16.7%,
`known:1533` 0%, `known:1701` 0%, `known:567` 0%). Collapse rule = trailing ≥2
speech-active zero-token chunks, or Z_K2 pair, or WER≥50%, or WER≥30% with base<20%
(same flags as wave-9 wavefront). All variants keep identical chunk geometry (27/27).

| Variant | long-27 corpus WER | exact/27 | word edits | collapses | new collapses | known:1455 | test-clean_long:1790 | notable degraded |
|---|---|---|---|---|---|---|---|---|
| U24 reference | 6.94% | 27/27 | 0 | 2 (1455, 1790) | – | 63.3% (39 tok) | 65.6% (32 tok) | – |
| ffn2_all | **2.86%** | 11/27 | 63 | **0** | **0** | 2.0% (104 tok) | 0.0% (74 tok) | many small edits; 245 16.7 vs 10 |
| ffn2_late6 | 4.95% | 19/27 | 23 | 1 (1455 only) | **0** | 63.3% (39 tok) | 0.0% (76 tok) | 2285 10.3% unchanged |
| ffn_both_p36 | **2.26%** | 11/27 | 59 | **0** | **0** | 2.0% (105 tok) | 0.0% (74 tok) | 1008 2.3% unchanged; 258 tok flips |
| ffn_both_p32 | 2.52% | 9/27 | 58 | **0** | **0** | 2.0% (105 tok) | 0.0% (75 tok) | 1705 3.3 vs 0; 2285 10.3 unchanged |

- No new long-clip collapses for any tested variant; the two U24 collapses are *rescued*
  (the perturbation breaks the degenerate TDT loop, similar to wave-9 A28 rescuing 1455).
  But 8–16 of 27 clips change transcript (23–63 word edits), so long-27 parity is also
  broken, consistent with the Libri90 WER regressions.
- Long-27 not run for the remaining variants (already rejected with large Libri90 WER /
  collapses: ffn_both_all, p24, freeze16/20/12_ffn, late4, late12), and ffn2_late12/freeze12
  skipped by the gate.

---

## 4. Why the lookahead frames are not second-class (interpretation)

1. **Attention K/V**: every core query in layers 1–23 attends to the 24 lookahead keys
   (within the L=128 window); their K/V are `linear_k/v(norm_lookahead)` at each layer.
   Removing FFN updates for the lookahead rows changes those K/V at every layer onward;
   freezing them after layer k feeds layer-(k+1..23) attention OOD keys/values (hence
   freeze variants produce empty/duplicated transcripts far worse than FFN skip).
2. **Stacked conv right halo**: the depthwise conv block at layer l is causal with a
   4-frame right context (kernel 9, 4-frame left cache state). The exact conv cone of a
   core frame after 24 layers spans **4×24 = 96 frames** — far beyond A=24. Every lookahead
   frame 16..39 (and in steady state even beyond the chunk) feeds the GLU/dw features of
   deeper layers that reach the core rows. So even the farthest lookahead frames (P=24/32/36
   skip) are inside the conv cone for later layers, explaining why skipping FFN on only
   frames 24..39 or 32..39 still costs +1.1/+1.8 pp or +0.33 pp WER.
3. **No headroom trick**: FFN updates are ~30% of steady chunk (measured −29.4% when
   skipped on all 24 lookahead frames) and are uniformly important across depth; there is no
   layer subset (early or late) whose lookahead FFNs are dispensable — even 4 late layers
   (late4, ~4–5% compute) cost 13/90 altered Libri transcripts.

---

## 5. Compute-budget modeling: what if the savings were usable? (model only)

Steady-state cost model calibrated from measured medians (see `model_estimates.json`):
- `T_base(E) = 53.8 + 3.350·E` ms (wave-9 fit shape 50.4 + 3.14E scaled ×1.067 to this
  window's U24 median 183.8 ms; T_base(40) = 187.8 vs measured 183.8).
- V1 FFN-skip-all-layers saving `k_ffn = 2.251 ms` per lookahead frame (measured
  (183.8−129.8)/24; partial-layer sweep 2.36–2.59 ms/frame).
- V2/V3 freeze extra saving `e_frz = 2.06 ms` per frozen layer (Q-side attention + pw2 +
  norms; from freeze12 1.88 / freeze16 2.24). Combined freeze12_ffn prediction 111.1 ms
  vs measured 123.4 ms → model is optimistic by ~12 ms on the aggressive combo; treat
  `frz+ffn` columns as upper bounds.
- Steady enc RTF = chunk_ms / (Q × 80 ms); measured Libri90 enc RTF is ~0.93× the
  model's steady RTF (ramp/tail/prefix effects), so compare ratios.

| Schedule | E | T_base ms | T_V1 ms | T_freeze12+ffn ms* | base RTF | V1 RTF | frz12+ffn RTF* | V1 vs U24-base RTF | existing accuracy evidence (wave-9) |
|---|---|---|---|---|---|---|---|---|---|
| U24 (Q16 A24) | 40 | 187.8 | **133.7** | 111.1 | 0.1467 | 0.1045 | 0.0868 | −29% | 2.63/3.13, 2/27 collapses |
| A28 (Q16 A28) | 44 | 201.2 | 138.1 | 115.5 | 0.1572 | 0.1079 | 0.0902 | −27% | TV **1.22** but Monsoon 7.45 (+1 word), prior collapse known:1008; +0.64 s lag floor |
| A32 (Q16 A32) | 48 | 214.6 | 142.5 | 119.9 | 0.1676 | 0.1114 | 0.0937 | −24% | TV 3.66 (reverts), same 4 edits; E=48 = 3 bursts (no extra burst wait) but +1.28 s token lag |
| Q12_A24 | 36 | 174.4 | 120.3 | 97.7 | 0.1816 | 0.1254 | 0.1018 | −14% | clean/other 2.89/3.79 (+0.26/+0.46 pp), 0 new long collapses; cadence 0.96 s |
| Q8_A24 | 32 | 161.0 | 106.9 | 84.3 | 0.2515 | 0.1671 | 0.1317 | +14% (vs U24 base) | 2.81/3.79 (+0.18/+0.66 pp), **3 new long collapses**; cadence 0.64 s |
| Q12_A32 | 44 | 201.2 | 129.1 | 106.5 | 0.2095 | 0.1345 | 0.1109 | −8% | untested combo (Q12 degrades + A32 reverts TV; more chunks + longer lookahead) |
| Q8_A32 | 40 | 187.8 | 115.7 | 93.1 | 0.2934 | 0.1808 | 0.1454 | +23% | untested combo; Q8 already collapsible |

\* upper bound (additive model optimistic; measured freeze12_ffn −32.9% vs model −41%).

**Reading:**
- V1-level savings (−29% steady, −25% chunk time) would buy a meaningful duty-cycle margin
  at U24 (steady 184→134 ms → duty 14.7%→10.4% at 1.28 s cadence, chunk p95 235→~173 ms)
  and would make **A32 cost less per chunk than U24-baseline** (142.5 vs 183.8 ms) or
  **Q12_A24** reach 120 ms/chunk (0.96 s cadence → steady RTF 0.125, ~15% below U24-base
  RTF) — and Q12_A32 (1.28 s cadence, A=32 lookahead) would match U24-base steady RTF.
- However, this is **moot without accuracy**: (a) the diet variants themselves do not
  preserve U24 accuracy at A=24 (above), so applying them to A28/A32/Q12/Q8 inherits that
  failure plus each schedule's own existing accuracy issues (A28 Monsoon/know:1008; A32 TV
  revert + latency; Q12 +0.26/+0.46 pp; Q8 3 new collapses). The saved compute alone does
  not make smaller-A or smaller-Q schedules accuracy-competitive — accuracy in that sweep
  was limited by context/chunking, not by compute. (b) Only a training-aware adaptation
  (distill/fine-tune lookahead rows to tolerate skipped FFNs or frozen depths, e.g. LoRA
  on FFN blocks/layers) could plausibly recover parity; that is outside local
  training-free scope (no GPU; wave-9 trained-components report found adapters infeasible).
- If compute relief is still needed, prefer exact/no-accuracy-loss levers already validated
  or queued: runtime IOBinding/preallocated outputs (−8–10%), layout transforms
  `linpos_pt` + `pre_nomask` (bit-exact, P0), selective A20→A24 escalation (accuracy-gated
  retry), final whole-file refinement, and (for long-clip robustness) collapse rescue.

---

## 6. Honest verdict & next integration recommendation

1. **Verdict:** All V1 (FFN skip for lookahead), V2 (freeze lookahead after layer k) and
   V3 (asymmetric light schedules, position thresholds) variants **fail the strict U24
   preservation bar** (2.63/3.13 WER, 90/90 exact, no new collapses). Strongest speedups
   are real but come with catastrophic accuracy loss (ffn_both_all −29% → 13.5/21.3 WER;
   freeze12_ffn −33% → ~49% WER); the mildest variants that keep WER within ~0.2–0.5 pp
   still alter 13–41/90 Libri transcripts and cost +0.16–0.7 pp WER (ffn_both_late4 77/90,
   ffn2_late6 75/90, ffn2_all 49/90). The best speed/accuracy trade in the tested family
   (`ffn2_late6`: −4.8…−6.4% enc RTF, 75/90 exact, +0.17/+0.33 pp, 0 new long collapses)
   is still not parity and not worth integrating.
2. **Do not integrate** the lookahead-token compute diet (I1) in the committed U24 path.
   Keep full-depth processing of all A=24 lookahead frames.
3. **What would change the answer:** training-time adaptation (distill/fine-tune the
   network so lookahead K/V and conv-halo features tolerate FFN-skipped/frozen lookahead
   rows), or a fundamentally different mechanism (e.g., cross-chunk KV reuse is already
   rejected in wave-9: r=4 adds 3 new collapses; selective A20→A24 retry is accuracy-gated
   and remains the best latency/compute lever). If someone still wants to explore graph
   diets, the validated `fd_lib.py` surgery + `uniquify_vi` ORT fix is reusable.
4. **Positive side finding for the benchmark record:** the four long-27-tested variants
   eliminate U24's two collapses and add zero new ones (long-27 corpus WER 6.94% → 2.26–4.95%),
   with unchanged known easy clips (258/1008/1029/1533) — but with 23–63 word edits across
   the 27 clips, i.e. a robustness/accuracy trade, not a free win.

---

## 7. Artifacts (all in `%LOCALAPPDATA%\Temp\opencode\wave10_ffndiet\`)

| File | Contents |
|---|---|
| `REPORT.md` | this report |
| `fd_lib.py` | graph transforms (`GraphPatcher.ffn_skip`, `GraphPatcher.freeze`, `uniquify_vi`, `apply_spec`), variant registry (`SPECS`, 25 variants), lock, session/linpos helpers, feed/bench helpers |
| `pipeline.py` | one-lock evaluation pipeline (sanity geoms + steady bench + Libri90 + long27; incremental JSON save; resume/merge) |
| `pipeline_results.json` / `pipeline_results_main.json` (`pipeline_main.log`) | run 1: timing for base + 10 variants; Libri90 for base + 6 variants; geoms invariants |
| `pipeline2.json` (`pipeline.log`, `pipeline3.out`) | run 2+3: timing for base + 4 light variants; Libri90 for 6 light variants; long27 for 4 variants |
| `all_results.json` | merged timing / Libri90 / long27 (full per-utt records incl. hypotheses, chunks, word edits) |
| `final_tables.json`, `tables.json` | consolidated per-variant table (timing, WER/CER, exact/edits, chunk ms, enc RTF, long-27 collapses) + long-27 baseline + model estimates |
| `model_estimates.json` | cost-model calibration + schedule projections (A28/A32/Q12/Q8) |
| `analyze.py`, `final_merge.py`, `model_estimates.py`, `detail_stats.py`, `make_tables_json.py` | table/model/analysis scripts |
| `proto_check.py`, `proto_check.json`, `inspect_*.py`, `tiny_*_test.py`, `dbg_*.py` | prototype diagnostics, ORT buffer-reuse repro/analysis, early failed attempts kept for provenance |

No large ONNX or model files remain in the temp dir (total ≈ 4 MB); repo untouched.
All heavy ORT runs used `heavy_eval.lock` (mkdir + 5 s heartbeat, threads=2, one session
at a time, in-memory build); the lock was released after the final run.
