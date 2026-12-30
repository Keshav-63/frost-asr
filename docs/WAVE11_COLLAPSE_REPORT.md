> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

﻿# Wave-11 — Root cause of long-clip greedy-TDT blank-run collapse (conv-edge attention lock-on → TDT blank fixed point)

**Temp-only; no repo edits.** Directory: `%LOCALAPPDATA%\Temp\opencode\wave11_collapse\`.
Heavy ORT runs serialized under shared `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir lock, 5 s poll, 5 s heartbeat,
stale >15 min break), `threads=2`, graph built in memory, one encoder session at a time.
Harness identical to wave-10 halo / U24 references: Q=16, A=24 (E=40), L=128 chunk_full mask, W=128 KV slice, utterance
pop-norm mel, incremental greedy TDT. `ctrl_zero` reproduces stored U24 chunk tokens/transcripts exactly on both
collapse clips (`known:1455` 39 tok `[8,3,8,4,7,8,1,0×10]`; `test-clean_long:1790` 32 tok `[7,7,8,8,2,0×6]`), and
`halo_mean` reproduces wave-10 `halo_A24` exactly (`106` / `72` tokens).

## 0. TL;DR

1. **Trigger (architectural, at the conv right edge).** Every stateful chunk zero-pads the 4 future taps of the
   depthwise conv (kernel 9, radius 4) at the last 4 window frames of **every** layer. Those 4 lookahead positions are
   OOD for the frozen encoder. Diagnostic taps show the streamed frames stay close to whole-file up to layer ~18, then
   in the collapse-onset chunk the late-layer attention **locks onto the 4 corrupted tail keys** at a specific set of
   vulnerable heads — L19 heads 2 & 7, L20 heads 0 & 7 (plus h3/h4) in both clips (all 16/16 core queries of a hijacked
   head put their argmax on a tail-4 key). Content scores `q·k` on tail-4 keys spike (`ac_tail4` 25.0 vs 10.8 under halo
   at L20 for 1455; 19.3 vs 10.2 for 1790), tail-4 attention mass reaches 0.93–0.98 for hijacked heads, up to 41–46 %
   of all core query-heads put their argmax on a tail-4 key, attention entropy drops, and layers 21–23 diverge
   (final-frame cosine vs whole 0.677 / 0.354 instead of ~0.92–0.95; final-frame norm ratio 0.79 / 0.52). The same
   hijack exists chronically in every chunk/clip under zero-pad (mean L20 tail-4 max 0.76–0.85 ctrl vs 0.17–0.23 halo;
   mean top-tail fraction 0.27–0.30 vs 0.007–0.022), so collapse is the unlucky extreme of a chronic zero-pad pathology.
2. **Amplifier / persistence (greedy TDT predictor-state blank fixed point + encoder state).** The perturbed onset chunk
   under-emits (1 token instead of ~7–8 for 1455; 2 instead of ~8 for 1790). Greedy TDT changes the predictor state `z`
   only on non-blank emissions, so a wrong `z` becomes a fixed point: `p_blank` ≈ 0.999–1.000 over every later speech
   chunk. **Decisive test:** injecting the *whole-file* predictor state (correct language prefix) at the onset or first-zero
   chunk boundary into the unchanged zero-pad streamed decode recovers 107/102 tokens for 1455 and 80/73 for 1790
   (Table §5) — the frames are decodable; the collapse is the wrong predictor state, not OOD frames. Resetting `z` to the
   blank state *at* fz does nothing (`reset_pred_fz` = 39 / 32 tok); resetting encoder KV or conv state at/after onset
   rescues 1790 (75 tok, 0 %) and 1455 at fz (96 tok, 12.2 %). Collapse is a joint **encoder-state × predictor-state
   trap** entered through the conv-edge attention lock-on in the onset chunk.
3. **Why mean-halo fixes it.** Replacing zero right-pad with the window channel mean removes the corrupted tail keys:
   1455 ch6 L20 tail-4 max mass 0.976 → 0.194, `topT` 0.41 → 0.01, `ac_tail4` 25.0 → 10.8, final cos 0.677 → 0.923;
   1790 ch4 L19/L20 0.928/0.857 → 0.284/0.243, final cos 0.354 → 0.945. Onset chunks then emit normal token counts and
   `z` never enters the bad basin. All 8 wave-10 halo variants rescue; 0/27 long collapses.
4. **Counterfactual matrix (1455 & 1790, 2 clips × 56 runs; `cf_results.json`, Table 4).**
   - One-chunk halo at the onset chunk alone rescues 1790 completely (76 tok, 0.0 %) and 1455 partially (84 tok, 22.5 %);
     switching to halo **after** the onset chunk rescues neither (at fz: 39 / 32 tok = baseline). The onset chunk is the
     causal gate. Halo→zero after the onset chunk never re-triggers collapse (107 / 74 tok).
   - Masking the 4 corrupted lookahead keys from attention (zero-pad conv kept) rescues both clips: `mask_tail4_all`
     (105 tok / 73 tok), `mask_tail4_L12_23` (105 / 74), **`mask_tail4_L18_23` (108 tok 2.0 % / 76 tok 0.0 %)**;
     `mask_tail4_L00_05` fails on 1455 (39 tok). Blocking the late-layer read path is sufficient even with zero-pad conv.
   - Layer-restricted halo is clip-dependent: 1455 is rescued by early/mid layers only (`L00_11`, `L00_05`, `L06_11`,
     `L04_23`, `L08_23`, `L00_15`) and not by late-only (`L12_17`, `L18_23`, `L20_23`, `L00_03`); 1790 is rescued by
     `L00_11`, `L12_23`, `L18_23`, `L20_23` (81 tok, 9.4 % WER) and `L06_11`, while `L00_05`/`L00_03` over-emit at ch4
     (25/21 tok, 37.5 % WER). No single small fixed layer subset is clean for both; the corrupted value reaching late-layer
     tail keys originates early and is amplified with depth.
   - Reset tests are clip-asymmetric (Table 4): `reset_pred_onset` rescues 1455 (105 tok) but not 1790 (30 tok);
     `reset_kv_onset` / `reset_conv_onset` rescue 1790 (75 tok) but not 1455; `reset_kv_fz` / `reset_conv_fz` rescue
     both partially/fully (1455 96 tok 12.2 %; 1790 75/76 tok 0 %). `restart` at onset/fz rescues both (73–104 tok).
   - Relative-position scaling is non-monotonic across clips (1455 rescues at 0.25/0.5, fails at 0.75–2.0; 1790 rescues
     at 0.0/0.25/0.75/2.0, fails at 0.5/1.0/1.25/1.5) → rel-pos bias sets the softmax knife-edge but is not a fix.
   - DQL ranges are not the cause: per-layer `|log(scale_ctrl/scale_halo)|` averages 0.02–0.08 with no anomaly at the
     onset chunk (1455 ch6 max 0.197 vs 0.2–0.34 in normal chunks), and prior static-DQL tests left 1455-L128 collapsed.
5. **Best root-cause fix.** `5. **Best root-cause fix: mean-halo right pad, tail-gated (`halo_tailgate_all_mean`)** — validated on long-47 (47 clips,
   692.8 s): **0/47 collapses** (baseline 2/47), raw WER **2.73 % vs 5.41 %**, WER on the 45 baseline-good clips
   **2.74 % vs 2.80 %** (parity); Libri90 clean/other **2.72 / 3.62 %** vs U24 2.63 / 3.13 % (+0.09 / +0.49 pp, 23 word
   edits), TV **2.44 %** vs 3.66 %, Monsoon6 7.45 % vs 6.38 %; 1455 108 tok / 4.1 %, 1790 73 tok / 0.0 %.
   A runner-only alternative, **tail-4 lookahead key quarantine in layers 18–23 (`mask_tail4_L18_23`)**, also gives
   **0/47 collapses** and rescues both known clips (1455 108 tok / 2.04 %, 1790 76 tok / 0.0 %) with zero compute and
   good long-47 parity (2.85 % vs 2.80 % on good 45; TV 2.44 %, Monsoon6 6.38 %), at the cost of Libri90 clean/other
   **3.07 / 3.95 %** (+0.44 / +0.82 pp, 10 word edits). Details, integration contract and residual risks in §6–§7.` (see §6; validation on long-47 + Libri90 + TV/Monsoon6 in Table 5).

## 1. Setup: diagnostic graph and observables

`diag_lib.py` builds on the verified repo graph (`stateful_encoder._build_patched_model_ex(lookahead_q=16,
graph_opts=("linpos_cache","dw_exact"))`, masked graph, 101 inputs / 74 outputs) and adds runtime controls + taps:

* `halo_all[24]`, `halo_rec[24]` — per-layer mean-halo right pad: replace each `/layers.k/conv/depthwise_conv/Pad`
  (right 4 zero frames) by `Concat([convsub/conv_in_k, halo_k])`, `halo_k` = 4 copies of
  `halo_all[k]·ReduceMean(where_out_k, axis=2) + halo_rec[k]·ReduceMean(where_out_k[:, :, -4:], axis=2)`.
  weights 0 = bit-exact zero pad.
* `relpos_scale[24]` — scalar multiplier inserted on the relative-position logit term (`Slice_3` / `matrix_bd`) before
  `/layers.k/self_attn/Add_2`; 1.0 = bit-exact baseline.
* `attn_mask_l1..23` — per-layer attention masks (layer 0 uses `attn_mask`).
* Taps (graph outputs, float unless noted): `/layers.k/norm_out/LayerNormalization_output_0` (layer output, `[1,E,1024]`),
  `/layers.k/self_attn/Softmax_output_0` (`[1,8,E,T_total]`), content scores `MatMul_1_output_0` (`ac`),
  relative-pos scores `Slice_3_output_0` (`bd`), conv GLU input `/layers.k/conv/Where_output_0` (`where`),
  depthwise-conv DQL `scale` and `zero_point` (uint8).
* `GreedyDiag` mirrors `se.IncrementalTDT` exactly and records per-join `p_blank`, blank margin, duration argmax,
  predictor/LSTM norms; per-chunk fresh-probe runs the joiner on every core frame with a fresh (blank-state) predictor
  and with the chunk-start carried predictor.

Verified: `ctrl_zero` (halo weights 0, relpos 1, all masks False) reproduces stored U24 transcripts & chunk tokens on
1790 and 1455; `halo_mean` reproduces wave-10 `halo_A24` chunks on both clips.

Data: `known:1455` (21.25 s, 17 chunks) and `test-clean_long:1790` (13.93 s, 11 chunks); good controls
`known:1008` (15.06 s, 12 chunks) and `test-clean_long:1` (14.23 s, 12 chunks). Broad validation set:
`long47` = long-27 + 20 extra out-of-set LibriSpeech-long clips (47 clips, 692.8 s; baseline stored U24: exactly 2
collapses = 1455 & 1790), `libri90` (60 clean + 30 other, 626.8 s), TV + Monsoon6.

## 2. Evidence: what happens in the collapse chunks

### 2.1 Chunk-by-chunk timeline (ctrl_zero vs mean-halo; `diag_main.json`, `evidence_tables.json`)

`known:1455` — ctrl_zero (`halo_mean` in parentheses):

| ch | tok | frame norm | final cos vs whole mean/min | norm ratio | p_blank | fresh-probe p_blank | L20 tail4 mass mean/max | L20 top-tail frac | L20 ac_tail4 | max head tail4 mass @(L,h) |
|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| 4 | 7 | 2.61 | 0.924 / 0.836 | 0.95 | 0.000 | 1.000 | 0.167 / 0.929 | 0.34 | 18.0 | 0.514 @L20h7 |
| 5 | 8 | 2.44 | 0.898 / 0.728 | 0.93 | 0.000 | 1.000 | 0.110 / 0.881 | 0.23 | 15.5 | 0.400 @L20h7 |
| **6 onset** | **1** (5) | **1.77** (2.08) | **0.677 / 0.152** (0.923 / 0.812) | **0.79** (0.93) | **0.823** (0.035) | **0.900** (0.966) | **0.289 / 0.976** (0.024 / 0.194) | **0.41** (0.01) | **25.0** (10.8) | **0.710 @L20h7** (0.110) |
| 7 first-zero | 0 (7) | 2.35 (2.41) | 0.912 / 0.814 (0.962 / 0.906) | 0.94 (0.96) | 1.000 (0.085) | 0.999 (0.996) | 0.152 / 0.930 (0.017 / 0.281) | 0.34 (0.02) | 18.3 (8.8) | 0.494 @L20h7 (0.079) |
| 8 | 0 (7) | 2.43 (2.43) | 0.885 / 0.670 (0.936 / 0.754) | 0.92 (0.92) | 1.000 (0.000) | 1.000 (0.999) | 0.203 / 0.972 (0.021 / 0.099) | 0.36 (0.01) | 20.0 (6.6) | 0.834 @L20h7 (0.159) |
| 9 | 0 (6) | 2.61 (2.76) | 0.860 / 0.471 (0.845 / 0.258) | 0.88 (0.93) | 0.994 (0.000) | 0.999 (0.994) | 0.085 / 0.763 (0.018 / 0.100) | 0.22 (0.01) | 13.9 (7.0) | 0.317 @L20h7 (0.084) |

`test-clean_long:1790`:

| ch | tok | frame norm | final cos vs whole mean/min | norm ratio | p_blank | fresh-probe p_blank | L20/L19 tail4 max | L20 top-tail frac | L20 ac_tail4 | max head tail4 mass @(L,h) |
|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| 3 | 8 | 2.78 | 0.896 / 0.600 | 0.95 | 0.016 | 1.000 | 0.792 / — | 0.25 | 10.1 | 0.316 @L20h7 |
| **4 onset** | **2** (1) | **1.49** (2.70) | **0.354 / −0.069** (0.945 / 0.922) | **0.52** (0.93) | **0.718** (0.554) | **0.849** (0.996) | **0.857 / 0.928** (0.243 / 0.284) | **0.46** (0.05) | **19.3** (10.2) | **0.709 @L19h2** (0.170) |
| 5 first-zero | 0 (7) | 2.01 (2.32) | 0.779 / 0.229 (0.967 / 0.862) | 0.81 (0.93) | 0.998 (0.000) | 0.949 (0.904) | 0.625 / — (0.191 / —) | 0.33 (0.02) | 14.7 (8.0) | 0.304 @L20h7 (0.063) |
| 6 | 0 (8) | 2.23 (2.38) | 0.698 / 0.259 (0.921 / 0.305) | 0.92 (0.99) | 0.999 (0.000) | 1.000 (0.997) | 0.950 / — (0.089 / —) | 0.22 (0.00) | 15.4 (7.1) | 0.561 @L20h0 (0.061) |

Notes:
* `halo_mean` restores normal chunk emissions, p_blank≈0 and cosine; even when halo's own chunk 4 on 1790 emits only 1
  token (p_blank 0.554), chunk 5 emits 7 and the stream never enters the blank fixed point.
* Collapse chunks after onset have **normal frame norms and cosine vs whole** (0.78–0.94) yet `p_blank` 0.987–1.000 and
  fresh-probe `p_blank` 0.949–1.000: the frames are blank-dominant for both the carried predictor state and the
  blank-state predictor, and the stream cannot leave the blank loop because no token is emitted to update `z`.
  Section 5 shows the same frames decode normally when the predictor state is aligned with the correct language prefix.

### 2.2 Layerwise chain at the onset chunk (faithful to whole-file frames until late layers)

`known:1455` chunk 6 (ctrl_zero) — selected layers (`cos` = mean/min cosine of core layer outputs vs whole-file at the
same global frames; `mT4` = attention mass on last-4 lookahead keys, mean/max over 8 heads × 16 core queries;
`tail1` = max single attention weight on a tail-4 key; `topT` = fraction of core query-heads whose argmax is a tail-4 key;
`acT`/`bdT` = mean |content| / |rel-pos| score on tail-4 columns before 1/√128):

| layer | cos mean/min | ent mean/min | mT4 mean/max | tail1 max | topT | acT | bdT | L-head max tail4 |
|---:|---|---|---|---:|---:|---:|---:|---|
| 0 | 0.996 / 0.993 | 3.98 / 2.27 | 0.025 / 0.099 | 0.057 | 0.00 | 16.1 | 48.1 | 0.06 @h6 |
| 8 | 0.989 / 0.974 | 3.78 / 1.50 | 0.023 / 0.248 | 0.190 | 0.02 | 9.1 | 57.8 | 0.24 @h7 |
| 16 | 0.985 / 0.969 | 3.64 / 2.22 | 0.057 / 0.446 | 0.209 | 0.09 | 10.5 | 90.5 | 0.44 @h7 |
| 18 | 0.969 / 0.941 | 3.55 / 0.99 | 0.051 / 0.379 | 0.311 | 0.12 | 10.6 | 73.2 | 0.38 @h7 |
| **19** | **0.958 / 0.914** | **2.58 / 0.71** | **0.123 / 0.928** | **0.686** | **0.18** | 11.4 | 97.0 | **0.93 @h2** |
| **20** | **0.924 / 0.851** | **2.51 / 0.56** | **0.289 / 0.976** | **0.740** | **0.41** | **25.0** | 67.6 | **0.71 @h7** (other heads up to 0.98) |
| 21 | 0.890 / 0.740 | 3.26 / 0.63 | 0.077 / 0.628 | 0.251 | 0.12 | 16.3 | 46.1 | — |
| 22 | 0.777 / 0.423 | 3.28 / 0.82 | 0.054 / 0.435 | 0.359 | 0.07 | 14.3 | 58.5 | — |
| 23 | 0.677 / 0.152 | 3.40 / 0.93 | 0.038 / 0.258 | 0.186 | 0.09 | 12.3 | 43.3 | out norm 1.77 |

Same chunk with `halo_mean`: layers 0–18 unchanged/close; L19 cos 0.973, mT4 max 0.265, tail1 0.075, topT 0.00;
L20 cos 0.945, mT4 max 0.194, tail1 0.073, topT 0.01, acT 10.85 (vs 25.0); L22 cos 0.924, L23 cos 0.923, out norm 2.08.
So the attention lock-on at L19–20 and the L21–23 divergence disappear when the conv right edge is halo-padded.

`test-clean_long:1790` chunk 4 (ctrl_zero): cos stays ≥0.98 through L4, declines to 0.90 at L10–L18 (still tail4 sub-mass at
L9–13: L13 mT4 max 0.811, tail1 0.704), then L19: cos 0.880, ent 2.25, mT4 0.187/0.928, tail1 0.887, topT 0.29,
acT 13.5, L20: cos 0.868, ent 2.29, maxw max 0.999, mT4 0.221/0.857, tail1 0.851, topT 0.46, acT 19.3; L21 cos 0.756,
L22 0.566, L23 0.354/−0.069, out norm 1.49 (norm ratio 0.52). `halo_mean`: L19 cos 0.941, mT4 max 0.284, tail1 0.135,
topT 0.00, L20 mT4 max 0.243, tail1 0.100, acT 10.2; L23 cos 0.945, norm ratio 0.93.

Good controls show the **same late-layer tail-4 attraction exists in ctrl_zero without collapse** — it is a
knife-edge competition, not a binary anomaly:
* `known:1008` ch3 (low-energy pause, emits 2 tokens, then recovers): ctrl_zero cos23 0.641/0.059, norm ratio 0.85,
  p_blank 0.550, margin +0.86, fresh-probe 0.989; L19 mT4 max 0.945 (tail1 0.723), L20 mT4 max 0.963 (mean 0.203,
  topT 0.33, acT 20.0, maxw 0.997). With halo: cos23 0.927, L20 mT4 max 0.233, acT 10.5. It does not collapse because
  the emitted tokens after ch3 leave a predictor state from which ch4 decodes normally (5 tokens, p_blank 0.374).
* `test-clean_long:1` ch3: ctrl_zero L20 mT4 max 0.817, topT 0.26, acT 15.2, cos23 0.959, 8 tokens, stable.

### 2.3 Attention head/query structure

* 1455 ch6 ctrl_zero: L19 heads 2 and 7 have mean tail-4 mass 0.45 / 0.44 with 69 % / 62.5 % of their core queries
  picking a tail-4 top-1 key; L20 heads 0 and 7 have mean tail-4 mass 0.686 / 0.710, both with topT = 1.0 (16/16 core
  queries), plus heads 3/4 at 0.33/0.37; per-query tail mass reaches 0.976. Halo reduces every head at L19–20 to
  ≤0.11 mean tail mass and 0 % topT (L20 h0 0.012, h7 0.055).
* 1790 ch4 ctrl_zero: L19 heads 2 and 7 mean tail-4 mass 0.709 / 0.694, both topT = 1.0 (max weight 0.624 / 0.678);
  L20 head 0 0.647 topT 1.0, head 3 0.394 topT 0.81, head 4 0.293 topT 0.81, head 7 0.342 topT 1.0; head 2 has
  entropy 0.572, max weight 0.850 (concentrated on a non-tail key). Halo: L19 0.170 max, L20 ≤0.158, topT 0–0.375.
* Same vulnerable heads also hijack tail-4 in good clip 1008 ch3 (L19 h2 0.601, h7 0.383; L20 h3 0.468, h7 0.627,
  h0 0.216; topT 0.33) — the hijack is a chronic zero-pad/attention-head interaction; collapse-onset chunks are the
  extreme where the hijacked output pushes the predictor into the blank fixed point.
* `bd` (rel-pos) on tail-4 keys is large in absolute terms (~43–130 raw → ~4–11.5 logit units after 1/√128) and
  essentially unchanged by halo (e.g., 1455 L20 bdT 67.6 vs 67.4), whereas `ac` (content) jumps 2–3× under zero pad
  (25.0 vs 10.9; 19.3 vs 10.2). The corrupted tail keys win through the **content** term; rel-pos bias decides how close
  the race was (hence relpos-scale sensitivity, §4).

### 2.4 DQL ranges, output norms, conv edge

* Depthwise-conv DQL `scale` per layer/chunk: ctrl-vs-halo log-ratios per chunk average 0.02–0.08 (max 0.47 on an
  unrelated layer); 1455 ch6 max 0.197 / mean 0.048, i.e. **no DQL-range anomaly at the onset chunk**; the DQL scale
  values at ch4–8 are within the same range as pre-collapse chunks and whole-file run. (Halo shifts DQL slightly only
  because its 4 halo values enter the conv input; the rescue is not a DQL-range effect.)
* Final-layer output norm ratio (streamed/whole, last layer): normal chunks 0.85–1.0; 1455 ch6 0.79, 1790 ch4 0.52;
  frame norms drop to 1.77 / 1.49 (normal 2.0–2.8) — feature-norm shrinkage, not explosion (so layer-norm scale-clamp
  is not the relevant failure mode).
* Conv-input (`where`) norms at last-4 lookahead positions vs core are similar in magnitude (e.g., 1455 ch6 L20
  43.1 vs 44.9; L0 133 vs 135), i.e. zero padding does not blow up norms; it rotates the vector (missing 4 right taps
  out of 9) into an OOD direction that specific late-layer keys/heads align with.

## 3. Causal mechanism summary

```
chunk window [a, a+E), E=Q+A=40, 4 future conv taps per layer -> zeros
        │  (interior frames trained with 9 real taps; tail-4 lookahead frames OOD at every layer)
        ▼
layers 0..18: mild drift; conv edge error propagates 4 frames/layer into the window + lookahead K/V
        ▼
layers 19..20: content score q·k on corrupted tail-4 keys spikes (ac_tail4 19–25 vs ~10)
               → attention locks onto tail-4 keys (topT 41–46 %, max weight up to 0.999, entropy ↓)
        ▼
layers 21..23: core outputs diverge (cos 0.35–0.68; norm ratio 0.52–0.79) in the onset chunk
        ▼
joiner: onset chunk under-emits (1 vs ~7–8 tokens; 2 vs ~8) → predictor state z misaligned
        ▼
greedy TDT fixed point: blank emits no z update; p_blank≈0.999–1.000 on all later frames
        (+ corrupted encoder KV/conv state keeps later frames blank even when z is reset at fz)
        ▼
whole trailing section lost (10/17 chunks for 1455, 6/11 for 1790)
```

Why earlier observations hold:
* **Incremental TDT == batch on streamed frames**: they share the same frames and greedy rule; the failure is in the
  frame sequence / state trajectory, not incremental decoding.
* **Whole single-shot recovers**: whole-file frames have clean interior conv context (no chunk-edge zeros), so the
  onset-chunk lock-on never happens.
* **Collapse begins mid-utterance at chunk boundaries**: the zero-pad corruption exists only at the 4 right-edge positions
  of each chunk window; chunks are independent opportunities for the tail-key lock-on; the extreme case occurs when the
  audio content at a particular boundary aligns with the corrupted key direction.
* **Halo rescues both and all 27**: removes the OOD tail keys at the source, so L19–20 attention never locks on.
* **Lookahead/L/W/DQL/relpos changes trigger or rescue chaotically**: they all perturb the near-tied softmax competition
  on tail keys and/or the encoder state after onset; once blank, any single non-blank emission resets `z` and can escape.
* **Reset tests inconsistent**: resetting `z` helps only if the reset state is not itself blank-dominant at the next
  chunk; resetting KV/conv helps only if the resulting frames yield at least one non-blank emission under the bad `z`.

## 4. Hypothesis test matrix (`cf_results.json`; 2 clips × 56 runs)

Legend: tok = total emitted tokens (baseline 39 for 1455, 32 for 1790; halo 106 / 72); R = rescued (more tokens than
baseline and last chunk non-zero), P = partial/recovered but WER still high, — = not rescued.

| Hypothesis / intervention | 1455 tok (WER) | 1790 tok (WER) | Verdict |
|---|---|---|---|
| ctrl zero-pad U24 | 39 (63.3 %) | 32 (65.6 %) | baseline collapse |
| mean halo all layers A24 | 106 (2.0 %) | 72 (0.0 %) | rescue both |
| recent-4 halo / 50-50 blend | 104 (2.0 %) / 104 | 72 / 72 | all halo variants rescue |
| halo only at onset chunk (c6 / c4) | 84 (22.5 %) P | 76 (0.0 %) R | onset chunk is the gate |
| halo only at first-zero chunk (c7 / c5) | 39 — | 32 — | too late |
| zero→halo switch at c5, c6, c7, c8, c9 (1455); c3–c7 (1790) | c5 104 R; c6 91 (20.4 %) P; c7+ 39 — | c3 73 R; c4 74 R; c5+ 32 — | must act at/before onset |
| halo→zero switch at c5..c9 (1455); c3..c7 (1790) | 107 (2.0 %) all R | 74 (0.0 %) all R | no re-trigger after onset chunk |
| halo layers 0–11 (1455) / 12–23 (1455) | 105 R / 100 (10.2 %) P | 73 R / 75 R | early or late can help |
| halo L00_05 / L00_03 | 106 R / 39 — | 91 (37.5 %, ch4 25 tok) / 97 (37.5 %, 21 tok) | over-emission / clip-specific |
| halo L06_11 / L12_17 / L18_23 / L20_23 | 105 R / 41 — / 39 — / 38 — | 74 R / 52 (34.4 %) P / 76 R / 81 (9.4 %) R | late-only halo fails 1455 |
| halo L16_23 / L08_23 / L00_15 / L04_23 | 100 (10.2 %) P / 107 R / 105 R / 106 R | 76 R / 74 R / 73 R / 72 R | no small common layer set |
| mask tail4 keys all layers (zero-pad conv) | 105 (2.0 %) R | 73 (0.0 %) R | attention read path causal |
| mask tail4 in L00_11 / L12_23 / L18_23 / L00_05 | 105 R / 105 R / 108 (2.0 %) R / 39 — | 75 R / 74 R / 76 R / 81 (9.4 %) R | **late-layer tail-key mask rescues both** |
| mask tail1 all / cutoff core / radius 24 / radius 16 | 105 / 105 / 105 / 106 all R | 74 / 74 / 75 / 74 all R | any attention perturbation rescues |
| relpos scale 0.0 / 0.25 / 0.5 / 0.75 / 1.25 / 1.5 / 2.0 | 96 R / 104 R / 104 R / 38 — / 39 — / 39 — / 41 — | 69 R / 72 R / 32 — / 75 R / 32 — / 32 — / 75 R | non-monotonic, not a fix |
| relpos late12×0.5 / late12×1.5 / early12×0.5 | 104 R / 39 — / 39 — | 87 P / 52 P / 100 P | late-layer rel-pos lever |
| reset predictor at onset / at fz / both | 105 R / 39 — / 41 — | 30 — / 32 — / 30 — | reset state basin-specific |
| reset KV at onset / at fz | 39 — / 96 (12.2 %) R | 75 R / 75 R | encoder state sustains |
| reset conv state at onset / at fz | 49 (55.1 %) P / 96 R | 75 R / 76 R | encoder state sustains |
| full restart at onset / at fz | 98 (4.1 %) R / 104 (8.2 %) R | 73 (3.1 %) R / 75 (0.0 %) R | fresh state breaks trap |
| DQL range analysis (taps + wave-10 static DQL) | no onset anomaly; static DQL leaves 1455-L128 collapsed | same | not causal |
| layer-norm / norm explosion | norms shrink (1.77 / 1.49), not explode | same | clamp not motivated |

## 5. Predictor-state alignment test (whole-file predictor state injected at chunk boundaries)

**Question:** are the streamed zero-pad encoder frames themselves OOD/blank-like, or is the blank run a TDT
predictor-state lock? Test: run the whole-file greedy TDT over the whole-file frames and snapshot its predictor state
`(dec_out, LSTM h/c)` in effect at each chunk boundary `16·c`; then re-run the ordinary zero-pad streamed encoder and
inject that whole-file predictor state at one chosen chunk boundary (encoder conv/KV states untouched, frames untouched).

| clip | run | tokens | chunk tokens |
|---|---|---:|---|
| 1455 | ctrl_zero | 39 | `[8,3,8,4,7,8,1,0,0,0,0,0,0,0,0,0,0]` |
| 1455 | inject whole predictor state @ onset (chunk 6, frame 96) | **107** | `[8,3,8,4,7,8,5,8,7,6,6,8,7,8,5,7,2]` |
| 1455 | inject whole predictor state @ fz (chunk 7, frame 112) | **102** | `[8,3,8,4,7,8,1,7,7,6,6,8,7,8,5,7,2]` |
| 1455 | inject @ onset−1 (chunk 5, frame 80) | 39 | unchanged (no state change at that boundary) |
| 1455 | inject @ fz+1 (chunk 8, frame 128) | **95** | `[8,3,8,4,7,8,1,0,7,6,6,8,7,8,5,7,2]` |
| 1455 | halo_mean (reference) | 106 | `[8,4,9,4,7,7,5,7,7,6,6,8,7,8,5,6,2]` |
| 1790 | ctrl_zero | 32 | `[7,7,8,8,2,0,0,0,0,0,0]` |
| 1790 | inject whole predictor state @ onset (chunk 4, frame 64) | **80** | `[7,7,8,8,7,7,8,8,9,6,5]` |
| 1790 | inject whole predictor state @ fz (chunk 5, frame 80) | **73** | `[7,7,8,8,2,5,8,8,9,6,5]` |
| 1790 | inject @ onset−1 (chunk 3, frame 48) | 32 | unchanged |
| 1790 | inject @ fz+1 (chunk 6, frame 96) | **68** | `[7,7,8,8,2,0,8,8,9,6,5]` |
| 1790 | halo_mean (reference) | 72 | `[7,7,8,7,1,7,8,8,9,6,4]` |

**Result: decisive.** The same zero-pad streamed frames that emit zero tokens from chunk fz onward decode almost the
entire remaining utterance as soon as the predictor state corresponds to the correct language prefix (onset injection:
107/102 tokens for 1455, 80/73 for 1790; injecting one chunk later recovers from the next chunk). Therefore:
1. the frames in collapse chunks are **not** intrinsically blank for the TDT joiner (the earlier "fresh-state tail
   decode = 0 tokens" was a misdiagnosis: the blank predictor state `run_dec(BLANK, 0)` is itself an invalid mid-utterance
   context and reproduces the blank fixed point);
2. the blank run is a **greedy-TDT predictor-state fixed point**: a wrong `z` (entered at the onset chunk where the
   conv-edge attention lock-on caused under-emission) makes `p_blank ≈ 0.999` on all following frames, and because blank
   emits no token, `z` never changes; the stream can only escape if something perturbs either `z` (correct/alternate state)
   or the encoder frames/KV/conv state enough to emit one non-blank token.
3. This also explains why resetting to the blank state at fz (`reset_pred_fz`) fails while injecting the whole-file
   state rescues, and why resets/restarts are clip-asymmetric in Table 4: only states/frames that produce a token escape.

## 6. Fix design, validation and integration contract

### 6.1 Candidates derived from the mechanism

1. **`halo_tailgate_all_mean` (recommended architectural fix).** Replace the 4-frame zero right pad of every layer's
   depthwise conv with 4 copies of the per-channel window mean of the GLU conv input `where_out_k`, on every chunk
   **except the final chunk** of the utterance (final chunk keeps zero pad, matching whole-file end behaviour).
   Mechanism: removes the OOD corrupted tail-4 keys at the source (all 24 layers), preventing the L19–20 attention
   lock-on; tail-gating avoids changing the true utterance-end boundary (trailing token/punctuation drift).
2. **`mask_tail4_L18_23` (attention-read quarantine; no halo, graph unchanged except per-layer mask inputs).** Keep
   zero-pad conv, but add to the attention mask (layers 18–23) `True` on the last 4 current-chunk lookahead keys
   (`j ≥ past_len + E − 4`, only when `E > core`), so late-layer queries cannot read the corrupted tail keys. Mechanism:
   cuts the read path of the hijack heads (L19–20) instead of repairing the keys. No compute change; can be implemented
   with 23 extra bool mask inputs (Cast rewire as in `diag_lib`) or, if per-layer masks are not wanted, masking tail-4
   for all layers with the existing single `attn_mask` (cf `mask_tail4_all` rescues 1455 105 tok / 1790 73 tok, not
   validated on the broad sets).
3. Rejected as primary fixes: layer-restricted halo (clip-dependent rescue, no common small set), relpos scaling
   (non-monotonic), predictor resets (clip/state-basin-dependent; blank-state reset is harmful at fz), KV/conv resets
   (partial, WER 12.2 % on 1455), whole-file fallback (detector+fallback, not a root-cause fix; still a valid safety net).

### 6.2 Validation (light diag graph, `fix_eval.json`; U24 baseline from stored fixed-U24 references)

| config | long-47 collapses (base 2) | long-47 raw WER | WER on 45 base-good clips (base 2.80) | 1455 tok / WER | 1790 tok / WER | Libri90 clean WER/CER (U24 2.63/1.10) | Libri90 other WER/CER (U24 3.13/1.08) | Libri90 exact / word edits / tokens (U24 3466) | TV WER (U24 3.66) | Monsoon6 WER (U24 6.38) |
|---|---:|---:|---:|---|---|---|---|---|---:|---:|
| **halo_tailgate_all_mean** | **0/47** | **2.73 %** | **2.74 %** (CER 0.74 %) | 108 / 4.08 % | 73 / 0.0 % | 2.72 / 1.15 | 3.62 / 1.41 | 42/90 exact, 23 edits, 3454 tok (−12) | **2.44** | 7.45 (+1 word) |
| **mask_tail4_L18_23** | **0/47** | **2.78 %** | **2.85 %** (CER 0.78 %) | 108 / 2.04 % | 76 / 0.0 % | 3.07 / 1.48 | 3.95 / 2.07 | 67/90 exact, 10 edits, 3463 tok (−3) | **2.44** | 6.38 (tie) |
| wave-10 ref `halo_A24` (all chunks; long-27 + Libri90) | 0/27 | 2.43 % (long-27) | 2.52 % (long-25) | 106 / 2.04 % | 72 / 0.0 % | 2.63 / 1.06 | 3.62 / 1.41 | 25/90 exact, 22 edits | n/a | n/a |
| stored U24 (fixed) | 2/27, 2/47 | 6.94 % L27 / 5.41 % L47 | 2.61 % L27 / 2.80 % L47 | 39 / 63.27 % | 32 / 65.62 % | 2.63 / 1.10 | 3.13 / 1.08 | 90/90 exact, 0 edits, 3466 tok | 3.66 | 6.38 |

Per-clip notes:
* `halo_tailgate_all_mean` long-47: 13 baseline-good clips change WER (7 improve, 6 worsen; e.g. `clean_long:245`
  10.0→6.67 %, `clean_long:1705` 0→3.28 %, `other_long:595` 2.22→6.67 %, `other_long:1194` 0→5.71 %); 24 clips change
  token count by a few tokens (gate drifted tokens 3669→3653). No new collapses; 1455 and 1790 rescued.
* `mask_tail4_L18_23` long-47: only 4 baseline-good clips change WER (2 improve: `clean_long:1571` 6.9→0 %,
  `other_long:2390` 3.57→0 %; 2 worsen: `clean_long:1149` 0→6.45 %, `other_long:1194` 0→5.71 %); 15 clips change token
  count by a few tokens (3671 vs 3669). Libri90 has one larger regression (`test-other:1649` 0→44.4 %, 4 edits) which
  drives most of the +0.44/+0.82 pp gap; TV is 2.44 % (improves) and Monsoon6 ties baseline.
* Both configs' `long47` timing runs were affected by host contention (`halo_tailgate` long47 ran at RAM 0.5–0.8 GB:
  enc_s 284.8 s; `mask` long47 ran at 0.9 GB: enc_s 102.6 s). On back-to-back Libri90 runs: halo enc_rtf 0.1427/0.1394,
  mask 0.1335/0.1328; wave-10 measured halo as <1 ms/chunk extra (same E, same session, no algorithmic work), so the
  difference is within host-load noise; mask is literally zero added compute. Neither adds an ORT session or disk model.

### 6.3 Integration contract

**A. Recommended: `conv_halo="mean"` with tail gate (graph + runner, ~30 lines of surgery + feeds).**
1. Graph build (`stateful_encoder._build_patched_model_ex` or a post-build patch step): for every layer `k`
   replace `/layers.k/conv/depthwise_conv/Pad` by
   `Concat([convsub/conv_in_k, halo_k], axis=2)`, `halo_k = Concat([m_k,m_k,m_k,m_k], axis=2)`,
   `m_k = halo_all[k] * ReduceMean(where_out_k, axes=[2], keepdims=1) + halo_rec[k] * ReduceMean(where_out_k[:, :, -4:], axes=[2], keepdims=1)`.
   Halo frames pass through the existing `DynamicQuantizeLinear` (DQL scale may shift by ~2–8 % on average; harmless).
   New graph inputs `halo_all[24]`, `halo_rec[24]` float32. With both all-zero, the graph is bit-exact U24
   (verified: ctrl chunks/transcripts identical to stored U24 on 1455, 1790 and Libri90 refs).
   Use `halo_all = ones(24), halo_rec = 0` for window mean; `rec4` / `blend` are available through the same inputs.
2. Runner (`StatefulParakeetEncoder._run_chunk`): accept `conv_halo` config; choose weights per chunk:
   `if a + core >= T_expected: weights = 0` (final chunk, tail gate) else `halo_all = 1`. For running/incremental mode
   without `T_expected`, determine "final chunk" from the streaming session's `finish()` call (the chunk produced by
   `finish()` uses zero weights; full chunks use halo). Feed `halo_all`, `halo_rec`; the 4 cached left conv frames
   (`conv_state_next_k`) are unchanged.
3. Cache/build integration: in-memory `onnx` surgery (same pattern as `dw_exact`/`linpos_cache`); can be cached as a
   separate graph artifact; no new ORT session, one encoder session, threads unchanged.
4. Safety/fallback: keep `conv_halo="none"` default if strict bit-exact U24 is required; the existing Z_K2 collapse
   detector + whole-file fallback stays as a second line for unknown OOD failures.

**B. Runner-only alternative (if graph edits are frozen): `mask_tail4_L18_23`.**
1. Graph: per-layer mask inputs `attn_mask_l1..23` (rewire `/layers.k/self_attn/Cast_1` & `Cast_2` input from
   `attn_mask` to `attn_mask_lk`; k=0 keeps `attn_mask`). No math/weights change; with identical masks to baseline it is
   bit-exact.
2. Runner (`make_attn_mask` / `_run_chunk`): build the base mask as today; for layers k in 18..23, set columns
   `j ≥ past_len + E − 4` to True when `E > core` (only exists at steady state E=40 and lookahead-bearing partial chunks;
   no-op on final chunks with E ≤ core). Layer 0..17 use the unmodified mask.
3. No compute added (same E=40); costs only 23 small bool arrays per chunk; no halo/DQL change.
4. If per-layer masks are too invasive, single-mask tail-4 quarantine for all layers is a 2-line change to
   `make_attn_mask` (cf rescues both collapse clips) but has not been validated on long-47/Libri90.

**C. Not recommended as primary:** rel-pos scaling, reset guards, layer-subset halo (see Table 4). The Z1/Z_K2
detector + whole-file fallback remains a useful safety net (wave-9/10: 2/2 detection, 0/93 FP, ~0.9–1.2 % extra compute).

## 7. Residual risks & caveats

* **Accuracy cost is real but small and uneven.** `halo_tailgate_all_mean` costs +0.09 pp clean / +0.49 pp other WER on
  Libri90 (23 word edits, −12 tokens) and **+1.07 pp on Monsoon6** (one word, 7.45 vs 6.38; the same edit that static-TV
  DQL calibration produced) while improving TV (2.44 vs 3.66). `mask_tail4_L18_23` costs +0.44/+0.82 pp on Libri90
  (10 edits, one 44 % outlier `test-other:1649`) with slightly better long-47 WER on the collapse clips (1455 2.04 %)
  and TV/Monsoon parity. Neither is bit-exact or WER-neutral on every set; if U24 transcripts must be preserved, keep
  the detector+whole-file fallback or use the mask variant only at finish/tail risk.
* **Validation breadth.** Long-47 is 47 clips (692.8 s) — 0/47 collapses still has a wide upper confidence bound on
  rare-collapse rate (~<6–7 % at 95 %); larger long pools (673 clean + 595 other ≥ 9 s available) and TV/Monsoon/Monsoon6
  beyond the single TV clip should be run before defaulting. Libri90 60+30 word edits are few (10–23), so single-word
  flips move WER by ~0.08–0.10 pp.
* **Halo variant choice.** Our long-47/Libri90/TV validation used tail-gated window-mean halo at A=24 only; wave-10
  validated all-chunks mean/recent-4/blend at A16/20/22/24 on long-27 + Libri90 (0/27 collapses; best clean WER was
  A=22 2.19/3.62 and recommended candidate A=20 2.45/3.62). Tail-gating did not remove all token drift (24 token-diff
  clips; gate tokens 3653 vs 3669 baseline) and slightly changed 1455's final tokens (108 tok, 4.1 % vs 106 tok, 2.0 %
  for all-chunks halo_A24). A20/A22 + tail-gated halo and rec4/blend + tail-gate remain untested on long-47.
* **Mask variant needs per-layer mask inputs** for the exact L18–23 variant; the all-layer single-mask equivalent
  (`mask_tail4_all`) is untested on the broad sets (cf only) and may have larger WER drift.
* **Mechanism caveat.** The chronic L19–20 tail-4 hijack exists in good clips too (e.g. 1008 ch3 has final cos 0.64 and
  topT 0.33 yet recovers). Therefore halo/mask do not remove a binary bug present only on collapsing clips; they remove
  a chronic OOD boundary pathology whose unlucky extreme triggers the TDT blank fixed point. Residual risk: some other
  route into a wrong predictor state (e.g. a genuine word error at a pause, or a future low-lookahead config A=16) can
  still enter the blank fixed point. A decoder-side guard against the greedy blank fixed point (e.g. on a speech-active
  zero-run, test an alternate aligned predictor state / local re-decode) is complementary and orthogonal.
* **DQL / layer-norm clamp** were not tested as separate graph clamps; we measured no DQL-range anomaly at onset and
  feature-norm shrinkage (not explosion), and cite wave-10 static-DQL results showing static DQL leaves 1455-L128
  collapsed. Any DQL-specific fix is unsupported by this evidence.

## 8. Artifacts

* `diag_lib.py` — diagnostic graph + runner (`run_stream`, `run_whole`, `GreedyDiag`, tap statistics).
* `run_phase1.py`, `run_phase1.log`, `diag_main.json` (full per-chunk/per-layer stats for 4 clips × whole/ctrl/halo),
  `cf_results.json`, `cf_summary.md`.
* `analyze_diag.py` / `diag_analysis.txt`, `analyze_diag2.py` / `diag_analysis2.txt`, `make_evidence.py` /
  `evidence_tables.json`, `analyze_cf.py` / `cf_summary.txt`.
* `build_long47.py`, `mels_long47.npz`, `meta_long47.json`, `check_long47_base.py`, `long47_baseline.json`.
* `run_phase2_state.py` / `state_align.json` / `run_phase2_state.log`.
* `run_fix_eval.py` / `fix_eval.json` / `run_fix_eval.log` (long47 + Libri90 + TV/Monsoon6 validation).
* `papers_notes.md` (Task 4 prior-art notes), `REPORT.md` (this file).
* No repo files modified; no large ONNX written to disk; lock released after each run.
