# Wave-11 — Attention Statistics & Layer/Head-Specific Streaming Windows (Parakeet-TDT-0.6B-v2, frozen U24)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19 · **Temp-only; no repo edits.** Workspace: `%LOCALAPPDATA%\Temp\opencode\wave11_attn\`
**Protocol:** heavy ORT under shared `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir acquire / rmdir release, 5 s poll, 20 s heartbeat, stale >15 min break), `threads=2`, in-memory graph build, one encoder session at a time, Q=16, L=128, W=128, whole-utterance pop-norm mel, incremental greedy TDT, `frost.wer` normaliser. Base graph = repo `stateful_encoder._build_patched_model_ex(graph_opts=("linpos_cache","dw_exact"))` (masked base) + runtime-selectable mean-halo weights + **per-head mask inputs** `attn_mask` / `attn_mask_l1..23` of shape `[B,8,T_new,T_total]` + optional probability taps `probs_k = /layers.k/self_attn/Where_1_output_0`.

---

## 0. TL;DR (most surprising / numerically useful findings)

1. **U24 attention is diffuse and global, not local.** Across 192 layer×head pairs (steady-state chunks, core queries, 36 chunks / 576 queries): mean entropy **3.75 nats** (effective keys exp(H) ≈ 62 of 168), **30.8%** of mass on future keys (range 2.4–92.4%), **65.5%** on past keys, 3.7% on self, **16.4%** beyond +8 frames, **9.9%** beyond +16, **21.8%** beyond −64 frames. Only **4/192 heads** are sharply local (R98 ≤ 6: L16H7, L19H1, L19H5, L21H3); **162/192 heads need a lookahead radius R98 ≥ 25 frames** to retain 98% of their mass. Value-norm-weighting gives nearly identical shares (31.1% future, corr 0.998), so diffuse mass is real output contribution, not low-norm noise.
2. **No "attention sink" in the frozen speech encoder.** In steady state the oldest key of the 128-frame cache gets **0.35%** of mass on average (max 2.2%, L18H7); the first frame of the current chunk 1.52%; self 3.7%. Even in warm-up chunks where absolute position 0 is in the window it gets 2.7% (8.4% on the very first chunk). The LLM attention-sink / StreamingLLM "keep the first tokens" mechanism does **not** apply to Parakeet-TDT-v2's FastConformer encoder.
3. **Layer trend is opposite to the wave-8 per-layer lookahead schedule.** Future mass *increases* with depth (layer correlation **+0.57**; mean 24% in L0–L8 → 35–44% in L9–L20) while entropy *falls* (correlation **−0.86**; 4.2–4.7 nats in layers 0–4 → 2.4–3.1 in layers 19–23). Every one of the 24 layers contains at least one head with R98 ≥ 25 (layer max 31–38), so neither "early layers need little future (R8)" nor a per-layer shrinking window (wavefront) has support in U24 attention statistics: **layer-wavefront E ratio = 1.000** for all non-destructive schedules.
4. **Head-specific schedules derived from statistics: lookahead caps are safe only when mild; left-context caps are essentially free.** On the 20+10 Libri subset + all long-27 (vs ctrl U24 = 2.61/4.33% WER, 30/30 exact):
   * `hs_L_tol05` (per-head **left** radius L covering 95% of mass; R full; **21.3% of attention keys masked**, retained 95.2% mass): Libri clean 2.61 / other **3.85** (28/30 exact, **1 word edit — an improvement** on other:582), long-27 2/27 collapses (same clips as U24), 24/27 exact, **0 word edits on the 25 non-collapse clips** (2 punctuation-only token diffs; 1790 still collapsed but 65.6→53.1% WER). Full-90 validation pending/see §4.
   * `hs_R_pastlocal` (mask only the 30 non-diffuse heads to their own R98; 98.6% keys kept, 99.7% mass): Libri 2.61/4.33 (26/30 exact, 1 word edit, 3 punctuation diffs), long-27 **1/27 collapses (0 new; rescued 1790 to 0.0%, 1455 remains)**, 5 word edits across the 26 non-collapse clips. Accuracy-neutral in practice, but saves almost nothing (1.4% keys, ideal sparse 0.06 ms/chunk).
   * Aggressive lookahead caps (`hs_R_tol05` = per-head R with 5% future-tail allowance, `hs_R_tol10`, `hs_RL_tol05`; keyfrac 94/90/73%): Libri other degrades +0.5–1.0 pp on the subset (5.29 vs 4.33; hs_RL_tol05 4.81) while **all give 0/27 long collapses (both U24 collapses rescued)** — the same "attention perturbation stabilises greedy TDT on long clips" effect seen in wave10 with radius masks. No accuracy-preserving lookahead cut was found.
5. **A16/A20 rescue is partial at best.** At A=16, `A16_u_R8` (uniform radius 8) and `A16_hs_R_tol05` cut long-27 collapses from 8/27 (stored zero-pad A16, 7 new) to **1/27 (new: clean_long:130)** and **3/27** respectively, and rescue 1455 & 1790; but Libri-other WER is 5.29% (+0.96 pp on the subset) vs 4.33. At A=20, `A20_hs_R_tol10` keeps clean 2.61 and 0/27 collapses (rescues both) but other 5.29 (+0.96). So head masks mitigate A16/A20 collapse instability but do not restore U24 accuracy. Halo + head masks (`halo_A24_hs_RL_tol05`) do **not** fix halo's other-set degradation (subset other 5.77 vs halo 5.29, ctrl 4.33; long raw 2.26% 0/27 collapses).
6. **Compute reality: dense ORT gets 0 ms from masks; even ideal sparsity is tiny.** From the per-node profile (steady chunk, E=40/T=168, node time 133.6 ms): QKᵀ `MatMul_1` 2.11 ms + AV `MatMul_2` 2.50 ms = **4.61 ms (3.5%)**; rel-pos `MatMul` 4.19 ms (3.1%) and QKV+out linears 11.11 ms (8.3%) are unaffected by key masks. `hs_L_tol05` (78.7% keys) has an ideal sparse-attention saving of **0.98 ms/chunk ≈ 0.6% of a 160 ms chunk**; `hs_RL_tol05` 1.26 ms. Measured chunk p50s are indistinguishable within host noise (187–222 ms across all configs). The real lever remains E (frame count), which these statistics argue against shrinking.
7. **Validation is exact:** three independent parity checks against wave10_halo stored per-utt transcripts — `ctrl_U24` 30/30 + 27/27 identical, `u_R16` vs wave10 `m_u16` 30/30 + 27/27 identical, `halo_A24` vs wave10 `halo_A24` 30/30 + 27/27 identical (all `hyp` strings and token counts). Full-90 runs did not complete inside this session's lock windows (see caveats); screen results use 20+10 Libri utts + all 27 long clips.

---

## 1. Method

### 1.1 Graph and masks
* Base: `AttnGraph` (`attn_lib.py`) = `stateful_encoder._build_patched_model_ex(lookahead_q=16, graph_opts=("linpos_cache","dw_exact"))` (101 inputs / 74 outputs) + mean-halo pad replacement (same edit as `wave10_halo/halo_lib.py`; weights 0 ⇒ exact zero pad) + per-layer mask inputs widened to **`[B,8,T_new,T_total]`** (`attn_mask` for layer 0, `attn_mask_l1..23` for the rest; the existing `Cast_1/Cast_2 → Where → Softmax → Where_1` chain broadcasts over 8 heads without any other change) + optional 24 probability taps (`Where_1_output_0`, post-mask probs).
* Per-head rule: keep key iff `-L <= d <= R` with `d = key_global_pos - query_global_pos` (chunk key `k` at `d=k-i`; cache key `j` at `d=j-past_len-i`). `R=None`/`L=None` = unlimited. A uniform radius R is the special case of all heads sharing R (verified identical to wave10 masks).
* Streaming runner (`attn_lib.run_stream`) is a line-for-line match of `wave10_halo.run_stream` (same chunk geometry: first chunk `E=Q+A`, steady `past_len=W=128`, `E=40`, `T_total=168`, cache slice `present[core : core+W]`; d offsets handled identically).
* Smoke validation: `ctrl_U24` reproduces stored U24 exactly on every compared utt; parity checks in §4.1 prove the per-head mask plumbing is exact (all-False and uniform masks equal wave10 bit-for-bit at transcript level).

### 1.2 Attention statistics extraction (Task 1)
* Utterances (9 loaded, 36 **steady** chunks / 576 core queries): TV clip `testing_video_english_16k.wav` (43.4 s, **24 steady chunks**), Libri `test-other:1455` (22.8 s, 8), Libri `test-clean:1677` (18.0 s, 4); the other 6 utts (short Libri clips + 2 Monsoon clips) contributed only warm-up/early chunks (0 steady). Tap-graph transcripts equal U24 on all checked Libri utts.
* For each chunk we record post-softmax attention probabilities `P[l,h,i,j]` (all 168 keys) and `present_value` norms. Distances `d=j-(128+i)` bins span −170…+45. Accumulated per (layer, head), separately for **core queries** i=0..15 and lookahead queries i=16..39, and chunk classes steady / warm / first / tail. Value-norm-weighted histogram = Σ p·‖v_j‖.
* Derived metrics: entropy H = −Σ p log p; exp(H); number of keys for 90% mass (n90); **future mass** Σ_{d≥1}; bands d>8, d>16, d≥21, d≥25; **k90_fut** = smallest k with Σ_{d=1..k} ≥ 0.90·future; **R_q** = smallest R≥0 with Σ_{d>R} ≤ (1−q)·total; **L_q** = smallest L≥0 with Σ_{d<−L} ≤ (1−q)·total; mass on oldest key (j=0), first chunk frame (k=0), self (d=0).
* **Caveat:** steady state is dominated by 1 TV clip (24/36 chunks) + 2 long Libri utts; warm/first classes cover all 9 utts but have incomplete caches by construction. See §7.

---

## 2. Task 1 — Attention locality / entropy statistics (steady U24, core queries)

### 2.1 Headline
* **Entropy** mean **3.75 nats** (min 1.05 at L19H5, max 5.09 at L0H4); **exp(H)** mean **62.1** of 168 keys; mean n90 = **65.6** keys.
* **Future mass** mean **30.8%** (min 2.4% L22H0, max 92.4% L9H6); far-future d>8 **16.4%**, d>16 **9.9%**, d≥21 **7.3%** (max 27.0%, L11H0), d≥25 **4.9%**, d≥29 **2.8%**.
* **Past mass** mean **65.5%**; far past d<−64 **21.8%**; self d=0 **3.7%**.
* **Lookahead depth:** k90_fut mean **26.8**, median **29** (of 39 possible future frames). Only **6/192 heads** concentrate 90% of their future mass within 8 frames (L17H0 k=3, L19H1 4, L19H3 6, L19H5 2, L21H3 3, L23H6 2); 16 heads within 16 frames; **160/192 heads need ≥ 24 lookahead frames** for 90% of their future mass.
* **Radii:** R95 mean 21.6 (max 35), R98 mean 28.2 (min 2 L19H5, max 38), R99 mean 31.7 (max 38); **162 heads have R98 ≥ 25**, only 4 have R98 ≤ 6. L98 mean 115.2 (max 137); **17 heads have L98 ≤ 64** (L5H4 21, L7H5 21, L11H1 64, L11H6 56, L12H5 48, L15H2 62, L16H7 63, L17H0 55, L17H3 11, L17H4 19, L18H5 30, L19H3 49, L19H5 2, L19H6 42, L20H6 45, L21H3 42, L21H5 55), 34 heads L98 ≤ 96.
* **Value-norm weighted:** future share 31.1% vs 30.8% raw (corr 0.998); far-past share similar ⇒ probability mass is representative of value contribution.
* **Layer trend:** corr(layer, mean future%) = **+0.57**; corr(layer, mean entropy) = **−0.86**. Layer mean future%: L0–L8 21–29%, L9–L20 26–44% (L20 43.5%, L11 40.5%, L19 40.1%, L15 39.8%), L21–L23 27–31%. Layer mean entropy: L0–L8 4.04–4.69 nats; L9–L18 3.2–3.8; L19 2.37 (min), L20 3.04, L21 3.11, L22 3.47, L23 3.22.

### 2.2 Head taxonomy (192 = 24×8 heads)
| Type | Rule | Count | Heads (examples / all) |
|---|---|---:|---|
| Future-heavy | future mass ≥ 45% | 36 | L4H6 L5H4 L7H5 L8H4 L9H0 L9H2 **L9H6 (92.4%)** L10H6 L11H0 **L11H1 (86.7%)** L11H3 L12H3 L12H5 L12H6 L13H0 L13H7 L14H3 L14H5 L14H6 **L15H3 (86.8%)** L15H6 L15H7 L16H5 L16H6 L17H1 **L17H4 (83.7%)** L19H2 L19H3 L19H6 L20H2 L20H5 L20H6 L20H7 L22H5 L22H6 L23H0 |
| Local | R98 ≤ 6 (future mass in brackets) | 4 | **L19H5** (R98=2, k90_fut=2, L98=2, future 35.1%, self 22.9%, H=1.05) · **L21H3** (R98=4, future 44.4%, self 22.3%) · **L19H1** (R98=5, future 27.1%) · **L16H7** (R98=5, future 4.9%) |
| Past-heavy | future mass ≤ 8% | 11 | L6H6 L9H5 L10H0 L11H6 L13H4 L13H5 L14H4 L15H2 L16H7 L17H3 L22H0 (future 2.4–6.5%) |
| Diffuse | R98 ≥ 25 (remaining) | 131 | most of L0–L8, L10–L23 |
| Mid | rest | 10 | L10H1 L12H1 L14H7 L17H0 L18H5 L19H0 L21H4 L21H5 L21H6 L23H1 L23H6 (11 incl. overlap with past-heavy/local rules) |

Top future-heavy heads: L09H6 92.4% future (H 2.60, k90_fut 21, R98 31, L98 71), L15H3 86.8%, L11H1 86.7%, L17H4 83.7%, L13H0 83.2%, L10H6 80.7%, L17H1 76.8%, L14H3 76.8%, L12H6 75.8%, L11H3 75.4%, L12H5 71.5%, L20H6 71.5%, L08H4 71.1%, L19H3 70.4% (these are the heads that any A reduction hits first). Note L19H3 is future-heavy *and* short-range (R98=13, k90_fut=6, future 70.4%), i.e. "next-few-frames" lookahead.

### 2.3 Layer aggregates
| layer | entropy | expH | fut% | fut>8% | fut>16% | R95 mean/max | R98 mean/max | R99 mean/max | L98 mean/max | far-past<-64% | loc[-32,+16]% | oldest-key% | k90_fut |
|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| 0 | 4.22 | 81.2 | 24.2 | 16.36 | 10.25 | 23.8/26 | 29.4/31 | 32.5/34 | 131.2/135 | 32.97 | 39.9 | 0.56 | 28.5 |
| 1 | 4.69 | 112.8 | 20.9 | 15.19 | 9.8 | 23.8/25 | 29.6/30 | 32.8/33 | 132.4/136 | 37.38 | 33.9 | 0.5 | 29.5 |
| 2 | 4.53 | 97.9 | 24.7 | 16.58 | 10.0 | 23.8/24 | 29.6/30 | 32.9/33 | 130.8/133 | 30.04 | 42.1 | 0.4 | 28.5 |
| 3 | 4.47 | 93.4 | 22.9 | 15.87 | 9.88 | 24.1/25 | 30.1/31 | 32.9/34 | 130.9/135 | 33.83 | 40.0 | 0.38 | 29.4 |
| 4 | 4.47 | 92.3 | 27.3 | 17.55 | 10.38 | 24.0/25 | 29.9/30 | 32.9/33 | 123.6/132 | 27.78 | 45.3 | 0.31 | 28.4 |
| 5 | 4.26 | 77.5 | 28.9 | 17.4 | 10.06 | 22.9/27 | 28.8/32 | 31.8/34 | 116.8/133 | 26.91 | 47.1 | 0.33 | 27.0 |
| 6 | 4.3 | 81.1 | 22.3 | 15.92 | 9.82 | 21.6/27 | 28.0/31 | 31.5/34 | 123.1/133 | 30.16 | 42.8 | 0.37 | 28.9 |
| 7 | 4.42 | 91.8 | 25.1 | 16.09 | 9.49 | 23.4/26 | 29.2/31 | 32.1/34 | 118.5/136 | 32.24 | 41.4 | 0.52 | 28.4 |
| 8 | 4.04 | 69.5 | 26.9 | 17.72 | 10.75 | 24.2/27 | 29.6/32 | 32.5/34 | 127.2/136 | 29.01 | 44.1 | 0.45 | 28.9 |
| 9 | 3.66 | 62.6 | 35.4 | 20.41 | 11.82 | 21.6/29 | 28.5/33 | 31.9/35 | 112.6/135 | 20.13 | 55.7 | 0.29 | 27.1 |
| 10 | 3.69 | 55.4 | 30.0 | 17.21 | 9.48 | 21.0/27 | 27.8/32 | 31.5/35 | 111.2/134 | 18.23 | 60.0 | 0.27 | 27.6 |
| 11 | 3.67 | 53.9 | 40.5 | 22.75 | 12.81 | 20.8/32 | 27.5/35 | 31.5/37 | 104.8/134 | 15.36 | 61.6 | 0.21 | 26.5 |
| 12 | 3.68 | 51.4 | 36.0 | 19.9 | 10.84 | 21.9/31 | 28.9/35 | 32.2/37 | 107.0/134 | 14.35 | 64.3 | 0.2 | 27.0 |
| 13 | 3.3 | 36.8 | 36.4 | 21.96 | 12.1 | 21.8/31 | 28.9/34 | 32.4/37 | 112.0/133 | 14.63 | 61.4 | 0.27 | 27.8 |
| 14 | 3.21 | 32.6 | 34.5 | 19.92 | 11.11 | 21.2/31 | 28.4/35 | 32.0/37 | 123.0/135 | 18.81 | 56.7 | 0.35 | 27.0 |
| 15 | 3.53 | 44.4 | 39.8 | 19.56 | 10.43 | 22.2/29 | 28.5/33 | 32.0/36 | 107.5/135 | 13.9 | 65.0 | 0.21 | 26.1 |
| 16 | 3.58 | 46.9 | 26.0 | 15.31 | 9.38 | 21.4/29 | 27.8/35 | 31.4/37 | 119.8/135 | 21.18 | 56.5 | 0.35 | 28.9 |
| 17 | 3.41 | 60.7 | 36.1 | 13.74 | 8.14 | 18.2/27 | 24.8/32 | 29.2/34 | 80.4/135 | 16.5 | 66.3 | 0.31 | 22.8 |
| 18 | 3.76 | 68.7 | 29.0 | 13.38 | 9.34 | 23.2/30 | 30.2/34 | 33.2/37 | 120.2/137 | 24.85 | 53.9 | 0.85 | 27.9 |
| 19 | 2.37 | 22.2 | 40.1 | 8.51 | 5.97 | 13.6/33 | 19.6/36 | 23.8/38 | 78.5/130 | 5.99 | 83.9 | 0.1 | 15.6 |
| 20 | 3.04 | 36.9 | 43.5 | 18.1 | 13.76 | 26.5/35 | 32.8/38 | 35.5/38 | 104.2/137 | 13.33 | 65.4 | 0.37 | 27.2 |
| 21 | 3.11 | 37.4 | 31.0 | 9.61 | 6.3 | 15.2/31 | 23.6/35 | 27.9/37 | 106.8/134 | 14.45 | 71.0 | 0.22 | 22.4 |
| 22 | 3.47 | 42.5 | 31.1 | 15.56 | 9.89 | 21.2/33 | 28.2/36 | 32.2/37 | 124.5/132 | 17.62 | 61.8 | 0.27 | 28.9 |
| 23 | 3.22 | 39.7 | 27.1 | 8.33 | 5.74 | 16.9/26 | 26.0/33 | 31.1/36 | 118.6/132 | 13.77 | 71.8 | 0.22 | 24.0 |

### 2.4 Layer×head tables (24 layers × 8 heads)
**Future (lookahead) attention mass, % of total — steady chunks, core queries**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 27.4 | 21.7 | 27.3 | 28.0 | 18.1 | 20.2 | 29.6 | 21.3 |
| L1 | 17.5 | 19.5 | 24.1 | 12.3 | 24.4 | 19.8 | 25.2 | 24.5 |
| L2 | 21.7 | 22.2 | 23.3 | 28.1 | 25.8 | 25.9 | 21.2 | 29.6 |
| L3 | 17.3 | 26.3 | 23.4 | 14.8 | 25.9 | 20.3 | 26.3 | 29.0 |
| L4 | 26.8 | 23.6 | 23.4 | 24.1 | 21.3 | 28.3 | 46.5 | 24.8 |
| L5 | 43.9 | 24.3 | 17.3 | 31.2 | 54.1 | 18.3 | 17.9 | 24.2 |
| L6 | 20.3 | 18.7 | 22.1 | 21.7 | 44.2 | 24.2 | 5.5 | 21.8 |
| L7 | 21.8 | 18.6 | 24.2 | 24.4 | 18.8 | 61.0 | 17.2 | 14.5 |
| L8 | 22.3 | 21.3 | 20.2 | 18.0 | 71.1 | 19.2 | 27.9 | 15.4 |
| L9 | 46.7 | 17.9 | 46.9 | 28.7 | 23.0 | 5.1 | 92.4 | 22.3 |
| L10 | 5.3 | 15.6 | 25.8 | 21.5 | 24.2 | 29.1 | 80.7 | 38.0 |
| L11 | 69.4 | 86.7 | 29.4 | 75.4 | 28.7 | 12.4 | 6.0 | 15.6 |
| L12 | 24.2 | 9.9 | 20.1 | 53.1 | 13.1 | 71.5 | 75.8 | 20.0 |
| L13 | 83.2 | 32.3 | 33.7 | 35.8 | 6.0 | 6.3 | 30.0 | 63.6 |
| L14 | 32.5 | 19.8 | 18.2 | 76.8 | 5.7 | 52.7 | 60.5 | 9.7 |
| L15 | 27.2 | 14.5 | 6.5 | 86.8 | 29.6 | 29.6 | 57.3 | 66.7 |
| L16 | 28.2 | 21.8 | 21.0 | 17.3 | 15.1 | 50.8 | 49.1 | 4.9 |
| L17 | 35.3 | 76.8 | 29.3 | 5.7 | 83.7 | 17.7 | 20.4 | 19.9 |
| L18 | 22.3 | 30.9 | 16.3 | 28.2 | 38.1 | 43.5 | 15.9 | 36.7 |
| L19 | 25.4 | 27.1 | 49.1 | 70.4 | 35.9 | 35.1 | 52.6 | 25.0 |
| L20 | 19.5 | 28.5 | 50.0 | 38.5 | 34.5 | 50.0 | 71.5 | 55.9 |
| L21 | 36.3 | 25.7 | 34.4 | 44.4 | 25.3 | 31.5 | 8.2 | 42.4 |
| L22 | 2.4 | 26.9 | 28.9 | 39.8 | 21.2 | 51.9 | 58.7 | 18.8 |
| L23 | 45.5 | 20.5 | 37.2 | 41.5 | 11.0 | 14.5 | 30.7 | 16.1 |

**Attention entropy (nats) — steady/core**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 4.18 | 3.08 | 4.14 | 4.22 | 5.09 | 4.61 | 4.25 | 4.19 |
| L1 | 4.92 | 4.45 | 4.78 | 4.88 | 4.68 | 4.95 | 4.30 | 4.52 |
| L2 | 4.66 | 4.81 | 4.14 | 4.44 | 4.48 | 4.32 | 4.86 | 4.52 |
| L3 | 4.91 | 4.68 | 4.20 | 4.65 | 4.55 | 4.28 | 4.08 | 4.44 |
| L4 | 4.41 | 4.72 | 4.73 | 4.09 | 4.68 | 4.45 | 4.15 | 4.57 |
| L5 | 4.66 | 4.08 | 4.28 | 4.34 | 3.39 | 4.36 | 4.43 | 4.52 |
| L6 | 4.19 | 4.38 | 3.74 | 4.74 | 4.36 | 4.56 | 3.73 | 4.71 |
| L7 | 4.72 | 4.72 | 4.75 | 4.45 | 4.36 | 3.38 | 4.75 | 4.19 |
| L8 | 4.68 | 4.14 | 3.81 | 2.76 | 3.97 | 4.58 | 3.89 | 4.47 |
| L9 | 4.21 | 4.91 | 3.68 | 1.90 | 4.24 | 2.97 | 2.60 | 4.72 |
| L10 | 2.69 | 3.84 | 4.44 | 3.79 | 4.09 | 4.53 | 3.32 | 2.86 |
| L11 | 3.96 | 2.57 | 4.21 | 3.48 | 4.23 | 4.57 | 2.91 | 3.39 |
| L12 | 3.95 | 2.94 | 3.52 | 4.18 | 4.03 | 2.97 | 3.40 | 4.48 |
| L13 | 3.06 | 4.35 | 3.30 | 2.07 | 3.60 | 2.79 | 3.90 | 3.35 |
| L14 | 3.51 | 4.07 | 1.96 | 2.94 | 3.16 | 3.37 | 3.24 | 3.43 |
| L15 | 4.50 | 3.88 | 3.00 | 3.03 | 3.80 | 3.45 | 3.48 | 3.11 |
| L16 | 2.75 | 3.78 | 4.10 | 3.59 | 3.90 | 3.52 | 4.17 | 2.82 |
| L17 | 1.70 | 2.66 | 3.70 | 2.00 | 2.74 | 4.93 | 4.82 | 4.73 |
| L18 | 4.80 | 4.71 | 4.04 | 3.85 | 3.16 | 1.73 | 4.46 | 3.34 |
| L19 | 2.58 | 1.75 | 3.12 | 1.96 | 3.50 | 1.05 | 1.41 | 3.64 |
| L20 | 4.04 | 2.33 | 2.91 | 2.84 | 3.70 | 1.73 | 2.62 | 4.12 |
| L21 | 2.71 | 4.34 | 3.24 | 1.60 | 3.46 | 2.15 | 3.95 | 3.46 |
| L22 | 2.49 | 4.03 | 3.14 | 3.35 | 4.30 | 3.43 | 3.31 | 3.72 |
| L23 | 3.51 | 4.12 | 2.92 | 3.56 | 2.68 | 3.92 | 2.52 | 2.58 |

**Effective number of attended keys exp(H) (of 168) — steady/core**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 71 | 24 | 71 | 71 | 162 | 102 | 78 | 70 |
| L1 | 138 | 90 | 119 | 133 | 110 | 141 | 77 | 95 |
| L2 | 107 | 124 | 68 | 89 | 93 | 78 | 130 | 93 |
| L3 | 135 | 108 | 71 | 106 | 99 | 76 | 64 | 88 |
| L4 | 85 | 113 | 115 | 64 | 109 | 88 | 66 | 98 |
| L5 | 108 | 63 | 75 | 81 | 30 | 82 | 86 | 95 |
| L6 | 69 | 82 | 48 | 115 | 81 | 99 | 43 | 112 |
| L7 | 114 | 113 | 119 | 88 | 81 | 30 | 119 | 70 |
| L8 | 110 | 71 | 50 | 19 | 60 | 100 | 52 | 94 |
| L9 | 78 | 136 | 43 | 8 | 76 | 27 | 18 | 114 |
| L10 | 19 | 53 | 88 | 53 | 68 | 98 | 37 | 27 |
| L11 | 60 | 17 | 77 | 42 | 78 | 99 | 22 | 36 |
| L12 | 62 | 23 | 41 | 70 | 62 | 24 | 36 | 93 |
| L13 | 25 | 81 | 31 | 9 | 41 | 20 | 54 | 33 |
| L14 | 39 | 62 | 9 | 23 | 28 | 33 | 29 | 38 |
| L15 | 93 | 54 | 24 | 25 | 51 | 41 | 38 | 30 |
| L16 | 19 | 51 | 69 | 48 | 57 | 37 | 75 | 20 |
| L17 | 8 | 20 | 53 | 8 | 18 | 140 | 125 | 115 |
| L18 | 123 | 118 | 65 | 63 | 42 | 7 | 91 | 41 |
| L19 | 18 | 10 | 31 | 9 | 48 | 3 | 7 | 52 |
| L20 | 71 | 15 | 30 | 24 | 59 | 8 | 17 | 71 |
| L21 | 23 | 84 | 31 | 6 | 42 | 12 | 59 | 43 |
| L22 | 17 | 62 | 31 | 35 | 81 | 35 | 34 | 46 |
| L23 | 44 | 73 | 28 | 50 | 22 | 55 | 19 | 27 |

**R98: minimal lookahead radius keeping 98% of total attention mass**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 30 | 29 | 29 | 31 | 29 | 30 | 29 | 28 |
| L1 | 29 | 30 | 30 | 29 | 30 | 29 | 30 | 30 |
| L2 | 30 | 30 | 30 | 30 | 29 | 30 | 30 | 28 |
| L3 | 31 | 30 | 29 | 30 | 30 | 30 | 31 | 30 |
| L4 | 30 | 30 | 30 | 30 | 30 | 30 | 29 | 30 |
| L5 | 32 | 30 | 30 | 29 | 19 | 29 | 30 | 31 |
| L6 | 29 | 29 | 31 | 30 | 31 | 30 | 14 | 30 |
| L7 | 31 | 30 | 30 | 30 | 29 | 25 | 30 | 29 |
| L8 | 30 | 29 | 30 | 32 | 30 | 30 | 28 | 28 |
| L9 | 33 | 29 | 24 | 31 | 29 | 21 | 31 | 30 |
| L10 | 19 | 24 | 31 | 30 | 30 | 30 | 26 | 32 |
| L11 | 35 | 19 | 30 | 33 | 32 | 28 | 18 | 25 |
| L12 | 30 | 24 | 27 | 35 | 27 | 28 | 29 | 31 |
| L13 | 34 | 33 | 28 | 33 | 22 | 17 | 33 | 31 |
| L14 | 31 | 30 | 30 | 27 | 19 | 35 | 31 | 24 |
| L15 | 32 | 28 | 21 | 26 | 30 | 31 | 33 | 27 |
| L16 | 32 | 35 | 31 | 29 | 29 | 32 | 29 | 5 |
| L17 | 10 | 27 | 32 | 9 | 29 | 31 | 29 | 31 |
| L18 | 30 | 33 | 26 | 34 | 33 | 24 | 28 | 34 |
| L19 | 18 | 5 | 36 | 13 | 27 | 2 | 20 | 36 |
| L20 | 36 | 31 | 29 | 36 | 38 | 28 | 28 | 36 |
| L21 | 28 | 30 | 30 | 4 | 23 | 18 | 21 | 35 |
| L22 | 9 | 31 | 27 | 30 | 30 | 33 | 36 | 30 |
| L23 | 33 | 22 | 27 | 30 | 28 | 33 | 9 | 26 |

**k90_fut: lookahead depth covering 90% of the head's future mass**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 28 | 29 | 27 | 29 | 30 | 30 | 27 | 28 |
| L1 | 30 | 30 | 29 | 31 | 29 | 29 | 29 | 29 |
| L2 | 29 | 29 | 29 | 28 | 28 | 29 | 30 | 26 |
| L3 | 32 | 29 | 28 | 31 | 28 | 30 | 29 | 28 |
| L4 | 28 | 29 | 30 | 29 | 29 | 28 | 25 | 29 |
| L5 | 28 | 29 | 30 | 26 | 14 | 30 | 30 | 29 |
| L6 | 29 | 29 | 30 | 30 | 27 | 29 | 27 | 30 |
| L7 | 31 | 30 | 29 | 29 | 29 | 18 | 31 | 30 |
| L8 | 29 | 29 | 30 | 33 | 24 | 30 | 26 | 30 |
| L9 | 29 | 30 | 20 | 30 | 28 | 30 | 21 | 29 |
| L10 | 31 | 26 | 30 | 30 | 29 | 29 | 17 | 29 |
| L11 | 31 | 10 | 28 | 26 | 30 | 31 | 30 | 26 |
| L12 | 29 | 29 | 27 | 31 | 29 | 20 | 20 | 31 |
| L13 | 27 | 30 | 24 | 31 | 30 | 26 | 31 | 23 |
| L14 | 28 | 30 | 30 | 16 | 28 | 30 | 25 | 29 |
| L15 | 30 | 30 | 29 | 17 | 28 | 30 | 28 | 17 |
| L16 | 30 | 34 | 30 | 30 | 31 | 27 | 24 | 25 |
| L17 | 3 | 15 | 30 | 25 | 17 | 32 | 29 | 31 |
| L18 | 30 | 31 | 28 | 33 | 29 | 14 | 28 | 30 |
| L19 | 14 | 4 | 32 | 6 | 22 | 2 | 9 | 36 |
| L20 | 36 | 28 | 22 | 34 | 36 | 14 | 15 | 33 |
| L21 | 23 | 28 | 27 | 3 | 22 | 13 | 31 | 32 |
| L22 | 34 | 29 | 24 | 25 | 30 | 27 | 32 | 30 |
| L23 | 27 | 21 | 23 | 24 | 32 | 35 | 2 | 28 |

**L98: minimal left radius keeping 98% of total attention mass (cache = 128 keys/query)**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 131 | 135 | 125 | 130 | 134 | 133 | 130 | 132 |
| L1 | 134 | 131 | 132 | 136 | 132 | 132 | 130 | 132 |
| L2 | 131 | 133 | 131 | 131 | 130 | 131 | 131 | 128 |
| L3 | 135 | 131 | 129 | 132 | 130 | 132 | 132 | 126 |
| L4 | 129 | 131 | 131 | 130 | 132 | 129 | 76 | 131 |
| L5 | 129 | 131 | 130 | 127 | 21 | 133 | 131 | 132 |
| L6 | 131 | 132 | 131 | 133 | 125 | 132 | 70 | 131 |
| L7 | 133 | 134 | 130 | 130 | 131 | 21 | 136 | 133 |
| L8 | 132 | 131 | 131 | 136 | 117 | 133 | 108 | 130 |
| L9 | 124 | 135 | 74 | 133 | 131 | 103 | 71 | 130 |
| L10 | 79 | 90 | 134 | 130 | 133 | 131 | 105 | 88 |
| L11 | 124 | 64 | 131 | 105 | 134 | 131 | 56 | 93 |
| L12 | 131 | 84 | 104 | 125 | 115 | 48 | 115 | 134 |
| L13 | 107 | 130 | 82 | 133 | 125 | 69 | 131 | 119 |
| L14 | 118 | 134 | 135 | 109 | 114 | 123 | 130 | 121 |
| L15 | 134 | 126 | 62 | 74 | 116 | 135 | 117 | 96 |
| L16 | 133 | 135 | 132 | 130 | 123 | 117 | 125 | 63 |
| L17 | 55 | 71 | 85 | 11 | 19 | 135 | 132 | 135 |
| L18 | 129 | 133 | 130 | 134 | 136 | 30 | 133 | 137 |
| L19 | 100 | 81 | 108 | 49 | 116 | 2 | 42 | 130 |
| L20 | 130 | 115 | 107 | 100 | 137 | 69 | 45 | 131 |
| L21 | 132 | 134 | 116 | 42 | 121 | 55 | 127 | 127 |
| L22 | 107 | 128 | 128 | 129 | 129 | 123 | 120 | 132 |
| L23 | 128 | 132 | 109 | 129 | 101 | 125 | 110 | 115 |

**Attention mass on far lookahead d>8, % — steady/core**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 16.2 | 15.9 | 15.8 | 21.0 | 13.2 | 16.2 | 18.4 | 14.3 |
| L1 | 14.1 | 15.8 | 17.0 | 10.2 | 16.4 | 14.1 | 16.6 | 17.2 |
| L2 | 15.1 | 15.8 | 15.7 | 17.1 | 16.4 | 19.6 | 15.8 | 17.2 |
| L3 | 13.7 | 17.0 | 15.4 | 11.7 | 16.1 | 16.5 | 17.8 | 18.7 |
| L4 | 17.2 | 15.8 | 16.3 | 16.6 | 15.3 | 17.1 | 26.2 | 15.9 |
| L5 | 33.3 | 17.1 | 13.4 | 15.9 | 14.9 | 13.4 | 15.3 | 16.0 |
| L6 | 13.1 | 13.8 | 17.0 | 16.3 | 30.9 | 16.9 | 2.8 | 16.5 |
| L7 | 17.1 | 13.6 | 17.7 | 17.9 | 13.2 | 24.2 | 12.9 | 12.0 |
| L8 | 16.0 | 14.5 | 15.9 | 16.3 | 32.2 | 14.1 | 19.9 | 12.7 |
| L9 | 42.1 | 12.7 | 20.9 | 23.2 | 15.4 | 3.9 | 28.9 | 16.1 |
| L10 | 3.8 | 9.9 | 18.1 | 16.2 | 18.5 | 20.1 | 27.7 | 23.3 |
| L11 | 57.1 | 12.7 | 18.0 | 49.8 | 21.9 | 10.0 | 3.1 | 9.3 |
| L12 | 13.9 | 5.9 | 11.5 | 44.1 | 9.2 | 29.9 | 29.5 | 15.1 |
| L13 | 47.9 | 22.8 | 15.6 | 28.0 | 4.5 | 3.6 | 22.7 | 30.5 |
| L14 | 21.0 | 14.6 | 15.7 | 21.3 | 3.8 | 42.1 | 34.2 | 6.6 |
| L15 | 20.4 | 10.3 | 4.7 | 28.6 | 19.7 | 17.1 | 36.7 | 19.0 |
| L16 | 16.8 | 17.5 | 14.8 | 10.5 | 9.7 | 31.8 | 19.9 | 1.4 |
| L17 | 2.2 | 15.7 | 22.9 | 2.0 | 23.3 | 13.6 | 15.4 | 14.8 |
| L18 | 15.3 | 21.9 | 10.3 | 17.7 | 10.9 | 5.5 | 12.0 | 13.4 |
| L19 | 3.4 | 1.2 | 29.1 | 3.4 | 8.8 | 0.0 | 5.5 | 16.6 |
| L20 | 16.2 | 9.3 | 9.6 | 22.1 | 24.8 | 6.0 | 15.0 | 41.8 |
| L21 | 9.4 | 11.0 | 14.3 | 0.7 | 7.1 | 4.7 | 3.1 | 26.6 |
| L22 | 2.0 | 12.6 | 9.7 | 13.8 | 12.3 | 20.2 | 43.1 | 10.8 |
| L23 | 18.2 | 5.4 | 8.9 | 9.4 | 7.2 | 9.3 | 2.0 | 6.2 |

**Attention mass on far past d<-64, % — steady/core**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 28.4 | 40.4 | 18.2 | 29.9 | 43.6 | 40.4 | 26.3 | 36.5 |
| L1 | 45.0 | 36.1 | 32.0 | 52.3 | 31.5 | 37.8 | 32.1 | 32.2 |
| L2 | 33.9 | 37.7 | 32.8 | 26.9 | 26.4 | 26.5 | 34.5 | 21.7 |
| L3 | 45.0 | 30.4 | 26.3 | 47.9 | 28.1 | 35.6 | 35.9 | 21.4 |
| L4 | 25.9 | 33.1 | 32.8 | 30.1 | 38.9 | 26.1 | 3.7 | 31.6 |
| L5 | 24.8 | 33.3 | 33.5 | 17.9 | 0.0 | 39.1 | 34.6 | 32.1 |
| L6 | 33.8 | 36.6 | 37.7 | 39.0 | 18.1 | 35.8 | 2.7 | 37.8 |
| L7 | 38.8 | 41.4 | 27.7 | 29.6 | 36.2 | 0.4 | 41.8 | 42.1 |
| L8 | 36.9 | 34.4 | 33.5 | 43.3 | 9.0 | 40.1 | 7.4 | 27.4 |
| L9 | 17.0 | 41.9 | 2.7 | 28.8 | 30.3 | 6.1 | 2.4 | 31.9 |
| L10 | 2.9 | 4.9 | 39.4 | 28.1 | 34.6 | 26.4 | 5.9 | 3.5 |
| L11 | 12.1 | 2.0 | 26.5 | 5.8 | 34.7 | 35.6 | 1.5 | 4.7 |
| L12 | 27.6 | 3.2 | 7.5 | 15.1 | 11.1 | 1.2 | 8.2 | 41.1 |
| L13 | 6.7 | 23.8 | 3.7 | 27.0 | 17.2 | 2.3 | 26.8 | 9.4 |
| L14 | 12.0 | 38.9 | 35.5 | 6.6 | 6.9 | 17.4 | 14.4 | 18.9 |
| L15 | 30.7 | 19.0 | 1.8 | 2.6 | 12.6 | 31.1 | 8.8 | 4.5 |
| L16 | 30.6 | 41.6 | 35.9 | 17.2 | 16.5 | 10.3 | 15.5 | 1.9 |
| L17 | 1.6 | 2.3 | 3.8 | 0.2 | 0.4 | 47.8 | 35.5 | 40.4 |
| L18 | 36.0 | 28.5 | 24.8 | 31.9 | 27.6 | 0.2 | 30.4 | 19.4 |
| L19 | 4.8 | 3.2 | 5.6 | 1.0 | 10.5 | 0.0 | 0.9 | 22.1 |
| L20 | 22.6 | 9.6 | 5.6 | 5.2 | 36.2 | 2.3 | 1.5 | 23.7 |
| L21 | 21.8 | 35.1 | 7.2 | 1.2 | 12.0 | 1.7 | 24.1 | 12.5 |
| L22 | 5.2 | 20.9 | 18.3 | 21.7 | 23.1 | 11.7 | 10.2 | 29.7 |
| L23 | 14.7 | 33.3 | 6.6 | 19.8 | 5.9 | 15.6 | 6.8 | 7.5 |

**Value-norm-weighted future share, %**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 27.4 | 22.6 | 27.3 | 28.3 | 18.0 | 20.0 | 29.6 | 21.3 |
| L1 | 17.4 | 19.4 | 24.1 | 12.3 | 24.4 | 19.7 | 25.3 | 24.5 |
| L2 | 21.7 | 22.0 | 23.4 | 28.3 | 25.8 | 25.7 | 21.1 | 29.5 |
| L3 | 17.2 | 26.0 | 23.5 | 14.8 | 25.9 | 20.3 | 26.2 | 28.9 |
| L4 | 26.9 | 23.5 | 23.3 | 24.1 | 21.3 | 28.2 | 46.5 | 24.7 |
| L5 | 44.0 | 24.2 | 17.5 | 31.3 | 54.0 | 18.5 | 17.9 | 24.1 |
| L6 | 20.4 | 18.8 | 22.1 | 21.8 | 44.2 | 24.3 | 5.6 | 22.0 |
| L7 | 22.1 | 18.6 | 24.5 | 24.5 | 18.8 | 61.1 | 17.5 | 14.8 |
| L8 | 22.4 | 21.3 | 20.1 | 18.4 | 71.4 | 19.5 | 27.9 | 15.6 |
| L9 | 47.3 | 18.5 | 46.7 | 29.0 | 23.1 | 5.1 | 92.7 | 22.5 |
| L10 | 5.0 | 14.9 | 25.4 | 21.3 | 24.2 | 29.3 | 81.3 | 37.1 |
| L11 | 69.2 | 87.4 | 29.9 | 76.1 | 28.8 | 12.2 | 5.4 | 15.2 |
| L12 | 24.3 | 9.2 | 18.7 | 52.8 | 11.8 | 73.2 | 77.9 | 20.2 |
| L13 | 84.8 | 31.9 | 33.1 | 37.0 | 5.4 | 5.0 | 28.5 | 68.4 |
| L14 | 32.8 | 19.0 | 19.6 | 82.4 | 4.6 | 56.4 | 69.3 | 8.8 |
| L15 | 27.0 | 13.3 | 5.9 | 87.3 | 29.3 | 29.9 | 56.8 | 68.3 |
| L16 | 30.3 | 23.0 | 20.9 | 16.5 | 14.3 | 52.1 | 49.6 | 4.6 |
| L17 | 35.4 | 76.8 | 29.8 | 5.7 | 84.0 | 18.6 | 21.0 | 20.4 |
| L18 | 23.2 | 31.6 | 16.9 | 28.5 | 39.0 | 43.4 | 17.7 | 37.6 |
| L19 | 26.0 | 27.9 | 50.5 | 70.2 | 37.0 | 35.3 | 52.6 | 26.9 |
| L20 | 21.9 | 28.7 | 51.1 | 40.2 | 38.4 | 50.5 | 71.6 | 59.1 |
| L21 | 36.0 | 25.6 | 33.8 | 44.4 | 24.7 | 31.6 | 8.0 | 44.1 |
| L22 | 2.3 | 28.6 | 29.4 | 43.9 | 21.3 | 51.8 | 60.9 | 20.3 |
| L23 | 46.0 | 20.6 | 37.3 | 42.1 | 10.4 | 13.5 | 30.2 | 15.5 |

Machine-readable per-head metrics: `attn_layer_head_table.json`; mean distance profiles m[l,h,d] for d∈[−170,+45]: `attn_distance_profiles.npz`; full raw extraction: `stats_attn.npz`, `stats_analysis.json`, `stats_steady_core_m.npz`.

### 2.5 Attention sinks, warm-up, query groups
* **Steady core:** oldest key in the 128-key cache 0.35% mean / 2.19% max (L18H7; next: L20H4 1.49%, L7H6 1.43%, L18H4 1.34%, L0H1 1.33%); first frame of current chunk 1.52%; self 3.67%. Cache-boundary mass is tiny — no sink.
* **Warm core** (partial cache, 336 queries): entropy 3.42, future 37.1%, past 59.3%, self 3.5%, oldest (= absolute position 0 here) 2.67%, far past<−64 8.6%.
* **First chunk core** (64 queries, no cache, T_total=40): entropy 2.71, future 64.2%, past 30.1%, self 5.7%, key 0 (absolute pos 0) 8.36% — mild first-token preference only when there is no cache, still far from LLM-scale sinks (often >30–50%).
* **Lookahead queries** (i=16..39, 864 queries): entropy 3.69, future 20.4%, past 75.6%, self 3.9%, far past 29.6% — they see the 16 core frames behind them plus the cache, and attend more to past than core queries do.
* Tail chunks exist in stats (`stats_attn.npz` keys `tail__*`) but are excluded from headline numbers.

---

## 3. Task 2 — Data-driven schedules and compute/latency estimates

### 3.1 Derivation
Per (layer, head), from the mean distance profile m[l,h,d] (steady/core):
* `R_tol(t)`: smallest R ≥ 0 with Σ_{d>R} m ≤ t (fraction of total mass); `R_futrel(p)`: R covering (1−p) of the head's *future* mass.
* `L_tol(t)`: smallest L with Σ_{d<−L} m ≤ t (left radius; keys within L frames behind each query retained).
* `R_pastlocal`: only heads with R98 ≤ 24 are masked, to their own R98; others full (R=39). `RL_tol05 = R_tol05 + L_tol05`.
* Schedules saved in `schedules.npz` / `.json`; per-head matrices in §3.3.

### 3.2 Candidate schedule table (retained attention mass & allowed-key fraction)
"Allowed-key frac" = average fraction of keys `j` (of T_total=168) allowed per core query under the rule; ideal sparse saving = 4.61 ms × (1 − keyfrac) [QKᵀ+AV only]; layer-wavefront E ratio = mean_l (Q + max_h R[l,h]) / (Q+A).

| schedule | retained mass mean / min | allowed-key frac mean (min–max) | R mean / max (heads R≤4 / R=0) | L mean / max (heads L≤32 / ≤64) | ideal sparse save ms/chunk | layer-wavefront E ratio |
|---|---|---|---|---|---:|---:|
| R_tol002 | 99.87% / 99.80% | 99.7% (83.0–100.0) | 36.3 / 39 (1 / 0) | — | 0.01 | 1.000 |
| R_tol005 | 99.60% / 99.50% | 99.3% (82.4–100.0) | 34.2 / 39 (1 / 0) | — | 0.03 | 1.000 |
| R_tol01 | 99.15% / 99.00% | 98.5% (82.4–100.0) | 31.7 / 38 (1 / 0) | — | 0.07 | 1.000 |
| R_tol02 | 98.20% / 98.01% | 97.2% (82.4–100.0) | 28.2 / 38 (2 / 0) | — | 0.13 | 1.000 |
| R_tol05 | 95.39% / 95.00% | 94.0% (81.2–99.6) | 21.6 / 35 (13 / 2) | — | 0.28 | 1.000 |
| R_tol10 | 90.84% / 90.02% | 89.7% (81.2–98.7) | 14.3 / 31 (29 / 14) | — | 0.47 | 0.945 |
| R_tol20 | 82.63% / 80.00% | 84.2% (81.2–96.1) | 5.0 / 25 (112 / 52) | — | 0.73 | 0.768 |
| R_futrel05 | 98.64% / 95.39% | 98.1% (82.4–100.0) | 30.6 / 38 (2 / 0) | — | 0.09 | 1.000 |
| R_futrel10 | 97.19% / 91.15% | 96.6% (82.4–99.8) | 26.8 / 36 (5 / 0) | — | 0.15 | 1.000 |
| R_futrel25 | 92.89% / 77.55% | 93.0% (81.8–99.2) | 19.8 / 33 (12 / 0) | — | 0.32 | 1.000 |
| R_futrel50 | 85.68% / 58.95% | 88.4% (81.8–97.1) | 12.0 / 27 (29 / 0) | — | 0.54 | 0.853 |
| R_pastlocal | 99.71% / 98.01% | 98.6% (82.4–100.0) | 35.5 / 39 (2 / 0) | — | 0.06 | 1.000 |
| R_nonlocal99 | 99.90% / 99.00% | 99.3% (82.4–100.0) | 37.0 / 39 (1 / 0) | — | 0.03 | 1.000 |
| L_tol002 | 99.84% / 99.80% | 97.1% (22.3–100.0) | — | 134.2 / 142 (1 / 4) | 0.13 | — |
| L_tol005 | 99.56% / 99.50% | 94.9% (21.7–100.0) | — | 129.2 / 142 (3 / 6) | 0.23 | — |
| L_tol01 | 99.09% / 99.00% | 92.1% (21.1–99.8) | — | 123.5 / 140 (4 / 8) | 0.36 | — |
| L_tol02 | 98.11% / 98.00% | 87.7% (20.5–99.2) | — | 115.2 / 137 (6 / 17) | 0.57 | — |
| L_tol05 | 95.20% / 95.00% | 78.7% (20.5–97.1) | — | 99.8 / 131 (17 / 35) | 0.98 | — |
| L_tol10 | 90.31% / 90.00% | 68.7% (19.3–93.2) | — | 82.8 / 124 (32 / 57) | 1.45 | — |
| L_local | 99.83% / 98.00% | 95.0% (20.5–100.0) | — | 156.7 / 168 (6 / 17) | 0.23 | — |
| L_tol20 | 80.93% / 80.00% | 55.0% (19.3–84.2) | — | 60.0 / 109 (62 / 85) | 2.07 | — |
| RL_tol005 | 99.16% / 99.01% | 94.2% (4.2–99.9) | 34.2 / 39 (1 / 0) | 129.2 / 142 (3 / 6) | 0.27 | 1.000 |
| RL_tol01 | 98.24% / 98.01% | 90.6% (3.6–99.7) | 31.7 / 38 (1 / 0) | 123.5 / 140 (4 / 8) | 0.43 | 1.000 |
| RL_tol05 | 90.59% / 90.01% | 72.7% (3.0–96.7) | 21.6 / 35 (13 / 2) | 99.8 / 131 (17 / 35) | 1.26 | 1.000 |
| RL_tol02 | 96.31% / 96.03% | 84.9% (3.0–99.2) | 28.2 / 38 (2 / 0) | 115.2 / 137 (6 / 17) | 0.70 | 1.000 |
| RL_pastlocal | 99.54% / 96.07% | 93.6% (3.0–100.0) | 35.5 / 39 (2 / 0) | 156.7 / 168 (6 / 17) | 0.29 | 1.000 |
| u_R4 | 78.77% / 32.63% | 83.6% (83.6–83.6) | 4.0 / 4 (192 / 0) | — | 0.76 | 0.500 |
| u_R8 | 83.63% / 42.92% | 86.0% (86.0–86.0) | 8.0 / 8 (0 / 0) | — | 0.65 | 0.600 |
| u_R12 | 87.14% / 52.87% | 88.4% (88.4–88.4) | 12.0 / 12 (0 / 0) | — | 0.54 | 0.700 |
| u_R16 | 90.10% / 63.05% | 90.8% (90.8–90.8) | 16.0 / 16 (0 / 0) | — | 0.42 | 0.800 |
| u_R20 | 92.71% / 73.00% | 93.2% (93.2–93.2) | 20.0 / 20 (0 / 0) | — | 0.32 | 0.900 |
| u_R24 | 95.14% / 79.37% | 95.5% (95.5–95.5) | 24.0 / 24 (0 / 0) | — | 0.21 | 1.000 |
| u_L32 | 65.38% / 27.38% | 38.4% (38.4–38.4) | — | 32.0 / 32 (192 / 192) | 2.84 | — |
| u_L64 | 78.19% / 47.74% | 57.4% (57.4–57.4) | — | 64.0 / 64 (0 / 192) | 1.96 | — |
| u_L96 | 88.53% / 71.11% | 76.5% (76.5–76.5) | — | 96.0 / 96 (0 / 0) | 1.08 | — |
| u_R8_L32 | 49.01% / 17.14% | 24.4% (24.4–24.4) | 8.0 / 8 (0 / 0) | 32.0 / 32 (192 / 192) | 3.48 | 0.600 |
| u_R16_L64 | 68.29% / 40.76% | 48.2% (48.2–48.2) | 16.0 / 16 (0 / 0) | 64.0 / 64 (0 / 192) | 2.39 | 0.800 |

Key observations:
* Retaining 99% of mass from the future side needs R_tol01 → R mean 31.7, keyfrac 98.5% (≈ no-op). Even R_tol05 (allow 5% tail) leaves R mean 21.6, keyfrac 94.0%, retaining 95.4%.
* Left masking is much more effective per unit mass: L_tol05 masks 21.3% of keys for 4.8% mass; uniform L64 masks 42.6% of keys for 21.8% mass; per-head L_tol05 strictly dominates uniform L64 (95.2% vs 78.2% retained at similar-ish keyfrac).
* Only destructive lookahead schedules (R_tol10/R_tol20/R_futrel50) reduce the layer-wavefront E ratio below 1 (0.945/0.768/0.853), and they already discard 9–17% of attention mass.

### 3.3 Proposed schedules (per-head matrices)
Recommended "safe" schedule: **left windows L_tol05 per head, lookahead R per head from R_tol05 or R98 only for non-diffuse heads** (masks 21% of keys; total retained mass ≥ 95%; measured in §4 as `hs_L_tol05`, `hs_R_pastlocal`). Per-head R_tol05 and L_tol05:

**Per-head lookahead radius R — R_tol05**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 23 | 24 | 23 | 26 | 23 | 24 | 24 | 23 |
| L1 | 24 | 24 | 24 | 21 | 24 | 23 | 25 | 25 |
| L2 | 24 | 24 | 24 | 24 | 23 | 24 | 24 | 23 |
| L3 | 25 | 25 | 23 | 23 | 24 | 24 | 25 | 24 |
| L4 | 23 | 24 | 25 | 24 | 24 | 24 | 24 | 24 |
| L5 | 27 | 24 | 23 | 23 | 15 | 23 | 24 | 24 |
| L6 | 23 | 23 | 25 | 24 | 27 | 24 | 2 | 25 |
| L7 | 26 | 23 | 25 | 24 | 23 | 20 | 24 | 22 |
| L8 | 24 | 23 | 24 | 27 | 26 | 24 | 23 | 23 |
| L9 | 29 | 23 | 19 | 27 | 23 | 1 | 26 | 25 |
| L10 | 6 | 16 | 25 | 24 | 25 | 25 | 20 | 27 |
| L11 | 32 | 13 | 25 | 28 | 27 | 21 | 3 | 17 |
| L12 | 23 | 12 | 19 | 31 | 19 | 23 | 23 | 25 |
| L13 | 31 | 28 | 21 | 29 | 6 | 6 | 28 | 25 |
| L14 | 25 | 24 | 24 | 20 | 6 | 31 | 27 | 13 |
| L15 | 27 | 21 | 8 | 20 | 25 | 27 | 29 | 21 |
| L16 | 26 | 29 | 25 | 20 | 21 | 27 | 23 | 0 |
| L17 | 2 | 21 | 27 | 1 | 22 | 25 | 23 | 25 |
| L18 | 24 | 28 | 18 | 30 | 27 | 10 | 21 | 28 |
| L19 | 4 | 3 | 32 | 7 | 18 | 2 | 10 | 33 |
| L20 | 33 | 23 | 22 | 32 | 35 | 14 | 19 | 34 |
| L21 | 18 | 23 | 23 | 3 | 13 | 8 | 3 | 31 |
| L22 | 0 | 24 | 18 | 23 | 23 | 27 | 33 | 22 |
| L23 | 26 | 10 | 19 | 22 | 17 | 26 | 2 | 13 |

**Per-head left radius L — RL_tol05**

|  | H0 | H1 | H2 | H3 | H4 | H5 | H6 | H7 |
|---|---|---|---|---|---|---|---|---|
| L0 | 122 | 130 | 112 | 122 | 128 | 128 | 122 | 125 |
| L1 | 127 | 125 | 124 | 131 | 124 | 126 | 123 | 123 |
| L2 | 123 | 127 | 124 | 121 | 122 | 123 | 126 | 117 |
| L3 | 129 | 124 | 121 | 127 | 123 | 125 | 125 | 112 |
| L4 | 121 | 124 | 123 | 123 | 126 | 119 | 58 | 124 |
| L5 | 119 | 124 | 123 | 116 | 14 | 126 | 124 | 125 |
| L6 | 124 | 126 | 125 | 127 | 110 | 125 | 51 | 124 |
| L7 | 126 | 128 | 120 | 122 | 125 | 12 | 131 | 127 |
| L8 | 125 | 125 | 123 | 130 | 90 | 127 | 79 | 121 |
| L9 | 109 | 126 | 43 | 125 | 123 | 73 | 28 | 123 |
| L10 | 39 | 64 | 126 | 119 | 127 | 122 | 73 | 48 |
| L11 | 104 | 27 | 122 | 72 | 129 | 123 | 38 | 62 |
| L12 | 120 | 40 | 79 | 108 | 92 | 23 | 91 | 127 |
| L13 | 76 | 118 | 54 | 125 | 105 | 44 | 119 | 93 |
| L14 | 98 | 126 | 128 | 80 | 80 | 108 | 113 | 107 |
| L15 | 126 | 110 | 38 | 40 | 98 | 127 | 91 | 60 |
| L16 | 124 | 130 | 126 | 115 | 107 | 91 | 110 | 40 |
| L17 | 13 | 28 | 58 | 7 | 6 | 129 | 125 | 129 |
| L18 | 121 | 126 | 121 | 127 | 131 | 12 | 125 | 131 |
| L19 | 59 | 47 | 71 | 2 | 88 | 2 | 7 | 121 |
| L20 | 120 | 88 | 71 | 66 | 131 | 28 | 17 | 122 |
| L21 | 121 | 128 | 83 | 5 | 103 | 20 | 116 | 114 |
| L22 | 68 | 116 | 115 | 118 | 119 | 102 | 97 | 124 |
| L23 | 113 | 124 | 76 | 116 | 72 | 110 | 80 | 83 |

(Note R_tol05 and RL_tol05 have identical R; L shown is L_tol05.) Per-head R for the milder R_pastlocal = R98 where R98 ≤ 24 else full — see `schedules.npz` key `R_pastlocal__R`; R98 matrix is in §2.4.

### 3.4 Compute savings and latency potential
* **Dense ORT (what Frost uses): 0 ms saved by masks.** The masked graph already computes `Where/Cast` on the full `[1,8,E,T_total]` score matrix; masking entries does not reduce MatMul work. Measured p50 chunk times across 13 configs (same graph, host noise ±10%): 186.8–222.1 ms, no config below ctrl's 215.8 ms mean beyond noise; `hs_L_tol05` p50 186.8 vs ctrl 222.1 is host-load drift, not algorithmic (the same drift appears for `u_R16` 214.1).
* **Ideal sparse-attention kernel upper bound:** profile per steady chunk (`graph_opt/profile_one.json`, 14 runs, 133.6 ms node time/run): `MatMul_1` QKᵀ 2.11 ms + `MatMul_2` AV 2.50 ms = **4.61 ms (3.45%)**; rel-pos `MatMul` 4.19 ms (3.1%, depends only on query count, not keys); QKV+out projections 11.11 ms (8.3%, depends on E); FFN `DynamicQuantizeMatMul` 38.45 ms (28.8%); pointwise convs 10.15 ms; Transpose_3 4.66 ms (removed by `linpos_pt`). With per-head masks and a sparse kernel, QKᵀ+AV save at most 0.06 ms (`hs_R_pastlocal`) → 0.28 ms (`hs_R_tol05`) → 0.98 ms (`hs_L_tol05`) → 1.26 ms (`hs_RL_tol05`) per chunk (**0.04–0.8% of a 160 ms chunk**); softmax could add a little more. So masking is not a compute lever in dense ORT and barely one with a custom kernel.
* **KV cache / memory:** per-head left windows enable ragged per-head KV caches: KV size scales with effective L per head. `L_tol05` mean L = 99.8 vs 128 ⇒ ideal KV memory ≈ **−22%** (25.17 MB → ~19.6 MB) and Python KV slice/copy ~6 ms/chunk → ~4.7 ms (≈ −1.3 ms/chunk, 0.8%), only if KV buffers are ragged per head; dense `[1,8,128]` cache still copies all 128 positions. Global W reduction (e.g., W=64) would hit diffuse heads (uniform L64 retains 78% mass) and is not equivalent.
* **Latency:** per-head masks do not change the chunk window E=40, so first-token wait and token lag are unchanged. The only latency levers are E=Q+A (reducing A) or per-layer E schedules; §2 shows all 24 layers contain heads that need R98 ≥ 25 and 160/192 heads spread 90% of future mass over ≥ 24 frames, so a layer-wavefront/window cut would discard large attention mass. This is consistent with the measured A16/A20 accuracy loss and collapses (§4).
* **What would help:** (i) per-head ragged left cache + sparse attention (small ~1–2% wall + 22% KV); (ii) real per-layer/per-head *query* skipping (not just key masks) if attention sparsity is exploited at the token level, requires kernel work; (iii) dynamic lookahead per chunk (wait only when TDT confidence is low) as in Selective Lookahead / ANCAT, orthogonal to head masks.

---

## 4. Task 3 — Head-specific mask experiments

### 4.1 Validation and parity
* Smoke: `ctrl_U24` exact vs stored U24 on first 2 subset utts; then full subset/long: ctrl_U24 30/30 + 27/27 identical to wave10 `ctrl_U24` per-utt transcripts & token counts.
* `u_R16` (uniform lookahead radius 16, implemented through per-head masks with all 8 heads equal): **30/30 + 27/27 identical** to wave10 `m_u16` (2.87/4.81 subset; long raw 2.60%, 0/27 collapses, 9/27 exact).
* `halo_A24` (w_all=1, full mask): **30/30 + 27/27 identical** to wave10 `halo_A24`; long raw 2.43%, 0/27 exact 0/27.
These three checks confirm the per-head mask graph, halo edit and runner reproduce wave10 bit-for-bit at transcript level.

### 4.2 Results table (screen = 20+10 Libri subset + full long-27; full = 90 Libri + long-27 where completed)
| file | config | A | halo | schedule | retained / keyfrac / ideal sparse ms | Libri clean WER (CER) | Libri other WER (CER) | exact / edits | Long-27 collapses (new) | long raw WER | long exact / edits | enc RTF | p50 ms |
|---|---|---:|---:|---|---|---|---|---|---|---|---|---:|---:|
| screen | ctrl_U24 | 24 | 0 | full | | 2.61 (0.93) | 4.33 (1.27) | 30/30 / 0 [subset20+10] | 2/27 (0) | 6.94% | 27/27 / 0 | 0.1935 | 222.1 |
| screen | u_R16 | 24 | 0 | u_R16 r=90.1% kf=90.8% 0.42ms | | 2.87 (1.52) | 4.81 (1.37) | 15/30 / 10 [subset20+10] | 0/27 (0) | 2.60% | 9/27 / 61 | 0.1830 | 214.1 |
| screen | hs_R_pastlocal | 24 | 0 | R_pastlocal r=99.7% kf=98.6% 0.06ms | | 2.61 (0.78) | 4.33 (1.27) | 26/30 / 1 [subset20+10] | 1/27 (0) | 4.86% | 19/27 / 26 | 0.1993 | 220.8 |
| screen | hs_R_tol05 | 24 | 0 | R_tol05 r=95.4% kf=94.0% 0.28ms | | 2.87 (1.42) | 5.29 (1.76) | 17/30 / 10 [subset20+10] | 0/27 (0) | 2.52% | 15/27 / 57 | 0.1795 | 217.7 |
| screen | hs_R_tol10 | 24 | 0 | R_tol10 r=90.8% kf=89.7% 0.47ms | | 3.13 (1.47) | 5.29 (1.76) | 15/30 / 8 [subset20+10] | 0/27 (0) | 2.52% | 12/27 / 57 | 0.1581 | 187.6 |
| screen | hs_RL_tol05 | 24 | 0 | RL_tol05 r=90.6% kf=72.7% 1.26ms | | 2.87 (1.42) | 4.81 (1.57) | 15/30 / 11 [subset20+10] | 0/27 (0) | 2.52% | 15/27 / 57 | 0.1728 | 200.9 |
| screen | hs_L_tol05 | 24 | 0 | L_tol05 r=95.2% kf=78.7% 0.98ms | | 2.61 (0.93) | 3.85 (1.08) | 28/30 / 1 [subset20+10] | 2/27 (0) | 6.60% | 24/27 / 24 | 0.1523 | 186.8 |
| screen | A16_hs_R_tol05 | 16 | 0 | R_tol05 r=95.4% kf=94.0% 0.28ms | | 1.57 (0.54) | 5.29 (1.76) | 18/30 / 7 [subset20+10] | 3/27 (3: known:1533,known:1701,test-other_long:354) | 7.47% | 12/27 / 118 | 0.1331 | 153.4 |
| screen | A16_u_R8 | 16 | 0 | u_R8 r=83.6% kf=86.0% 0.65ms | | 2.09 (1.17) | 5.29 (1.76) | 9/30 / 11 [subset20+10] | 1/27 (1: test-clean_long:130) | 5.12% | 5/27 / 91 | 0.1300 | 152.6 |
| screen | A20_hs_R_tol10 | 20 | 0 | R_tol10 r=90.8% kf=89.7% 0.47ms | | 2.61 (1.42) | 5.29 (1.76) | 16/30 / 6 [subset20+10] | 0/27 (0) | 2.43% | 11/27 / 58 | 0.1417 | 174.2 |
| screen | halo_A24 | 24 | 1 | full | | 2.09 (1.22) | 5.29 (1.96) | 5/30 / 10 [subset20+10] | 0/27 (0) | 2.43% | 0/27 / 63 | 0.1533 | 185.8 |
| screen | halo_A24_hs_RL_tol05 | 24 | 1 | RL_tol05 r=90.6% kf=72.7% 1.26ms | | 2.61 (1.27) | 5.77 (2.15) | 5/30 / 12 [subset20+10] | 0/27 (0) | 2.26% | 3/27 / 57 | 0.1484 | 184.3 |
| screen | halo_A20_hs_R_tol10 | 20 | 1 | R_tol10 r=90.8% kf=89.7% 0.47ms | | 3.13 (1.47) | 5.29 (1.76) | 5/30 / 8 [subset20+10] | 0/27 (0) | 2.43% | 4/27 / 59 | 0.1522 | 174.3 |

### 4.3 Findings by question
**(a) Does masking only local/past-heavy heads' far keys preserve U24 accuracy?** Yes.
* `hs_R_pastlocal` (masks 30 non-diffuse heads to their R98, 162 heads full; 98.6% keys kept): Libri subset WER identical to U24 (2.61/4.33), 26/30 exact, 1 word edit (clean:688 50%→50%), 3 punctuation/token-count-only diffs; long-27 19/27 exact, 1/27 collapsed (0 new: 1790 rescued to 0.0%, 1455 remains collapsed), 5 word edits across the 26 non-collapse clips. Cost is negligible (1.4% keys masked).
* `hs_L_tol05` (per-head left radius L for 95% mass, lookahead full; 21.3% keys masked): Libri clean 2.61 / other **3.85** (28/30 exact, 1 word edit *better*), long-27 24/27 exact, 2/27 collapsed (same two clips as U24; 1790 65.6→53.1%), **0 word edits on the 26 non-collapse clips** (2 punctuation-only diffs). This is the best accuracy/compute trade found: free 21% key sparsity in attention (still 0 ms in dense ORT; ~1 ms ideal sparse; −22% KV in a ragged cache).

**(b) Are more aggressive per-head lookahead budgets better than uniform ones?** Only marginally.
* Compare at ~90% key fraction: `hs_R_tol10` (per-head 10% tail; keyfrac 89.7%, R mean 14.3) gives 3.13/5.29 subset (15/30 exact, 8 edits); uniform `u_R16` (keyfrac 90.8%) gives 2.87/4.81 (15/30 exact, 10 edits); `hs_RL_tol05` (R+L 5% tail; keyfrac 72.7%) gives 2.87/4.81 (15/30, 11 edits) vs uniform `u_R8_L32` not run. All aggressive configs get 0/27 long collapses (both U24 collapses rescued; raw long WER 2.52% vs U24 6.94%) but lose ~+0.5–1.0 pp on Libri-other (subset: 4.81–5.29 vs 4.33). On this subset the head-specific allocation does not beat uniform radius materially (within 1–2 word edits); the main determinant of accuracy loss is how much future mass is cut, not how it is allocated.

**(c) Can better masks rescue A16/A20?** Partially for collapse stability, not for accuracy.
* Stored wave10 controls (full 90): zero-pad A16 = 4.12/3.62, 58/90 exact, 36 edits, long 13.45% with 8/27 collapses (7 new); zero-pad A20 = 2.89/3.95, 72/90 exact, 10 edits, long 4.51% 1/27 (1455).
* `A20_hs_R_tol10` (A=20, per-head R_tol10): subset Libri 2.61/5.29 (16/30 exact, 6 edits), long-27 **0/27 collapses (both rescued), raw 2.43%**, 11/27 exact. Clean WER equals ctrl on subset, other +0.96 pp; collapses eliminated.
* `A16_u_R8` (A=16, uniform radius 8): subset 2.09/5.29 (9/30 exact, 11 edits), long-27 **1/27 collapse (new: test-clean_long:130, 1.0 WER)**, rescues 1455 & 1790, raw 5.12% (vs 13.45% for zero-pad A16 double-length) — huge collapse reduction from masking the farthest 8 lookahead frames.
* `A16_hs_R_tol05`: subset 1.57/5.29 (18/30 exact, 7 edits), long-27 3/27 collapses (new: known:1533, known:1701, test-other_long:354), raw 7.47% — worse than A16_u_R8 on long stability, better on subset clean.
* So masks can make A16/A20 long-run behaviour much less collapse-prone (8→1–3 collapses at A16, 1→0 at A20) but leave Libri-other ~+0.5–1.0 pp worse (subset). A16 clean improvement (2.09/1.57 vs 2.61 ctrl on the 20-utt clean subset) is intriguing but subset-noisy and not matched on other; full-90 confirmation needed before any claim.

**(d) Can masks fix halo's other-set degradation?** No.
* `halo_A24` subset 2.09/5.29 (5/30 exact, 10 edits, token diffs −12/−3), long raw 2.43%, 0/27 collapses — matches wave10 stored halo_A24 (full-90 clean 2.63/other 3.62; +0.49 pp other).
* `halo_A24_hs_RL_tol05`: subset 2.61/5.77 (+0.48 pp other vs halo, worse), 5/30 exact, 12 edits; long raw 2.26%, 0/27 collapses (slightly better long WER).
* `halo_A20_hs_R_tol10`: subset 3.13/5.29, 5/30 exact, 8 edits, long raw 2.43%, 0/27 collapses. No recovery of the other-set gap.

**(e) Timing / RTF (screen, host contended, threads=2):** ctrl U24 enc RTF 0.19 / p50 216 ms; configs at the same E=40 span 0.15–0.20 / 187–222 ms p50 (noise; identical graph work). A=20 configs ~0.14–0.15 / 174–183 ms; A=16 configs ~0.13 / 153–164 ms (E=32 vs 40: −16% frames). Masks do not change these within noise.

---

## Literature context (Task 4)

Web-verified 2026-12-19 (You.com search/extract of ISCA/PMLR/arXiv pages); full annotated list in `refs.json`.

1. **Head redundancy / specialization in speech Transformers.** Audhkhasi et al., Interspeech 2022 [R01] show Conformer self-attention heads become highly correlated during training (diversity-promoting losses give up to 6% rel. WER gain on LibriSpeech) — heads are partly redundant, supporting asymmetric per-head budgets. Yang et al., Interspeech 2020 [R02] categorise self-supervised audio-transformer heads into vertical/frame-local, diagonal/neighbourhood, and global roles, with layer-dependent proportions, and propose head-importance ranking. Voita et al. 2019 [R11] and Michel et al. 2019 [R10] established that a minority of heads carries most of the work while many can be pruned with input/layer-dependent loss. Lin et al., arXiv:2211.09949 [R09] find diagonal (local) attention heads are the significant ones in SSL speech Transformers, but head pruning saves parameters rather than wall-clock.
   *Frost link:* our U24 measurements confirm strong head specialisation but of a different mix: only 4/192 heads are sharply local, 36/192 are future-heavy (up to 92% of mass on lookahead keys), 10–11 past-heavy, and the majority are diffuse (exp(H)≈62 of 168 keys).

2. **Locality of speech attention.** Sun et al., arXiv:2203.15609 [R03] argue neighbouring speech tokens are more connected and impose a cosine locality re-weighting on linear attention to beat vanilla Conformer on LibriSpeech. Our frozen Parakeet-TDT-v2 encoder is *not* dominated by such locality at U24: steady-state mean entropy is 3.75 nats, 16.4% of mass sits beyond +8 frames and 21.8% beyond −64 frames; 68% of heads need an R98 radius of 25–39 frames. Locality is a property of a few heads and of layers 19–23, not of the whole encoder.

3. **Attention sinks.** StreamingLLM (Xiao et al., ICLR 2024) [R04] and Gu et al., arXiv:2410.10781 [R05] show LLM softmax attention dumps surplus probability on the first tokens, so keeping a few initial KVs restores window-attention quality. We tested the speech-encoder analogue directly: in steady state the oldest key in the 128-frame cache receives **0.35% of mass on average** (max 2.2% in L18H7), the first frame of the current chunk 1.5%, and self-attention 3.7%. In warm-up chunks (absolute position 0 still in window) the first key gets 2.7% (8.4% on the very first chunk). **There is no LLM-style attention sink in the frozen Parakeet encoder**; cache-boundary tokens do not act as a dumping ground, so StreamingLLM-style "keep first tokens" cache policies have no basis here.

4. **Adaptive / per-layer lookahead.** ANCAT ("Lookahead When It Matters", Strimel et al., ICML 2023, arXiv:2305.04159) [R06] computes per-edge attention DAGs over stacked encoder layers so a streaming transducer can decide per layer when and how much future context to read, reaching non-causal accuracy at much lower latency (with training). Selective Lookahead (arXiv:2609.37611, 2026) [R12] caps each chunk's future receptive field independent of depth and adds a per-token confidence trigger for dynamic future-chunk wait: 306 ms median emission delay vs 860 ms static at matched 6.5% LS-clean WER (p90 2.8 s; wait budget B=1 → 964 ms p90 at +0.3 pp). Cache-aware FastConformer (Noroozi et al., arXiv:2312.17279 [R07]; FastConformer, Rekesh et al., arXiv:2305.05084 [R08]) constrains lookahead/past contexts and caches activations at training time — the route Frost cannot take without retraining.
   *Frost link:* ANCAT/Selective-Lookahead allocate lookahead *per layer/chunk*, which requires knowing which layers/heads actually use far future. Our layer×head table gives that map for the frozen encoder: future mass rises with depth (layer correlation +0.57; entropy −0.86), concentrating in layers 9–20, and every layer contains at least one head with R98 ≥ 25, so a per-layer E schedule has no "free" early-layer cut in this checkpoint.

5. **Pruning / structure.** Structured Conformer pruning (arXiv:2305.19549) [R13] gets 50% size / 28% cost cuts with retraining+distillation. Whisper head-level studies (arXiv:2509.09987 [R14]) show individual attention heads can be isolated for tasks. Frost has no retraining budget, so the actionable version is inference-time masks / per-head cache sizes, whose dense-ORT wall-clock upside is small (see compute section).


---

## 5. Verdict and next tests

1. **Attention statistics deliver a clear negative on lookahead/wavefront and a positive on left-context/cache.**
   * *Lookahead:* U24 attention is diffuse (H 3.75 nats; 30.8% future spread across ~27 frames) and late-layer future-heavy; 162/192 heads need R98 ≥ 25; no layer can shrink E. Head-specific lookahead caps do not rescue A16/A20 accuracy. The wave-8 "early R8 / late R32" prior is contradicted by per-head statistics (late layers are the future-hungry ones), though radius masks' empirical ability to eliminate long-clip collapses is reproduced (0/27 collapses for hs_R_tol05/10, hs_RL_tol05, A20_hs_R_tol10; 1/27 for A16_u_R8).
   * *Left context:* per-head left windows (`L_tol05`, 17 heads L≤64, 35 heads L≤64) are essentially lossless (Libri 28/30 exact, 1 word edit improving; long 26 non-collapse clips 0 word edits; 2/27 same collapses) while masking 21.3% of attention keys. **Next test:** full-90 + full long validation of `hs_L_tol05` (and `hs_RL_tol05` if any full-90 budget), then prototype a per-head ragged KV cache (head-specific cache lengths L_h from L_tol05; or 2–3 cache-size groups: full 128 for 151 heads, 64 for 18 heads, 32/16 for 6, 2 for L19H5) to convert the 21% key sparsity into −22% KV memory / copy time, and an int8/fp16 KV or sparse attention kernel to capture ~1 ms/chunk. Only worth building as an optional graph flag with exact `attn_mask` fallback (bit-exact U24 when all L=128).
2. **Do not build per-layer wavefront / split-block E schedules on attention grounds** (ratio 1.000 for all non-destructive R schedules; layer max R98 31–38). If attempted for compute, the only measured candidates remain wave10's `m_e8cut_lfull`-like variants, which already failed U24 parity.
3. **Do not port LLM-style attention-sink cache policies:** no sink on first/cache-edge tokens (0.35% mass; 2.7% in warmup); keeping first tokens would not help.
4. **A16/A20:** head masks (especially uniform R8 at A16, R_tol10 at A20) cut long-clip collapses sharply (8→1, 1→0 on long-27) at a small other-set WER cost on the subset; worth a full-90 check only if A16/A20 latency tier is revived (also pair with mean-halo, which rescued collapses with +0.49 other). Not a path to accuracy-preserving low latency.
5. **Understand collapse sensitivity:** tiny attention perturbations (4-head/30-head local masks included for 1790 rescue) flip long-clip greedy-TDT collapses; `known:1455` is robust (stays collapsed under hs_R_pastlocal & hs_L_tol05, rescued by hs_R_tol05/RL_tol05/A16_u_R8) whereas `test-clean_long:1790` is fragile. A collapse-alert/fallback (Z1/Z_K2 + whole-file pass) remains the robust answer; masks are not a reliable rescue.
6. **Literature hooks:** ANCAT [R06] / Selective Lookahead [R12] motivate adaptive lookahead, but for this frozen encoder a per-chunk *confidence-triggered* A24 escalation (already proposed wave-9) is better aligned than per-layer lookahead cuts, because the heads that need lookahead need it at every layer.

---

## 6. Artifacts (all in `%LOCALAPPDATA%\Temp\opencode\wave11_attn\`)
* `REPORT.md` (this file), `refs.json`, `lit_review.md`
* `attn_lib.py` (graph: per-head masks + halo + prob taps; streaming runner; lock helpers), `extract_stats.py`, `analyze_stats.py`, `derive_schedules.py`, `sched_lib.py`, `eval_sched.py`, `master.py`, `report_tables.py`, `report_results.py`, `show_results.py`, `compare_parity.py`, `explore_stats.py`, `build_report.py`
* `stats_attn.npz` (raw accumulators), `stats_meta.json`, `stats_analysis.json`, `stats_steady_core_m.npz` (+ other classes), `attn_layer_head_table.json`, `attn_distance_profiles.npz`, `tables.md`, `tables.json`
* `schedules.npz`, `schedules.json`; `results_screen.json` (13 configs), `results_full.json` (if produced), `results_table.json/md`
* `logs/` (master.log/out, eval.log, eval_screen.out/log, eval_full.out/log, extract.log, analyze.out, derive.out)
* No repo files modified; no ONNX written to disk (graphs built/serialized in memory only).

## 7. Caveats
* **Statistics coverage:** steady state (past_len=128, E=40) comes from 36 chunks of 3 utterances (TV 24, Libri other:1455 8, Libri clean:1677 4); short Libri/Monsoon utts only contribute warm-up chunks. Numbers could shift on more speakers/domains; a larger extraction pass is prepared in `extract_stats.py` (`load_items(3,3,monsoon=2)` picks 3+3 long Libri utts + TV + 2 long Monsoon clips, ~52 steady chunks across 9 utts) but did not run: the first master attempt skipped extraction because `stats_attn.npz` already existed, and subsequent lock windows were consumed by the 13-config evaluation queue. Re-run `python extract_stats.py --n_clean 3 --n_other 3 --monsoon 2` + `analyze_stats.py` + `derive_schedules.py` to harden the layer×head tables (note: this would regenerate schedules with the same names; re-run evals afterwards for strict comparability).
* **Subset noise:** screen WER uses 20 clean + 10 other Libri utts (190 chunks) + all 27 long clips; one word edit moves clean/other WER ~0.1 pp on this subset. Full-90 rows (when present) are the trustworthy WER numbers.
* **Host contention:** shared 8 GB machine with several agents polling the lock; chunk p50/RTF vary ±10–20% between configs (only accuracy/collapse numbers are deterministic). p50 values are not a timing benchmark; dense masks cannot change compute.
* **Lock window:** the full-90 phase failed its own RAM threshold (available RAM dropped below 1.95 GB while other processes used memory) and a second full-90 attempt (reduced RAM threshold, 0.5 s lock polling) never won a simultaneous lock+RAM window before this report was finalized; screen results (13 configs) were unaffected. `results_screen.json` therefore holds all numbers; `results_full.json` is absent unless later filled by `master.py --stages full`.
* **Stats scope:** relative-position terms, attention output norms and per-head value-cosine structure were not analyzed; only query-key probabilities and value-norm weighting. Tail chunks and head pruning not tested.
