# Wave-9 Synthesis — Deep Architecture, Math, Engine & SOTA Swarm

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-19. Base system: Frost stateful streaming conversion of frozen
Parakeet-TDT-0.6B-v2 int8 (`U24`: Q=16 core, A=24 lookahead = 1.92 s, L=128 left
window, W=128 bounded KV, exact graph opts `linpos_cache + dw_exact + nomask`,
incremental greedy TDT, collapse detector + whole-file fallback, provisional
display M8/U8, derived structural view). Repo head before wave-9 docs:
`4f3f4e4`. All 8 agents worked temp-only; reports/results saved under
`docs/WAVE9_*.md` and `results/wave9_*` (no engine code changed by this wave).

## 0. Agent deliverables

| # | Direction | Report / evidence |
|---|---|---|
| 1 | SOTA & literature survey (61 sources) | `docs/WAVE9_SOTA_REPORT.md`, `results/wave9_sota_refs.json` |
| 2 | Layer-wavefront / lookahead recycling math | `docs/WAVE9_WAVEFRONT_REPORT.md`, `results/wave9_wavefront_*` |
| 3 | Speculative early-commit / agreement gating | `docs/WAVE9_SPEC_REPORT.md`, `results/wave9_spec_*` |
| 4 | Accuracy frontier (streaming vs offline gap) | `docs/WAVE9_ACCURACY_REPORT.md`, `results/wave9_acc_*` |
| 5 | Kernel/runtime round 2 (exact transforms) | `docs/WAVE9_ENGINE_REPORT.md`, `results/wave9_engine_*`, `experiments/wave9_engine_xf_lib.py` |
| 6 | Trained components / hybrid models | `docs/WAVE9_TRAINED_REPORT.md`, `results/wave9_trained_*` |
| 7 | Novel math/algorithm ideas lab | `docs/WAVE9_NOVEL_REPORT.md`, `results/wave9_novel_*` |
| 8 | Ultimate benchmark table vs SOTA | `docs/WAVE9_BENCHMARK_REPORT.md`, `results/wave9_bench_*` |

## 1. Headline numbers (current system)

| Set (clips) | Frost U24 WER clean/other (CER) | Offline same-subset refs |
|---|---|---|
| Libri 60+30 (60/30) | 2.63 / 3.13 (1.10 / 1.08) | sherpa direct 2.45 / 2.80; manual whole 2.54 / 2.31 |
| Libri 180 (120/60) | 2.46 / 3.31 (0.96 / 1.54) | sherpa direct 2.59 / 3.12 |
| TV (43 s, 1 clip) | 3.66 / 1.00 | sherpa direct 0.00; manual whole 1.22 / 1.13; masked R16 2.44 / 0.50 |
| Monsoon6 | 6.38 / 2.43 | sherpa direct 6.38 / 2.23; manual whole 6.38 / 2.43 |

- Speed/latency (pre-wave-9 integration): enc RTF **0.172** (quiet 0.156), e2e
  0.180, chunk 200.6 mean / 284 p95 ms; long-27 enc 0.184. Startup 6.5–8 s; RSS
  2.0→2.36 GB. Token lag p50/p95 2.25/3.05 s; first token ~3.41 s continuous /
  4.06 s burst. Fallback rate ~2.5% long clips (1/40; 2/47 incl. known), detector
  TPR 2/2 FP 0/93+0/6.
- Provisional display M8: first visual text 2.17 s vs 3.56 s committed (−1.39 s),
  visual lag 1.73/2.35 s; +0.139 enc RTF; display WER 5–10%; committed identical.
- Frost vs SOTA: at ~1.9 s lookahead U24 is in the same league as the best
  trained streaming 0.6B (Parakeet-Unified-en-0.6B: OASR avg 6.14 @2.08 s,
  6.29 @1.12 s) and far better than other frozen Parakeet conversions (native
  streaming mode 7.99 @2.08 s, 22.8 @1.12 s, 69.6 @0.56 s; buffered 7.0 @2.5 s),
  with zero training and CPU-only 2 threads. Gaps: latency vs 2026 natives
  (80–1120 ms lookahead), no full LibriSpeech/OASR-8-set evaluation, rare
  long-clip collapses, memory/startup.

## 2. What we learned by direction

### 2.1 Accuracy frontier
- TV gap = mostly word-boundary/tokenisation flips at core chunk boundaries
  (`TV→T V` ×2, `Media Tech→MediaTech` ×2, deleted `to`/`so`); glued CER U24
  0.63% vs whole 1.26%. No gradual long-audio drift remains after L=128.
- No streaming knob gives robust gain: A=28 TV 1.22 but Monsoon 7.45 and
  collapses known:1008; A=32 TV 3.66; L=W=256 TV 6.71; KV slicing/quant not
  cause; per-utterance/DQL calibration variants improve TV to 2.44 but worsen
  fresh Libri 60+30 (+0.09/+0.17 pp); 11 decoder tweaks none improve.
- **Optional stop-time whole-file single-shot refinement** (existing fallback
  path): Libri 60+30 2.803→**2.460%** (clean 2.629→2.542, other 3.130→2.306; CER
  1.095/1.082→0.963/0.754); TV 3.66→**1.22%**; Monsoon6 equal 6.38; Libri 180
  2.728→2.639% (clean slightly worse 2.463→2.506, other 3.308→2.930; CER
  1.138→0.820). Cost whole RTF 0.063–0.076 at stop (~0.9 s for 12 s audio); not
  per-utterance monotone (2/90 worse) → label/provenance. Gates (in-sample):
  dur≥6 s or dur≥8 s/lowest-20% margin keep 2.460% at ~50% utts.

### 2.2 Latency via speculative early commit
- **No strictly lossless early-commit strategy exists.** M8==U8 agreement is a
  weak U24 predictor (25/54 chunks agree, only 7 M8=U8=U24, 72% of agreed chunks
  change at U24; immutable gated commit WER 3.28→7.66%, +4.38 pp). LCP/consensus
  variants worse (+2.2…+11.0 pp). TDT confidence near chance (AUC 0.48–0.55).
- Honest UI tiers: committed exact U24 (append-only/exports/evidence) → optional
  visually distinct "fast / unverified" → dim provisional. Never call speculative
  text committed.
- Dual-phase staggered A8 not recommended (≤0.64 s intrinsic, 3-stream cost).
- Final whole-file pass (see 2.1) is the clean accuracy/latency knob.

### 2.3 Layer-wavefront & lookahead recycling
- U24 evaluates each frame **2.5×** on average (core j<8 3×, j≥8 2×). Reuse-prefix
  runner (freeze first r lookahead outputs/KV from previous call):
  - r=4 (E=36): WER 2.80/3.29 (+0.17/+0.16 pp), 83/90 exact but **3 new
    long-clip collapses** (5/27 vs 2/27) → rejected for strict preservation.
  - r=8 (E=32): WER 3.94/3.29 (+1.31/+0.16), 72/90 exact, new collapses → rejected.
- Layer-wavefront math (B equal blocks, total lookahead A): compute ratio
  `(Q+A/B)/(Q+A)` → B=2 0.70, B=3 0.60, ideal per-layer 0.40; caveat late
  layers need R≥24, so B=2 at A=24 gives late R2=16 (risk); R1=8/R2=24 needs
  A=32 (+0.64 s floor), ratio 0.80. Cheap next test: per-layer attention-mask
  simulation before split sessions.

### 2.4 Novel math ideas (probe-supported)
- **Z1 tail-cancelled collapse alert**: alert at first speech-active zero-token
  chunk, cancel at finish if no later speech chunk; TP 2/2, FP 0/91+0/8, alerts
  1.28 s earlier; trivial runner-only change.
- **Per-utterance running-envelope static DQL**: replace per-chunk ranges with a
  per-utterance running range; cross-file pooled scales clip 29–53% TV nodes
  (worst 49× spread), so per-utterance control could target TV gain without
  Monsoon regression (WER test pending).
- **Selective A20→A24 escalation**: default Q16/A20 (0 new collapses, first
  token −0.30 s, lag −0.26/−0.32 s), retry only uncertain chunks at A24; 90.7%
  (486/536) Libri90 chunks identical pieces, 9.3% differ; work ratio 0.9+r
  (break-even r=10%); needs trigger + TDT state snapshot.
- **Mean-extrapolated conv right halo**: static channel-mean predicts missing right
  pad 26–37% better MSE than zero-pad across layers (naive hidden extrapolation
  falsified); tiny graph edit; test at A=16/20/24.
- **Halo-pyramid layer budgets** (I05): exact conv cone `E0≥Q+96`; feasible
  shrinking `E_l = Q + max(A_min, 24−4l)` cuts mean E 40→25.7 (−36%, floor 8) or
  19.5 (−51%, floor 0) at same A0=24; accuracy risk in deep near-causal layers.
- **Lookahead-token compute diet** (from SOTA survey): skip FFN1/FFN2 for
  lookahead positions ≥Q / freeze hidden state after layer k / lazily carry KV
  → est. −20–40% enc RTF; may also fix masked/mid-A mismatch.
- **Burst-aligned lookahead ramp**: chunk 0 A=16 (E=32 = exactly 2 bursts) then
  A=24 cuts burst first-token 4.10→~2.80 s at zero compute; A=32 (E=48 = 3
  bursts) has same burst wait as A=24 → 8 extra lookahead frames "free" in
  burst-latency terms (test TV/long accuracy).

### 2.5 Kernel/runtime round 2
- Updated profile (optimized graph): FFN DynamicQuantizeMatMul 82.8 ms (26.3%),
  pre_encode 37.3 ms (11.8%), attn_other 20.3, QKV 17.9, pw 28, Transpose_3 9.5,
  rel-pos MatMul 8.05, norms 8.0, QuickGelu 6.8, dw_exact 9.7, KV concat 6.0.
- Exact transforms (SHA-256 identical 74/74 × 3 geometries):
  - `linpos_pt` (cache pre-transposed `[1,8,128,T_rel]`, drop 24× Transpose_3;
    5579→5384 nodes) — recommend (removes 33 MB/chunk copies; time within noise).
  - `pre_nomask` (drop 8 pre_encode mask Muls + builder when length==width;
    −370 nodes; sub-model 549→136 nodes, 50.05→33.10 ms 1.51×) — recommend.
  - `pm_mmi`, `static_b1`, `dqmm_mmitf` bit-exact optional, no resolvable wall gain.
  - rejected: explicit DQL+MMI/MMI-only/fp32 FFN (0.4–0.55×), pre_dw/pre_pm.
- Runtime: threads=2 keep; **IOBinding preallocated outputs bit-identical,
  −9.7%/−8.1%** in clean round; **HIGH_PRIORITY_CLASS 1.15–1.18× in busy window**.
  Arena/mem_pattern ON keep.
- Quiet full-graph E=40 **172.3 ms mean / 169.0 med / 189.0 p95** (fit
  `50.4 + 3.14·E` vs unoptimized `35.9 + 6.91·E`); module Libri-30 enc RTF
  **0.1349** (30/30 identical). Headroom: Q16 13.5% duty, Q12 16.9%, Q8 25.1%;
  Q4 projects ~138 ms vs 320 ms cadence (accuracy untested); provisional
  E=24 = 0.70× committed fits every chunk.
- External EP: onnxruntime-directml (23 MB wheel) and onnxruntime-openvino
  (11.7 MB + 90 MB OpenVINO DLLs) install isolated and run tiny MatMuls (not
  bit-exact); full-graph EP skipped (disk <0.1 GB then; contrib ops fallback).

### 2.6 Trained components / hybrids
- No external streaming model beats U24 committed accuracy: best Kroko streaming
  Zipformer2-EN (71 MB, CC-BY-SA) 5.35/9.06 Libri60+30, 12.80 TV, 10.48
  Monsoon20; parakeet110 whole 3.94/5.27, TV 16.46; NeMo 80ms int8 24.82% on 6
  clips; no official Parakeet-TDT-0.6B-v2/v3 cache-aware streaming configs.
- Best external **dim** provider: Kroko — RTF 0.049–0.105, first text ~1.5 s fed,
  cascade frontier lag p50/p95 0.64/1.52 s, word recall 89.7%, chunk exact 68%;
  separate session keeps U24 RTF 0.16–0.17 (projected total 0.22–0.27 vs 0.348
  for U24+M8). p110 tail-window draft (no download): first dim 1.34 s @1.28 s /
  0.90 s @0.64 s cadence, +0.087–0.103 RTF; visible dim WER 4.2–4.6 TV / 9.9 other.
- Consensus native+p110 only dim (21/22 correct but 6–13% chunk coverage).
- Untested promising: NVIDIA Parakeet-Realtime-EOU-120M-v1 int8 ONNX (137 MB col:
  `CHRV/parakeet_realtime_eou_120m-v1-onnx`; published LS 3.61/7.79 @160 ms;
  needs custom ORT cache loop).
- Training adapters inside U24 infeasible locally (no GPU, low RAM/disk);
  external models only run beside U24. Novelty: exact-parity state-cached
  streaming of frozen Parakeet-TDT-0.6B-v2; two-stream display contract with an
  independent trained streamer/offline tail drafter.

## 3. Prioritized roadmap

### P0 — cheap, validated, low-risk (ready to integrate)
1. Integrate **`linpos_pt` + `pre_nomask`** exact graph transforms into
   `stateful_encoder.py` (guard `length==width`); keep U24 outputs bit-identical.
2. Live server: set **HIGH_PRIORITY_CLASS**; keep threads=2; optional
   **IOBinding** preallocated output buffers (double-buffered shape-keyed).
3. **Z1 tail-cancelled collapse alert** (1.28 s earlier, FP 0) — runner-only.
4. **Final pass toggle** Off / Auto / Always: run whole-file single-shot
   refinement at finish (async for mic, sync option for files), rebuild
   structure/exports, badge provenance; default Auto = fallback-only for live,
   Always/async for files/export/long clips.
5. UI/UX: optional M8/U8/off dim selector; structure view already integrated.

### P1 — high-impact research experiments (must prove parity/robustness)
1. **Lookahead-token compute diet** (skip FFN for lookahead positions / lazy KV):
   biggest compute lever (~−20–40% RTF); test outputs/WER + collapses, and
   whether A=12–16/M-configs become accuracy-competitive.
2. **Selective A20→A24 escalation** with TDT state snapshot + router: target
   p50 lag 2.32→~1.8 s at U24 WER; measure retry rate/accuracy.
3. **Burst-aligned lookahead ramp** (chunk 0 A16 then A24; test A32 too): target
   burst first-token 4.10→~2.80 s; verify WER/collapse on 60+30/180/long.
4. **Conv right-halo mean extrapolation** + **halo-pyramid layer budgets** (and
   cheap per-layer attention-mask sim for 2-block layer-wavefront).
5. **Per-utterance running-envelope static DQL** (target TV without Monsoon
   regression) — needs ORT WER + adaptive policy.
6. **Dim provider decision**: test Parakeet-Realtime-EOU-120M int8; evaluate
   Kroko vs p110 tail vs M8/U8 for accuracy/latency/license/CPU; keep committed
   path Frost U24 regardless.
7. **Q4 feasibility** now that chunks fit cadence (accuracy likely poor; check).

### P2 — credibility / benchmark hardening
- Run **full LibriSpeech test-clean/test-other** and **OASR 8-set** evaluation of
  U24 + fallback/final pass; align normalizer conventions with leaderboards.
- Re-measure production live path (running norm) vs harness on TV; monitor
  collapse rate on long clips; report provisional post-integration timing/WER.

## 4. Caveats
- Subsets are small (TV 1 clip/164 w; Monsoon6 94 w; Libri60+30 1748 w; 180 3372 w).
- Timings on shared 2-core/4-thread box with contention; quiet-window vs busy
  windows differ 15–35%.
- Final whole-file pass improves aggregate WER but is not monotone per utterance.
- Disk was very tight during wave 9 (~0.1–0.5 GB free); downloaded models were
  removed; remaining agents were warned to keep temp files small.
- No engine code was changed by wave-9 agents; recommended P0 items are ready
  for the next integration cycle.
