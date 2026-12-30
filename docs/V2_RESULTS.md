# FROST v2 Results — Decision (P7)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Plain statement (spec §9/P7): sub-second committed text at offline accuracy was
NOT reached, and will not be reached without training.** Bounded-lag streaming
(ghost <1 s, commits at pauses / ~3 s on long-form) at near-offline accuracy was
reached on the VAD route. Every number below traces to a file in `results/`.

## Attribution ladder (measured)
| Rung | System | Monsoon×20 WER | Clip1 entities (of 6) |
|---|---|---|---|
| A0 | v1 EN VAD session (parismita-en sherpa greedy) | 12.18% | 1 (DDR substring) |
| A1 | Whole-file offline sherpa greedy | 10.48% | 1 |
| A2 | Own logit path greedy (ORT + Hindi fb/win) | 12.46% | 1 (frontend tax +1.98 pts) |
| A3 | A2 + beam + WS boost5 (B0b chosen) | dev beam 11.11% / test chosen 12.88% (n=5 subsets) | 3 (WS rescues MediaTek-Pentonic, Loomio) |
| A4 | v2 streaming shell (F0/N0) | 11.33% Monsoon · 10.0% long10_en | — |
| A5 | Parakeet-110M (offline / VAD session) | **8.50% / 7.93%** | **4** (LED, UIs, DDR, Pentonic) |

Files: `results/attribution_ladder.json`, `results/en_greedy_parity.json`,
`results/en_frontend_wer.json`, `results/b0b_{devgrid,test}.json`,
`results/engine_v2_*.json`, `results/parakeet110_*.json`,
`results/engine_envad_parakeet_monsoon20.json`, `results/rescuability*.json`.

## Gates
| Gate | Verdict | Evidence |
|---|---|---|
| G0 attribution report | PASS (completeness) | docs/ATTRIBUTION_REPORT.md |
| G1 EN logit parity ≥99.5% token | **FAIL strict (95.6%)**; explained-difference accepted with +1.98 pt frontend tax | results/en_greedy_parity.json, en_frontend_wer.json |
| H1 decoder stack entity gain | **Narrow PASS** via WS boost5 (clip1 entities 1/6→3/6, FA=0 dev+test); LM component FAILED (killed α>0) | results/b0b_devgrid.json |
| H2 streaming tax ≤3% rel | **FAIL** (long10 +144% rel vs offline; Monsoon +8% rel) → VAD fallback shipped as production | results/engine_v2_long10en*.json |
| H3 lag p50≤3s p95≤6s | Borderline (long10 p50 3.2–3.5 s, p95 ≤4.3 s; ghost first-token 0.64 s ✓) | engine_v2 benches |
| H4 Tier-S RTF≤0.5 / RSS≤450MB | RTF PASS (0.035 offline / 0.16 session); RSS session 496 MB **FAIL strict** (fits VM) | Phase-4 measurements |
| H5 flat state 30 min | **NOT RUN** (queued soak) | — |
| H6 zero committed revisions | PASS by construction (emitter assert), no violations observed | tests + benches |
| H7 Hindi port within +3% rel | **FAIL** long-form (v2 shell 25.84% vs offline 9.98%) → Hindi stays VAD/ctxwin | results/engine_v2hi_*.json |

## What shipped as production
- EN live: **EnglishVadSegmentSession + Parakeet-110M** (live default),
  segment-local provisionals, WS-ready logit path exists in v2 shell.
- HI live: VAD-segment (long-form) / ctxwin (short/dense), unchanged.
- Live UX: chat-style in-place provisional line, permanent COMMITs, ITN view.

## What remains (in order)
1. Decoder drop-in into EnglishVadSegmentSession (logit decode per segment:
   beam+WS measured at B0b) — expected: Monsoon session 7.93% → beam/WS gains.
2. Kaldi-exact frontend (kills the +1.98 pt A2 tax; P3 frontend module exists,
   kaldi framing variant pending).
3. 30-min soak (H5) + EN ctxwin grid bench (pause-free commits).
4. P8 innovations: **blocked per spec order** (H2 failed) — SAPF/SCL/SAR/CFC
   experiments only after the H2 fallback path (VAD + decoder stack) is benched
   and the input-gate re-evaluated. None started; nothing claimed.
