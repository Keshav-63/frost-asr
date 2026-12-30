# Phase 0 Report — Triage and attribution

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate G0: PASS (completeness). Scientific verdict: NEGATIVE on rescuability**
(see `docs/ATTRIBUTION_REPORT.md` for full tables).

## What ran
- Baseline: `git status` clean except user recordings; 36 unit tests OK.
- Copied `FROST_V2_SPEC.md` + `FROST_V3_INNOVATIONS.md` into `docs/`; read both,
  plus `FROST_COMPLETE.md` (authored previous phase) and falsification record.
- JARGON v0 manifest built (`scripts/build_jargon_v0.py` → `data/jargon/manifest.json`,
  11 clips: clip 1 = testing_video_english with null ref pending human correction;
  clips 2–11 = Monsoon×10 with dataset references, dev/test split by index).
- Ladder A0/A1 on all 11 clips via `experiments/attribution_ladder.py`
  (VM solo, load 0.00) → `results/attribution_ladder.json`.
- Rescuability v1 (whole-token) + v2 (piece-paths) on clip 1 via
  `experiments/rescuability_probe.py`, `experiments/rescuability_paths.py`
  → `results/rescuability.json`, `results/rescuability_paths.json`.

## Headline numbers
- Wrapper cost (A0−A1, Monsoon×10 corpus): **+1.41 pts** (13.15% vs 11.74%).
- Entities `ity / U eyes / fifty word / GVI` already present at A1 (offline greedy).
- Rescuability geo-mean path probs: LED 0.0003, UIs 0.0036, 50-watt n/a (no digit
  tokens), MediaTek ~0.0004, Loomio 0.070, Pentonic already correct pieces.

## Verdict
Attribution complete: **model error >> wrapper error**; decoder-side rescue is
mostly blocked by near-zero acoustic probability (except Loomio marginal,
Pentonic casing). H1 as spec'd is at high risk on this clip — P1 parity path
still required (enables P2 decoder experiments + P4 model bench), but
expectations for hotword gains are lowered; P4 model bench priority rises.

## Next step
P1 — English logit path: manifest-driven adapter, greedy parity vs sherpa
(gate G1 ≥99.5% token match on Monsoon×20).
