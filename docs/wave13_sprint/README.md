# Wave-13 sprint artifacts (2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Durable copies of the reports and summary JSONs produced by the 2026-12-22 Wave-13 execution sprint. Scripts live in `experiments/wave13_sprint/`; raw checkpoints/logs/parts remain machine-local under `%LOCALAPPDATA%\Temp\opencode\wave13_work\`.

| Report | Result | Status |
|---|---|---|
| `e22_gate_official.md/json` | Earnings22 digit gate official OASR **7.184/7.203%** (1106 edits) vs baseline 7.645/7.663%; e2e confirmed (`results/earnings22_aa_digit_*`) | PASS, integrated opt-in `final_pass="digit"` |
| `h17_text_audits.md/json` | Acronym + ticker consensus + boundary decimal join official OASR **7.573/7.590%** (1166 edits), 0 parent worse, 0 Libri fires | PASS, views in `frost/view/itn.py` |
| `h04_selector.md/json` | LOPO best 1164 edits / 7.560% but AUCneg 0.57–0.65 (<0.70), 6-parent overfit | PARTIAL, not integrated |
| `h15_tdt_beam.md/json` | Best beam B=2 −1 edit on Libri90, 0 on whole117; B=4/8 regress with empties; TDT-SAFE no-op | KILL / beam closed |
| `bo_cmvn_screen.md/json` | sil3 misses ≤2.3% (2.936/3.110), test-other regresses +0.30–0.37 pp; bo_lead catastrophic | FAIL, no T1-A |
| `h01_report.md/json` | Frozen onset gate 5 exact / 11 ±1 / 15 any-fire TP of 31, 40 FP; oracle replay 57–64 edits vs 54 for Wave-14 Z1 | H01 KILL; H02 not run |

See `docs/WAVE13_WORK_REPORT.md` for the integrated narrative and `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` for the full project compendium.
