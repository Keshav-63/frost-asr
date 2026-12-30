# Wave-13 sprint work report (2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: execution of the evidence-ranked Wave-13 roadmap after the external-report audits (`docs/FROST_ASR_EXTERNAL_RESEARCH_AUDIT.md`). Zero-ORT rescores use the official OASR-component scorer (`experiments/score_earnings22_official.py`: vendored EnglishTextNormalizer + kaldialign `merge_compounds=True`) unless labelled legacy Whisper proxy. Official OASR components on Earnings22-Cleaned-AA-chunked are **not** a verified AA-WER v2.2 submission. `desktop/` and `docs/wave13_research/` remain untracked by design.

## 1. Earnings22 final-pass digit gate — PASS, integrated (opt-in)

Text-rescore on stored checkpoints (341 chunks, 6 parents, 15,396 ref words; baseline `rescue=off` effective OASR **7.645 pooled / 7.663 dw**, legacy 8.061):

| Gate | OASR pooled/dw % | Edits | Passes | Audio refined |
|---|---:|---:|---:|---:|
| Baseline effective (`rescue=off`) | 7.645 / 7.663 | 1177 | 64/341 fallback | 22.1% |
| Always refine | 7.281 / 7.294 | 1121 | 341/341 | 100% |
| **Digit-only (new `final_pass="digit"`)** | **7.184 / 7.203** | **1106** | **161/341 (47.2%)** | **54.6%** |
| Digit OR top-50% token-rate (≥5.172 tok/s) | 7.171 / 7.180 | 1104 | 239/341 (70.1%) | 73.8% |
| LOPO digit+rate (optimized thresholds) | 7.216 / 7.234 | 1111 | 189/341 (55.4%) | 61.2% |

All six parents improve under digit (per-parent edits −22/−3/−7/−5/−17/−17) and digit+rate; LOPO is within 0.045 pp of the full gate. Digit-only captures nearly all of the gain (1106 vs 1104 edits) at far fewer passes, so **digit-only was integrated** as `final_pass="digit"` (refine iff streaming text contains a digit; collapse fallback unchanged). `smart` (digit OR ≥6 s) remains the Libri profile — on full LibriSpeech stored rows digit-only fires on only 30 non-fallback utts (−4 edits, 2.7296→2.7258%), i.e. a safe no-op there.

**End-to-end digit bench: measured.** `earnings22_aa_bench.py --threads 2 --rescue off --final-pass digit` (fresh checkpoint; first attempt OOM-killed at model build under concurrent load, second killed by the 600 s shell cap at 137/341 and resumed detached to completion): legacy **7.521/7.529%** pooled/dw (1158 edits), official OASR **7.184/7.203% (1106 edits I136/D334/S636)** — bit-identical to the checkpoint rescore. Text sources: streaming 180, `final_pass_whole` 97, `fallback_whole` 64. Timing (host-contended, within-run only): wall 1588 s, e2e RTF **0.2301**, enc RTF 0.1685, refinement elapsed 322.7 s over 97 chunks; pure streaming unchanged (legacy dw 8.885%). Artifacts: `results/earnings22_aa_digit_v1.json`, `results/earnings22_aa_digit_official.json`; temp `e22_gate_official.{py,json,md}`.

## 2. Stop-time text post-processing — PASS (small), integrated as views

Official OASR on baseline chunks (1177 edits / 7.645%):

| Rule | OASR pooled/dw % | Edits Δ | Fires | Libri |
|---|---:|---:|---:|---|
| `finance_acronym_view` (existing) | 7.612 / 7.630 | −5 | 3 | 0 / 5559 |
| `ticker_consensus_view` (new) | 7.625 / 7.643 | −3 | 3 (`HDDIN/HDDN→HDD`) | 0 (per-row & corpus-scope) |
| `chunk_boundary_view` decimal join (new) | 7.625 / 7.643 | −3 | 1 | n/a (pair rule) |
| **Combined** | **7.573 / 7.590** | **−11 (1166)** | 7 chunks | **0** |

Per-parent combined: 4468919 −3, 4471586 −3, 4474955 0, 4475604 −2, 4482968 0, 4483046 −3; no parent worse. Rare-word consensus variants and boundary duplicate-removal are negative (wrong majorities; removing legitimate “Thank you” repeat) and closed. New pure functions in `frost/view/itn.py` + tests in `tests/test_itn.py`; they are stop-time views over finished chunk texts and do not alter streaming decode. Combined digit+views delta not measured (do not add deltas).

## 3. H04 rescue-vs-whole-file selector — PARTIAL, not integrated

Anchors: baseline 7.645% (1177 edits, 0R/64W); current rescue 7.762% (1195, 44R/20W); all-R 7.879% (1213); offline 7.281% (1121). Oracle 7.405% (1140, 21R/43W); accepted-only oracle 7.476% (1151). LOPO best: `len_diff_raw` and L8 both 1164 edits / 7.560% pooled (dw 7.579/7.580), but **AUCneg 0.647 / 0.566 (<0.70 gate)**, L8 worsens 2/6 parents, and `len_diff_raw` keeps only 17/64 streaming (buys accuracy by spending fallback). Verdict: text-only features on 6 parents are insufficient; requires joiner-confidence features captured during a rescue run, then frozen ≤4-feature selector validated LOPO with AUCneg≥0.70 and no parent worse. `rescue="off"` remains the Earnings22 effective recommendation; Wave-14 rescue remains the fallback-free streaming option. Details: `h04_selector.md` / `.json`.

## 4. H15 corrected TDT beam + TDT-SAFE — KILL

Stored-frame decoder-only experiment (legacy Whisper edits; Libri90 greedy 42/1739 words = 2.415%, whole117 greedy 63/2889 = 2.181%; B=1 argmax-d parity 90/90). Semi-Markov beam: Libri90 B=2 raw/anchored 41 edits (−1, 2.38% rel < 3% gate), B=4/8 regress with 2 raw empties (`1720`/`2813` raw empty score beats greedy-finished path); whole117 B=2 63 (0 saved), B=4 64 (−1). TDT-SAFE forced arms: triggers 0.68%/0.78% of joins, **0 utts changed, 0 edits**, joins +0.2–0.3%. Verdict: beam line closed; no integration. Details: `h15_tdt_beam.md` / `.json`.

## 5. BO-CMVN leading-silence normalizer — FAIL, not integrated

sil24 (24 utts, mean WER): baseline 1.963/3.096/4.047 (clean/sil3/sil6); gated zero-out 1.963/3.040/3.594; trim 2.124/2.663/2.663; `bo_hard_prior` 1.963/2.936/2.649; `bo_soft_occ` 1.676/3.110/2.649; `bo_lead` 1.963/8.565/8.168 catastrophic. Both viable variants miss sil3 ≤2.3% and sil6 ≤2.6% targets; `bo_hard_prior` gains only +0.104 pp over gated at sil3; on other30 both regress test-other (+0.370/+0.303 pp mean, +0.169 pooled; clean30 hard identical / soft 2.011 vs 2.241). No new fallbacks/empties. Priors from 12 held-out test-clean clips disjoint from eval; with exact components/occupancy the mixture equals stock Welford, so gains come only from priors. Pre-registered gate FAIL; no T1-A. Details: `bo_cmvn_screen.md` / `.json`.

## 6. H01/H02 onset repair — H01 KILL, H02 not run

**H01 Stage A (frozen detector on 282 utts):** gate r_t<0.85, tokens ≤0.5×prior median, ≥5 prior tokens, chunks 3–9. TP exact **5/31**, ±1 **11/31**, any-fire **15/31**; FN exact 26/31; FP utts **40/251**. Fails recall ≥26 / kill <22 and FP ≤2; FP replay on 8 sampled false triggers was edit-neutral (sum delta 0) but wastes compute.

**H01 Stage B (oracle onset map on 31 keys, 1139 ref words):** onset chunk−1 pre-emptive halo replay gives **57 edits** (mean2; 30/31 tzr<2, 21/31 strict, 2 collision flags) or 59 (tailgate2) / 64 (tailgate rest) versus **54 edits** for the Wave-14-style Z1 rewind R2 rest-mean reference (30/31, 22/31, 2 flags). Even with perfect onset detection it is worse than waiting for Z1; no integration.

**H02:** not run (worker stopped; prior all-head `mask_tail4_L18_23` rescues 0/47). Per-head quarantine `{L19h2,h7; L20h0,h7}` (rescue-only) remains untested; low priority since Wave-14 rescue already gives 31/31 + 0 fallbacks on Libri. Details: `h01_report.md` / `.json`.

## 7. Code changes in this sprint

- `frost/stream/stateful_encoder.py`: new `final_pass="digit"` mode (`digit_gate`/`digit_skip`); fixed latent bug where `zero_output_guard` was omitted from `finish()`'s refine set. Defaults unchanged (`final_pass="off"`, `rescue="auto"`).
- `frost/view/itn.py`: new `ticker_consensus_view`, `chunk_boundary_view` (pure views); `finance_acronym_view` OASR-verified.
- `experiments/earnings22_aa_bench.py`: `--final-pass` flag + run-signature field; `experiments/full_libri_bench.py`: choices include `digit`.
- Tests: digit normalization/gate reasons; ITN ticker/boundary tests. Full-suite result recorded in §8 below.

## 8. Verification

- Tests: digit normalization/gate reasons; ITN ticker/boundary tests. Full-suite post-sprint: **160 passed**, 3 `TestConvHaloModel` tests errored in the full run but **passed individually** in fresh processes, and `TestGraphTransformsStructure::test_linpos_pt_and_pre_nomask_transform_graphs` fails `MemoryError` at `m_mc.SerializeToString()` with ~3.5 GB free host RAM (reproduced in isolation; untouched code). Targeted ITN 6 passed; digit/zero-guard tests 2 passed.

## 9. What remains

- H04 with joiner-confidence features (requires rescue run dumping logits/margins).
- H14 ramp+halo / U22H+digit/smart OASR; H19 memory stack; W96 T1-A; normalizer-aware final pass (H16); H02 per-head quarantine (low priority).
- Full LibriSpeech `rescue=auto` validation (user-gated; projection streaming 2.7343%).

Artifacts (temp, machine-local): `%LOCALAPPDATA%\Temp\opencode\wave13_work\` — see `WAVE13_WORK_REPORT_DRAFT.md`/individual reports. Committed results: `results/earnings22_aa_digit_v1.json`, `results/earnings22_aa_digit_official.json`.
