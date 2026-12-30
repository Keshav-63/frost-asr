# H04 rescue-vs-whole-file evidence selector (Wave-13, 2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: zero-ORT text/checkpoint analysis (no repo edits, no ORT/inference). Official OASR scorer = `experiments/score_earnings22_official.py` (vendored EnglishTextNormalizer + kaldialign `merge_compounds=True`); primary metric OASR pooled + AA duration-weighted on Earnings22-Cleaned-AA-chunked (341 chunks, 6 parents, 15,396 ref words). Legacy proxy never mixed with OASR. `h04_lib.py` fast scorer reproduces official per-parent/pooled edits exactly.

## Triggers and field verification (MEASURED)

- 64 triggers = `rescued == True` rows in the Wave-14 rescue checkpoint; 44 accepted (`text_source=streaming`, `collapse_alert=None`; `text == stream_text == R`) and 20 failed (`text_source=fallback_whole`; `collapse_alert.reason = rescue_failed:trailing_zero_run_2..7`; `text == offline W`, `stream_text = R`).
- `R` (rescued streaming text) = `stream_text` on all 64; `W` (whole-file per-chunk) = offline ckpt `text` (identical to failed-row `text` 20/20). `R == W` on 6 triggers (ord 144, 144? no: 144,155,156,171,208,214). Rescue attempts: 53 `rescue_count=1` (41 accepted/12 failed), 11 `rescue_count=2` (3 accepted/8 failed); triggers per parent: 4468919_trimmed 5, 4471586 12, 4474955 11, 4475604 13, 4482968 8, 4483046 15.
- Exact per-trigger counterfactual parent-OASR deltas (`h04_deltas.json`): 21 negative (R better), 19 zero (tie), 24 positive (R worse). Single-flip deltas are symmetric 64/64 and **exactly additive**: parent edits = 1,177 + Σ delta_k over triggers kept on R (verified on 5 random/structured subsets incl. 25/40 random and `text_only_len_ge_W`; no inter-trigger interaction).

## Anchors (MEASURED, official score_run verified)

| Policy on 64 triggers | OASR pooled/dw % | Edits | Kept R / W | Per-parent edits (4468919,4471586,4474955,4475604,4482968,4483046) |
|---|---|---:|---:|---|
| Baseline effective (`rescue=off`, all W) | 7.645 / 7.663 | 1177 | 0 / 64 | 148, 206, 150, 52, 299, 322 |
| Current Wave-14 rescue (44 accepted R, 20 failed W; = pure rescue streaming) | 7.762 / 7.792 | 1195 | 44 / 20 | 150, 207, 162, 54, 297, 325 |
| All R (incl. 20 failed trailing-zero R) | 7.879 / 7.903 | 1213 | 64 / 0 | 148, 207, 162, 75, 297, 324 |
| Offline per-chunk (all 341 chunks) | 7.281 / 7.294 | 1121 | — | 127, 216, 135, 44, 290, 309 |
| Baseline pure streaming (uncollapsed, pre-rescue) | 8.496 / 8.519 | 1308 | — | — |

## Oracle and simple rules (MEASURED; full-data, test-inspected)

- Oracle (all 64, `delta<0` picks): **7.405 / 7.425%, 1140 edits (21 R / 43 W)**; ties free keeps R on 40 / W on 24, same 1140 edits. Oracle accepted-only (`delta<0`): **7.476 / 7.497%, 1151 edits (13 R / 51 W)**; accepted-only with ties R: 25 R / 39 W, same 1151. Accepted-all + failed `delta<=0`: 7.690 / 7.720%, 1184 edits, 59 R / 5 W.
- Best simple full-data rules (not LOPO-validated; thresholds seen on all 64):
  - `accepted_R_ends_punct` (accepted & R ends with `.!?`): 7.599 / 7.616%, 1170 edits (11 R / 53 W; 11 accepted R, 0 failed R).
  - `text_only_len_ge_W` (raw word len R ≥ W, ignores accept bit): 7.606 / 7.626%, 1171 edits (52 R / 12 W; 33 accepted R, 19 failed R); per-parent −5/−4/+4/+1/−2/0 (2/6 worse).
  - `accepted_edit_norm_le2`: 7.632 / 7.649%, 1175 edits (22/42); `accepted_len_ge_W`: 7.632 / 7.652%, 1175 (33/31).
  - `accepted_edit_raw_le5`: 7.677 / 7.695%, 1182 (22/42); `accepted_edit_norm_le4`: 7.677 / 7.694%, 1182 (31/33).
  - `acc_plus_failed_noshort` (accepted OR failed with len_shortfall ≤0.10): 7.736 / 7.766%, 1191 (63 R / 1 W; accepts 19 trailing-zero-failed R, rejects only truncated ord 185) — fallbacks collapse to 1 but OASR is worse than baseline.
- Full table (42 rules): `h04_rules.json`; threshold sweeps: `h04_sweeps.py` (e.g., len_diff_raw≥2: 7.560/7.579%, 1164, 17/47, 1/6 worse — test-inspected).

## Leave-one-parent-out selectors (MEASURED; `h04_lopo_all.json`, detail in `h04_lopo_detail.log`)

Protocol: 6-fold leave-one-parent-out; features standardized on training folds only; closed-form OLS on delta, closed-form linear-probability OLS, and L2 logit (λ=1) on binary targets; fixed thresholds (pred delta < 0, prob > 0.5); ~90 feature-set/target/model specs scored. **Caveat:** feature sets, target choice and thresholds were screened on all 64 points, so LOPO numbers are optimistic; no test-parent labels enter fitting, but model selection saw all 6 parents.

| Model | LOPO OASR pooled/dw % | Edits (Δ) | R/W (accR, failR) | AUCneg / AUCnonpos / AUCstrict | Parents worse than baseline |
|---|---|---:|---:|---|---|
| `len_diff_raw` OLS (delta) | 7.560 / 7.579 | 1164 (−13) | 17/47 (12, 5) | 0.647 / 0.489 / 0.595 | 4474955 (+1) |
| L8 OLS (nonpos prob): `len_ratio_raw, edit_RW_norm, repeat3_max_R, rescue_count, R_ends_punct` | 7.560 / 7.580 | 1164 (−13) | 45/19 (29, 16) | 0.566 / 0.741 / 0.690 | 4474955 (+3), 4475604 (+1) |
| L8 logit λ=1 (nonpos) | 7.593 / 7.612 | 1169 (−8) | 49/15 (32, 17) | 0.586 / 0.731 / 0.694 | 4474955 (+4), 4475604 (+1), 4483046 (+2) |
| L7 OLS (delta): `len_diff_raw, accepted, edit_RW_norm, rescue_count` | 7.567 / 7.584 | 1165 (−12) | 24/40 (17, 7) | 0.566 / 0.591 / 0.599 | 4474955 (+1), 4475604 (+1) |
| L4 OLS (delta): `len_ratio_raw, accepted, R_ends_punct` | 7.573 / 7.592 | 1166 (−11) | 17/47 (12, 5) | 0.608 / 0.522 / 0.581 | 4474955 (+1) |
| L1 OLS (nonpos): `len_ratio_raw` only | 7.736 / 7.766 | 1191 (+14) | 63/1 (44, 19) | 0.710 / 0.429 / 0.593 | 4/6 parents worse |

- AUC labels: AUCneg = R strictly better (`delta<0`, 21 pos / 43 neg/ties); AUCnonpos = R no worse (`delta<=0`, 40 / 24); AUCstrict = `delta<0` vs `delta>0` excluding 19 ties (21 / 24).
- `len_diff_raw` OLS per-parent LOPO edits: 148/201/151/52/297/315 vs baseline 148/206/150/52/299/322 (equal 2, better 3, worse 1). Full-fit: `pred_delta = 0.5625 − 2.4912·z(len_diff_raw)`, mu=0.5938, sd=3.7405; fold slope −2.533, −2.804, −2.673, **−0.913** (held-out 4475604), −2.809, −2.823.
- L8 OLS per-parent: 143/199/153/53/295/321 (better 4, worse 2). Full-fit: `p_nonpos = 0.6250 + 0.0117·z(len_ratio_raw) − 0.1471·z(edit_RW_norm) + 0.0876·z(repeat3_max_R) − 0.0379·z(rescue_count) + 0.1569·z(R_ends_punct)`; mu=[1.0159, 3.6250, 1.1875, 1.1719, 0.4219], sd=[0.0687, 4.0292, 0.3903, 0.3773, 0.4939]. Fold signs stable for edit_RW_norm (−), repeat3_max_R (+), R_ends_punct (+); `len_ratio_raw` coefficient ≈0 and sign-unstable; drop in 4475604 fold is a warning.
- No LOPO model gets AUCneg ≥ 0.70 with good edits; the only AUCneg ≥ 0.70 model (L1, 0.710) keeps 63 R and is worse than baseline (1191 edits, 4/6 parents worse).

## H04 gate verdict: PARTIAL / DO NOT INTEGRATE YET

Targets: held-out OASR < 7.70% (ideally < 7.645%), ≥44 streaming, fallbacks < 64 (ledger target ≤ 32), AUC ≥ 0.70 (kill AUC < 0.60), edits < 1195 (ideally < 1180), kill if worse than 1177 edits on 2/3 folds or missed truncation.

| Criterion | `len_diff_raw` OLS | L8 OLS (nonpos) |
|---|---|---|
| OASR pooled < 7.70 / < 7.645 (LOPO) | PASS 7.560 | PASS 7.560 |
| ≥ 44 chunks streaming | FAIL 17 R | PASS 45 R |
| Fallbacks < 64 (≤32) | PASS 47 | PASS 19 (but 15 accepted dropped + 16 failed kept R) |
| Edits < 1195 / < 1180; not >1177 on 2/3 folds | PASS 1164; worse 1/6 | PASS 1164; worse 2/6 |
| AUC ≥ 0.70 | FAIL (AUCneg .647, AUCstrict .595) | ONLY on AUCnonpos (.741); AUCstrict .690 < .70; **AUCneg .566 < .60** |
| Missed truncation | not certifiable (keeps only 5 failed R) | not certifiable: keeps 16/20 trailing-zero-failed R (rejects visibly truncated ord 185, R 44 vs W 65 words, delta +22), drops 15 accepted rescues |

- Accuracy, edit and streaming targets are met by L8 in LOPO (7.560/7.580%, 1164 edits, 45 R/19 W) and by `len_diff_raw` on accuracy alone (7.560/7.579%, 1164 edits, but only 17 R).
- The AUC gate is not met on the strict "R better" label (`delta<0`): L8 is 0.566 (would trip the AUC<0.60 kill), `len_diff_raw` 0.647; even excluding ties AUCstrict is 0.690/0.595. Only the permissive "R no worse" label clears 0.70 for L8.
- Six parents / 64 triggers, test-inspected feature/threshold selection, and fold instability make 7.560% optimistic; truncation safety of accepting trailing-zero-failed R rows cannot be established from text-only features.

**Recommendation:** do not wire a selector into the runtime yet. Keep `rescue=off` as the Earnings22 effective-accuracy recommendation (7.645/7.663%, 1177 edits) and Wave-14 rescue as the fallback-free streaming option (7.762/7.792%, 1195 edits) until the selector is validated on real confidence features. Next decisive step: capture during rescue runs the **joiner token log-prob / blank margin per frame**, trailing-zero/token-rate trace, and **prefix edit distance over the last 8 committed tokens** (all unavailable in current checkpoints — only `chunk_ms`, `n_tokens`, final `stream_text`, `rescue_events`, and `collapse_alert` failure reasons exist), then train a frozen ≤4-feature closed-form selector on more rescue runs/parents with pre-registered features and LOPO AUCneg ≥ 0.70, ≥44 streaming, and no parent worse than baseline.

Artifacts (`%LOCALAPPDATA%\Temp\opencode\wave13_work\`): `h04_selector.py` (frozen coefficients + summary), `h04_selector.json`, `h04_selector.md`, `h04_lib.py`, `h04_features.py/json`, `h04_deltas.py/json`, `h04_rules.py/json`, `h04_sweeps.py`, `h04_lopo.py`, `h04_lopo_all.json`, `h04_lopo_detail.py/log`, `h04_screen.py`, `build_h04_selector.py`.
