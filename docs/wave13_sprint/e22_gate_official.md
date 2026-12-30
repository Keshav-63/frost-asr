# E22 final-pass gates: official OASR rescore + leave-one-parent-out (Wave-13 P0 / roadmap #1)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

- Generated (UTC): 2026-12-22T07:40:53.794770+00:00
- Scorer: `experiments/score_earnings22_official.py` — `score_run(...)`: vendored OASR/Whisper EnglishTextNormalizer + `kaldialign.edit_distance(..., merge_compounds=True)`; also legacy plain-word Levenshtein proxy and `frost.wer`.
- Zero model: all figures are text/checkpoint rescoring with stdlib + existing scorer. Repo tracked files untouched.
- **Units:** OASR pooled and AA-method duration-weighted are primary; legacy Whisper proxy is secondary and never mixed with OASR. These are OASR components on AA-cleaned corpus/chunking, **not** a verified AA-WER v2.2 submission.

## 1. Baseline anchor reproduction

| Run | OASR pooled / dw (%) | OASR edits/ref | Legacy pooled / dw (%) | Frost pooled / dw (%) |
|---|---|---|---|---|
| Baseline effective (`text`) | 7.645 / 7.663 | 1177/15396 | 8.061 / 8.064 | 13.125 / 13.044 |
| Offline per-chunk (all 341) | 7.281 / 7.294 | 1121/15396 | 7.573 / 7.583 | 14.167 / 14.107 |
| Pure streaming (`stream_text`) | 8.496 / 8.519 | 1308/15396 | 8.879 / 8.888 | 13.787 / 13.747 |

Anchors match the documented values: baseline OASR 7.645/7.663 (legacy 8.061), offline per-chunk OASR 7.281/7.294 (legacy 7.573), pure streaming `stream_text` OASR 8.496/8.519. No discrepancy beyond float display rounding.

## 2. Gate reconstruction (legacy cross-check vs W12/11 doc)

- `has_digit` = regex `\d` on row `text` (base non-fallback text; identical to `stream_text` for all 277 non-fallback rows).
- `token_rate = n_tokens / dur_s` from the base chunks.
- `top-50%` primary formula: `rate >= quantile_linear(non-fallback rates, 0.5)` (= `statistics.median`; threshold **5.171664 tokens/s**). The inclusive median selects 139/277 rate chunks + 97 digit chunks = **175** non-fallback chunks (the strict `>` variant selects 174).
- Hybrid semantics: start from base effective rows; fallback rows (`text_source == fallback_whole`) always keep base text; selected non-fallback chunks replace `text` with offline per-chunk `text`; unselected non-fallback rows keep base text.
- **One-chunk doc discrepancy:** W12 table lists 174 extra chunks / 238 passes (69.8%) but 73.8% audio and re-sim 7.437; `rate > median` gives 174/238/69.8% at **73.5%** audio and legacy 7.4435, while `rate >= median` gives 175/239/70.1% at **73.8%** audio and legacy **7.4370**. The doc's 73.8% audio and 7.437/7.433 re-sim match inclusive `>=`; the 174 count/69.8% match strict `>`. Primary uses inclusive `>=`; both are in the JSON.

| Gate | Sel. non-fb | Total passes | Whole-file audio | Legacy pooled / dw (%) | OASR pooled / dw (%) |
|---|---|---|---|---|---|
| has_digit (primary) | 97 | 161/341 (47.2%) | 54.6% | 7.5214 / 7.5289 | 7.184 / 7.203 |
| has_digit OR rate>=med (primary) | 175 | 239/341 (70.1%) | 73.8% | 7.4370 / 7.4370 | 7.171 / 7.180 |
| rate>=med only (primary) | 139 | 203/341 (59.5%) | 62.5% | 7.5864 / 7.5900 | 7.307 / 7.319 |
| has_digit OR rate>med (strict variant) | 174 | 238/341 (69.8%) | 73.5% | 7.4435 / 7.4439 | 7.177 / 7.186 |

Reconstruction checks: `has_digit` = 97 non-fb, 161/341=47.2%, 54.6% audio, legacy 7.521 pooled (doc 7.525 / re-sim 7.521). `digit OR rate>=median` = 175 non-fb, 239/341=70.1%, 73.8% audio, legacy 7.437 (doc table 174/69.8%, re-sim 7.437/7.433). `rate>=median` only = 139 non-fb, 203/341=59.5%, 62.5% audio, legacy 7.586.

## 3. Primary results — baseline effective as base (rescue=off)

| Config | Sel. non-fb | Total passes | Whole-file audio | OASR pooled / dw (%) | Δ OASR pooled vs base (pp) | Legacy pooled / dw (%) | # parents worse (OASR) |
|---|---|---|---|---|---|---|---|
| baseline_effective | 0 | 64/341 (18.8%) | 22.1% | 7.645 / 7.663 |  | 8.061 / 8.064 | 0 |
| always_refine | 277 | 341/341 (100.0%) | 100.0% | 7.281 / 7.294 | -0.364 | 7.573 / 7.583 | 1 |
| digit_gate | 97 | 161/341 (47.2%) | 54.6% | 7.184 / 7.203 | -0.461 | 7.521 / 7.529 | 0 |
| digit_or_rate50 | 175 | 239/341 (70.1%) | 73.8% | 7.171 / 7.180 | -0.474 | 7.437 / 7.437 | 0 |
| rate50_only | 139 | 203/341 (59.5%) | 62.5% | 7.307 / 7.319 | -0.338 | 7.586 / 7.590 | 0 |

## 4. Leave-one-parent-out (LOPO) threshold

Primary LOPO rule: for each held-out parent, choose the token-rate threshold on the other 5 parents that minimizes total official OASR edits (equivalently maximizes net edits saved) on those 5 parents; candidate thresholds are the training parents' non-fallback token rates plus `+inf` (digit-only); ties broken toward the largest threshold (fewest passes). Apply `digit OR rate >= threshold` to the held-out parent.

- LOPO optimized OASR: **7.216 / 7.234%** (pooled/dw), selected non-fb **125**, passes **189/341 (55.4%)**, whole-file audio **61.2%**, legacy 7.508/7.518%; parents worse vs baseline OASR: [].
- LOPO median-other-5 sensitivity: 175 selected non-fb, passes 239/341, audio 73.4%, OASR 7.171/7.181%, legacy 7.437/7.438%.

LOPO tie-break sensitivity (many thresholds tie on the 5-parent training objective; all pass the 0.05 pp LOPO target):

| Tie rule | Sel. non-fb | Total passes | Whole-file audio | OASR pooled / dw (%) | Parents worse |
|---|---|---|---|---|---|
| largest_thr | 125 | 189/341 (55.4%) | 61.2% | 7.216 / 7.234 | none |
| smallest_thr | 142 | 206/341 (60.4%) | 65.5% | 7.177 / 7.187 | none |
| closest_median_train | 141 | 205/341 (60.1%) | 65.1% | 7.164 / 7.174 | none |

**Legacy LOPO reconciliation:** W12's legacy LOPO re-sim (179 non-fb, 243/341=71.3%, 75.1% audio, legacy 7.418/7.416) was not reproduced exactly by any tested LOPO rule: median-of-other-5 rates gives 175 non-fb / 239 passes / 73.4% audio / legacy 7.4370, while optimizing the threshold on the other 5 parents' training edits gives 125–142 non-fb depending on tie-break (legacy 7.443–7.508). The doc likely used a different threshold-selection/tie-break rule or text join. This does not change the conclusion: every LOPO variant tested is OASR 7.164–7.216% pooled (gain 0.429–0.481 pp vs baseline 7.645%) and within 0.05 pp of the full digit+rate gate 7.171%.

| Held-out parent | Chosen threshold (tok/s) | # tied opt thresholds | Held-out selected non-fb | Held-out whole-file audio |
|---|---|---|---|---|
| 4468919_trimmed | 5.7326 | 1 | 28 | 69.4% |
| 4471586 | 6.0101 | 4 | 13 | 45.5% |
| 4474955 | inf (digit-only) | 3 | 11 | 58.5% |
| 4475604 | 5.7326 | 1 | 16 | 52.0% |
| 4482968 | 5.7326 | 1 | 31 | 65.5% |
| 4483046 | 5.8426 | 17 | 26 | 77.5% |

## 5. Per-parent OASR deltas vs baseline (edits and pp)

| Parent | Baseline OASR edits (WER) | Always | Digit | Digit+rate50 | Rate50 only | LOPO optimized |
|---|---|---|---|---|---|---|
| 4468919_trimmed | 148 (6.95%) | 127 (-21, -0.99pp) | 126 (-22, -1.03pp) | 126 (-22, -1.03pp) | 131 (-17, -0.80pp) | 125 (-23, -1.08pp) |
| 4471586 | 206 (7.78%) | 216 (+10, +0.38pp) | 203 (-3, -0.11pp) | 201 (-5, -0.19pp) | 205 (-1, -0.04pp) | 205 (-1, -0.04pp) |
| 4474955 | 150 (8.73%) | 135 (-15, -0.87pp) | 143 (-7, -0.41pp) | 136 (-14, -0.81pp) | 137 (-13, -0.76pp) | 143 (-7, -0.41pp) |
| 4475604 | 52 (1.80%) | 44 (-8, -0.28pp) | 47 (-5, -0.17pp) | 44 (-8, -0.28pp) | 44 (-8, -0.28pp) | 47 (-5, -0.17pp) |
| 4482968 | 299 (8.97%) | 290 (-9, -0.27pp) | 282 (-17, -0.51pp) | 288 (-11, -0.33pp) | 288 (-11, -0.33pp) | 285 (-14, -0.42pp) |
| 4483046 | 322 (11.98%) | 309 (-13, -0.48pp) | 305 (-17, -0.63pp) | 309 (-13, -0.48pp) | 320 (-2, -0.07pp) | 306 (-16, -0.60pp) |

## 6. Secondary diagnostics (not preselected primary gates)

| Variant | Sel. non-fb | Total passes | Whole-file audio | OASR pooled / dw (%) | Δ vs base (pp) | Legacy pooled / dw (%) | # parents worse |
|---|---|---|---|---|---|---|---|
| digit_or_rate50_strict | 174 | 238/341 (69.8%) | 73.5% | 7.177 / 7.186 | -0.468 | 7.443 / 7.444 | 0 |
| digit_or_rate40 | 155 | 219/341 (64.2%) | 69.2% | 7.190 / 7.197 | -0.455 | 7.469 / 7.467 | 0 |
| digit_or_rate60 | 189 | 253/341 (74.2%) | 77.9% | 7.210 / 7.221 | -0.435 | 7.489 / 7.493 | 0 |
| digit_or_dur20 | 186 | 250/341 (73.3%) | 88.8% | 7.242 / 7.259 | -0.403 | 7.528 / 7.539 | 1 |
| dur20_only | 89 | 153/341 (44.9%) | 56.2% | 7.703 / 7.719 | +0.058 | 8.067 / 8.075 | 4 |

## 7. Secondary result — Wave-14 rescue rows as base (NOT the primary recommendation)

| Rescue-base config | Sel. non-fb | Total passes | Whole-file audio | OASR pooled / dw (%) | Δ vs rescue base (pp) | Legacy pooled / dw (%) | # parents worse (OASR) |
|---|---|---|---|---|---|---|---|
| rescue_baseline_effective | 0 | 20/341 (5.9%) | 6.0% | 7.762 / 7.792 |  | 8.164 / 8.180 | 0 |
| rescue_always_refine | 321 | 341/341 (100.0%) | 100.0% | 7.281 / 7.294 | -0.481 | 7.573 / 7.583 | 1 |
| rescue_digit_gate | 111 | 131/341 (38.4%) | 43.5% | 7.288 / 7.311 | -0.474 | 7.612 / 7.623 | 0 |
| rescue_digit_or_rate50 | 204 | 224/341 (65.7%) | 67.5% | 7.281 / 7.298 | -0.481 | 7.534 / 7.542 | 0 |
| rescue_rate50_only | 161 | 181/341 (53.1%) | 53.6% | 7.431 / 7.456 | -0.331 | 7.684 / 7.700 | 1 |
| rescue_lopo_rate50_optimized_oasr | 242 | 262/341 (76.8%) | 78.2% | 7.431 / 7.451 | -0.331 | 7.723 / 7.738 | 1 |

Rescue base has 20 fallback rows remaining (vs 64 baseline); fallback rows keep rescue baseline text. Rescue base is itself worse than the primary baseline (OASR 7.762/7.792% vs 7.645/7.663%); gates applied to rescue only recover to OASR 7.281/7.298% (offline-level), worse than the primary digit+rate gate 7.171/7.180%. All rescue numbers are secondary; primary recommendation uses rescue=off baseline.

## 8. Pass / kill vs roadmap #1 targets

| Target | Observed | Result |
|---|---|---|
| Digit+rate OASR pooled <= 7.40 | 7.171% | PASS |
| Digit+rate OASR dw <= 7.42 | 7.180% | PASS |
| Digit-only OASR pooled <= 7.50 at <= 55% whole-file audio | 7.184% at 54.6% | PASS |
| LOPO within 0.05 pp of full gate (pooled) | 0.045 pp diff | PASS |
| No parent worse (primary digit+rate gate, OASR) | none | PASS |
| No parent worse (LOPO optimized, OASR) | none | PASS |
| Gain >= 0.10 pp vs baseline (primary pooled) | 0.474 pp | PASS |
| LOPO does not reverse vs baseline | baseline 7.645% -> LOPO 7.216% | PASS |

**Overall verdict: PASS** — All roadmap #1 targets pass under the official OASR component scorer: digit+rate gate OASR 7.171/7.180% (gain 0.474 pp vs baseline 7.645%), digit-only 7.184% at 54.6% whole-file audio, LOPO 7.216/7.234% (diff 0.045 pp), no parent worse.

## 9. Honest caveats

- Thresholds (top-50% token rate, digit rule) were inspected on this E22 test set in earlier waves; LOPO mitigates six-parent threshold overfit but is not a fresh dataset or a new benchmark.
- Only six parent calls; per-parent deltas are coarse and one chunk can flip a parent by several edits.
- OASR pooled/dw are from stored predictions scored with the vendored OASR component scorer (`merge_compounds=True`); legacy plain-Levenshtein proxy is reported separately. Do not compare across units or claim AA-WER v2.2.
- No model/ORT inference was run; selected chunks reuse cached offline per-chunk text. Cost figures are not re-measured here.

## 10. Reproduce

```powershell
python "%LOCALAPPDATA%\Temp\opencode\wave13_work\e22_gate_official.py"
```

Reference official scorer command:
```powershell
python experiments\score_earnings22_official.py --parents "%LOCALAPPDATA%\Temp\opencode\earnings22_aa_chunked\earnings22_cleaned_aa_v1.jsonl" --chunks-jsonl baseline=results\regression\earnings22_aa_v1\chunks.jsonl.gz
```

Artifacts: `e22_gate_official.py`, `e22_gate_official.json`, `e22_gate_official.md` in `%LOCALAPPDATA%\Temp\opencode\wave13_work\`.
