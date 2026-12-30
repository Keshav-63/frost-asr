# H17 Earnings22 text audits: acronym, ticker consensus, rare-word, boundary (Wave-13, 2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: zero-ORT text/checkpoint analysis completed by swarm worker + main-agent follow-up (boundary audit and production-rule verification). Official OASR-component scorer (`experiments/score_earnings22_official.py` via `scoring_fast.py` with baseline cache; baseline verified: OASR pooled 7.645% / dw 7.663%, 1177 edits, legacy 1241). Primary metric OASR pooled + duration-weighted; legacy secondary. No AA-WER v2.2 claim.

## Results (MEASURED)

| Rule | OASR pooled/dw % | Edits Δ | Fires | Parents worse | Libri fires | Verdict |
|---|---|---:|---:|---:|---:|---|
| Baseline | 7.645 / 7.663 | 1177 (—) | — | — | — | anchor |
| `finance_acronym_view` (existing allowlist) | 7.612 / 7.630 | 1172 (−5) | 3 chunks | none | 0 / 5559 | **PASS** (≥0.02 pp) |
| `ticker_consensus_view` (strict ALL-CAPS component, production rule) | 7.625 / 7.643 | 1174 (−3) | 3 chunks | none | 0 (per-row and corpus-scope) | **PASS** (small, safe) |
| Acronym + ticker combined | 7.593 / 7.610 | 1169 (−8) | 6 chunks | none | 0 | **PASS** |
| + boundary decimal-join (`chunk_boundary_view`) | **7.573 / 7.590** | **1166 (−11)** | +1 chunk | none | n/a (pair rule) | **PASS** |
| Rare-word consensus variants (d1/morph/component, k=3–25) | 7.63–7.68 | +2…+6 worse | 6–16 | yes (4475604/4482968) | 1–2 | **KILL** |
| Boundary duplicate-removal n≥2 / n≥3 | 7.658 (n2) / 7.645 (n3) | +2 / 0 | 1 / 0 | yes (n2) | — | **KILL** |

Details:
- **Acronym**: `P and L`/`Q and A`/`R and D` etc. allowlist only. Per-parent: 4471586 −3, 4475604 −2. Official gain −0.0324 pp pooled matches the earlier legacy-proxy estimate exactly.
- **Ticker consensus** (production rule in `frost/view/itn.py`): ALL-CAPS tokens len≥3, count≤25, one-edit components, unique-majority canonical ≥2, ties skipped. Fires: `HDDIN`→`HDD` ×2, `HDDN`→`HDD` ×1 (parent 4483046, −3 edits). Corpus-scope Libri check: 0 changed rows. Note: one additional neutral fire in 4468919 (text changed, edits unchanged) — harmless but worth knowing.
- **Boundary decimal join**: chunk ends `four points.` + next starts `zero billion...` → `four point` + `zero...`; normalizer then reads 4000000000. One fire, −3 edits (4468919). Duplicate suffix/prefix removal fires on legitimate repeats (`Thank you.`/`Thank you.` in ref) and is harmful — not implemented.
- **Rare-word consensus**: naive/morph/component variants systematically pick wrong majorities (`Negra`→`Negre`, `provably`→`provable`, `tonne`→`tonnes`, `hedge`→`hedging`) and regress OASR. Closed, consistent with prior C-17.

## Integration

- `finance_acronym_view` already existed in `frost/view/itn.py`; now verified under official OASR.
- Added `ticker_consensus_view(texts)` and `chunk_boundary_view(texts)` to `frost/view/itn.py` (pure stop-time views over finished chunk texts; committed streaming tokens untouched) with unit tests in `tests/test_itn.py`. Combined measured effect on baseline chunks: **OASR 7.645 → 7.573% pooled (−11 edits), dw 7.663 → 7.590%, no parent worse, 0 Libri fires**.
- These are opt-in post-processing views for chunked/long-form output; they do not change the streaming engine, defaults, or claimed latency. Wire-up in a caller (e.g. Earnings bench `--postprocess`) is optional follow-up; the functions are the deliverable.

Artifacts (`%LOCALAPPDATA%\Temp\opencode\wave13_work\`): `scoring_fast.py`, `acronym_score_run.json`, `acronym_transformed_rows.jsonl`, `rare_eval.py`, `rare_scored_results.json`, `rare_eval_scored.log`, `libri_baseline_legacy.json`, `boundary_audit.py`, `boundary_audit_results.json`, `test_acronym.py`.
