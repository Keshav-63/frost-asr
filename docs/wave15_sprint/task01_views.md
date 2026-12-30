# Task 0.1 (extension) — Official OASR scoring of `digit + §8.2 views` (zero-ORT)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Status: MEASURED (2026-12-22/23).** Zero-ORT text/scoring only. No model/ORT inference, no git commit/push, no existing tracked code/docs/tests modified.

- Script: `experiments/score_earnings22_digit_views.py`
- Results JSON: `results/earnings22_digit_views_official.json`
- Archived canonical copies (new, byte-identical to `wave13_work` sources; existing `results/earnings22_aa_digit_*` untouched):
  - `results/earnings22_digit_bench.json` (SHA256 `718093E1…452448`, identical to `wave13_work/earnings22_digit_bench.json` and to `results/earnings22_aa_digit_v1.json`)
  - `results/earnings22_digit_official.json` (SHA256 `C8851D86…210F9D`, identical to `wave13_work/earnings22_digit_official.json` and to `results/earnings22_aa_digit_official.json`)
- Scorer: `experiments/score_earnings22_official.py::score_run` (vendored official OASR normalizer + kaldialign `merge_compounds=True`; legacy = Whisper normalizer + plain Levenshtein; frost = `frost.wer`).
- **Caveat:** these are official OASR-component scores on Earnings22-Cleaned-AA-chunked; this is **not** a verified AA-WER v2.2 submission.

## 1. Input verification

- Digit chunk rows: `%LOCALAPPDATA%\Temp\opencode\wave13_work\earnings22_digit_ckpt\chunks.jsonl` — `341` rows, `6` parents (chunk counts: `4468919_trimmed` 51, `4471586` 62, `4474955` 44, `4475604` 61, `4482968` 66, `4483046` 57; all contiguous from `chunk_index=0`).
- `text_source` counts: `streaming=180`, `final_pass_whole=97`, `fallback_whole=64` (matches expected). Run signature: `final_pass="digit"`, `rescue="off"`, `config=U24`, `conv_halo=none`, `normalizer=running`.
- For every parent, `" ".join(chunk.text in chunk_index order)` equals `parents[].effective.hyp` in `results/earnings22_aa_digit_v1.json` **exactly** (`6/6`, 0 mismatches).
- Raw digit scoring with `score_run` reproduces the official anchor exactly:
  - OASR pooled **7.18368%** / dw **7.20292%**, **1106** edits (`I136 / D334 / S636`, ref_len 15396) = 7.184% / 7.203%.
  - Legacy Whisper pooled 7.52143% / dw 7.52894%, 1158 edits (`ref_words` 15396).
  - Frost pooled 13.64612% / dw 13.60515%, 2225 edits (`ref_words` 16305).

## 2. View application (parent-scoped, same digit chunk texts)

For each parent, chunks are sorted by `chunk_index` and the consecutive chunk texts `texts` are passed as a **list**:

```python
views = chunk_boundary_view([finance_acronym_view(t) for t in ticker_consensus_view(texts)])
```

- Transformed rows are new dicts keeping all original fields; **only `text` is changed**; `stream_text` and metadata are untouched; original row order is preserved.
- Order checks (both digit and baseline): the plan order (`ticker → acronym → boundary`) produces text identical to `acronym → ticker → boundary`; `ticker_consensus_view([finance_acronym_view(t) ...])` equals `[finance_acronym_view(t) for t in ticker_consensus_view(texts)]` on all 6 parents. Overlap check: **0 chunks changed by more than one view**; combined changed-chunk set equals the union of single-view changed chunks on both digit and baseline. Combined was still scored directly (deltas are not assumed additive).

## 3. Digit results (official OASR; deltas vs raw digit)

| Condition | OASR pooled % | OASR dw % | OASR edits (Δ) | I/D/S | Legacy pooled / dw % | Legacy edits (Δ) | Frost pooled / dw % | Frost edits (Δ) | Fires (chunks / occurrences) | Parents worse |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| raw digit | 7.18368 | 7.20292 | 1106 (0) | 136/334/636 | 7.52143 / 7.52894 | 1158 (0) | 13.64612 / 13.60515 | 2225 (0) | — | — |
| + `finance_acronym_view` | 7.15121 | 7.16972 | 1101 (−5) | 132/334/635 | 7.48896 / 7.49574 | 1153 (−5) | 13.62772 / 13.58667 | 2222 (−3) | 3 / 3 | none |
| + `ticker_consensus_view` | 7.16420 | 7.18362 | 1103 (−3) | 136/334/633 | 7.50195 / 7.50964 | 1155 (−3) | 13.62772 / 13.58709 | 2222 (−3) | 8 / 11 | none |
| + `chunk_boundary_view` | 7.16420 | 7.18279 | 1103 (−3) | 134/334/635 | 7.50195 / 7.50881 | 1155 (−3) | 13.64612 / 13.60515 | 2225 (0) | 1 / 1 | none |
| **+ all three (combined)** | **7.11224** | **7.13030** | **1095 (−11)** | 130/334/631 | **7.44999 / 7.45632** | **1147 (−11)** | **13.60932 / 13.56861** | **2219 (−6)** | **12 / 15** | **none** |

- Combined vs raw digit: **−0.07145 pp pooled**, **−0.07262 pp dw**, **−11 edits**; legacy −0.07144 pp / −11 edits; frost −6 edits. Combined **improves** over digit `7.18368 / 7.20292` → `7.11224 / 7.13030`.
- Here the measured combined delta equals the sum of the directly-measured single-view deltas (`−5 −3 −3 = −11`) because the changed-chunk sets are disjoint; this is a measured outcome, not an assumption.

### Per-parent OASR (edits; Δ vs raw digit; WER % for combined)

| Parent | Raw edits (WER %) | + acronym | + ticker | + boundary | + combined (WER %) |
|---|---:|---:|---:|---:|---:|
| 4468919_trimmed | 126 (5.92105) | 126 (0) | 126 (0) | 123 (−3) | **123 (5.78008, −3)** |
| 4471586 | 203 (7.66616) | 200 (−3) | 203 (0) | 203 (0) | **200 (7.55287, −3)** |
| 4474955 | 143 (8.31879) | 143 (0) | 143 (0) | 143 (0) | 143 (8.31879, 0) |
| 4475604 | 47 (1.63138) | 45 (−2) | 47 (0) | 47 (0) | **45 (1.56196, −2)** |
| 4482968 | 282 (8.46339) | 282 (0) | 282 (0) | 282 (0) | 282 (8.46339, 0) |
| 4483046 | 305 (11.34673) | 305 (0) | 302 (−3) | 305 (0) | **302 (11.23512, −3)** |

**Any parent worse?** No — for every single view and for combined, `parents_worse = []`; combined improves 4 parents (`4468919_trimmed`, `4471586`, `4475604`, `4483046`) and leaves 2 unchanged (`4474955`, `4482968`).

## 4. Fires on digit texts

| View | Changed chunks | Occurrences | Changed chunks per parent | Text sources of changed chunks |
|---|---:|---:|---|---|
| `finance_acronym_view` | 3 | 3 | `4471586`: 1, `4475604`: 2 | streaming 2, final_pass_whole 1 |
| `ticker_consensus_view` | 8 | 11 token rewrites | `4468919_trimmed`: 5, `4483046`: 3 | streaming 3, final_pass_whole 4, fallback_whole 1 |
| `chunk_boundary_view` | 1 | 1 boundary join | `4468919_trimmed`: 1 | fallback_whole 1 |
| **combined** | **12** | **15** | `4468919_trimmed`: 6, `4471586`: 1, `4475604`: 2, `4483046`: 3 | streaming 5, final_pass_whole 5, fallback_whole 2 |

**Overlapping fires:** 0 chunks changed by multiple views (combined set = union = 3 + 8 + 1 = 12 chunks).

### Exact changed chunks

**`finance_acronym_view` (3 chunks):**
- `4471586` c41 (streaming): `P and L` → `P&L` (OASR parent −3)
- `4475604` c0 (final_pass_whole): `Q and A` → `Q&A`
- `4475604` c7 (streaming): `Q and A` → `Q&A` (4475604 OASR parent −2)

**`ticker_consensus_view` (8 chunks, 11 token rewrites):**
- Parent `4468919_trimmed` (5 chunks, 8 rewrites; **parent OASR net 0: 126 → 126**):
  - c5 (streaming): `GAP` → `GDP`
  - c8 (streaming): `EBTA` → `BTA`, `EBDA` → `BTA`
  - c23 (streaming): `EBTA` → `BTA`
  - c27 (final_pass_whole): `FTA` → `BTA`, `FBTA` → `BTA` (×2)
  - c29 (final_pass_whole): `LBDA` → `BTA`
- Parent `4483046` (3 chunks, 3 rewrites; **parent OASR −3: 305 → 302**):
  - c26 (final_pass_whole): `HDDN` → `HDD`
  - c27 (fallback_whole): `HDDN` → `HDD`
  - c41 (final_pass_whole): `HDDIN` → `HDD`

Note: on digit texts the parent-scoped ticker consensus finds a larger one-edit component in `4468919_trimmed` (`BTA` count 4, `EBTA` 2, `FBTA` 2, `EBDA` 1, `FTA` 1, `LBDA` 1; also `GDP` 2 vs `GAP` 1) and rewrites 8 occurrences there; OASR-wise that parent is unchanged (net 0 edits). The −3 ticker gain comes from the `4483046` HDD rewrites.

**`chunk_boundary_view` (1 chunk):**
- `4468919_trimmed` c33 → c34 (c33 `fallback_whole`): c33 ends `"...a total debt of four points."`, c34 starts `"zero billion pesos..."` → c33 ends `"...a total debt of four point"` (join makes `four point zero billion` = 4.0 billion). OASR parent −3 (`126 → 123`).

**Combined:** all 12 chunks above (15 rewrite occurrences total: 3 acronym + 11 ticker + 1 boundary), no chunk changed by two views.

## 5. Baseline effective rows cross-check (same function)

Rows: `results/regression/earnings22_aa_v1/chunks.jsonl.gz` (341 chunks, 6 parents).

| Condition | OASR pooled % | OASR dw % | OASR edits (Δ) | I/D/S | Legacy pooled / dw % | Legacy edits | Frost pooled / dw % | Frost edits | Fires (chunks / occ) | Parents worse |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| baseline raw | 7.64484 | 7.66277 | 1177 (0) | 159/323/695 | 8.06054 / 8.06447 | 1241 | 13.12481 / 13.04362 | 2140 | — | — |
| baseline + all views | **7.57340** | **7.59015** | **1166 (−11)** | 153/323/690 | 7.98909 / 7.99186 | 1230 (−11) | 13.08801 / 13.00707 | 2134 (−6) | 7 / 8 | none |

- Matches the known combined baseline anchor **7.5734% / 7.5902% (1166 edits)** exactly (`matches_known_combined_7.5734_7.5902 = true`); raw baseline also matches 7.64484 / 7.66277 (1177 edits).
- Fires on baseline: acronym 3 chunks/3 occ (`4471586` c41, `4475604` c0, c7); ticker 3 chunks/4 occ (`4468919_trimmed` c5 `GAP→GDP`; `4483046` c26 `HDDIN→HDD` ×2, c27 `HDDN→HDD`); boundary 1 chunk/1 occ (`4468919_trimmed` c33); combined 7 chunks/8 occ; 0 overlapping chunks.
- Baseline per-parent OASR: `4468919_trimmed` 148→145 (−3), `4471586` 206→203 (−3), `4474955` 150→150 (0), `4475604` 52→50 (−2), `4482968` 299→299 (0), `4483046` 322→319 (−3); no parent worse.

## 6. Verdict

**MEASURED PASS (accuracy):** On the same end-to-end `final_pass=digit` chunk texts, applying `chunk_boundary_view([finance_acronym_view(t) for t in ticker_consensus_view(texts)])` per parent reduces official OASR from **7.18368% pooled / 7.20292% dw (1106 edits)** to **7.11224% pooled / 7.13030% dw (1095 edits)**: **−11 edits, −0.07145 pp pooled, −0.07262 pp dw**, legacy 1158→1147 (−11), frost 2225→2219 (−6), **no parent worse** (4 better, 2 unchanged). All three views fire on digit texts (12 chunks changed, 15 rewrite occurrences, 0 overlapping chunks); ticker fires 8 chunks on digit vs 3 on baseline because of parent-scoped `BTA`-component rewrites in `4468919_trimmed` that are OASR-net-neutral there, while the ticker −3 comes from `4483046` HDD fixes. The same function reproduces the known baseline combined anchor 7.5734 / 7.5902 (1166 edits). No AA-WER v2.2 claim.
