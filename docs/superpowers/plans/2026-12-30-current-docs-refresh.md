# Current Docs Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give Frost a short, accurate open-source README and current guides while preserving older U24/research material as clearly labelled history.

**Architecture:** Move complete dated documents with `git mv` so provenance follows them, label them as historical, then replace only the current-facing paths with concise plain-language guides. No code, model, UI, or evaluation behavior changes.

**Tech Stack:** Markdown, Git, existing committed JSON evidence.

**Spec:** `docs/superpowers/specs/2026-12-30-current-docs-refresh-design.md`

## Global Constraints

- Do not delete historical reports, results, or research records.
- Do not call U24 the best/default overall path in current guides; describe it only as the earlier baseline.
- Use only committed measurements: full DEVL-final OASR WER 2.0795%, stable 5.2409%; paced22 stable 5.7416%, final 2.2329%; corrected full total compute RTF 0.2670; paced EOS p50 722 ms, p95 1328 ms.
- Keep timing labelled model-clock where applicable and CER labelled a diagnostic.
- Root README target: roughly 100–180 lines, plain language, no badge wall, no internal temp paths, no obsolete benchmark dumps.

## Review Focus

- A moved historical page must retain its original content and get the historical banner without corrupting its H1.
- A stale "U24 default/best" claim must not survive in any current guide.
- README links and relative paths must resolve from their file locations.
- Numbers in current guides must match `results/frost_full_libri_devl_combined.json`.
- Historical research mention of U24 must never be rewritten as if it measured the current DEVL system.

---

### Task 1: Preserve and label historical documentation

**Files:**
- Rename: `README.md` → `docs/history/U24_STREAMING.md`
- Rename: `docs/CHECKPOINT_STATE.md` → `docs/history/CHECKPOINT_STATE_2026-12-21.md`
- Rename: `docs/RANKING_AFTER_FULL_LIBRI.md` → `docs/history/RANKING_U24_AFTER_FULL_LIBRI.md`
- Rename: `docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md` → `docs/history/AGENT_HANDOFF_PACK_2026-12-29.md`
- Create: `docs/HISTORICAL.md`
- Modify: dated markdown files under `docs/` mentioning U24 or earlier-stage decisions, except the current guide paths named in Task 2.

**Interfaces:**
- Consumes: existing historical markdown files.
- Produces: moved historical pages, a short archive index, and one fixed historical banner used by Task 2 links.

- [ ] **Step 1: Move complete historical documents with provenance**

Use `git mv` for the four files. Do not edit their measurements. Add the banner directly below each H1:

```markdown
> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.
```

- [ ] **Step 2: Create the historical index**

Write `docs/HISTORICAL.md` grouping links into: legacy U24 system, Q8/A6 dual-state research, and wave/research reports. Explain that these pages are dated records and point to the current README/checkpoint first.

- [ ] **Step 3: Label dated pages that still discuss U24 or earlier research stages**

Audit markdown under `docs/`. For pages outside the Task 2 current guides, `docs/HISTORICAL.md`, and active `docs/superpowers/{specs,plans}` pages, insert the same historical banner below the H1 when they mention U24 or present an earlier stage as current/best. Do not alter body measurements.

- [ ] **Step 4: Verify history preservation and banner coverage**

Run a generated audit script that checks: `README.md`, current checkpoint/ranking/handoff paths are absent until Task 2; moved originals exist with banners; every non-current docs markdown mentioning U24 has the banner; no body lines from moved files were removed. Run `git diff -M --stat` and `git diff --check`.

- [ ] **Step 5: Commit history preservation**

Stage only moved/labelled historical files and `docs/HISTORICAL.md`; commit as `archive legacy U24 documentation`.

### Task 2: Write the short README and current guides

**Files:**
- Create: `README.md`
- Modify: `PRODUCT.md`
- Create: `docs/CHECKPOINT_STATE.md`
- Create: `docs/RANKING_AFTER_FULL_LIBRI.md`
- Modify: `docs/frost_dual_state_preview/LIVE_SERVER.md`
- Modify: `docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md`
- Create: `docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md`
- Add: spec and this plan.

**Interfaces:**
- Consumes: Task 1 historical paths/banner; committed v2 result JSON values.
- Produces: current project front door and current guides linked from the README.

- [ ] **Step 1: Write the README from scratch**

Cover, in 140–180 lines: what Frost is; current recommended mode and live console; model requirements and start command; mode selector; full/paced result table; short explanation of preview/committed/final and DEVL EOS; current docs map; historical archive link; focused tests; real limitations; license. Remove badge wall, old U24 benchmark dumps, internal machine paths, and research jargon.

- [ ] **Step 2: Rewrite current guides in plain language**

Keep useful current detail while removing stale U24 defaults and research prompt noise:
- `PRODUCT.md`: users, product purpose, current capability/evidence, non-goals.
- `docs/CHECKPOINT_STATE.md`: current model/runtime/modes, full/paced metrics, corrected timing, safety, artifacts, limits, link to archived checkpoint.
- `docs/RANKING_AFTER_FULL_LIBRI.md`: what is measured, comparison only to same-model offline/final parity and stable streaming, no unsupported peer ranking, explicit unknown multi-domain/leaderboard.
- `docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md`: full/paced headline first, locked Pareto evidence, browser default vs API default, links.
- `docs/frost_dual_state_preview/LIVE_SERVER.md`: keep runtime contract, API/events, browser selector, verification evidence, limits; humanize stale claims.
- `docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md`: short developer handoff for the current branch, tests, artifacts, constraints, and historical archive pointer; no internal temp prompts.

- [ ] **Step 3: Verify current-guide claims and links**

Run the generated docs audit: README 140–180 lines; all local markdown links resolve; required current numbers match `results/frost_full_libri_devl_combined.json`; no stale total RTF `0.27656`, no "U24 default/best" in current guides; all moved-history links resolve; `git diff --check`. Run focused docs-display tests only if HTML/docs parser tests exist; report full pytest collection failures separately.

- [ ] **Step 4: Commit current docs**

Stage only Task 2 files and commit as `rewrite README for the DEVL live system`.

### Task 3: Independent review, final verification, push

**Files:**
- Verify only; fix current docs if review finds inaccuracies.

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces: reviewed docs branch pushed to origin.

- [ ] **Step 1: Request independent docs review**

Provide the spec, this plan, `git diff` from starting commit, and the committed result JSON. Ask for concrete inaccuracies, broken links, stale U24 guidance, deleted-history risk, and tone/verbosity issues only.

- [ ] **Step 2: Fix verified findings**

Address only verified inaccuracies or broken links, rerun the docs audit, and commit any fixes.

- [ ] **Step 3: Push and report**

Push `frost-dual-state-streaming` to its existing origin. Report commits, README summary, preserved-history paths, verification results, and any known unrelated test-collection failures.
