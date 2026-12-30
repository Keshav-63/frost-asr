# Current docs refresh design

Date: 2026-12-30
Status: Approved (2026-12-30)

## Intent

Give the repository an open-source-quality entry point centred on the measured `Q8A6_DEVL_utt` dual-state system and localhost console, without discarding useful legacy documentation or research provenance.

## Goals

- Rewrite `README.md` as a conventional project front door, roughly 100–180 lines:
  - A plain description of Frost and the current recommended path.
  - Quick start: requirements, model-directory layout, live-server command, URL, and mode selector.
  - One compact results table covering full LibriSpeech and paced22.
  - A short explanation of preview, committed, and final text.
  - A documentation map split into current guides and historical records.
  - Tests, verified limits, and license.
  - No badge wall, internal paths, research jargon, old benchmark command dumps, or obsolete U24 claims.
- Preserve older detailed material rather than deleting it:
  - Move the current README's legacy U24 details into `docs/history/U24_STREAMING.md`.
  - Move the dated `CHECKPOINT_STATE.md` content to `docs/history/CHECKPOINT_STATE_2026-12-21.md`.
  - Move the dated U24 peer ranking to `docs/history/RANKING_U24_AFTER_FULL_LIBRI.md`.
  - Move the internal research-agent handoff prompts to `docs/history/AGENT_HANDOFF_PACK_2026-12-29.md`.
- Replace those current-facing paths with concise, plain-language guides:
  - `PRODUCT.md`
  - `docs/CHECKPOINT_STATE.md`
  - `docs/RANKING_AFTER_FULL_LIBRI.md`
  - `docs/frost_dual_state_preview/LIVE_SERVER.md`
  - `docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md`
  - `docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md`
- Keep useful current detail: runtime contract, live API/events, locked-evaluation definition, full and paced results, correct v2 timing, and real limitations.
- Add `docs/HISTORICAL.md` as a short map of legacy/research records. Add one consistent historical note to dated markdown files that present U24 or an earlier research stage as current/best; keep their measurements unchanged.
- Keep limitations explicit: model-clock timing is not acoustic alignment, OASR-normalized CER is a diagnostic, paced22 had late feeds, always-on EOS adds Stop latency, and no official multi-domain leaderboard submission exists.

## Non-goals

- No model, runtime, UI, or evaluation behavior changes.
- No deletion of historical reports, benchmark results, or raw evidence.
- No rewriting of dated measurements to match current results.
- No unsupported cross-model ranking claims.

## Approaches considered

1. **Open-source-style current docs with preserved history — selected.** Clean short front door, practical current guides, dated material moved or labelled history instead of deleted.
2. **Refresh in place without moving old detail.** Less file churn, but old U24 README/checkpoint text would either be lost or make current guides too long.
3. **Aggressive prune.** Cleanest tree, but destroys useful provenance and negative results.

## Content rules

- Plain, short paragraphs; tables only where numbers are clearer than prose.
- Explain what works, what it costs, and what is unverified.
- Name modes literally (`Q8A6_DEVL_utt`, `Q8A6_dual_preview`) without marketing labels in technical descriptions.
- Describe U24 only as the earlier stateful baseline; never as the best overall default.
- Historical pages begin with one fixed note directing readers to the current README and checkpoint.
- Current guides may be shorter than before, but must not drop useful operational contracts or verified evidence.

## Verification

- Confirm every current guide agrees with committed v2 result JSON values.
- Confirm no current-facing guide calls U24 the best/default overall path.
- Confirm dated pages moved to history and all dated markdown files mentioning U24 carry either current-status context or the historical note.
- Confirm README links resolve and README length stays near the target.
- Use `git mv` where moving complete documents so provenance follows the file.
- Report repository-wide pytest collection failures separately from markdown checks; no model test is required for markdown-only changes.
