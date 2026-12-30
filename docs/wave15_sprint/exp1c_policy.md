# Exp 1C — Progressive Commit / Micro-LocalAgreement / Anti-Flicker

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Implemented a standalone, standard-library-only policy for Exp 1A/1B speculative token records. It maintains per-utterance committed and mutable-preview transcripts, commits the held-back LCP of the last K consecutive provisional tails, folds settled spine deltas without duplication, rejects provisional un-commits (and raises `SpineConflictError` for contradictory spine overlap), debounces preview replacements/deletions, enforces per-token and whole-window rewrite budgets, exposes the requested counters plus diagnostic counters, supports reset and direct Exp 1B record adaptation, joins SentencePiece `▁` pieces with Frost's exact rule, and provides a pure `fold_committed_spine` passthrough that preserves token records and object identity. Authoritative agreement/spine commits are never blocked by preview anti-flicker budgets; any visible correction is still counted. **MEASURED (pure units only):** `python -m pytest tests/test_local_agreement.py -q` completed with **23 passed in 0.53 s**. No ORT/model inference, heavy lock, package installation, benchmark, commit, or push was performed; token-survival and real replay flicker rates remain **not measured**.

## Files

- `frost/stream/local_agreement.py` — new policy module (no numpy/ORT imports).
- `tests/test_local_agreement.py` — new pure unit suite, 23 tests.
- `%LOCALAPPDATA%\Temp\opencode\wave15\exp1c_policy.md` — this report.

## Parameter choices

| Parameter | Default | Basis / status |
|---|---:|---|
| `k` | 2 | Plan LA-2 operating point; plan sweep remains `{1,2,3}`. Selecting it as the default is **HYPOTHESIS** pending replay. |
| `holdback_tokens` | 1 | Middle of plan sweep `{0,1,2}`; exact operating point is **HYPOTHESIS** pending replay. |
| `min_stable_ticks` | 2 | **HYPOTHESIS**; two 320 ms MT-KV ticks = 640 ms candidate stability before an ordinary preview rewrite. |
| `max_rewrites` | 2 | **HYPOTHESIS**; maximum rewrites per frame/token slot inside each trailing window. |
| `rewrite_window_ticks` | 8 | **HYPOTHESIS**; eight 320 ms ticks = 2.56 s sliding accounting window. |
| `max_window_rewrites` | 4 | **HYPOTHESIS**; maximum total mutable-preview rewrite batches per window, including changes to different token slots. |

`commits` counts nonempty agreement/spine commit batches (including spine confirmations); `new_committed` in each snapshot counts newly visible committed tokens. `preview_chars` and `committed_chars` are current rendered lengths; rewrite/failure counters are cumulative until reset.

## Test result

```text
.......................                                                  [100%]
23 passed in 0.53s
```
