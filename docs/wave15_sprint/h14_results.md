# H14 follow-up — long-47 and Libri90 (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp2e_negative_control.py --arms h14` on long-47 and Libri90
(`results/exp2e_h14_long47.json`, `results/exp2e_h14_libri90.json`, 2026-12-23 18:12–18:14).

| Corpus | H14 WER | collapses | empty hyps | blank join fraction | e2e RTF | arm verdict |
|---|---|---|---|---|---|---|
| canaries (12) | 2.8037% | 2/12 | 0 | 0.124 | 0.144 | FAIL (any-collapse criterion; 0 kill-key events) |
| long-47 | **2.4185%** | **1/47** | 0 | 0.0998 | 0.151 | FAIL (1 collapse) |
| Libri90 | **2.3577%** | **0/90** | 0 | 0.1267 | 0.139 | **PASS** |

- **Libri90: 2.3577% vs U24's 2.5302%** on the same 90 utterances (41 vs 44 edits / 1,739 words,
  DERIVED −0.1725 pp, −3 edits) **and zero collapses**. This is the first configuration in the
  next-frontier execution that is *more accurate than U24* on Libri90 rather than merely equal.
- Long-47 (the collapse-stress set): 2.4185% with a single collapse — a large improvement over the
  collapse-afflicted U24 behaviour on this set, but not collapse-free, so the harness's strict
  any-collapse verdict stays FAIL.
- No pre-registered kill-key events on any corpus (`h14_kill_events=[]` everywhere).
- Mechanism: chunk-0 A16 + mean-halo warmup, then steady A24 zero-pad. Committed text (not a
  preview) is what improved; this is orthogonal to MT-KV and can compose with it later.

## Promotion status
**Candidate, not yet promoted.** Before becoming a default/profile: full-LibriSpeech run (gates:
effective WER ≤ 2.73429% rescue baseline, 0 regressions on non-collapse utts, fallbacks/rescue
counts), an Earnings22 check, and integration as a named `STREAM_CONFIGS` preset with unit tests.
Pytest checkpoint after all Wave-15 harnesses: **282 passed** (2:32).
