# Phase 3 — Tail-recompute experiments (measured 2026-12-13, VM)

## Per-layer tail recompute (`frost/tail_encoder.py`)

Manual replica of transformers v5 WhisperEncoderLayer (pre-norm) with
per-layer state caching: positions older than horizon H are locked,
only tail queries recompute through each layer (K/V over all positions).

**Equivalence check passed exactly:** H=None (never lock) reproduces the
stock encoder output bit-for-bit (maxdiff 0.0) on every utterance tested.

Results (Monsoon×10 valid, whisper-tiny, greedy; `results/tail_tiny12.json`):

| H (enc frames) | WER (tail) | vs offline 13.14% | mean positions/push |
|---|---|---|---|
| 0 | 0.6992 | collapse | 0.86 |
| 50 (1 s) | 0.1695 | +29% rel | 0.89 |
| 100 (2 s) | 0.1737 | +32% rel | 0.91 |
| 250 (5 s) | 0.1695 | +29% rel | 0.96 |
| None | 0.1314 | = offline (exact) | 1.00 |

Findings:
- Per-layer freezing **fails the +10% rel-WER gate** at all tested horizons —
  materially worse than final-layer assembly at the same H (13.56% at H=100
  in the stale simulation). Cause: mixed-age K/V across layers — each
  position's deeper-layer state is computed from shallower states that were
  frozen at different times (staleness compounds with depth; bad news for a
  17-layer IndicConformer).
- **Pad tax:** Whisper's fixed 1500 positions mean the tail always includes
  ~800 pad-region positions on short clips → only ~9% position saving at
  H=100 on 14 s audio. Savings would grow on long-form (lock → up to 1400),
  but the WER gate already fails.

## Assembly-form stale test, Whisper-base (n=5 valid, Monsoon×6 requested)

`results/stale_horizon_base6.json`, peak RSS 535 MB (full base fits):

| H | WER |
|---|---|
| 0 | 0.6522 (collapse) |
| 25 (0.5 s) | 0.0761 |
| 50 / 100 / 250 | 0.0870 |
| None (offline) | 0.0870 |

Assembly-form freezing (each position's final output taken from one
consistent prefix run when it aged past H) matches offline from H=25 —
**state consistency, not horizon length, is the operative variable.**
An implementable engine approximating assembly must recompute a consistent
window (embeddings → all layers over [t-W, t] with snapshot K/V for the
frozen prefix), not freeze states layer-by-layer independently. That
design + its cost model is the next Phase-3 step; for Whisper the pad tax
caps savings on short audio regardless.

## IndicConformer (.nemo) status

HF token received from user, stored only at VM `~/.cache/huggingface/token`
(600). Token valid (whoami 200). Repo tree confirms
`indicconformer_stt_hi_hybrid_rnnt_large.nemo` (523,192,320 B) but resolve
returns 404 → **gated access not yet granted to this account**. User action
required: open the repo page logged into the token-owning account and click
"Agree and access repository". Download + config/density probe follows
automatically after grant. (`scripts/hf_check.py` re-verifies in seconds.)
