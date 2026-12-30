# Exp 3A stages 2–3 — Q32/A96 and Q24/A48 (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`results/exp3a_cone_q32a96.json` (69 rows, verdict KILL), `results/exp3a_cone_q24a48.json`
(69 rows, verdict DIAGNOSTIC — 12-layer partial-cone comparator only). Corpus: canaries + long27 +
30 Libri90 utts, same aligned-running-mel whole-file reference as stage 1.

## All geometries at once

| Geometry | stream WER | same-mel whole WER | stream−whole (DERIVED) | whole-token exact | hidden cos (all / known clips) | enc RTF |
|---|---|---|---|---|---|---|
| U24 streaming control | 8.5674% | 2.2940% (u24 whole) | +6.2734 pp | — | — | 0.1499 |
| Q16/A96 | 2.4813% | 2.3408% | +0.1404 pp | 0.536 | 0.9216 / 0.9267 | 0.2453 |
| **Q32/A96** | **2.2940%** | 2.3408% | **−0.0468 pp** | 0.652 | 0.9510 / 0.9465 | **0.1734** |
| Q24/A48 (partial cone) | 2.4813% | 2.3408% | +0.1404 pp | 0.420 | 0.8901 / 0.9357 | 0.1360 |

## Verdicts

- **Q32/A96 is the best streaming operating point measured in this sprint**: WER 2.2940% on the
  mixed corpus, 1 collapse, 0 collapses on the known-collapse clips, and it *matches or beats* its
  same-mel whole-file reference (−0.047 pp) while running at enc RTF 0.173 (only ~16% above U24).
- **But the exact-cone U5 gate still fails everywhere**: final-hidden cosine on known-collapse
  clips = 0.9465 (Q32) / 0.9267 (Q16) / 0.9357 (Q24), all below the required 0.96; whole-token
  exact rates are 0.42–0.65, not 1.0. So "A96 ⇒ exact offline equivalence" is **not confirmed**
  even at Q32 — the output is close and often better, not bit-exact.
- Q24/A48 is a partial-cone comparator (0 full-cone chunks) with the same WER as Q16/A96 and worse
  hidden alignment (0.890); it adds no exactness benefit.

## Caveats (important for interpretation)

- The `--with-offline` reference uses the **geometry-aligned running-normalizer mel**, so whole-file
  WER is not identical across geometries (u24 whole 2.2940% vs others 2.3408%): part of the
  stream-vs-whole delta reflects the normalizer release schedule, not only the attention cone.
  The full-Libri int8 anchor (2.4471%) uses utterance normalization and is not paired.
- The Q32 KILL verdict is on the U5 hidden-cosine gate (plus the separate-run control fields being
  absent), **not** on accuracy — accuracy and collapse behaviour are the best measured here.
- Promotion candidate ranking for the full-Libri gate (pending user permission): **U24H14** and
  **Q32/A96** are the two accuracy candidates; Q32/A96 costs ~16% more encoder RTF than U24 on this
  corpus, H14 was *faster* than U24 on Libri90.
