# Exp 3A (stage 1) — Q16/A96 exact-cone vs U24 control (MEASURED, KILL on U5 hidden gate)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp3a_exact_cone.py --geometries q16a96,u24` on canaries + long27 + 30 Libri90 utts
(69 rows per geometry; `results/exp3a_cone_q16a96_u24.json`).

## What improved (a lot)

| Metric | Q16/A96 | U24 control |
|---|---|---|
| WER (69 mixed clips) | **2.4813%** | 8.5674% |
| collapses | **1** | 6 |
| known-collapse clips (1455, 1790) | **0 collapses** | — |
| stream-minus-whole-file WER | **+0.1404 pp** | +6.2734 pp |
| whole-file same-mel WER | 2.3408% | 2.2940% |
| enc RTF | 0.2453 (within 0.36 budget) | 0.1499 |
| stream WER vs offline int8 anchor | 2.4813% | — |

The A=96 lookahead removes almost all of U24's collapse-driven error on this corpus (−6.09 pp,
−5 collapses), and its streaming output is close to whole-file offline (+0.14 pp).

## Why the verdict is still KILL

The experiment's pre-registered **U5 exact-cone hidden-alignment gate** fails:
`u5_final_cos_ge_0_96_on_known_clips = false` — final-hidden cosine on the known collapse clips is
**0.9267 mean** (< 0.96 required), with `stream_minus_whole_wer_pp = +0.1404` (the 0.00 pp offline
goal is not met; whole-token exact rate 0.536). All other pass criteria held (paired control
complete, known-clip coverage and zero collapses, no new collapse, WER drift, RTF ceiling,
full-cone chunks observed).

**Interpretation:** A=96 is a genuinely better *streaming accuracy* operating point on collapse-
prone audio, but the "exact 24-layer conv-cone ⇒ exact offline equivalence" hypothesis is **not**
confirmed — hidden states and token streams still differ from whole-file offline. Q32/A96 and
Q24/A48 stages are queued next; Q24/A48 is explicitly a 12-layer partial-cone comparator only.
