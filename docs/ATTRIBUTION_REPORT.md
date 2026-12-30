# P0 Attribution Report — model error vs decoder error vs wrapper error

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate G0 verdict: PASS (completeness) with a NEGATIVE rescuability result.**
A0/A1 measured rows and the rescuability table exist below. The scientific
verdict is unfavourable to the planned hotword fix on clip 1: most correct
entity paths have near-zero probability under the frozen acoustic model.

## Method (exact commands, all VM solo, load ~0.00 at run start)

```bash
# JARGON v0 manifest (local builder; refs from dataset, clip1 ref=null pending human)
python scripts/build_jargon_v0.py

# Ladder A0/A1 (VM)
PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
  experiments/attribution_ladder.py --manifest data/jargon/manifest.json \
  --out results/attribution_ladder.json

# Rescuability v1 (whole-token probes) + v2 (piece paths)
PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
  experiments/rescuability_probe.py --wav /tmp/testing_video_english_16k.wav \
  --out results/rescuability.json
PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
  experiments/rescuability_paths.py --wav /tmp/testing_video_english_16k.wav \
  --out results/rescuability_paths.json
```

Result files: `results/attribution_ladder.json`, `results/rescuability.json`,
`results/rescuability_paths.json`. Normaliser: `frost.wer` everywhere.

## Ladder rows (A0 session vs A1 offline greedy, same parismita-en model)

Monsoon subset (10 clips, dataset references; corpus WER over the 10):

| Rung | Corpus WER |
|---|---|
| A0 v1 EN VAD session | 0.1315 |
| A1 whole-file offline greedy | 0.1174 |
| **Wrapper cost (A0−A1)** | **+1.41 pts** |

Per clip A0/A1: 0000 .500/.500 · 0001 .157/.157 · 0002 0/0 · 0003 **0/.111**
(session better) · 0004 .308/.308 · 0005 0/0 · 0006 .091/.030 · 0007 .073/.073 ·
0008 .214/.167 · 0009 0/0. Wrapper cost concentrates in 2 clips; most clips are
identical between session and offline — the session is not the entity-error source.

Clip 1 (`testing_video_english_001`, 43.4 s, ref=null pending human correction):
both A0 and A1 already contain `miniial/mini ity`, `U eyes`, `fifty word`,
`GVI/GVDDR`-family, `Lumo/Lomio`. **All headline entity errors exist at A1**
(whole-file offline greedy) → model + greedy-decoder error, wrapper exonerated
for entities (consistent with spec §1 R2).

## Rescuability (clip 1, per wrong entity)

Whole-word correct tokens (`▁LED`, `▁UI`, `▁50`, `▁Media`, `▁Pentonic`,
`▁Loomio`) are **absent from the 1024-BPE vocab** — measured at piece-path level:

| Entity (wrong form) | Correct piece path | Piece max-probs over span | Geo-mean | Verdict |
|---|---|---|---|---|
| LED (`ity`, conf 0.763) | `▁le`+`d` | 0.0002, 0.0006 | 0.0003 | **Not rescuable** |
| UIs (`U eyes`) | `▁`+`u`+`is` | 0.0016, 0.0014, 0.020 | 0.0036 | **Not rescuable** |
| 50-watt (`fifty word`) | `50` missing from vocab; `▁wa`+`t`+`t` | —, 0.040, 0.103, 0.103 | 0.025* | **Not rescuable as spelled digits** (model vocab has no digit tokens; numbers arrive as words) |
| MediaTek (`media te`) | `▁me`+`d`+`ia`+`te`+`k` | 0.86, 0.84, 0.96, 0.0016, 0.0 | ~0.0004 | **Not rescuable** (`te`/`k` ≈ 0) |
| Pentonic (`pentonic se`) | `▁p`+`ent`+`on`+`ic` | 0.76, 0.46, 0.97, 0.99 (in its span) | — | **Already acoustically correct** — casing/view-layer issue, not hotwords |
| Loomio (`Lumo`) | `▁lo`+`om`+`i`+`o` | 0.012, 0.024, 0.086, 0.967 | 0.070 | **Marginal** — only entity where biasing has a plausible path |

\* geo over in-vocab pieces only; `50` has no token at all.

## Verdict

1. **Wrapper error is small** (+1.41 pts corpus on the subset; entities pre-exist at A1).
2. **Decoder error is the lever speculated in §1 R1 — but rescuability says the
   acoustic model gives the correct paths ~zero probability** for LED/UIs/50-watt/
   MediaTek on this clip. CTC-WS/LM biasing would need extreme boosts → false-accept
   risk dominates. Expect H1 (entity recall +30% rel) to **fail on this clip** unless
   the SCL pronunciation-variant paths (V3 I5) find spoken forms the model *does*
   probablise (e.g. letter-spelled "el-ee-dee" as in the spec example).
3. **Model error dominates.** Per spec §6/P4, the Tier-S model bench (Parakeet
   TDT-CTC 110M int8 heads check, Moonshine window-level) becomes the priority
   after P1 parity — a different acoustic model may simply hear these entities.
4. ORT-direct greedy (Hindi fb/win) differed from sherpa greedy by one entity
   spelling (`Lumo` vs `Lomio`) — frontend parity is near-exact but not bit-exact
   on this clip; P1 gate G1 (≥99.5% token match on Monsoon×20) adjudicates.

## JARGON v0 limitations (honest)

- Clip 1 has **no human reference** (agent cannot listen); entities annotated from
  measured v1 errors. WER for clip 1 remains unmeasured until a human corrects it.
- Monsoon clips are general Indian-English regression material with dataset
  references, **not** tech jargon; entity annotations are clip-1-only.
- Dev/test split is by clip index within one corpus (weak split) — parenting by
  source video applies once real jargon clips are added.
