# Phase 2 Report — Decoder stack on whole-file logits (B0b)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate G2 verdict: PASS (narrow) via word-spotter; LM component FAILED and disabled.**
Frozen config: prefix beam (alpha=0) + CTC-WS boost=5. LM alpha>0 rejected on dev.

## What ran
- `frost/decode/prefix_beam.py` — CTC prefix beam (log-space, frame pruning
  logp>log(1e-4), blank-skip >0.999, optional LM word-completion scoring).
  Unit tests incl. LM-flip synthetic (42→49 tests total, all pass).
- `frost/decode/lm.py` — trigram backoff LM built from repo doc texts only
  (FROST_COMPLETE, V2/V3 specs, CONTEXT_WINDOW, MODEL_RANKING, PHASE1;
  vocab 1569 — documented small pilot corpus, not a general LM).
- `frost/decode/hotwords.py` — TECH_PACK (15 entries, variants per entry),
  greedy longest-match piece tokenization (38 paths in EN vocab).
- `frost/decode/ctc_ws.py` — span forward-scoring spotter (boost/margin),
  greedy word spans from frame ids.
- `experiments/b0b_decode.py` dev grid (VM solo, load ~0.0–0.7):
  `results/b0b_devgrid.json`; frozen test run (alpha=0, boost=5):
  `results/b0b_test.json`. One normaliser (`frost.wer`) throughout.

## Results (dev = clip1 + Monsoon dev5; test = Monsoon test5, frozen params)

| Config | Dev WER (5 clips) | Test WER (5 clips) | Clip1 entities correct (of 6) | False accepts |
|---|---|---|---|---|
| greedy (A2) | 14.81% | 12.88% | 1 (DDR substring) | 0 |
| beam α=0 | **11.11%** | 12.88% | 1 | 0 |
| beam+LM α=0.3 | 14.81% | — | 2 (+UIs) | 0 |
| beam+LM α=0.7 | 25.93% | — | 1 | 0 |
| beam+LM α=1.0 | 62.96% | — | 1 | 0 |
| greedy+WS boost5 | 14.81% | — | **3 (+MediaTek Pentonic, +Loomio)** | **0** |
| greedy+WS boost10 | 16.05% | — | 2 | 2 |
| greedy+WS boost20 | 82.72% | — | 3 (forced) | 58 |
| **chosen (beam α=0 + WS b5)** | (combined logic, see below) | **12.88%** | — (dev clip) | **0** |

Notes: combined chosen config applies WS acceptance on greedy spans; when WS
fires it replaces beam text with WS-corrected greedy text (span-alignment
limitation documented in script). On test5 WS never fired and beam==greedy
outputs, hence identical WER. Beam's dev gain (−25% rel) did **not** replicate
on test5 (0.0) — small-n (5 clips) noise; treat beam gain as unproven.

## Gate H1 evaluation
- Entity recall: clip1 1/6 → 3/6 with WS boost5 (**+200% rel**, gate +30% ✓,
  n=6 entities — tiny sample, stated plainly).
- Non-hotword WER: WS b5 dev WER == greedy (14.81%) ✓ (≤ +2% rel).
- False accepts: 0 at boost5 on dev+test ✓ (≤2%).
- **LM: FAILED.** Any α>0 degraded dev WER (α0.3 tied greedy but lost beam gain;
  α0.7/1.0 catastrophic). Frozen α=0. LM kill rule for this corpus applies;
  revisit only with a real general-English corpus (P2 corpus upgrade, not tuning).

## Quick win (spec §9) — status: IMPLEMENTED, MEASURED WORSE, not production
Logit drop-in landed in `EnglishVadSegmentSession` (beam + CTC-WS per segment,
`from_en_vad_logit`, server `FROST_EN_DECODER=logit` opt-in) and benched with
Parakeet-110M on Monsoon×20: **WER 9.63% @ RTF 0.314** vs sherpa-text session
**7.93%** (`results/engine_envadlogit_parakeet_monsoon20.json`). The torch
frontend tax (+~2 pts, see P1) outweighs beam+WS gains. Production default
stays sherpa-text; revisit after the kaldi-exact frontend (P3 C2) closes parity.

## Next step
P3 streaming shell (grid windows, frontend N0/N1/N2 incl. kaldi-parity fix,
edge profile, fusion F0/F2/F3, frontier controller, emitter, telemetry),
starting with `frontend/raw_mel.py` + `windows/grid.py` + edge profile.
