# Phase 1 Report — English logit path

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate G1 verdict: FAIL on strict ≥99.5% token match (95.6% measured);
PASS via the spec's documented-explained-difference clause, with a measured
frontend WER tax of +1.98 pts that P3 frontend work must eliminate.**

## What ran
- Frontend artifact extracted from Hindi `.nemo` on VM (`scripts/extract_frontend.py`
  → `~/stt-research/models/frontend_hi.pt`, sha256 `42abd24d…ee9`, fb `[1,80,257]`,
  window `[400]`, reload `torch.equal=true`; `results/frontend_hi_artifact.json`).
- `frost/context_engine.py` generalized: `offset/blank_local/class_slice/subsampling/
  frontend_path` params (Hindi defaults byte-identical), grid-alignment validation,
  certificate subsampling/frame_s/offset keys. `frost/engine.py`: `from_en_context_window`
  + passthrough kwargs on `from_indic_context_window`. Hindi callers unchanged
  (39 unit tests pass incl. EN collapse/grid tests).
- Smoke (`experiments/en_ctxwin_smoke.py`): EN ctxwin session (whole-file window)
  final text **exactly equals** sherpa offline text on long_en3.wav (285 chars).
- Parity (`experiments/en_greedy_parity.py`, Monsoon×20, tokens normalised for
  sherpa leading-space vs `▁` formatting): **aggregate token match 0.9558,
  exact clips 8/20** → `results/en_greedy_parity.json`.
- Frontend WER (`experiments/en_frontend_wer.py`, same clips):
  **sherpa greedy 10.48% vs ORT-direct greedy 12.46%** (Δ +1.98 pts)
  → `results/en_frontend_wer.json`.

## Explanation of the difference (documented, per spec §9 G1 clause)
Sherpa's internal frontend is kaldi-native-fbank (Povey window, per-frame DC
removal, pre-emphasis, population-std `per_feature`, snip_edges framing);
our logit path uses the NeMo torch frontend (Hann window, unbiased std,
centre-padded STFT, log guard 1e-5). On clean read speech (long_en3) the two
agree token-for-token; on noisy conversational Monsoon they flip ~4.4% of
tokens near posterior ties, costing ~2 WER pts. This is a *frontend
implementation* difference, not a graph/init bug (same ONNX, same tokens).

## Consequence / next step
- P2 decoder experiments measure gains internally (A3 vs A2 on the *same* ORT
  frontend), so relative decoder gains remain valid; absolute numbers carry
  the +1.98 pt frontend tax until P3 implements the kaldi-exact raw-mel
  frontend (`frost/frontend/raw_mel.py`, spec §4.2) and re-runs parity.
- Do not claim A2 == A1. The ladder in P7 must show A2 with this tax annotated.
