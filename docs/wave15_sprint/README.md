# Wave-15 execution sprint artifacts

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Reports from executing `docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md` (2026-12-23).

- `task05_normalizer.md` — generalized `RunningNormalizer.set_encoder_geometry` + read-only `preview_normalize` (for MT-KV).
- `task01_views.md` — official OASR scoring of digit-gate + `finance_acronym_view` + `ticker_consensus_view` + `chunk_boundary_view` on end-to-end digit bench: **7.112 / 7.130% (1095 edits)**, no parent worse; raw digit 7.184/7.203.
- `task02_offline_libri.md` — full LibriSpeech offline int8 anchor (5,559 utts, 10.745 h, 40.9 min, RTF 0.0634): Whisper-proxy **1.6943% clean / 3.2021% other / 2.4471% combined**, OASR-component **1.3472 / 2.8141 / 2.0795%**, frost.wer 1.9409 / 3.4137 / 2.6766%.
- `task04_feature_dump.md` — optional default-off per-chunk feature dump sidecar (`--feature-dump`, real join stats `p_blank_mean` / token logprob from existing joiner logits; 9 pure tests, default bit-identical).
- `phase1_scaffold.md` — Exp 1A lookahead decoder, Exp 1B MT-KV prototype, Exp 1D.1 RelPos single-max slice test (bit-exact for T_total ≥ 8; DQL-lattice finding at T=6/7), 1-utterance ORT smokes.
