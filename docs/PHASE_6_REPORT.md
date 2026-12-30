# Phase 6 Report — Live UX

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Smoke verdict: PASS.** `mic_client.py --wav testing_video_english_16k.wav
--realtime --itn` (default server = EN VAD session, Parakeet-110M):

- Ghost/provisional tier: segment-local provisionals drip token-by-token on one
  in-place live line (tail view when > terminal width); revisions overwrite the
  same line. COMMIT lines permanent. (Renderer rewritten this phase: previous
  append-only version re-printed whole provisionals per snapshot.)
- FINAL (committed, raw): coherent full transcript; entities `mini LED`, `UIs`,
  `DDR`, `Pentonic` correct with Parakeet acoustic model (vs `mini ity`, `U eyes`,
  `Lomio` under parismita-en v1).
- FINAL-ITN (derived view only, committed text unchanged): `65-inch`, `64-GB DDR`,
  `700` rendered; numbers/units normalised, everything else passthrough.
- Mic path: auto-selects pTron WASAPI 16 kHz by name/hostapi/sr triple (indices
  unstable — verified live), fixed gain x4 (no AGC pumping), no zero-gating,
  server feeds real silence. `--record-out` saves exactly-sent audio (also on
  Ctrl+C) for offline forensic decode.

Remaining UX gap: committed lag is segment-bound on the VAD route (by design,
H2 fallback); v2 shell (`--server v2`) gives ~3 s commits at higher WER/RTF.
30-min soak (H5) still queued — not run this phase.
