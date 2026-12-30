# Phase 5 Report — Hindi / Hinglish port

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate H7 verdict: FAIL for the v2 shell on Hindi long-form. Hindi stays on
VAD-segment (best) / ctxwin (short/dense) routes, both already shipped.**

## What ran
- `FrostASR.from_hi_stream_v2` factory (Hindi params: offset 1536-class slice via
  full-vocab ids, blank 5632, subsampling ×4, frontend artifact, frame counts
  doubled vs EN at equal seconds).
- `experiments/engine_v2_bench.py --lang hi` on the VM (solo):
  MUCS×20, long10_hi, long_hi3. Results:
  `results/engine_v2hi_{mucs20,long10,longhi3}.json`.
- EN ablations on long10_en (from P3, summarised): N1 9.2%, N2 8.8%, F1 9.6%
  vs N0/F0 10.0% — norm mode helps ~1 pt, fusion method within noise (n=1 file).

## Hindi v2 session results (F0/N0, ghost on, WS off)
| Set | WER | Wall RTF | First prov | Lag p50/p95 | Reference points |
|---|---|---|---|---|---|
| MUCS×20 | 46.07% | 0.42 | 0.64 s | — (finalize commits) | ctxwin session 46.44% @0.135; offline 49.44% |
| long10_hi | 25.84% | 1.15 | 1.6 s | 2.56/4.77 s | VAD 12.36% @0.09; ctxwin W20 19.1% @0.52; offline 9.98% |
| long_hi3 | 13.92% | 0.95 | 0.64 s | 2.52/5.12 s | ctxwin 6.33%; VAD 18.99% |

## Verdict
- Short clips: v2 shell ≈ ctxwin (46.07 vs 46.44) — parity where window ≈ file.
- Long-form: v2 shell is **worse than both shipped Hindi routes** and its wall
  RTF exceeds 1.0 on long10 (ghost trailing decodes + grid replay on the
  5633-vocab Hindi graph). H7 (within +3% rel of offline Hindi stack) **fails**
  on long-form (+159% rel vs offline greedy).
- Hinglish: Hindi manifest handles MUCS Hinglish input at ctxwin parity
  (46.07%); Latin-script output lane (Swift sherpa-Whisper) is not ported to
  the v2 session (different loader) — deferred, documented.
- Production Hindi path unchanged: **VAD-segment for long-form with pauses,
  ctxwin for short/dense** (`docs/CONTEXT_WINDOW.md` route guidance stands).

## Next step
P6 live UX (mic_client ghost/provisional/committed rendering already in place;
ITN view added as derived FINAL line, `--itn`), smoke test, then P7 decision.
P8 innovation track remains gated on P3 — H2 failed, so P8 does not start
until/unless the H2 fallback path (VAD + decoder stack drop-in) is benched.
