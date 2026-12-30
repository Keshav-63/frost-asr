# Phase 3 Report — Streaming shell (StreamSessionV2)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate verdicts: H2 FAIL (fallback triggered) · H3 borderline · H5 NOT RUN · H6 PASS by construction.**

## What was built
- `frost/frontend/raw_mel.py` — global-frame raw log-mel (slice-exact vs whole-file,
  unit-tested incl. buffered-offset slices; edge-pad robust after crash fix).
- `frost/frontend/normalise.py` — N0 per-window / N1 running / N2 blend stats.
- `frost/windows/grid.py` — grid-aligned scheduler (validation: window/step must
  align to encoder frame grid).
- `frost/windows/fuse.py` — F0 newest-centre (stream-start exempt) + F1 prob-mean
  (negative control). Edge ramp D=16/F=32 frames from measured edge profile
  (`results/edge_profile.json`: agreement 0.50–0.61 at edge → 0.88 plateau ≥24 frames).
- `frost/stream/frontier.py` — right-guard + K=2 agreement + pause accelerator +
  logged force-commit (spec §4.5).
- `frost/stream/emitter.py` — ghost/provisional/committed channels; committed
  append-only asserted.
- `frost/stream/session_v2.py` — push_audio/finalize: grid windows → fusion →
  beam provisional + trailing-ghost decodes (display-only, never fused) →
  frontier commits (greedy spans; WS boost=5 at commit).
- `experiments/live_v2_server.py`, `experiments/engine_v2_bench.py`.

## Measured (VM, solo-ish; load logged per run)
| Config | Set | WER | Wall RTF | Lag p50/p95 | First prov | Forced |
|---|---|---|---|---|---|---|
| v2 F0/N0 | Monsoon×20 | 11.33% | 0.287 | 5.6/5.81 s* | 0.64 s | 6 |
| v2 F0/N0 | long10_en | 10.0% | 0.53 | 3.28/4.24 s | 0.64 s | 0 |
| v2 F0/N1 | long10_en | 9.2% | 0.57 | 3.52/4.24 s | 0.64 s | 1 |
| v2 F0/N2 | long10_en | 8.8% | 0.51 | 3.20/4.17 s | 0.64 s | 0 |
| v2 F1/N0 | long10_en | 9.6% | 0.52 | 3.28/4.08 s | 0.64 s | 0 |
| **EN VAD session (fallback)** | long10_en | **3.60%** | — (live run) | segment-bound | segment-local prov | — |
| EN VAD session | Monsoon×20 | 12.18% | 0.159 | first-commit median 3.36 s | — | — |
| Offline greedy (A1) | Monsoon×20 / long10_en | 10.48% / 3.60% | 0.035 | — | — | — |

\* Monsoon lag stats cover only mid-stream commits (short clips mostly commit at
finalize — grid window 12 s never completes during pushes; ghost tier covers perception).

Ghost-in-fuser bug found+fixed during P3: trailing ghost decodes initially fed
the fuser (Monsoon WER 14.45%); display-only exclusion restored 11.33%.

## Gate evaluation
- **H2 (streaming tax ≤3% rel vs A3): FAIL.** vs offline greedy A1: Monsoon
  +8.1% rel, long10 +144% rel (best ablation N2). A3-on-Monsoon20 not measured;
  tax is dominated by per-window norm/context truncation (N1/N2 recover only
  ~1 pt). Per spec kill rule (>8% after ablations): **fallback to VAD-segment +
  pause accelerator is the production path** (EN VAD long10 = offline-exact
  3.60%). Decoder stack (beam+WS) retained for the VAD drop-in (P3 quick-win
  pending: logit decode inside EnglishVadSegmentSession).
- **H3 (lag p50≤3, p95≤6, forced≤5%): borderline.** long10 p50 3.2–3.5 s
  (strict fail by ~0.3 s), p95 ≤4.3 s ✓, forced 0–1 ✓. First provisional
  0.64 s fed ✓ (ghost SLO met).
- **H5 (flat state 30 min): NOT RUN** — soak queued; ring-buffer prune
  invariant holds by construction (retained ≤ hard_cap+pad+chunk).
- **H6 (0 committed revisions): PASS by construction** (emitter assert; no
  violations in any bench run).

## Decision
Production live path = **EN VAD session** (`live_envad_server.py`, mic_client
default restored to `envad`). StreamSessionV2 remains experimental behind
`--server v2`, valuable for pause-free speech where VAD force-cuts.
Next: P4 model bench (Tier S) + decoder drop-in into VAD session; P8 remains gated.
