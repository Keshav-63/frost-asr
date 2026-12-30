# H01/H02 onset repair (Wave-13, 2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: H01 run completed on cached running-norm mels (`sample282_runmels.npz`) by swarm worker shell (worker hit usage limit after the run completed; report assembled from `h01_feature_dump.json`, `h01_replay_*.json`, `h01_full.log`). No repo edits. threads=2, one encoder session, total 846 s.

## H01 Stage A — onset-gate feature dump (282 utts; 31 collapse fallbacks, 251 non-fallback)

Frozen gate: chunk t in 3..9, prior tokens >=5, `r_t = mean_core_norm_t / median(prev 2 chunk norms) < 0.85`, `ntok_t <= max(2, 0.5*median prior ntok)`.

| Metric | Result | Gate |
|---|---:|---|
| TP exact onset | 5 / 31 | — |
| TP within ±1 chunk | 11 / 31 | — |
| TP any fire | 15 / 31 | pass ≥26, kill <22 |
| FN exact onset | 26 / 31 | — |
| FP utts (of 251 non-fallback) | **40** | pass ≤2 |
| TN utts | 211 | — |

**Detector verdict: FAIL.** Recall is far below the kill threshold (5 exact / 15 any-fire vs 22), and 40/251 good utts would trigger. The frame-norm+token dip rule tuned on two clips does not generalize as an online detector. FP replay on 8 sampled false triggers was edit-neutral (sum delta 0), so false alarms cost compute but did not damage sampled texts.

## H01 Stage B — perfect-onset-map replay on the 31 keys (1139 ref words)

Uses known `onset = fz-1` map (oracle detector), `rewind_back=1` (snapshot before onset chunk), onset chunk re-encoded with halo, quarantine 2/rest.

| Replay mode | Edits / 1139 | Valid rescues (tzr<2) | Strict (tzr=0) | Collapsed flags |
|---|---:|---:|---:|---:|
| onset + mean halo 2 chunks | 57 | 30/31 | 21/31 | 2 |
| onset + tailgated halo 2 chunks | 59 | 28/31 | 21/31 | 4 |
| onset + tailgated halo rest | 64 | 28/31 | 21/31 | 5 |
| **reference: Wave-14-style Z1 rewind R2 rest-mean** | **54** | 30/31 | 22/31 | 2 |

**Replay verdict: FAIL.** Even with an oracle onset detector and mean-halo replay, pre-emptive chunk-t−1 halo is **worse than waiting for Z1 confirmation and rewinding 2 chunks** (57–64 vs 54 edits; more collapses). It also misses the H01 pass target (≤28 edits; Wave-14 already achieves 28 edits in the real-path sample282 rescue, 23 for fallback-effective reference). No integration; Wave-14 rescue stays.

## H02 — not run

The worker stopped at its usage limit before H02. Prior evidence stands: all-head `mask_tail4_L18_23` rescues 0/47 collapses (`WAVE11_COLLAPSE`); the per-head quarantine `{L19h2,h7; L20h0,h7}` (rescue-only) remains untested due to the custom per-head mask graph not being built in this run. Given H01's failure and Wave-14 rescue already giving 31/31 + 0 fallbacks on Libri, H02 is low priority; if revisited it should be a rescue-replay quarantine only, gated on 31 keys/long47/Libri90.

Artifacts (`%LOCALAPPDATA%\Temp\opencode\wave13_work\`): `h01_feature_dump.py`, `h01_feature_dump.json`, `h01_replay_onset_mean2.json`, `h01_replay_onset_tg2.json`, `h01_replay_onset_tg_rest.json`, `h01_replay_z1_R2_rest_mean.json`, `h01_replay_fp.json`, `h01_full.log`, `h01_report.json`.
