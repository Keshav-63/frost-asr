# Q8/A6 Dual-State Preview Validation Report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-28  
**Verdict:** **PASS — proceed to developer SDK design**  
**Scope:** 30-clip `dev_screen`, 239.86 s audio, no training and no locked evaluation

## Top-line result

The same Q8/A6 model now produces a separate revisable lookahead preview without another encoder pass. Across all 30 clips, the final committed text, token IDs, and emission frames are **identical to the saved baseline**, while measured model-clock preview lag is **0.313 s p50 / 0.48865 s p95**.

This validates fast **preview**, not immutable final-word delivery. The stable transcript remains **4.0625% official OASR WER**, with stable model-clock lag **0.805 s p50 / 1.115 s p95**.

## Gates

| Gate | Result |
|---|---:|
| Rows complete | **30/30** |
| Final text/token/frame identity | **30/30 exact** |
| Final OASR WER | **4.0625%** |
| Total compute RTF | **0.133607 ≤ 0.20** |
| New empty outputs | **0** |
| New loop-4-gram detections | **0** |
| Preview capture complete and isolated | **PASS** |
| Locked evaluation | **Not run or unlocked** |

Baseline versus validation:

| Metric | Saved Q8/A6 baseline | Dual-state validation |
|---|---:|---:|
| Final OASR WER | 4.0625% | **4.0625%** |
| Compute RTF | 0.141553 | **0.133607** |
| Stable model-clock lag p50 | 0.806 s | **0.805 s** |
| Stable model-clock lag p95 | 1.11645 s | **1.115 s** |

The small RTF/lag differences are separate-run measurements and are **not claimed as a preview-caused speedup**. The measured additional speculative decoder work was **0.540053 s total**, approximately **0.00225 RTF** over the full evaluation audio.

## Post-review contract hardening

The final artifacts include strict per-chunk capture/horizon/frame validation, a smoke artifact bound to the exact model/baseline/split signature and smoke key, actual next-core extents, and complete preview/commit/final event records with visible snapshots. Metadata corrections were regenerated from checkpoints without another inference run.

## Measured preview behavior

- Preview events: **386**
- Preview tokens: **888**
- Empty preview events: **42** (tail or no-token windows)
- Actual next-core encoder-frame coverage: **2107/2774 = 75.955%**. Terminal regions are empty and tail lengths are clamped to each utterance's real `T_expected`; nonexistent frames are excluded.
- Committed events: **386**; segment-finalized events: **30**
- Pooled LCS token survival against later committed tokens: **743/888 = 83.67%**

Survival measures agreement with later committed tokens. It is **not preview WER** and does not establish that the preview text is correct.

### Lag and survival by lookahead horizon

Horizon 0 is closest to the unreliable right edge; horizon 5 is furthest from it.

| Exact horizon | Tokens | Preview lag p50 | Preview lag p95 | Survival for tokens at horizon ≥ h |
|---:|---:|---:|---:|---:|
| 0 | 101 | 0.085 s | 0.119 s | 83.67% |
| 1 | 135 | 0.164 s | 0.202 s | 87.17% |
| 2 | 159 | 0.244 s | 0.281 s | 90.18% |
| 3 | 168 | 0.324 s | 0.360 s | 93.71% |
| 4 | 171 | 0.405 s | 0.4395 s | 95.69% |
| 5 | 154 | 0.484 s | 0.5197 s | 96.75% |

This provides a measured quality/latency tradeoff for the future SDK: early boundary tokens arrive sooner but survive less often; tokens further from the boundary are more stable but arrive later relative to their model-clock timestamps.

## Interpretation

The validation supports this developer contract:

```text
preview_updated  → revisable early text, with horizon and revision metadata
words_committed  → unchanged stable transcript
segment_finalized → unchanged authoritative final output
```

A future UI can show preview text gray/italic and committed text solid. Preview events must retain their separate buffer and must never contaminate final join statistics, traces, collapse detectors, or OASR scoring.

## Limitations

- All preview and stable lag values are **model-clock**, not independently aligned acoustic word-end lag.
- Preview-word WER is **null**: no independent frozen acoustic word timeline is integrated in this runner.
- Visible revision analysis covers **386 snapshots**, **343 changed snapshots**, and **386 retracted words** across **5,803 words in previous changed snapshots**: visible-word retraction rate **6.65%**. This is a custom word-level SequenceMatcher delete/replace rate between consecutive full visible snapshots, not UPWR or acoustic preview WER.
- The preview does not cover every frame or every token, and empty preview events are expected on some tails.
- The initial smoke attempt failed because horizon origins and compact-baseline traces were wrong. That artifact is preserved as `results/frost_q8a6_dual_state_preview_smoke_initial_failure.json`; the implementation was corrected and retested before the passing runs.
- No locked Libri90, long27, TV, canary, or u24_paced22 evaluation was performed.

## Recommendation

**Proceed to a small developer SDK design**, using these measured horizon/survival distributions rather than the earlier arithmetic estimate. Expose preview horizon and revision metadata, keep preview/commit/final states distinct, and require independent acoustic alignment plus a separately authorized evaluation before making production latency or accuracy claims.

## Reproduction

```powershell
python -m pytest tests/test_frost_dual_state_preview.py tests/test_wave17_step3_small_e_baseline.py -q
# 62 passed

python -m experiments.frost_q8a6_dual_state_preview --smoke-only --lock-max-wait 120 --model-dir "C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2"
python -m experiments.frost_q8a6_dual_state_preview --lock-max-wait 120 --model-dir "C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2"
```

Artifacts:

- `results/frost_q8a6_dual_state_preview_smoke.json`
- `results/frost_q8a6_dual_state_preview.json`
- `results/frost_q8a6_dual_state_preview_smoke_initial_failure.json`
