# BO-CMVN leading-silence screen (Wave-13, 2026-12-22)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: ORT screen completed by main agent using temp harness (`bo_cmvn_screen.py`, `bo_cmvn_normalizer.py`, threads=2). Component priors are a closed-form calibration module from 12 held-out LibriSpeech test-clean clips (idx 150+221k, k=0..11; 7,965 frames; speech occupancy 0.896), disjoint from eval slices 0..89; no weights/ONNX changed. Suites ran in 94.3 s (sil24) + 183.4 s (other30) = 277.7 s wall. One OOM abort during suite transition was recovered by resume (records are append-only/resumable). Original temp LibriSpeech parquet cache was absent; a compact 30+30-row cache was restored from `openslr/librispeech_asr` and verified 30/30 clean + 30/30 other against wave-12 baseline uid+ref+duration.

## Results (MEASURED mean WER %; pooled in json)

### sil24 suite (24 clean utts × clean/sil3/sil6)

| Arm | clean | sil3 | sil6 | vs gated sil3/sil6 |
|---|---:|---:|---:|---|
| baseline (stock RunningNormalizer) | 1.963 | 3.096 | 4.047 | — |
| gated (skip all-silent blocks) | 1.963 | 3.040 | 3.594 | — |
| trim (leading-silence trim) | 2.124 | 2.663 | 2.663 | −0.38 / −0.93 (clean +0.16) |
| bo_hard_prior | 1.963 | 2.936 | 2.649 | +0.104 / +0.945 gain |
| bo_soft_occ | 1.676 | 3.110 | 2.649 | −0.069 / +0.945 gain |
| bo_lead | 1.963 | 8.565 | 8.168 | catastrophic — kill |

Pooled: bo_hard_prior sil6 2.534% vs gated 2.729% vs trim 2.339%; sil3 pooled 2.924% = gated.

### other30 suite (30 clean + 30 other, no prepended silence)

| Arm | test-clean | test-other |
|---|---:|---:|
| baseline | 2.241 | 1.464 |
| bo_hard_prior | 2.241 (identical) | 1.834 (**+0.370 mean / +0.169 pooled**, 1 utt worsened) |
| bo_soft_occ | 2.011 (−0.230) | 1.767 (**+0.303 / +0.169**, 1 utt worsened) |

## Gate verdict: FAIL — do not integrate, no T1-A

Pre-registered N2 gate (`bo_cmvn_screen.json` → `gate`): clean ≤ baseline+0.1 pp; sil3 ≤2.3%; sil6 ≤2.6%; ≥0.5 pp better than gated at both sil3 and sil6; no new fallback/collapse/empty; clean30/other30 slice ≤ slice baseline+0.1 pp (baseline clean30 2.241%, other30 1.464%).

- `bo_hard_prior`: clean pass (1.963%, 0 pp, identical WER; no clean utt worsens). **sil3 fails** (2.936% vs ≤2.3% target; gain vs gated only +0.104 pp, below +0.5 pp) and **sil6 misses the ≤2.6% target** (2.649% by +0.049 pp, although gain vs gated +0.945 pp passes the ≥0.5 pp margin). **other30 regresses +0.370 pp mean / +0.169 pp pooled** (1.834% vs 1.464%; 1 utt worsened: idx0 "I am from…"→"I'm from…"; clean30 identical). `pass_all=false`.
- `bo_soft_occ`: clean improves to 1.676% (−0.287 pp mean; 1 utt improved, none worsened), but **sil3 fails** (3.110%, worse than gated by 0.069 pp), **sil6 misses ≤2.6%** (2.649%, +0.945 pp vs gated), and **other30 regresses +0.303 pp mean / +0.169 pp pooled** (1.767% vs 1.464%; 1 utt worsened idx18; clean30 2.011%, −0.230 pp). `pass_all=false`.
- `bo_lead`: catastrophic on sil3/sil6 (8.565 / 8.168 mean; idx12 125% both) — kill immediately.
- No new fallbacks, empties or collapse alerts in any arm/condition (all 0; tokens 1040–1060 sil24; 1204–1205 clean30 / 1078–1079 other30). All three BO arms `pass_all=false`.

Interpretation (consistent with audit math): with exact components/occupancy the mixture reconstruction reduces to stock Welford; gains must come from priors/soft occupancy. Priors help sil6 (long silence) and clean30 for soft occupancy, but hard/soft gating misfires on test-other speech (same failure family as `weight_hard` +0.60 pp) and sil3 remains gated-level. BO-CMVN as implemented (these priors/gates) is **not** a production normalizer. A future variant would need a noise-robust soft gate and priors validated on other/noisy domains first; do not spend T1-A time on this incarnation.

Artifacts (`%LOCALAPPDATA%\Temp\opencode\wave13_work\`): `bo_cmvn_normalizer.py`, `bo_cmvn_screen.py`, `bo_cmvn_screen.json`, `bo_cmvn_records.jsonl`, `bo_cmvn_priors.npz`, `bo_cmvn_priors_meta.json`, `bo_cmvn_calib.py`, `bo_cmvn_fetch_cache.py`, `bo_screen_sil24*.log`, `bo_screen_other30*.log`. No T1-A ±3 s run; verdict is kill as a production normalizer.
