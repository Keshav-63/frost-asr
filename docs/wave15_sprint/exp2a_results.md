# Exp 2A — Mid-utterance synthetic-silence / fade-to-noise-floor tail pad (MEASURED, KILL)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/exp2a_tailpad.py --datasets libri90,long27,canaries --variants all --whole-hidden 10`
(129 utterances × 8 pad variants + unpadded mean-halo control, 17:24 finish; `results/exp2a_tailpad.json`).
Positive deltas below are improvements vs the same utterance unpadded; **negative = worse**.

## Verdict: pre-registered KILL on the full dataset

`kill_evaluation`: **every variant's h=6 WER is worse or within ±0.2 pp**, and at least one variant
exceeds the punctuation/early-EOS surge bound (norm_zero_p8 early-EOS +16.1%).

| Variant | h6 WER Δ (pp) | h12 WER Δ (pp) | flicker h6 | new probe collapses | early-EOS Δ |
|---|---|---|---|---|---|
| floor_const_p4 | −0.513 | +0.241 | −1.0% | 0 | +5.2% |
| floor_const_p8 | −1.206 | +0.030 | −1.2% | 1 | +3.0% |
| floor_const_p16 | −1.688 | −0.332 | −2.0% | 2 | +9.7% |
| floor_const_p24 | −1.719 | −0.392 | −2.7% | 2 | +12.4% |
| exp_fade_p8 | −1.477 | −0.211 | −1.7% | 1 | +4.1% |
| exp_fade_p16 | −1.658 | −0.362 | −3.3% | 3 | +7.5% |
| norm_zero_p8 | −0.392 | +0.181 | −0.2% | 0 | **+16.1%** |
| norm_zero_p16 | −0.663 | +0.030 | −1.0% | 0 | +9.4% |

- No variant comes close to the required ≥0.8 pp h6/h4 gain or ≥5% flicker reduction; longer pads
  monotonically make the preview worse and add probe collapses (0 → 3).
- **Committed spine is untouched**: `commit_ids_exact_vs_unpadded_control=true` on all 129 rows —
  padding only affects the provisional preview path in this harness, so there is no hidden accuracy
  regression in committed output; there is simply no benefit.
- Control (unpadded, A=6 probe policy) on this mixed corpus: spine WER 6.4215%, h6 7.4163%,
  probe collapses 6, blank probe ticks 165. Probe-vs-whole hidden cosine mean 0.788 (diagnostic).
- Mechanistic conclusion: the A=6 probe problem is **not** missing right-context mel content that a
  synthetic silence/noise-floor tail can supply. Do not retry this family; boundary work moves to
  Exp 2B pad zoo and Exp 2C logit-level surgery.

Cost: ~2 h 17 min for 1,032 streaming passes (RTF ~0.68 per probe-heavy pass), no ORT errors.
