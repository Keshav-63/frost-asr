# Exp 2B — Non-trained conv-right-pad zoo at A=6 (MEASURED, DIAGNOSTIC)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/exp2b_pad_zoo.py --datasets libri90,long27,canaries --variants all`
(129 utts, finished 17:50:40; `results/exp2b_pad_zoo.json`).

## Runnable variants (only two exist in the current graph)

| Variant | h6 WER | speech-active blank probe ticks | probe collapses | committed spine |
|---|---|---|---|---|
| `window_mean` (halo_scale=1) | **7.4163%** | 145 | 6 | bit-exact vs U24 |
| `zero_pad` (halo_scale=0) | 8.0494% | 127 | 5 | bit-exact vs U24 |

- Mean-halo beats zero-pad by **+0.633 pp at h6**, but with *more* speech-active blank ticks
  (145 vs 127) and one more probe collapse — i.e. better tokens, not fewer blankouts. Neither meets
  the pre-registered PASS rule vs the other; this is a diagnostic, not a promotion.
- **U24 parity: 258/258 comparisons exact, maxabs 0.0** (`parity_vs_u24.exact=true`).
- Corpus = same 129-utterance mix as Exp 2A (spine WER 6.4215%).

## Explicitly BLOCKED (no approximation substituted)

`reflect_pad`, `damped_repeat` (need per-layer gather/interpolation transforms the halo graph does
not have); `halo_mask_tail4_l18_23` (needs six layer-restricted tail-4 masks; dropping `nomask`
alone is insufficient); `halo_l0_5`, `halo_l6_11`, `halo_l0_11` (halo_scale is one global scalar —
per-layer routing requires a new transform). Reasons recorded in `diagnostics.blocked_reasons`.
`mse_screen=null` because the pre-registered saved-activation MSE screen only applies to the
blocked variants; no numeric WER-kill threshold was pre-registered for this experiment.

## Read-across

Together with Exp 2A's KILL: at A=6, mel-domain tail synthesis does not help and mean-halo remains
the best available conv right-pad, but it does not eliminate speech-active blankouts. Remaining
avenues are Exp 2C logit-level surgery (tail-4 penalty / late-layer temperature) and the MT-KV
clean-spine route rather than more pad variants.
