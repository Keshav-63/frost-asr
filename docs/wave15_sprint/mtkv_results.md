# Exp 1B — MT-KV first full runs: parity PASS, speed not yet competitive (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Runs: `experiments/mtkv_proto.py --parity` on the 12 standing canaries and Libri90
(`results/mtkv_canaries.json`, `results/mtkv_libri90.json`; rows in `wave15/mtkv_*_ckpt`).
Config: Q_tick=4, Q_commit=16, A_commit=24, A_min=6; warmup probes E=10..38, steady 28/32/36,
commit E=40 halo_scale=0; two-view normalizer (`preview_normalize`, auto frozen/blend).

## Correctness — the hard gate

| Run | rows | committed-spine parity vs U24 | max abs frame diff | token diffs | spine WER |
|---|---|---|---|---|---|
| 12 canaries | 12/12 | **exact on all 12** | **0.0** | 0 | 22.1963% (collapse-clip set) |
| Libri90 | 90/90 | **exact on all 90** | **0.0** | 0 | **2.5302% — identical to U24** |

`commit_exact_vs_u24=true` everywhere; 0 fallbacks, 0 rescues, 0 empty outputs, 0 loop-4gram events.
**The two-zone clean-spine design is numerically sound: probes never poison the committed state.**

## Speed — honest negative/diagnostic

| Metric | canaries | Libri90 | U24 reference |
|---|---|---|---|
| e2e RTF | 0.6738 | **0.6093** | ~0.19–0.20 (full-Libri streaming, Task 0.4) |
| enc RTF total | 0.6230 | 0.5688 | ~0.174 |
| probe-only RTF | 0.4684 | 0.4293 | 0 (not present in U24) |
| tick ms mean | 210.9 | 186.3 | — |
| peak RSS MB | 2656 | 2629 | ~2.7 GB |

The unoptimized prototype is **~3× slower than U24** because every probe tick re-encodes the full
E-row window from a spine fork (probe encode = ~75% of all encoder seconds: Libri90 269.0 of
356.5 s). This is exactly the overhead Exp 1D (RelPos single-max slice, cache/IOBinding work) and
probe-schedule tuning must remove before MT-KV can be promoted. **No RTF or TTFT improvement is
claimed.** `ttft_p50`, `mutable_lag_*`, `spine_lag_*` are still null — the paced/five-clock
measurement is not yet implemented, so user-perceived latency is **not measured**.

## Metric caveats

- `mutable_wer_by_h` is null pending a settled provisional-replay definition; raw per-tick tokens
  are in the checkpoint rows.
- `token_survival_by_h` here (LCS of probe tokens with horizon≥h against committed ids) is **not
  comparable** to Exp 1A's survival numbers (different definition); it stays a scaffold metric.
- Verdicts: canaries **PASS** (parity + collapse scaffold gate), Libri90 **DIAGNOSTIC** by the
  harness's own labeling; the accuracy gate is the meaningful result, the speed gate is not met.

## Next
1. Exp 1D.1 ORT parity + prefix-miss elimination (`experiments/exp1d_parity.py`), then enable
   `relpos_single_max` for MT-KV probes.
2. Reduce probe re-encode cost (steady probes reuse immutable spine KV rather than full re-fork),
   then re-measure RTF; implement paced TTFT/mutable-lag clocks before any latency claim.
