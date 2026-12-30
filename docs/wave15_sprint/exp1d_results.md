# Exp 1D.1 — RelPos single-max slice ORT parity + prefix-miss elimination (MEASURED, PASS)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/exp1d_parity.py --datasets canaries,libri90 --libri-limit 3` → `results/exp1d_relpos_parity.json`
(15 utterances: 12 canaries + 3 Libri90; two independent cold encoder arms, sequential; 2026-12-23 15:07).

## Gate verdict: PASS

- **726 chunks compared across 30 route comparisons** (MT-KV probe/commit + U24 steady/tail):
  **every chunk maxabs = 0.0**, geometry identical, committed token streams identical
  (`commit_exact_vs_u24=true`).
- Coverage includes all MT-KV warmup probes E=10..38, steady probes 28/32/36, commit E=40,
  past_len 0..128, U24 steady T_total=168; direct-compute fallback verified.
- **T=6/7 was not exercised** (`T_6_7_exercised=false`) — the DQL-lattice exception remains a
  pure-numpy finding; those shapes simply never occur in these routes.

## Measured savings (probe-heavy workload)

| Arm | LinPos requests | misses | prefix compute | wall (726 chunks) |
|---|---|---|---|---|
| default | 726 | 461 | **19,079.9 ms** | 175.71 s |
| single_max | 1 | 1 | **57.4 ms** | **160.63 s** |

- **460/461 prefix misses eliminated (99.78%)**; prefix compute time −99.7%.
- Wall time **−15.08 s = −8.58%** on this MT-KV-heavy route mix (saving is slightly less than raw
  prefix time because slices are materialized as C-contiguous copies).
- Mean RSS after runs: 2294 MB (single_max) vs 2373 MB (default); peak 3904 MB reflects both cold
  arms resident in one process, not a production configuration.

This is a **prefix-compute saving, not a whole-encoder −8.6% claim**; IOBinding (E,T_total) slot
rebuilds are unchanged. The integration stays **default-off** (`relpos_single_max=False`) until it
is enabled explicitly for MT-KV and re-measured end-to-end (next: MT-KV Libri90 re-run with the
flag on, comparing RTF against the 0.6093 unoptimized-probe baseline).
