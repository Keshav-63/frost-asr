# Exp 1.2 (M2-S2) — minimum-phase DWConv spectral factorization (MEASURED, full protocol, KILL)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/exp12_minphase_dwconv.py eval` — all **3,264 rows** (4 arms × A∈{0,2,4,6} ×
{causal,offline} × 102 utterances). `results/wave16_exp12_minphase.json`, verdict **KILL**.

## Exact results (Libri90 WER %)

| Arm | A=2 causal | A=4 causal | A=6 causal | A=0 offline | A=4 offline | A=6 offline |
|---|---|---|---|---|---|---|
| a naive truncation | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| b energy fold | ~99.3 | 99.31 | 99.19 | 100.0 | 100.0 | 100.0 |
| c minimum-phase | 97.12 | 98.04 | 98.50 | 97.76 | 98.04 | 98.50 |
| d hybrid (min-phase only on L00/L22/L23) | — | **30.53** | **24.84** | — | — | 5.26–5.88 on 2 canaries |

- **KILL events (plan criterion):** `arm_c` full-offline-attention WER = 97.76 / 97.12 / 98.04 /
  98.50% at A=0/2/4/6 — far above the 15% kill line. **Preserving |H(ω)| does NOT preserve the
  network's behavior**: the phase of the DWConv kernels is load-bearing, and the causal minimum-phase
  equivalent destroys the trained representation just as badly as naive truncation.
- **arm_d** (min-phase only on the three lowest-future-tap layers) is much less bad (24.84% at A6,
  30.53% at A4), and at A6 it formally meets the per-point pass comparison (≥3 pp cut vs arm_a,
  ≥1 pp vs arm_b, 0 new canary collapses). But 24.8% WER is still ~10× U24's 2.53% on Libri90, so it
  is **not a candidate**. A4 adds canary collapses (known:1008, known:1701, test-other_long:354).
- Polarity mismatches logged: 10,870 channels (arm_c) / 944 (arm_d) — the sign flips alone are
  enough to break GLU/residual polarity, consistent with the collapse.

## Negative-ledger entry (do not retry)
`MIN-PHASE DWCONV`: spectral-factorization causalization of the 24 K=9 DWConv kernels is a
**disproven training-free causalization route** on Parakeet-TDT-0.6B-v2. Any future causalization
work must go through component grafting (Phase 2 G1), Causal-CORP ridge folding (Phase 3), or the
fenced MCR-LoRA path — not through min-phase/minimum-phase FIR replacement.

## Paused follow-on work (resume after the user's break)
- `exp13_mtkv_opt.py` was interrupted at `vad` arm 6/22 (parity=True on all completed rows;
  checkpoint `wave16/exp13_mtkv_opt_ckpt` is resume-safe).
- PC-Softmax eval (`--ort-adapter experiments.exp13c_pc_softmax_graph:create_executor`) not started.
- M5 sibling benchmark not started (harness ready, URLs verified, sherpa-onnx 2.0.4 installed).
- Phase 2 lineage probe paused mid-run (status file `wave16/lineage/PAUSED.md` when written).
