# Causal-CORP tiny calibration smoke — MEASURED KILL

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Scope

This was a deliberately tiny mechanism test requested to avoid a multi-hour calibration:

- Calibration: **2 train clips + 1 dev clip**, seed `20261223`, `orig_trunc` DWConv init.
- Lookaheads: **R=4 and R=6** (24/24 layers completed for each).
- Evaluation: **2 disjoint held-out Libri90 clips**, `test-clean:0` and `test-clean:43`,
  5.4 seconds total audio; 12 rows across raw-causal/final-candidate and causal/offline conditions.
- Closed-form ridge/Procrustes calibration only: **no gradients, optimizer, labels, LoRA, or training**.

This is **not the full Phase-3 corpus protocol** (`full_protocol_complete=false`). Its KILL verdict applies
to this tiny-calibration configuration; it is not statistical proof that every possible Causal-CORP
calibration must fail.

## Results

| Arm | R | Attention | Held-out WER | E2E RTF |
|---|---:|---|---:|---:|
| raw causal | 4 | causal | 100.00% | 0.098 |
| raw causal | 6 | causal | 100.00% | 0.085 |
| Causal-CORP (`plus_ffn2_ridge`) | 4 | causal | **108.33%** | 0.116 |
| Causal-CORP | 4 | offline control | **83.33%** | 0.066 |
| Causal-CORP | 6 | causal | **116.67%** | 0.146 |
| Causal-CORP | 6 | offline control | **108.33%** | 0.074 |

The final-layer activation cosine remained only **0.4056 (R=4)** and **0.4077 (R=6)**.
Exposure-matched MSE improved just **1.42% (R=4)** and **1.25% (R=6)**, below the 15% gate.
The R=6 WER also exceeded the 6.5% kill threshold by a very wide margin.

## Transcript sanity check

- Raw causal, both clips and both lookaheads: **`Mm.`**
- R=4 CORP, `test-clean:0`: empty causal output; offline output **`Concord to its plays and mids`**
  instead of `CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS`.
- R=4 CORP, `test-clean:43`: **`But she sung her mind to`** instead of
  `THEN SHE SUDDENLY REMARKED`.
- R=6 remained empty or incorrect; it did not rescue the failures.

The poor **offline controls** are important: the failure is not merely missing future attention.
The tiny fitted/folded weights also fail to preserve the teacher's behavior on held-out clips.
Activation-cosine gains on the tiny dev set therefore did **not** translate into usable transcription.

## Verdict and next action

**KILL the exact 2-train/1-dev configuration; do not repeat it.** There is no measured basis for
promoting these weights or changing the default U24 configuration. A larger calibration could be
tested as a separate experiment, but this smoke supplies no positive evidence that justifies asking
the user to wait hours for one. No larger calibration was launched.

Both tiny ONNX exports were deleted after successful serialization and hash recording. The complete
fold checkpoints remain in temp for reproducibility/resume; committed JSON/JSONL artifacts preserve
the calibration summaries, aggregate verdict, and every evaluation transcript.

Artifacts:

- `results/wave16_causal_corp_tiny_smoke.json`
- `results/wave16_causal_corp_tiny_smoke_rows.jsonl`
- `results/wave16_causal_corp_tiny_calibration_R4.json`
- `results/wave16_causal_corp_tiny_calibration_R6.json`
