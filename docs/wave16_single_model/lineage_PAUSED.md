# Wave 16 lineage probe — PAUSED (2026-12-24)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Paused by user request. No probe process, download, or ORT inference is running. No git commit/push was made.

## Complete

- `experiments/exp21_lineage_probe.py` and `tests/test_exp21_lineage.py` exist.
- Focused tests: **7 passed** (CKA/cosine/Procrustes plus ONNX layer-name mapping).
- Both requested HF repo names were API-verified earlier. Neither repo ships an ONNX file.
- `results/wave16_lineage_parakeet-unified-en-0.6b.json` is a **partial/preliminary** result containing measured tokenizer, parameter-shape, and per-layer weight-cosine diagnostics:
  - exact token-ID match: **1.953125%** (20/1024); shared piece inventory: **65.917969%**.
  - pooled median weight cosine: **0.0000224808** (not the same weight basin).
  - 264 sibling-only layer bias tensors; `joint.joint_net.2` is 1025 outputs vs anchor 1030.
  - preliminary G4 architecture gate is unlocked; direct merge/G2/G3 are not unlocked by these measurements.
- Unified activation inference reached **17/20 clips** before termination. No CKA/Procrustes result was saved, so activation is **pending from clip 1**, not resumable from partial Gram statistics.

## Pending

- Unified: rebuild the derived activation ONNX and rerun all 20 clips, then finalize CKA/Procrustes and verdict fields in its JSON.
- Nemotron: all tokenizer/shape/cosine/activation measurements and `results/wave16_lineage_nemotron-speech-streaming-en-0.6b.json`.
- `docs/wave16_single_model/lineage_report.md` and final headline verdicts after both JSON files are complete.

## Artifacts / cleanup state

- Deleted the incomplete derived `lineage/models/parakeet-unified-en-0.6b_activation.onnx` (654,030,618 bytes).
- No `.nemo` checkpoint or partial sibling download remains. Earlier partial downloads were removed. Remote random-access mode did not write checkpoint files.
- Kept only small anchor metadata in this directory: `anchor/tokenizer.model` and `anchor/model_config.yaml`.
- No `heavy_eval.lock` was present at the final cleanup check.

## Exact resume steps

From `C:\Users\Keshav suthar\Desktop\frost-asr`:

1. Rebuild Unified activation artifacts and rerun all 20 clips while reusing its saved cosine JSON:
   ```powershell
   python experiments/exp21_lineage_probe.py --sibling parakeet-unified-en-0.6b --clips 20 --threads 2 --remote-sibling --reuse-weight-results
   ```
   Remote mode needs >=0.9 GiB free for one temporary derived ONNX. A normal local-checkpoint run instead requires the hard >=3.5 GiB guard.
2. After Unified finishes and cleans its temporary ONNX, run Nemotron (one sibling at a time):
   ```powershell
   python experiments/exp21_lineage_probe.py --sibling nemotron-speech-streaming-en-0.6b --clips 20 --threads 2 --remote-sibling
   ```
   If its full activation path is infeasible, use `--skip-activation` with a precise `--skip-activation-reason`; do not fabricate CKA.
3. Rerun focused tests:
   ```powershell
   python -m pytest -q tests/test_exp21_lineage.py
   ```
4. Inspect both final `results/wave16_lineage_*.json` files, then write `docs/wave16_single_model/lineage_report.md` with G1/G2/G3/G4 verdicts.
