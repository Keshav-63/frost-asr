#!/usr/bin/env python3
"""Extract Hindi frontend tensors from the IndicConformer .nemo checkpoint.

Uses frost.context_engine._load_frontend_tensors to get fb (1, 80, 257) and
window (400,), saves them as a torch dict to
~/stt-research/models/frontend_hi.pt, then reloads the artifact and verifies
torch.equal against a fresh _load_frontend_tensors output. Computes sha256
of the artifact and of the source .nemo and writes
results/frontend_hi_artifact.json (repo root).

Defaults (VM layout):
  nemo:     ~/stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo
  artifact: ~/stt-research/models/frontend_hi.pt
  json:     <repo-root>/results/frontend_hi_artifact.json

Usage (VM):
  PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
      ~/frost-asr/scripts/extract_frontend.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HOME = Path.home()
DEFAULT_NEMO = HOME / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
DEFAULT_ARTIFACT = HOME / "stt-research/models/frontend_hi.pt"
DEFAULT_JSON = REPO_ROOT / "results/frontend_hi_artifact.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nemo", type=Path, default=DEFAULT_NEMO,
                    help=f"Hindi .nemo path (default: {DEFAULT_NEMO})")
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT,
                    help=f"output .pt path (default: {DEFAULT_ARTIFACT})")
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON,
                    help=f"output JSON path (default: {DEFAULT_JSON})")
    args = ap.parse_args()

    nemo_path = args.nemo.expanduser()
    artifact_path = args.artifact.expanduser()
    json_path = args.json.expanduser()
    if not json_path.is_absolute():
        json_path = (REPO_ROOT / json_path).resolve()

    import torch

    from frost.context_engine import _load_frontend_tensors

    fb, win = _load_frontend_tensors(str(nemo_path))
    print(f"loaded fb shape={list(fb.shape)} dtype={fb.dtype}")
    print(f"loaded window shape={list(win.shape)} dtype={win.dtype}")

    if list(fb.shape) != [1, 80, 257]:
        raise RuntimeError(f"unexpected fb shape: {list(fb.shape)} (expected [1, 80, 257])")
    if list(win.shape) != [400]:
        raise RuntimeError(f"unexpected window shape: {list(win.shape)} (expected [400])")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "preprocessor.featurizer.fb": fb,
            "preprocessor.featurizer.window": win,
        },
        str(artifact_path),
    )
    print(f"saved artifact: {artifact_path}")

    reloaded = torch.load(str(artifact_path), map_location="cpu", weights_only=True)
    fb2, win2 = _load_frontend_tensors(str(nemo_path))
    equal_after_reload = bool(
        torch.equal(reloaded["preprocessor.featurizer.fb"], fb2)
        and torch.equal(reloaded["preprocessor.featurizer.window"], win2)
    )
    print(f"equal_after_reload={equal_after_reload}")
    print(f"  fb equal={torch.equal(reloaded['preprocessor.featurizer.fb'], fb2)} "
          f"reloaded_shape={list(reloaded['preprocessor.featurizer.fb'].shape)}")
    print(f"  window equal={torch.equal(reloaded['preprocessor.featurizer.window'], win2)} "
          f"reloaded_shape={list(reloaded['preprocessor.featurizer.window'].shape)}")

    result = {
        "artifact_path": str(artifact_path),
        "artifact_sha256": sha256_of(artifact_path),
        "source_nemo_sha256": sha256_of(nemo_path),
        "fb_shape": list(fb.shape),
        "window_shape": list(win.shape),
        "equal_after_reload": equal_after_reload,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote json: {json_path}")
    print(json.dumps(result, indent=2))
    return 0 if equal_after_reload else 1


if __name__ == "__main__":
    raise SystemExit(main())
