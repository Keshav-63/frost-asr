#!/usr/bin/env python3
"""Dump .nemo weight key taxonomy (prefix groups + layer0 full + embed/ctc keys)."""
import tarfile
import tempfile
from collections import Counter
from pathlib import Path


def main() -> int:
    nemo = Path.home() / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "model_weights.ckpt"
        with tarfile.open(str(nemo)) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("model_weights.ckpt"))
            f = tar.extractfile(member)
            with ckpt_path.open("wb") as out:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        import torch

        sd = torch.load(str(ckpt_path), map_location="cpu", mmap=True, weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        groups = Counter(".".join(k.split(".")[:2]) for k in sd.keys())
        print("== top-level groups (first two components) ==")
        for g, c in sorted(groups.items()):
            print(f"  {g}: {c}")
        print("\n== layer 0 ALL keys ==")
        for k in sorted(sd.keys()):
            if k.startswith("encoder.layers.0."):
                print(f"  {k} {tuple(sd[k].shape)}")
        print("\n== non-layer encoder keys ==")
        for k in sorted(sd.keys()):
            if k.startswith("encoder.") and ".layers." not in k:
                print(f"  {k} {tuple(sd[k].shape)}")
        print("\n== ctc/joint/prediction keys (first 30) ==")
        shown = 0
        for k in sorted(sd.keys()):
            if any(s in k for s in ("ctc", "joint", "prediction", "decoder.")):
                print(f"  {k} {tuple(sd[k].shape)}")
                shown += 1
                if shown >= 30:
                    break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
