#!/usr/bin/env python3
"""Featurizer weight shapes + sherpa ONNX node sequence (first encoder layer)."""
import tarfile
import tempfile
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
        print("== preprocessor keys ==")
        for k in sorted(sd.keys()):
            if k.startswith("preprocessor"):
                print(f"  {k} {tuple(sd[k].shape)} {sd[k].dtype}")
        del sd

    import onnx

    onnx_path = Path.home() / "stt-research/models/parismita/hi/model.int8.onnx"
    model = onnx.load(str(onnx_path), load_external_data=False)
    nodes = model.graph.node
    print(f"\nonnx nodes={len(nodes)}")
    print("inputs:", [i.name for i in model.graph.input][:6])
    print("first 60 node op_types:")
    print("  " + " ".join(n.op_type for n in nodes[:60]))
    # find first layer-ish node names to locate encoder layer 0 span
    for idx, n in enumerate(nodes):
        if "layers.0" in n.name or "layer.0" in n.name or ".0." in n.name and "attend" in n.name.lower():
            print(f"first layer0-ish node @{idx}: {n.name} {n.op_type}")
            print("  span:", " ".join(x.op_type for x in nodes[idx:idx+70]))
            break
    meta = {p.key: p.value[:200] for p in model.metadata_props}
    print("\nmetadata:", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
