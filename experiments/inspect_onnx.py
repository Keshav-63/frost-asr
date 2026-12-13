#!/usr/bin/env python3
"""Inspect ONNX graph IO + tokens for a sherpa NeMo-CTC export (VM)."""
import sys
from pathlib import Path


def main() -> int:
    onnx_path, tokens_path = sys.argv[1], sys.argv[2]
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    print(f"model: {onnx_path}")
    for i in sess.get_inputs():
        print(f"  IN  {i.name} {i.shape} {i.type}")
    for o in sess.get_outputs():
        print(f"  OUT {o.name} {o.shape} {o.type}")
    meta = sess.get_modelmeta().custom_metadata_map
    for k in sorted(meta):
        print(f"  META {k}={meta[k]!r}")
    toks = [ln.split()[0] for ln in Path(tokens_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"  tokens: n={len(toks)} first5={toks[:5]} last3={toks[-3:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
