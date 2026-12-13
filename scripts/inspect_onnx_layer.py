#!/usr/bin/env python3
"""Dump ONNX node names for encoder layer 0 + list parismita HF repo files."""
import json
import urllib.request
from pathlib import Path

import onnx

onnx_path = Path.home() / "stt-research/models/parismita/hi/model.int8.onnx"
model = onnx.load(str(onnx_path), load_external_data=False)
nodes = model.graph.node
print(f"total nodes={len(nodes)}")
layer0 = [n for n in nodes if "/layers.0/" in n.name]
print(f"layer0 nodes={len(layer0)}")
for n in layer0:
    print(f"  {n.op_type:22s} {n.name}")
print("\n== pre_encode / frontend node names (first 40 with those substrings) ==")
shown = 0
for n in nodes:
    if any(s in n.name for s in ("pre_encode", "featurizer", "subsampling", "encoder_embed")):
        print(f"  {n.op_type:22s} {n.name}")
        shown += 1
        if shown >= 40:
            break

print("\n== HF parismita repo files ==")
try:
    with urllib.request.urlopen(
            "https://huggingface.co/api/models/parismitaglobalsolutions/indicconformer-sherpa-onnx/tree/main?recursive=true",
            timeout=30) as r:
        items = json.loads(r.read().decode())
    for it in items:
        print(f"  {it.get('path')}  {it.get('size')}")
except Exception as e:
    print("hf api error:", type(e).__name__, str(e)[:160])
