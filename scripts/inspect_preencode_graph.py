#!/usr/bin/env python3
"""Print /pre_encode/ ONNX node attributes (perm/strides/pads) + initializers."""
from pathlib import Path

import onnx

HOME = Path.home()
ONNX = HOME / "stt-research/models/parismita/hi/model.int8.onnx"
model = onnx.load(str(ONNX), load_external_data=False)
for n in model.graph.node:
    if n.name.startswith("/pre_encode/") or n.name.startswith("/featurizer") or "pre_encode" in n.name:
        attrs = {}
        for a in n.attribute:
            if a.name in ("perm", "strides", "pads", "kernel_shape", "dilations", "group"):
                attrs[a.name] = list(a.ints) if a.ints else a.i
        print(f"{n.op_type:12s} {n.name:45s} {attrs} in={list(n.input)[:3]} out={list(n.output)[:2]}")
print("\n== initializer shapes containing pre_encode ==")
for init in model.graph.initializer:
    if "pre_encode" in init.name:
        print(f"  {init.name} {list(init.dims)}")
print("\n== first 12 graph nodes overall ==")
for n in model.graph.node[:12]:
    print(f"  {n.op_type:12s} {n.name} in={list(n.input)[:3]}")
