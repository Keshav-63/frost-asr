#!/usr/bin/env python3
"""Print perm attrs for graph-entry Transpose nodes + conv0 output shape info."""
from pathlib import Path

import onnx

HOME = Path.home()
model = onnx.load(str(HOME / "stt-research/models/parismita/hi/model.int8.onnx"), load_external_data=False)
for n in model.graph.node[:14]:
    attrs = {a.name: list(a.ints) for a in n.attribute if a.ints}
    print(f"{n.op_type:12s} {n.name:35s} {attrs} in={list(n.input)[:2]}")
