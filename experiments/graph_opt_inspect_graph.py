import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
import onnx
from onnx import numpy_helper, helper
from frost.stream import stateful_encoder as se

t0 = time.time()
m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
print("loaded", time.time()-t0, "nodes", len(g.node), "in", [i.name for i in g.input], "out", [o.name for o in g.output])

# find all nodes whose name contains pos_enc, linear_pos, depthwise_conv (layer 0), self_attn (layer 0)
def show(pred, limit=80):
    n = 0
    for i, nd in enumerate(g.node):
        if pred(nd.name):
            attrs = {a.name: helper.get_attribute_value(a) for a in nd.attribute}
            print(i, nd.op_type, nd.name, "in=", list(nd.input), "out=", list(nd.output), "attrs=", {k: (v if not isinstance(v, onnx.TensorProto) else "T") for k, v in attrs.items()})
            n += 1
            if n >= limit: break

print("=== pos_enc nodes ===")
show(lambda s: s.startswith("/pos_enc"), 100)
print("=== layer0 linear_pos / MatMul ===")
show(lambda s: s.startswith("/layers.0/self_attn") and ("linear_pos" in s or "MatMul" in s or "pos" in s.lower() or "Transpose" in s or "Where" in s or "Slice" in s or "Concat" in s or "Cast" in s or "Softmax" in s), 100)
print("=== layer0 conv nodes ===")
show(lambda s: s.startswith("/layers.0/conv"), 100)
