"""Build probe model: expose every DQL input tensor as a graph output (all 223).
Temp script only; repo untouched.
"""
import json
import sys
import time
from pathlib import Path

import onnx
from onnx import TensorProto, helper

M = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
D = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static")

t0 = time.time()
m = onnx.load(str(M / "encoder.int8.onnx"), load_external_data=False)
g = m.graph
dqls = [n for n in g.node if n.op_type == "DynamicQuantizeLinear"]
print("loaded in", round(time.time() - t0, 1), "s; dql", len(dqls), flush=True)

dql_info = []
seen = {}
for n in dqls:
    x, y, s, z = list(n.input)[0], list(n.output)[0], list(n.output)[1], list(n.output)[2]
    dql_info.append({"name": n.name, "x": x, "y": y, "scale": s, "zp": z})
    if x not in seen:
        seen[x] = len(seen)
        g.output.append(helper.make_tensor_value_info(x, TensorProto.FLOAT, None))
# drop any existing value_info clash not needed
(D / "dql_nodes.json").write_text(json.dumps(dql_info, indent=1))
print("unique inputs", len(seen), flush=True)
out = D / "probe_all.onnx"
onnx.save(m, str(out))
print("saved", out, round(out.stat().st_size / 2**20, 1), "MB in", round(time.time() - t0, 1), "s", flush=True)
