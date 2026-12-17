"""Build stats probe: for each of the 223 DQL inputs emit ReduceMin + ReduceMax scalars.
Keeps peak memory low (no big graph outputs). Temp only.
"""
import json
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
dql_info = json.loads((D / "dql_nodes.json").read_text())
assert len(dqls) == 223 == len(dql_info)
added = 0
for i, (n, info) in enumerate(zip(dqls, dql_info)):
    assert n.name == info["name"] and list(n.input)[0] == info["x"]
    x = info["x"]
    mn, mx = f"dqlprobe/{i}/min", f"dqlprobe/{i}/max"
    g.node.append(helper.make_node("ReduceMin", [x], [mn], name=f"dqlprobe/{i}/reduce_min", keepdims=0))
    g.node.append(helper.make_node("ReduceMax", [x], [mx], name=f"dqlprobe/{i}/reduce_max", keepdims=0))
    g.output.append(helper.make_tensor_value_info(mn, TensorProto.FLOAT, []))
    g.output.append(helper.make_tensor_value_info(mx, TensorProto.FLOAT, []))
    added += 1
# also expose layer-0 attention input (x_norm) for the small-slice chunked test
L0X = "/layers.0/norm_self_att/LayerNormalization_output_0"
g.output.append(helper.make_tensor_value_info(L0X, TensorProto.FLOAT, None))
out = D / "probe_stats.onnx"
onnx.save(m, str(out))
print("added", added, "stats pairs; saved", round(out.stat().st_size / 2**20, 1), "MB in", round(time.time() - t0, 1), "s", flush=True)
