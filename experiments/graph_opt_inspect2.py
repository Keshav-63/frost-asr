import sys, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from onnx import numpy_helper, helper
from frost.stream import stateful_encoder as se

# 1. profile parse
prof = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\inference_eng\ort_profile_2026-12-17_21-56-13.json")
ev = json.loads(prof.read_text())
print("profile events", len(ev), "sample", {k: ev[0].get(k) for k in ("cat","name","dur","args")})
# aggregate node durations by name and op
node_by_name = {}
runs = 0
for e in ev:
    if e.get("cat") == "Session":
        runs += 1
print("session events", runs)
agg = defaultdict(lambda: [0.0, 0])
for e in ev:
    if e.get("cat") != "Node": continue
    args = e.get("args", {})
    nm = e.get("name")
    op = args.get("op_name", "")
    d = e.get("dur", 0)
    agg[(op, nm)][0] += d; agg[(op, nm)][1] += 1
# print top 60 nodes
items = sorted(agg.items(), key=lambda kv: -kv[1][0])[:70]
print("=== top nodes (profiled, total ms over 4 timed runs? counts shown) ===")
for (op, nm), (d, c) in items:
    print(f"{d/1000:8.2f} ms n={c:2d} {op:22s} {nm}")

# group by name prefix (strip layer number)
import re
grp = defaultdict(lambda: [0.0, 0])
for (op, nm), (d, c) in agg.items():
    g = re.sub(r"layers\.\d+", "layers.N", nm)
    g = re.sub(r"convsub/.*", lambda m: m.group(0), g)
    grp[(op, g)][0] += d; grp[(op, g)][1] += c
print("=== top grouped nodes ===")
for (op, g), (d, c) in sorted(grp.items(), key=lambda kv: -kv[1][0])[:70]:
    print(f"{d/1000:8.2f} ms n={c:3d} {op:22s} {g}")

# 2. initializers / constants of interest
m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
inits = {t.name: t for t in g.initializer}
consts = {}
for nd in g.node:
    if nd.op_type == "Constant":
        for a in nd.attribute:
            if a.name == "value":
                consts[nd.output[0]] = a.t
print("=== pos_enc constants ===")
for nm in ["/pos_enc/Constant_output_0","/pos_enc/Constant_1_output_0","/pos_enc/Constant_2_output_0","/pos_enc/Constant_3_output_0","/pos_enc/Constant_4_output_0","/pos_enc/Constant_5_output_0","/pos_enc/Constant_6_output_0"]:
    t = consts.get(nm)
    if t is not None:
        arr = numpy_helper.to_array(t)
        print(nm, arr.dtype, arr.shape, arr.ravel()[:5])
print("onnx::Slice_1244 in inits?", "onnx::Slice_1244" in inits)
for nm, t in inits.items():
    if "Slice_1244" in nm or "MatMul_6876" in nm or "Conv_6774" in nm or "MatMul_6864" in nm:
        print("init", nm, t.data_type, list(t.dims), len(t.raw_data) if t.raw_data else "float_data")
# linear_pos consumers
for nd in g.node:
    for x in nd.input:
        if x == "/layers.0/self_attn/linear_pos/MatMul_output_0":
            print("linear_pos out consumer:", nd.op_type, nd.name, list(nd.input), list(nd.output))
# check shapes of nodes between MatMul_quant_output_scale_mul and Add_1
for i, nd in enumerate(g.node):
    if nd.name in ("/layers.0/self_attn/linear_pos/MatMul_output_0_output_quantized_cast_output",):
        pass
# print nodes that use MatMul_output_0 transitively: just print names around /layers.0/self_attn that reference 'linear_pos'
for nd in g.node:
    if "/layers.0/self_attn/" in nd.name and ("linear_pos" in nd.name or "Add_1" in nd.name or "Reshape_4" in nd.name or "Shape" in nd.name):
        print(nd.op_type, nd.name, list(nd.input), "->", list(nd.output))
