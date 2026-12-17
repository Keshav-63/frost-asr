import sys
from pathlib import Path
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from frost.stream import stateful_encoder as se

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
by_out = {}
for nd in g.node:
    for o in nd.output:
        by_out[o] = nd
for k in range(24):
    mm = by_out[f"/layers.{k}/self_attn/linear_pos/MatMul_output_0_output_quantized"]
    print(k, mm.op_type, list(mm.input))
    if k >= 2: break
# all distinct weight inputs
ws = set()
for k in range(24):
    mm = by_out[f"/layers.{k}/self_attn/linear_pos/MatMul_output_0_output_quantized"]
    ws.add(tuple(mm.input[1:]))
print("distinct linear_pos weight/input tuples:", len(ws), ws)
# check Reshape_3 Concat_3 Unsqueeze_3 producer
for k in (0, 1):
    u = by_out[f"/layers.{k}/self_attn/Unsqueeze_3_output_0"]
    print(k, "Unsqueeze_3:", u.op_type, list(u.input))
    for x in u.input:
        nd = by_out.get(x)
        if nd is not None:
            print("   ", nd.op_type, nd.name, list(nd.input), list(nd.output))
        else:
            for nd in g.node:
                if x in nd.output:
                    print("   const:", nd.op_type, nd.name, [(a.name, onnx.helper.get_attribute_value(a)) for a in nd.attribute if a.name != "value"], list(nd.input))
# what consumes Shape_1 output
for nd in g.node:
    if "/layers.0/self_attn/" in nd.name and "/layers.0/self_attn/Shape_1_output_0" in nd.input:
        print("Shape_1 consumer:", nd.op_type, nd.name, list(nd.input), list(nd.output))
for nd in g.node:
    if nd.name.startswith("/layers.0/self_attn/") and any(x.startswith("/layers.0/self_attn/Gather") or x.startswith("/layers.0/self_attn/Unsqueeze_3") or x.startswith("/layers.0/self_attn/Shape_1") for x in nd.input):
        print(nd.op_type, nd.name, list(nd.input), "->", list(nd.output))
# Shape_1 -> Gather -> Unsqueeze_3? print all nodes that use /layers.0/self_attn/Shape_1_output_0 transitively up to 3 hops
frontier = {"/layers.0/self_attn/Shape_1_output_0"}
for hop in range(5):
    nxt = set()
    for nd in g.node:
        if any(x in frontier for x in nd.input):
            if "/layers.0/self_attn/" in nd.name or "/layers.0/" in nd.name:
                print("hop", hop, nd.op_type, nd.name, list(nd.input), "->", list(nd.output)); nxt.update(nd.output)
    frontier = nxt
    if not frontier: break
