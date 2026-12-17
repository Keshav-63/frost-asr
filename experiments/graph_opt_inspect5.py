import sys
from pathlib import Path
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from onnx import numpy_helper, helper
from frost.stream import stateful_encoder as se

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
inits = {t.name: t for t in g.initializer}
by_out = {}
for nd in g.node:
    for o in nd.output:
        by_out[o] = nd

def show(name_or_out, hops=3, depth=0, seen=None):
    if seen is None: seen = set()
    if depth > hops: return
    nd = by_out.get(name_or_out)
    if nd is None: return
    if nd.op_type == "Constant":
        for a in nd.attribute:
            if a.name == "value":
                arr = numpy_helper.to_array(a.t)
                print("  "*depth + f"{nd.op_type} {nd.name} -> {name_or_out} const {arr.dtype}{list(arr.shape)} {arr.ravel()[:8] if arr.size<=8 else ''}")
        return
    print("  "*depth + f"{nd.op_type} {nd.name} in={list(nd.input)} -> {list(nd.output)}")
    for x in nd.input:
        if x in seen: continue
        seen.add(x)
        if x in inits:
            t = inits[x]; print("  "*(depth+1) + f"INIT {x} dtype={t.data_type} dims={list(t.dims)}")
        elif x in by_out:
            show(x, hops, depth+1, seen)
        else:
            print("  "*(depth+1) + f"(graph input / other) {x}")

print("=== conv Where condition chain (layer 0) ===")
show("/layers.0/conv/Where_output_0", hops=8)
print("=== depthwise bias producer ===")
show("/layers.0/conv/depthwise_conv/Conv_output_0_bias_reshape_output", hops=4)
print("=== depthwise conv inputs ===")
for nm in ["/layers.0/conv/depthwise_conv/Pad", "/layers.0/conv/depthwise_conv/Pad_output_0_QuantizeLinear", "/layers.0/conv/depthwise_conv/Conv_quant"]:
    nd = by_out.get({"/layers.0/conv/depthwise_conv/Pad":"/layers.0/conv/depthwise_conv/Pad_output_0"}.get(nm, nm))
    targets = [n for n in g.node if n.name == nm]
    for nd in targets:
        print(nd.op_type, nd.name, list(nd.input), "->", list(nd.output))
        for x in nd.input:
            if x in inits:
                t = inits[x]; print("   INIT", x, t.data_type, list(t.dims), "rawlen", len(t.raw_data))

print("=== Not_1 producer (conv Where condition) ===")
show("/layers.0/conv/Where", hops=0)
nd = [n for n in g.node if n.name == "/layers.0/conv/Where"][0]
for x in nd.input:
    show(x, hops=10, seen=set())

print("=== self_attn mask chain layer0 ===")
for nm in ["/layers.0/self_attn/Cast_1", "/layers.0/self_attn/Cast_2", "/layers.0/self_attn/Where", "/layers.0/self_attn/Where_1"]:
    nd = by_out[nm] if nm in by_out else [n for n in g.node if n.name == nm][0]
    print(nd.op_type, nd.name, list(nd.input), "->", list(nd.output))

print("=== pos_enc consumers ===")
uses = {}
for nd in g.node:
    for x in nd.input:
        if x: uses.setdefault(x, []).append(nd.name)
for x in ["/pos_enc/Sub_output_0","/pos_enc/Add_output_0","/pos_enc/Sub_1_output_0","/pos_enc/Slice_output_0","/pos_enc/Slice_output_0_quantized","/pos_enc/Slice_output_0_scale","/pos_enc/Slice_output_0_zero_point","/pos_enc/Add","/pos_enc/Sub"]:
    print(x, "->", len(uses.get(x, [])), uses.get(x, [])[:4])

# attn constants for layer0: Constant_10 (gather index), Concat_4 / Reshape_4 / Slice / Slice_1 / Slice_3 / Pad (rel shift)
print("=== layer0 attn structure ===")
for nm in ["/layers.0/self_attn/Slice_3","/layers.0/self_attn/Pad","/layers.0/self_attn/Add_2","/layers.0/self_attn/Slice_1","/layers.0/self_attn/Concat_5","/layers.0/self_attn/Concat_6","/layers.0/self_attn/Slice_2","/layers.0/self_attn/Shape_2","/layers.0/self_attn/Shape_3","/layers.0/self_attn/Shape_4","/layers.0/self_attn/Shape_5"]:
    nds = [n for n in g.node if n.name == nm]
    for nd in nds:
        print(nd.op_type, nd.name, "in", list(nd.input), "out", list(nd.output), {a.name: helper.get_attribute_value(a) for a in nd.attribute if a.name != "value"})
for nm in ["/layers.0/self_attn/Constant_10_output_0","/layers.0/self_attn/Constant_96_output_0","/layers.0/self_attn/Constant_97_output_0","/layers.0/self_attn/Constant_98_output_0","/layers.0/self_attn/Constant_99_output_0","/layers.0/self_attn/Constant_104_output_0","/layers.0/self_attn/Constant_105_output_0","/layers.0/self_attn/Constant_107_output_0"]:
    nd = by_out.get(nm)
    if nd is not None and nd.op_type == "Constant":
        for a in nd.attribute:
            if a.name == "value":
                arr = numpy_helper.to_array(a.t); print(nm, arr.dtype, list(arr.shape), arr.ravel()[:6])
