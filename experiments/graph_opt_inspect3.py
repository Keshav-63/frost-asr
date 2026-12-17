import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from onnx import numpy_helper, helper
from frost.stream import stateful_encoder as se

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
inits = {t.name: t for t in g.initializer}
consts = {}
for nd in g.node:
    if nd.op_type == "Constant":
        for a in nd.attribute:
            if a.name == "value":
                consts[nd.output[0]] = a.t

def get_arr(name):
    if name in consts: return numpy_helper.to_array(consts[name])
    if name in inits: return numpy_helper.to_array(inits[name])
    return None

for nm in ["onnx::Slice_1244", "/pos_enc/Constant_2_output_0", "/pos_enc/Constant_3_output_0", "/pos_enc/Constant_4_output_0", "/pos_enc/Constant_5_output_0", "/pos_enc/Constant_6_output_0"]:
    a = get_arr(nm)
    print(nm, None if a is None else (a.dtype, a.shape, a.ravel()[:6]))

# producer of onnx::Slice_1244
for nd in g.node:
    if "onnx::Slice_1244" in nd.output:
        print("producer of Slice_1244:", nd.op_type, nd.name, list(nd.input), {a.name: helper.get_attribute_value(a) for a in nd.attribute})
        t = [a.t for a in nd.attribute if a.name == "value"][0]
        a = numpy_helper.to_array(t)
        print(" value:", a.dtype, a.shape, a.ravel()[:6])

# linear_pos chain for layer 0: find Reshape_3 target shape and Transpose_3, MatMul consumer
for nm in ["/layers.0/self_attn/Reshape_3", "/layers.0/self_attn/Concat_3", "/layers.0/self_attn/Transpose_3", "/layers.0/self_attn/MatMul", "/layers.0/self_attn/Transpose_2", "/layers.0/self_attn/Add_2", "/layers.0/self_attn/Shape_1"]:
    for nd in g.node:
        if nd.name == nm:
            print(nd.op_type, nd.name, "in", list(nd.input), "out", list(nd.output), {a.name: helper.get_attribute_value(a) for a in nd.attribute})
            for x in nd.input:
                a = get_arr(x)
                if a is not None and a.size <= 16:
                    print("    const", x, a.dtype, a.shape, a.ravel())

# consumers of Shape_1 etc for layer 0 self_attn
uses = {}
for nd in g.node:
    for x in nd.input:
        uses.setdefault(x, []).append(nd.name)
for x in ["/layers.0/self_attn/Reshape_3_output_0", "/layers.0/self_attn/MatMul_output_0", "/pos_enc/Slice_output_0", "/pos_enc/Slice_output_0_quantized", "/pos_enc/Slice_output_0_scale"]:
    print("uses of", x, "->", uses.get(x))

# check dtypes: pos slice input & linear_pos weight
for nm in ["/pos_enc/Slice_output_0", "/layers.0/self_attn/linear_pos/MatMul_output_0", "onnx::MatMul_6876_quantized", "onnx::MatMul_6876_scale", "onnx::MatMul_6876_zero_point", "onnx::Conv_6774_quantized", "onnx::Conv_6774_scale", "onnx::Conv_6774_zero_point"]:
    a = get_arr(nm)
    print(nm, None if a is None else (a.dtype, a.shape, a.ravel()[:4]))

# check graph value_info for shapes maybe
vi = {v.name: v for v in g.value_info}
for nm in ["/layers.0/self_attn/linear_pos/MatMul_output_0", "/layers.0/self_attn/Transpose_3_output_0", "/layers.0/self_attn/Reshape_3_output_0", "/pos_enc/Slice_output_0"]:
    v = vi.get(nm)
    if v is not None:
        print("vi", nm, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim], v.type.tensor_type.elem_type)
    else:
        print("no vi", nm)
print("n value_info", len(g.value_info))
