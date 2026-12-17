import sys
from pathlib import Path
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from onnx import numpy_helper
from frost.stream import stateful_encoder as se
import gopt_lib as G

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
bo = G.by_output(g)
for k in (0, 1):
    p = f"/layers.{k}/self_attn/"
    r3 = G.node_by_name(g, p + "Reshape_3")
    print(k, "Reshape_3 inputs:", list(r3.input))
    concat3 = bo[r3.input[1]]
    print("  shape inputs:", list(concat3.input))
    for x in concat3.input:
        nd = bo.get(x)
        if nd is not None:
            print("   ", nd.op_type, nd.name, list(nd.input), list(nd.output))
            if nd.op_type == "Gather":
                idxc = bo.get(nd.input[1]); 
                print("      gather idx:", nd.input[1])
                for nd2 in g.node:
                    if nd2.op_type == "Constant" and nd2.output and nd2.output[0] == nd.input[1]:
                        a = numpy_helper.to_array([a.t for a in nd2.attribute if a.name == "value"][0]); print("      idx val:", a)
            if nd.op_type == "Unsqueeze":
                sh = bo.get(nd.input[0])
                print("      unsq src:", sh.op_type, sh.name, list(sh.input) if sh else None)
        else:
            print("    const/init", x)
    # what does layer k linear_pos MatMul output consumer look like
    mmq = G.node_by_name(g, p + "linear_pos/MatMul_quant")
    print("  linpos mm out:", list(mmq.output), "-> consumer:", [n.op_type + ":" + n.name for n in g.node if mmq.output[0] in n.input])
    # list Shape/Reshape nodes that use 'linear_pos' or Slice_output_0 in layer k
    for n in g.node:
        if n.name.startswith(p) and any("linear_pos" in x or "Slice_output_0" in x or "MatMul_output_0" in x for x in n.input):
            print("   node:", n.op_type, n.name, list(n.input))
