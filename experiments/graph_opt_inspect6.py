import sys
from pathlib import Path
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from frost.stream import stateful_encoder as se
import gopt_lib as G

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
bo = G.by_output(g)
# consumers of /pos_enc/Slice_output_0 per layer
cons = [n.name for n in g.node if "/pos_enc/Slice_output_0" in n.input]
print("consumers of pos slice (first 8, count):", cons[:8], len(cons))
for k in (0, 1, 2):
    p = f"/layers.{k}/self_attn/"
    sh1 = G.node_by_name(g, p + "Shape_1")
    print(k, "Shape_1 in:", list(sh1.input), "out:", list(sh1.output))
    # find Shape nodes taking pos slice
    ss = [n.name for n in g.node if n.input and n.input[0] == "/pos_enc/Slice_output_0"]
    print("   layer", k, "shape of pos slice:", ss)

# debug dw chain layer 0
p = "/layers.0/conv/depthwise_conv/"
ci = G.node_by_name(g, p + "Conv_quant")
print("ci", ci.op_type, list(ci.input), list(ci.output))
dql = bo[ci.input[0]]; pad = bo[dql.input[0]]
print("dql", dql.op_type, dql.name, list(dql.output)); print("pad", pad.op_type, pad.name, list(pad.input), list(pad.output))
cast = bo[ci.output[0]]; print("cast", cast.op_type, cast.name, list(cast.output))
out_mul = bo[cast.output[0]]; print("out_mul", out_mul.op_type, out_mul.name, list(out_mul.input), list(out_mul.output))
print("out_mul.input[1] producer:", G.bo if False else bo[out_mul.input[1]].op_type, bo[out_mul.input[1]].name)
smul = bo[out_mul.input[1]]; print("smul", smul.op_type, smul.name, list(smul.input))
bias_add = bo[out_mul.output[0]]; print("bias_add", bias_add.op_type, bias_add.name, list(bias_add.input))
br = bo[bias_add.input[1]]; print("bias_reshape", br.op_type, br.name, list(br.input))

# debug nomask chain layer 0
p = "/layers.0/self_attn/"
wh = G.node_by_name(g, p + "Where"); print("wh", wh.op_type, wh.name, list(wh.input), list(wh.output))
print("consumer of wh output:", bo[wh.output[0]].op_type, bo[wh.output[0]].name)
c1 = G.node_by_name(g, p + "Cast_1"); print("c1", list(c1.input), list(c1.output))
