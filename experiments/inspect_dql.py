import onnx, re, json
from collections import Counter
from pathlib import Path
from onnx import numpy_helper
M = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
m = onnx.load(str(M / "encoder.int8.onnx"), load_external_data=False)
g = m.graph
print("ir", m.ir_version, "opsets", [(o.domain, o.version) for o in m.opset_import])
print("inputs", [(i.name, i.type.tensor_type.elem_type, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in g.input])
print("outputs", [(o.name, o.type.tensor_type.elem_type, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in g.output])
print("nodes", len(g.node), "inits", len(g.initializer))
print(Counter(n.op_type for n in g.node).most_common(40))
prod = {}
for n in g.node:
    for o in n.output: prod[o] = n
out_names = {o.name for o in g.output}
init_names = {i.name for i in g.initializer}
inp_names = {i.name for i in g.input}
dql = [n for n in g.node if n.op_type == "DynamicQuantizeLinear"]
print("DQL count", len(dql))
print("DQL input also graph input:", [n.name for n in dql if n.input[0] in inp_names])
print("DQL output is graph output:", [(n.name, o) for n in dql for o in n.output if o in out_names])
# consumers of scale/zp
pat = Counter()
cons_kinds = Counter()
for n in dql:
    x, y, s, z = n.input[0], n.output[0], n.output[1], n.output[2]
    for t in (y, s, z):
        cs = [c for c in g.node if t in c.input]
        pat[(t == y, len(cs))] += 1
        for c in cs:
            cons_kinds[(("y" if t == y else "s" if t == s else "z"), c.op_type)] += 1
print("consumer count patterns", pat)
print("consumer kinds", cons_kinds)
# sample DQL nodes
import random
for n in dql[:5] + dql[-3:]:
    print("DQL", n.name, "| in:", list(n.input), "| out:", list(n.output))
    for t in n.output:
        cs = [c for c in g.node if t in c.input]
        print("    ", t, "->", [(c.op_type, c.name) for c in cs][:6])
# per-layer DQL counts and names
by = Counter()
for n in dql:
    mm = re.search(r"layers\.(\d+)", n.name)
    by[mm.group(1) if mm else "other"] += 1
print("per-layer DQL counts", dict(sorted(by.items(), key=lambda kv: (kv[0]=="other", int(kv[0]) if kv[0]!="other" else 0))))
small = [n.name for n in dql if not re.search(r"layers\.(\d+)", n.name)]
print("non-layer DQL:", small)
# provide value_info for DQL input?
vi = {v.name for v in g.value_info}
print("dql input in value_info", sum(1 for n in dql if n.input[0] in vi), "of", len(dql))
