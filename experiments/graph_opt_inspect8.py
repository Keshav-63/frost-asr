import sys
from pathlib import Path
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
import onnx
from onnx import helper, numpy_helper
from frost.stream import stateful_encoder as se
import gopt_lib as G

m = onnx.load(str(se.resolve_model_paths().encoder), load_external_data=False)
g = m.graph
for n in g.node:
    if n.name.startswith("/pre_encode/conv") and n.op_type in ("ConvInteger", "Conv", "Cast", "Mul", "Add", "DynamicQuantizeLinear", "MaxPool", "Relu", "Pad", "Transpose", "Reshape"):
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute if a.name != "value"}
        print(n.op_type, n.name, "in", list(n.input), "out", list(n.output), attrs)
