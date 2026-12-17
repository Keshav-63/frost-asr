import json
import numpy as np
import onnxruntime as ort
from pathlib import Path

D = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static")
L0 = D / "l0"
X = "/layers.0/norm_self_att/LayerNormalization_output_0"
MASK = "/layers.0/self_attn/Unsqueeze_35_output_0"


def sess(p):
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
    return ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])


def stats(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return (float(d.max()), float(d.mean()), float(d.max() / max(float(np.abs(b).max()), 1e-12)),
            float((a == b).mean()))


xnorm = np.load(D / "tv_l0_xnorm.npy")
x = np.ascontiguousarray(xnorm[:, :80, :])
s_full = sess(L0 / "orig_l0attn_static.onnx")
s_c = sess(L0 / "cached_l0attn_static.onnx")
outs = s_c.run(None, {X: x, "attn_mask": np.zeros((1, 1, 80, 80), dtype=bool),
                      "past_key": np.zeros((1, 8, 128, 0), np.float32),
                      "past_value": np.zeros((1, 8, 0, 128), np.float32),
                      "cache_len": np.array(0, dtype=np.int64)})
out_c80 = outs[0]
out_full = s_full.run(None, {X: x, MASK: np.zeros((1, 1, 80, 80), dtype=bool)})[0]
print("cached cache_len=0 T=80 vs full:", stats(out_c80, out_full))

# single chunk only (L=30)
o30 = s_full.run(None, {X: x[:, :30, :], MASK: np.zeros((1, 1, 30, 30), dtype=bool)})[0]
c30 = s_c.run(None, {X: x[:, :30, :], "attn_mask": np.zeros((1, 1, 30, 30), dtype=bool),
                     "past_key": np.zeros((1, 8, 128, 0), np.float32),
                     "past_value": np.zeros((1, 8, 0, 128), np.float32),
                     "cache_len": np.array(0, dtype=np.int64)})[0]
print("cached chunk0 L=30 vs full prefix30:", stats(c30, o30))
print("full prefix30 vs full80 rows0:30:", stats(o30, out_full[:, :30, :]))
print("cached chunk0 (from 80 run) rows0:30 vs full80 rows0:30:", stats(out_c80[:, :30, :], out_full[:, :30, :]))
print("cached cache0 80 vs full prefix30: diff per row max first 35 rows:",
      [round(float(np.abs(out_c80[0, i] - o30[0, i]).max()), 3) if i < 30 else None for i in range(0, 32, 5)])

# inspect key nodes
m = __import__("onnx").load(str(L0 / "cached_l0attn.onnx"))
for n in m.graph.node:
    if n.name in ("/Gather", "kvcache/Add_total_len", "/pos_enc/Sub", "/pos_enc/Add", "/layers.0/self_attn/MatMul_1",
                  "/layers.0/self_attn/MatMul_2", "kvcache/Concat_key", "kvcache/Concat_value",
                  "/layers.0/self_attn/Cast_1", "/layers.0/self_attn/Cast_2"):
        print(n.op_type, n.name, "IN", list(n.input), "OUT", list(n.output), [(a.name, a.i, list(a.ints)) for a in n.attribute])
