"""Small-slice chunked-vs-batch exactness test for static DQL on layer-0 attention.

Builds (from the frozen encoder) a standalone layer-0 int8 attention subgraph and
its KV-cache (chunked) variant, plus static-DQL patches of both using TV-calibrated
scale/zp. Then compares chunked runs vs full-sequence runs on real TV x_norm slices.
Temp only.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
M = ROOT / "models-native/parakeet06b-v2"
D = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static")
L0 = D / "l0"
L0.mkdir(exist_ok=True)

X = "/layers.0/norm_self_att/LayerNormalization_output_0"
MASK = "/layers.0/self_attn/Unsqueeze_35_output_0"
OUT_T = "/layers.0/self_attn/linear_out/MatMul_output_0"
PRESENT_K = "kvcache/present_key"
PRESENT_V = "kvcache/present_value"
T_TOTAL = "kvcache/T_total"
DQL_NAMES = ["/layers.0/norm_self_att/LayerNormalization_output_0_QuantizeLinear",
             "/layers.0/self_attn/Reshape_8_output_0_QuantizeLinear",
             "/pos_enc/Slice_output_0_QuantizeLinear"]


def build_standalone():
    t0 = time.time()
    m = onnx.load(str(M / "encoder.int8.onnx"), load_external_data=False)
    g = m.graph
    prod = {}
    for i, n in enumerate(g.node):
        for o in n.output:
            prod[o] = i
    gather_idx = None
    for i, n in enumerate(g.node):
        if n.name == "/Gather":
            assert list(n.input) == ["/Shape_output_0", "/Constant_output_0"], list(n.input)
            gather_idx = i
            break
    assert gather_idx is not None
    STOPS = {X, MASK, "__SHAPE_OUT__"}
    need = set()

    def visit(t):
        if t in STOPS:
            return
        idx = prod.get(t)
        if idx is None or idx in need:
            return
        need.add(idx)
        n = g.node[idx]
        for inp in n.input:
            if not inp:
                continue
            if idx == gather_idx and inp == "/Shape_output_0":
                visit("__SHAPE_OUT__")
            else:
                visit(inp)

    visit(OUT_T)
    nodes = [g.node[i] for i in sorted(need)]
    inits = {i.name: i for i in g.initializer}
    prod_after = {o for n in nodes for o in n.output} | {"/Shape_output_0"}
    used = {inp for n in nodes for inp in n.input if inp}
    needed = [inits[k] for k in used if k in inits and k not in prod_after]
    missing = [t for t in used if t not in prod_after and t not in inits and t not in STOPS]
    assert not missing, missing
    new_nodes = [helper.make_node("Shape", [X], ["/Shape_output_0"], name="/Shape_x")] + nodes
    new_inputs = [
        helper.make_tensor_value_info(X, TensorProto.FLOAT, ["B", "T", 1024]),
        helper.make_tensor_value_info(MASK, TensorProto.BOOL, ["B", 1, "T", "T"]),
    ]
    new_outputs = [helper.make_tensor_value_info(OUT_T, TensorProto.FLOAT, ["B", "T", 1024])]
    ng = helper.make_graph(new_nodes, "l0_attn_orig", new_inputs, new_outputs, initializer=needed)
    keep_names = set()
    for n in new_nodes:
        keep_names.update(n.output); keep_names.update(n.input)
    ng.value_info.extend([v for v in g.value_info if v.name in keep_names])
    nm = helper.make_model(ng, opset_imports=list(m.opset_import), ir_version=m.ir_version)
    nm.producer_name = "dql_static_l0"
    onnx.checker.check_model(nm)
    p = L0 / "orig_l0attn.onnx"
    onnx.save(nm, str(p))
    del m, nm
    print("built", p.name, round(p.stat().st_size / 2**20, 2), "MB in", round(time.time() - t0, 1), "s", flush=True)
    return onnx.load(str(p))


def make_cached(m_in, out_path):
    m = onnx.ModelProto(); m.CopyFrom(m_in)
    g = m.graph
    old_in = list(g.input)
    assert old_in[0].name == X and old_in[1].name == MASK
    del g.input[:]
    g.input.extend([
        old_in[0],
        helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, ["B", 1, "T", "T_total"]),
        helper.make_tensor_value_info("past_key", TensorProto.FLOAT, ["B", 8, 128, "T_past"]),
        helper.make_tensor_value_info("past_value", TensorProto.FLOAT, ["B", 8, "T_past", 128]),
        helper.make_tensor_value_info("cache_len", TensorProto.INT64, []),
    ])
    g.output.append(helper.make_tensor_value_info(PRESENT_K, TensorProto.FLOAT, ["B", 8, 128, "T_total"]))
    g.output.append(helper.make_tensor_value_info(PRESENT_V, TensorProto.FLOAT, ["B", 8, "T_total", 128]))
    new_nodes = []
    for n in g.node:
        nm = n.name
        if nm in ("/layers.0/self_attn/Cast_1", "/layers.0/self_attn/Cast_2"):
            assert list(n.input) == [MASK], list(n.input)
            n.input[0] = "attn_mask"
            new_nodes.append(n)
        elif nm == "/Gather":
            new_nodes.append(n)
            new_nodes.append(helper.make_node("Add", ["/Gather_output_0", "cache_len"], [T_TOTAL], name="kvcache/Add_total_len"))
        elif nm == "/pos_enc/Sub":
            assert list(n.input)[0] == "/pos_enc/Constant_output_0"
            n.input[1] = T_TOTAL
            new_nodes.append(n)
        elif nm == "/pos_enc/Add":
            assert list(n.input)[0] == "/pos_enc/Constant_1_output_0"
            n.input[1] = T_TOTAL
            new_nodes.append(n)
        elif nm == "/layers.0/self_attn/MatMul_1":
            new_nodes.append(helper.make_node("Concat", ["past_key", "/layers.0/self_attn/Transpose_5_output_0"], [PRESENT_K], name="kvcache/Concat_key", axis=3))
            new_nodes.append(helper.make_node("Concat", ["past_value", "/layers.0/self_attn/Transpose_output_0"], [PRESENT_V], name="kvcache/Concat_value", axis=2))
            n.input[1] = PRESENT_K
            new_nodes.append(n)
        elif nm == "/layers.0/self_attn/MatMul_2":
            n.input[1] = PRESENT_V
            new_nodes.append(n)
        else:
            new_nodes.append(n)
    del g.node[:]; g.node.extend(new_nodes)
    del g.value_info[:]
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return m


def fix_dql(m_in, out_path, params):
    m = onnx.ModelProto(); m.CopyFrom(m_in)
    g = m.graph
    n_repl = 0
    new_nodes = []
    removed_vi = set()
    for n in g.node:
        if n.op_type == "DynamicQuantizeLinear":
            assert n.name in params, n.name
            p = params[n.name]
            x, y, s, z = list(n.input)[0], list(n.output)[0], list(n.output)[1], list(n.output)[2]
            assert p["x"] == x and p["y"] == y
            g.initializer.append(numpy_helper.from_array(np.array(p["scale"], dtype=np.float32), s))
            g.initializer.append(numpy_helper.from_array(np.array(p["zp"], dtype=np.uint8), z))
            removed_vi.update([s, z])
            new_nodes.append(helper.make_node("QuantizeLinear", [x, s, z], [y], name=n.name))
            n_repl += 1
        else:
            new_nodes.append(n)
    assert n_repl == 3, n_repl
    del g.node[:]; g.node.extend(new_nodes)
    kept = [vi for vi in g.value_info if vi.name not in removed_vi]
    del g.value_info[:]; g.value_info.extend(kept)
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return m


def sess(path, threads=2):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def stats(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    d = np.abs(a - b)
    denom = max(float(np.abs(b).max()), 1e-12)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "max_rel_to_peak": float(d.max() / denom),
            "rel_l2": float(np.sqrt((d ** 2).sum() / max((b ** 2).sum(), 1e-12))),
            "exact_frac": float((a == b).mean())}


def main():
    static_params = {p["name"]: p for p in json.loads((D / "calib_tv.json").read_text())["params"]}
    l0p = {k: static_params[k] for k in DQL_NAMES}
    print("layer0 DQL calib:", json.dumps({k: {"scale": v["scale"], "zp": v["zp"], "dmin": v["dmin"], "dmax": v["dmax"]} for k, v in l0p.items()}), flush=True)
    if not (L0 / "orig_l0attn.onnx").exists():
        orig = build_standalone()
    else:
        orig = onnx.load(str(L0 / "orig_l0attn.onnx"))
    if not (L0 / "cached_l0attn.onnx").exists():
        make_cached(orig, L0 / "cached_l0attn.onnx")
    if not (L0 / "orig_l0attn_static.onnx").exists():
        fix_dql(orig, L0 / "orig_l0attn_static.onnx", l0p)
    if not (L0 / "cached_l0attn_static.onnx").exists():
        cached = onnx.load(str(L0 / "cached_l0attn.onnx"))
        fix_dql(cached, L0 / "cached_l0attn_static.onnx", l0p)

    s_orig = sess(L0 / "orig_l0attn.onnx")
    s_stat = sess(L0 / "orig_l0attn_static.onnx")
    s_corig = sess(L0 / "cached_l0attn.onnx")
    s_cstat = sess(L0 / "cached_l0attn_static.onnx")

    xnorm = np.load(D / "tv_l0_xnorm.npy")  # (1, 543, 1024) real TV layer-0 attn input
    z = np.zeros((1, 1, 1, 1))
    res = {"source": "tv_l0_xnorm.npy", "chunks_per_slice": None, "slices": []}
    chunks = [30, 30, 20]
    res["chunks_per_slice"] = chunks
    for sl in (slice(0, 80), slice(200, 280), slice(400, 480)):
        x = np.ascontiguousarray(xnorm[:, sl, :])
        B, T, _ = x.shape
        assert T == sum(chunks)
        full_mask = np.zeros((B, 1, T, T), dtype=bool)
        out_orig = s_orig.run(None, {X: x, MASK: full_mask})[0]
        out_stat = s_stat.run(None, {X: x, MASK: full_mask})[0]

        def chunked(sess_obj, with_cache):
            pk = np.zeros((B, 8, 128, 0), dtype=np.float32)
            pv = np.zeros((B, 8, 0, 128), dtype=np.float32)
            outs = []
            s0 = 0
            for Lc in chunks:
                e = s0 + Lc
                if with_cache:
                    msk = np.zeros((B, 1, Lc, e), dtype=bool)
                    o = sess_obj.run(None, {X: x[:, s0:e, :], "attn_mask": msk, "past_key": pk,
                                            "past_value": pv, "cache_len": np.array(s0, dtype=np.int64)})
                    outs.append(o[0]); pk, pv = o[1], o[2]
                else:
                    # prefix call on a full-attention graph with zero mask
                    msk = np.zeros((B, 1, e, e), dtype=bool)
                    outs.append(sess_obj.run(None, {X: x[:, :e, :], MASK: msk})[0][:, s0:e, :])
                s0 = e
            return np.concatenate(outs, axis=1)

        chunk_orig = chunked(s_corig, True)
        chunk_stat = chunked(s_cstat, True)
        row = {
            "slice": [int(sl.start), int(sl.stop)],
            "full_static_vs_full_orig_int8": stats(out_stat, out_orig),
            "orig_int8_chunked_cached_vs_orig_full": stats(chunk_orig, out_orig),
            "static_chunked_cached_vs_static_full": stats(chunk_stat, out_stat),
            "static_chunked_cached_vs_orig_full": stats(chunk_stat, out_orig),
            "static_chunked_vs_orig_chunked": stats(chunk_stat, chunk_orig),
        }
        res["slices"].append(row)
        print(json.dumps(row), flush=True)
    (D / "chunk_exactness_l0.json").write_text(json.dumps(res, indent=1))
    print("wrote chunk_exactness_l0.json")


if __name__ == "__main__":
    main()
