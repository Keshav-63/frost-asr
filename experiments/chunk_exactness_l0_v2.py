"""Chunked-vs-batch exactness test for static DQL on layer-0 attention (corrected refs).

For each chunk [s0,e] of a real TV x_norm slice:
  cached chunked output (orig int8 / static DQL) is compared against the
  full-sequence call on prefix x[:, :e] restricted to rows [s0:e] (the only
  rows that are causally comparable: they attend to past<=present keys).
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

D = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static")
L0 = D / "l0"
X = "/layers.0/norm_self_att/LayerNormalization_output_0"
MASK = "/layers.0/self_attn/Unsqueeze_35_output_0"


def sess(p):
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
    return ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])


def stats(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    d = np.abs(a - b)
    denom = max(float(np.abs(b).max()), 1e-12)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "max_rel_to_peak": float(d.max() / denom),
            "rel_l2": float(np.sqrt((d ** 2).sum() / max((b ** 2).sum(), 1e-12))),
            "exact_frac": float((a == b).mean())}


def main():
    s_orig = sess(L0 / "orig_l0attn.onnx")
    s_stat = sess(L0 / "orig_l0attn_static.onnx")
    s_corig = sess(L0 / "cached_l0attn.onnx")
    s_cstat = sess(L0 / "cached_l0attn_static.onnx")
    xnorm = np.load(D / "tv_l0_xnorm.npy")
    chunks = [30, 30, 20]
    res = {"source": "tv_l0_xnorm.npy", "chunks": chunks, "slices": []}
    for sl in (slice(0, 80), slice(200, 280), slice(400, 480)):
        x = np.ascontiguousarray(xnorm[:, sl, :])
        B, T, _ = x.shape
        pk = np.zeros((B, 8, 128, 0), np.float32); pv = np.zeros((B, 8, 0, 128), np.float32)
        pk_s = np.zeros((B, 8, 128, 0), np.float32); pv_s = np.zeros((B, 8, 0, 128), np.float32)
        rows = []
        cache_ok = {}
        s0 = 0
        for Lc in chunks:
            e = s0 + Lc
            ref_o = s_orig.run(None, {X: x[:, :e, :], MASK: np.zeros((B, 1, e, e), dtype=bool)})[0][:, s0:e, :]
            ref_s = s_stat.run(None, {X: x[:, :e, :], MASK: np.zeros((B, 1, e, e), dtype=bool)})[0][:, s0:e, :]
            msk = np.zeros((B, 1, Lc, e), dtype=bool)
            o = s_corig.run(None, {X: x[:, s0:e, :], "attn_mask": msk, "past_key": pk, "past_value": pv,
                                   "cache_len": np.array(s0, dtype=np.int64)})
            co = o[0]; pk, pv = o[1], o[2]
            os_ = s_cstat.run(None, {X: x[:, s0:e, :], "attn_mask": msk, "past_key": pk_s, "past_value": pv_s,
                                     "cache_len": np.array(s0, dtype=np.int64)})
            cs = os_[0]; pk_s, pv_s = os_[1], os_[2]
            row = {
                "chunk": [s0, e], "prefix_e": e,
                "orig_int8_chunked_vs_orig_prefix_rows": stats(co, ref_o),
                "static_chunked_vs_static_prefix_rows": stats(cs, ref_s),
                "static_chunked_vs_orig_prefix_rows": stats(cs, ref_o),
                "full_static_vs_full_orig_prefix_rows": stats(ref_s, ref_o),
                "static_vs_orig_chunked": stats(cs, co),
            }
            if e == T:
                row["static_chunked_last_vs_orig_full_last_rows"] = stats(cs, s_orig.run(
                    None, {X: x, MASK: np.zeros((B, 1, T, T), dtype=bool)})[0][:, s0:T, :])
            rows.append(row)
            print(json.dumps(row), flush=True)
            s0 = e
        res["slices"].append({"slice": [int(sl.start), int(sl.stop)], "chunks": rows})
    (D / "chunk_exactness_l0.json").write_text(json.dumps(res, indent=1))
    print("wrote chunk_exactness_l0.json")


if __name__ == "__main__":
    main()
