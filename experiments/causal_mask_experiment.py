#!/usr/bin/env python3
"""Causal / windowed-attention surgery on the frozen Parakeet 0.6B encoder.

The encoder's attention mask is built ONCE and shared by all 24 layers:
  /Less (padding) -> /Unsqueeze_4 -> /And_1 -> /Not_output_0
  -> Unsqueeze_35 -> Cast_1/Cast_2 per layer -> Where(cond, -10000, scores)
     / Where_1(cond, 0, softmax)
cond True == masked out (score -> -10000).

We insert a window condition (query - L <= key <= query + R) into the mask:
  /And_1_output_0 = And(/And_1_valid, window_allowed)
so attention becomes sliding-window with left context L frames and right
lookahead R frames (encoder frame = 80 ms; L=-1 means unlimited left).

No weights are changed. The patched encoder is written next to a copy of
decoder/joiner/tokens and evaluated with sherpa OfflineRecognizer
(model_type="nemo_transducer", feature_dim=128).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import onnx
from onnx import helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models-native/parakeet06b-v2"


def build_window_nodes(L: int, R: int):
    """Nodes producing disallow[1,T,T] (True = masked) from /Range_output_0."""
    nodes = []
    inits = []

    def const(name, val):
        inits.append(helper.make_tensor(name, TensorProto.INT64, [], [val]))

    const("frost_R", R)
    const("frost_L", L if L >= 0 else 10 ** 9)
    inits += [
        helper.make_tensor("frost_ax1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("frost_ax0", TensorProto.INT64, [1], [0]),
    ]
    # q [T,1], k [1,T] from /Range_output_0 (int64 0..T-1)
    nodes += [
        helper.make_node("Unsqueeze", ["/Range_output_0", "frost_ax1"], ["frost_q"], name="frost/q"),
        helper.make_node("Unsqueeze", ["/Range_output_0", "frost_ax0"], ["frost_k"], name="frost/k"),
        helper.make_node("Add", ["frost_q", "frost_R"], ["frost_qR"], name="frost/qR"),
        helper.make_node("Sub", ["frost_q", "frost_L"], ["frost_qL"], name="frost/qL"),
        # allowed: k <= q+R  AND  k >= q-L
        helper.make_node("LessOrEqual", ["frost_k", "frost_qR"], ["frost_hi"], name="frost/hi"),
        helper.make_node("GreaterOrEqual", ["frost_k", "frost_qL"], ["frost_lo"], name="frost/lo"),
        helper.make_node("And", ["frost_hi", "frost_lo"], ["frost_allow"], name="frost/allow"),
        helper.make_node("Unsqueeze", ["frost_allow", "frost_ax0"], ["frost_allow4"], name="frost/allow4"),
        # /And_1_output_0 is the ALLOWED mask (True = may attend); /Not inverts it.
        helper.make_node("And", ["/And_1_valid", "frost_allow4"], ["/And_1_output_0"], name="frost/and"),
    ]
    return nodes, inits


def patch_graph(g, L: int, R: int, conv_causal: bool = False):
    and1 = None
    for n in g.node:
        if n.name == "/And_1":
            and1 = n
            break
    assert and1 is not None and "/And_1_output_0" in and1.output
    and1.output[0] = "/And_1_valid"
    nodes, inits = build_window_nodes(L, R)
    g.node.extend(nodes)
    g.initializer.extend(inits)
    if conv_causal:
        # 24 depthwise convs (kernel 9, [B,C,T]): pads [0,0,4,0,0,4] -> [0,0,8,0,0,0]
        import re

        n_dw = 0
        for n in g.node:
            if n.op_type == "Pad" and n.name.endswith("/conv/depthwise_conv/Pad"):
                m = re.match(r"/layers\.(\d+)/", n.name)
                assert m, n.name
                pname = f"frost_convpad_{m.group(1)}"
                g.initializer.append(helper.make_tensor(
                    pname, TensorProto.INT64, [6], [0, 0, 8, 0, 0, 0]))
                n.input[1] = pname
                n_dw += 1
        # 3 strided subsampling convs (ConvInteger, pads [h0,w0,h1,w1]=[1,1,1,1])
        n_sub = 0
        for n in g.node:
            if n.op_type == "ConvInteger" and n.name.startswith("/pre_encode/conv/") \
                    and any(k in n.name for k in ("conv.0/", "conv.2/", "conv.5/")):
                for a in n.attribute:
                    if a.name == "pads":
                        a.ints[:] = [2, 1, 0, 1]
                        n_sub += 1
        print(f"conv_causal: depthwise={n_dw} subsampling={n_sub}", file=__import__("sys").stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--L", type=int, default=-1, help="left context in encoder frames (-1 unlimited)")
    ap.add_argument("--R", type=int, default=8, help="right lookahead in encoder frames")
    ap.add_argument("--base-encoder", default=str(M / "encoder.int8.onnx"))
    ap.add_argument("--also-conv-causal", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = onnx.load(args.base_encoder)
    patch_graph(m.graph, args.L, args.R, conv_causal=args.also_conv_causal)
    enc_out = out / "encoder.int8.onnx"
    onnx.save(m, str(enc_out))
    for f in ("decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        dst = out / f
        if not dst.exists():
            import shutil

            shutil.copyfile(M / f, dst)
    print(json.dumps({"ok": True, "encoder": str(enc_out), "L": args.L, "R": args.R}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
