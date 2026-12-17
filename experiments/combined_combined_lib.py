"""Combined stateful streaming Parakeet-0.6B-v2 encoder (temp-only, no repo edits).

Merges two verified surgeries onto the frozen encoder.int8.onnx IN MEMORY (bytes):
  1) convsub/build_enc_stream.py : sub_start slice of pre_encode output + per-layer
     depthwise-conv left cache (conv_state_k -> conv_state_next_k).
  2) kvcache_all/build_all_cached.py : all-24-layer KV cache (attn_mask, cache_len,
     past_key/value -> present_key/value) + shared pos_enc T_total.

Order: convsub first (rewires raw pre_encode consumers incl. /Shape to the sliced
tensor), then KV patch wires T_total = /Gather_output_0 (= post-slice T_new) + cache_len.

Inputs (77):
  audio_signal [B,128,T_mel] float32
  length [B] int64
  sub_start int64 [1]                 (0 first chunk, 1 steady/tail: drop first pre_encode frame)
  conv_state_0..23 [1,1024,4] float32 (depthwise-conv left cache; zeros on chunk 0)
  attn_mask bool [B,1,T_new,T_total]  (True = masked)
  cache_len int64 []                  (0-D scalar; total frames emitted before this chunk)
  past_key_0..23 [B,8,128,T_past] float32, past_value_0..23 [B,8,T_past,128] float32
Outputs (74):
  outputs [B,1024,T_new] float32
  encoded_lengths [B] int64
  conv_state_next_0..23 [1,1024,4] float32
  present_key_0..23 [B,8,128,T_total] float32, present_value_0..23 [B,8,T_total,128] float32
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
MODEL_DIR = REPO / "models-native" / "parakeet06b-v2"
ORIG_ENC = MODEL_DIR / "encoder.int8.onnx"
DQL_TV_CALIB = TMP / "dql_static" / "calib_tv.json"
NL = 24
INT64_MAX = int(np.iinfo(np.int64).max)


def _find_node(g, name):
    hits = [i for i, n in enumerate(g.node) if n.name == name]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def _init_i64(g, name, vals):
    from onnx import numpy_helper

    g.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name))


def _apply_static_dql(g, calib_path, verbose=True):
    """Static-DQL patch (same as experiments/build_static.py): replace all 223
    DynamicQuantizeLinear with QuantizeLinear(x, const_scale, const_zp); keep the
    original scale/zp tensor names as scalar initializers so consumers are unchanged."""
    from onnx import helper, numpy_helper

    calib = json.loads(Path(calib_path).read_text())
    params = {p["name"]: p for p in calib["params"]}
    assert len(params) == 223, len(params)
    init_names = {i.name for i in g.initializer}
    vi_remove = set()
    new_nodes = []
    n_repl = 0
    for n in g.node:
        if n.op_type != "DynamicQuantizeLinear":
            new_nodes.append(n)
            continue
        p = params.get(n.name)
        assert p is not None, n.name
        x, y, s, z = n.input[0], n.output[0], n.output[1], n.output[2]
        assert p["x"] == x and p["y"] == y, (n.name, p["x"], x, p["y"], y)
        assert s not in init_names and z not in init_names, (s, z)
        g.initializer.append(numpy_helper.from_array(np.array(p["scale"], dtype=np.float32), s))
        g.initializer.append(numpy_helper.from_array(np.array(p["zp"], dtype=np.uint8), z))
        init_names.add(s)
        init_names.add(z)
        vi_remove.add(s)
        vi_remove.add(z)
        new_nodes.append(helper.make_node("QuantizeLinear", [x, s, z], [y], name=n.name))
        n_repl += 1
    assert n_repl == 223, n_repl
    del g.node[:]
    g.node.extend(new_nodes)
    kept = [vi for vi in g.value_info if vi.name not in vi_remove]
    del g.value_info[:]
    g.value_info.extend(kept)
    names = [i.name for i in g.initializer]
    assert len(names) == len(set(names))
    if verbose:
        print(f"[build] static-DQL patch: replaced {n_repl} DQLs from {Path(calib_path).name}", flush=True)


def build_model(orig_path=ORIG_ENC, static_calib=None, verbose=True, lookahead_q=None):
    """Apply BOTH surgeries (+ optional static-DQL patch) in memory. Returns onnx ModelProto.

    lookahead_q: optional int Q. When set, conv_state_next_k = Slice(conv_in_k, [Q:Q+4]) instead
    of last 4 frames, i.e. the 4 GLU frames ending at the core frame Q-1. Used only by the
    experimental 'conv right-lookahead' variant (Q core frames + up to 4 lookahead frames per
    call; lookahead frames' outputs/KV sliced off) that removes the depthwise-conv right-edge
    boundary error of the left-only conv cache. Default None = as-specified combined graph.
    """
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    t0 = time.time()
    m = onnx.load(str(orig_path), load_external_data=False)
    g = m.graph
    if verbose:
        print(f"[build] loaded {Path(orig_path).name}: {len(g.node)} nodes, {len(g.input)} in, {len(g.output)} out "
              f"in {time.time() - t0:.1f}s", flush=True)
    assert [i.name for i in g.input] == ["audio_signal", "length"], [i.name for i in g.input]
    assert [o.name for o in g.output] == ["outputs", "encoded_lengths"], [o.name for o in g.output]

    # ================= PHASE 1: convsub cache + subsampling slice =================
    g.input.append(helper.make_tensor_value_info("sub_start", TensorProto.INT64, [1]))
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"conv_state_{k}", TensorProto.FLOAT, [1, 1024, 4]))

    _init_i64(g, "convsub/slice_ends", [INT64_MAX])
    _init_i64(g, "convsub/slice_axes", [1])
    _init_i64(g, "convsub/slice_steps", [1])

    raw_pre = "/pre_encode/out/Add_output_0"
    raw_prod = [n.name for n in g.node if raw_pre in n.output]
    assert len(raw_prod) == 1, raw_prod
    consumers = []
    for n in g.node:
        for x in n.input:
            if x == raw_pre:
                consumers.append(n.name)
    assert "/Shape" in consumers, consumers
    slice_node = helper.make_node(
        "Slice", [raw_pre, "sub_start", "convsub/slice_ends", "convsub/slice_axes", "convsub/slice_steps"],
        ["convsub/pre_encode_out"], name="convsub/pre_encode_slice")
    inserts_after = {raw_prod[0]: [slice_node]}
    rewired = 0
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == raw_pre:
                n.input[i] = "convsub/pre_encode_out"
                rewired += 1
    assert rewired == len(consumers) and rewired == 3, (rewired, consumers)
    if verbose:
        print(f"[build] pre_encode consumers rewired ({rewired}): {consumers}", flush=True)
    # /Shape must now read the sliced tensor so /Gather -> T_new = Q (not Q+1)
    assert list(g.node[_find_node(g, "/Shape")].input) == ["convsub/pre_encode_out"]

    # encoded_lengths = raw_encoded_lengths - sub_start
    el_prod = [n for n in g.node if "encoded_lengths" in n.output]
    assert len(el_prod) == 1, el_prod
    eln = el_prod[0]
    eln.output[list(eln.output).index("encoded_lengths")] = "convsub/encoded_lengths_raw"
    g.node.append(helper.make_node("Sub", ["convsub/encoded_lengths_raw", "sub_start"], ["encoded_lengths"],
                                   name="convsub/encoded_lengths_sub"))

    # per-layer depthwise-conv left cache
    if lookahead_q is None:
        _init_i64(g, "convsub/state_starts", [-4])
        _init_i64(g, "convsub/state_ends", [INT64_MAX])
    else:
        # lookahead variant: state = conv_in[Q : Q+4] = GLU frames Q-4..Q-1 (core end), not last 4
        _init_i64(g, "convsub/state_starts", [int(lookahead_q)])
        _init_i64(g, "convsub/state_ends", [int(lookahead_q) + 4])
    _init_i64(g, "convsub/state_axes", [2])
    _init_i64(g, "convsub/state_steps", [1])
    g.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 4], dtype=np.int64), "convsub/rightpad"))
    inserts_before = {}
    by_name = {n.name: n for n in g.node}
    for k in range(NL):
        where_out = f"/layers.{k}/conv/Where_output_0"
        pad_name = f"/layers.{k}/conv/depthwise_conv/Pad"
        pad = by_name[pad_name]
        assert pad.op_type == "Pad" and pad.input[0] == where_out, (k, pad.op_type, list(pad.input))
        inserts_before.setdefault(pad_name, []).append(helper.make_node(
            "Concat", [f"conv_state_{k}", where_out], [f"convsub/conv_in_{k}"],
            name=f"convsub/concat_cache_{k}", axis=2))
        pad.input[0] = f"convsub/conv_in_{k}"
        pad.input[1] = "convsub/rightpad"
        if len(pad.input) < 3:
            pad.input.append("")
        else:
            pad.input[2] = ""
        if not any(a.name == "mode" for a in pad.attribute):
            pad.attribute.append(helper.make_attribute("mode", "constant"))
        g.node.append(helper.make_node(
            "Slice", [f"convsub/conv_in_{k}", "convsub/state_starts", "convsub/state_ends",
                      "convsub/state_axes", "convsub/state_steps"],
            [f"conv_state_next_{k}"], name=f"convsub/state_slice_{k}"))
        g.output.append(helper.make_tensor_value_info(f"conv_state_next_{k}", TensorProto.FLOAT, [1, 1024, 4]))
    new_order = []
    for n in g.node:
        new_order.extend(inserts_before.get(n.name, []))
        new_order.append(n)
        new_order.extend(inserts_after.get(n.name, []))
    del g.node[:]
    g.node.extend(new_order)
    if verbose:
        print(f"[build] convsub patched: {NL} layers", flush=True)

    # ================= PHASE 2: all-24-layer KV cache =================
    g.input.append(helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, ["B", 1, "T_new", "T_total"]))
    g.input.append(helper.make_tensor_value_info("cache_len", TensorProto.INT64, []))
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"past_key_{k}", TensorProto.FLOAT, ["B", 8, 128, "T_past"]))
        g.input.append(helper.make_tensor_value_info(f"past_value_{k}", TensorProto.FLOAT, ["B", 8, "T_past", 128]))

    # T_total = T_new + cache_len, where /Gather_output_0 now = Shape(sliced pre_encode)[1] = T_new = Q
    i_gather = _find_node(g, "/Gather")
    assert list(g.node[i_gather].input) == ["/Shape_output_0", "/Constant_output_0"], list(g.node[i_gather].input)
    g.node.insert(i_gather + 1, helper.make_node("Add", ["/Gather_output_0", "cache_len"], ["kvcache/T_total"],
                                                 name="kvcache/Add_total_len"))
    i_sub = _find_node(g, "/pos_enc/Sub")
    assert list(g.node[i_sub].input) == ["/pos_enc/Constant_output_0", "/Gather_output_0"], list(g.node[i_sub].input)
    g.node[i_sub].input[1] = "kvcache/T_total"
    i_add = _find_node(g, "/pos_enc/Add")
    assert list(g.node[i_add].input) == ["/pos_enc/Constant_1_output_0", "/Gather_output_0"], list(g.node[i_add].input)
    g.node[i_add].input[1] = "kvcache/T_total"

    stats = {"layers": 0, "casts": 0, "concat_key": 0, "concat_value": 0, "matmul1": 0, "matmul2": 0}
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        for nm in ("Cast_1", "Cast_2"):
            n = g.node[_find_node(g, p + nm)]
            assert list(n.input) == ["/layers.0/self_attn/Unsqueeze_35_output_0"], (k, nm, list(n.input))
            n.input[0] = "attn_mask"
            stats["casts"] += 1
        i_mm1 = _find_node(g, p + "MatMul_1")
        n_mm1 = g.node[i_mm1]
        assert list(n_mm1.input) == [p + "Transpose_1_output_0", p + "Transpose_5_output_0"], (k, list(n_mm1.input))
        assert list(n_mm1.output) == [p + "MatMul_1_output_0"]
        k_in, v_in, k_out, v_out = f"past_key_{k}", f"past_value_{k}", f"present_key_{k}", f"present_value_{k}"
        g.node.insert(i_mm1, helper.make_node("Concat", [k_in, p + "Transpose_5_output_0"], [k_out],
                                              name=f"kvcache/Concat_key_{k}", axis=3))
        stats["concat_key"] += 1
        g.node.insert(i_mm1 + 1, helper.make_node("Concat", [v_in, p + "Transpose_output_0"], [v_out],
                                                  name=f"kvcache/Concat_value_{k}", axis=2))
        stats["concat_value"] += 1
        i_mm1 = _find_node(g, p + "MatMul_1")
        assert list(g.node[i_mm1].input) == [p + "Transpose_1_output_0", p + "Transpose_5_output_0"]
        g.node[i_mm1].input[1] = k_out
        stats["matmul1"] += 1
        i_mm2 = _find_node(g, p + "MatMul_2")
        n_mm2 = g.node[i_mm2]
        assert list(n_mm2.input) == [p + "Where_1_output_0", p + "Transpose_output_0"], (k, list(n_mm2.input))
        n_mm2.input[1] = v_out
        stats["matmul2"] += 1
        stats["layers"] += 1
    for k in range(NL):
        g.output.append(helper.make_tensor_value_info(f"present_key_{k}", TensorProto.FLOAT, ["B", 8, 128, "T_total"]))
        g.output.append(helper.make_tensor_value_info(f"present_value_{k}", TensorProto.FLOAT, ["B", 8, "T_total", 128]))

    # ---- structural verification
    assert len(g.input) == 77, len(g.input)
    assert len(g.output) == 74, len(g.output)
    assert stats == {"layers": 24, "casts": 48, "concat_key": 24, "concat_value": 24, "matmul1": 24, "matmul2": 24}, stats
    from collections import Counter
    cons = Counter(i for n in g.node for i in n.input if i)
    assert cons["attn_mask"] == 48, cons["attn_mask"]
    assert cons["/layers.0/self_attn/Unsqueeze_35_output_0"] == 0
    assert cons["convsub/pre_encode_out"] == 3, cons["convsub/pre_encode_out"]
    assert cons[raw_pre] == 1, cons[raw_pre]
    assert cons["kvcache/T_total"] == 2, cons["kvcache/T_total"]
    out_names = {o.name for o in g.output}
    in_names = {i.name for i in g.input}
    for k in range(NL):
        assert cons[f"present_key_{k}"] == 1 and cons[f"present_value_{k}"] == 1
        assert cons[f"past_key_{k}"] == 1 and cons[f"past_value_{k}"] == 1
        assert cons[f"conv_state_{k}"] == 1 and cons[f"conv_state_next_{k}"] == 0
        assert f"conv_state_next_{k}" in out_names and f"conv_state_{k}" in in_names
        assert f"present_key_{k}" in out_names and f"present_value_{k}" in out_names
        assert cons[f"convsub/conv_in_{k}"] == 2  # Concat->Pad and state Slice
    if verbose:
        print(f"[build] structural checks passed: inputs={len(g.input)} outputs={len(g.output)} stats={stats}", flush=True)

    # ================= optional static-DQL patch =================
    if static_calib is not None:
        _apply_static_dql(g, static_calib, verbose=verbose)

    t1 = time.time()
    if verbose:
        print("[build] running onnx.checker ...", flush=True)
    onnx.checker.check_model(m)
    if verbose:
        print(f"[build] onnx.checker OK in {time.time() - t1:.1f}s", flush=True)
    return m


def build_bytes(static_calib=None, verbose=True, lookahead_q=None):
    """Build combined model in memory, return serialized bytes (no big onnx on disk)."""
    t0 = time.time()
    m = build_model(static_calib=static_calib, verbose=verbose, lookahead_q=lookahead_q)
    b = m.SerializeToString()
    del m
    gc.collect()
    if verbose:
        print(f"[build] serialized {len(b) / 1e6:.1f} MB in-memory bytes, total {time.time() - t0:.1f}s", flush=True)
    return b


# ============================ ORT / runner ============================

def make_session(model_or_bytes, threads=2, arena=True):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = bool(arena)
    so.enable_mem_pattern = bool(arena)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_or_bytes, sess_options=so, providers=["CPUExecutionProvider"])


def make_mask(T_new, cache_len, L, mode="chunk_full"):
    """attn_mask bool [1,1,T_new,T_total], True = masked. Global key positions 0..T_total-1,
    global query positions q = cache_len + i (i=0..T_new-1).
      chunk_full : every query sees ALL current-chunk keys + cached keys k >= cache_len - L
      sliding    : per-query causal window k in [q - L, q]
    """
    T_total = cache_len + T_new
    k = np.arange(T_total, dtype=np.int64)[None, :]
    if mode == "chunk_full":
        if L is None or L < 0:
            allow = np.ones((T_new, T_total), dtype=bool)
        else:
            allow = np.broadcast_to(k >= (cache_len - L), (T_new, T_total))
    elif mode == "sliding":
        q = (cache_len + np.arange(T_new, dtype=np.int64))[:, None]
        allow = k <= q
        if L is not None and L >= 0:
            allow = allow & (k >= q - L)
    else:
        raise ValueError(f"unknown mask mode {mode}")
    return (~allow)[None, None, :, :].astype(np.bool_)


class TDTDecoder:
    """Greedy TDT (sherpa DecodeOneTDT port) with persistent decoder + joiner sessions."""

    VOCAB = 1025
    BLANK = 1024
    N_DUR = 5
    MAX_TOK = 5

    def __init__(self, model_dir=MODEL_DIR, threads=2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        d = Path(model_dir)
        self.dec = ort.InferenceSession(str(d / "decoder.int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.joi = ort.InferenceSession(str(d / "joiner.int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.dec_names = [i.name for i in self.dec.get_inputs()]
        self.joi_names = [i.name for i in self.joi.get_inputs()]
        self.tokens = [ln.split()[0] for ln in (d / "tokens.txt").read_text(encoding="utf-8").splitlines()
                       if ln.strip()]

    def run_dec(self, token, states):
        feeds = {self.dec_names[0]: np.array([[token]], dtype=np.int32),
                 self.dec_names[1]: np.array([1], dtype=np.int32)}
        for nm, st in zip(self.dec_names[2:], states):
            feeds[nm] = st
        outs = self.dec.run(None, feeds)
        return outs[0], [outs[2], outs[3]]

    def join(self, enc_frame, dec_out):
        logits = self.joi.run(None, {self.joi_names[0]: enc_frame, self.joi_names[1]: dec_out})[0]
        return logits.ravel()


class IncrementalTDT:
    """Greedy TDT fed encoder frames in arrival chunks; carries predictor dec_out,
    LSTM (h,c), token-run counter tf, and next_frame across chunks (tokens append-only)."""

    def __init__(self, tdt: TDTDecoder):
        self._run_dec = tdt.run_dec
        self._join = tdt.join
        self._tokens = tdt.tokens
        self.states = [np.zeros((2, 1, 640), dtype=np.float32),
                       np.zeros((2, 1, 640), dtype=np.float32)]
        self.dec_out, self.states = self._run_dec(tdt.BLANK, self.states)
        self.tf = 0
        self.next_frame = 0
        self.n_frames = 0
        self.joins = 0
        self.pieces = []
        self.trace = []

    def feed(self, frames):
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        assert frames.ndim == 2 and frames.shape[1] == 1024, frames.shape
        start = self.n_frames
        self.n_frames += len(frames)
        assert self.next_frame >= start, (self.next_frame, start)
        emitted = []
        while self.next_frame < self.n_frames:
            t = self.next_frame
            enc_f = np.ascontiguousarray(frames[t - start].reshape(1, 1024, 1))
            logits = self._join(enc_f, self.dec_out)
            self.joins += 1
            y = int(np.argmax(logits[:TDTDecoder.VOCAB]))
            skip = int(np.argmax(logits[TDTDecoder.VOCAB:TDTDecoder.VOCAB + TDTDecoder.N_DUR]))
            if y != TDTDecoder.BLANK:
                piece = self._tokens[y]
                self.pieces.append(piece)
                rec = {"frame": t, "token": y, "piece": piece}
                self.trace.append(rec)
                emitted.append(rec)
                self.dec_out, self.states = self._run_dec(y, self.states)
                self.tf += 1
            if skip > 0:
                self.tf = 0
            if self.tf >= TDTDecoder.MAX_TOK:
                self.tf = 0
                skip = 1
            if y == TDTDecoder.BLANK and skip == 0:
                self.tf = 0
                skip = 1
            self.next_frame = t + skip
        return emitted

    @property
    def raw(self):
        return "".join(self.pieces)

    @property
    def text(self):
        return self.raw.replace("\u2581", " ").strip()


def batch_tdt(tdt: TDTDecoder, enc_td):
    """Reference batch greedy TDT on stitched frames (same loop as stale_display._decode_tdt)."""
    T = len(enc_td)
    states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
    dec_out, states = tdt.run_dec(TDTDecoder.BLANK, states)
    pieces = []
    tf = 0
    t = 0
    joins = 0
    while t < T:
        enc_f = np.ascontiguousarray(enc_td[t].reshape(1, 1024, 1), dtype=np.float32)
        logits = tdt.join(enc_f, dec_out)
        joins += 1
        y = int(np.argmax(logits[:TDTDecoder.VOCAB]))
        skip = int(np.argmax(logits[TDTDecoder.VOCAB:TDTDecoder.VOCAB + TDTDecoder.N_DUR]))
        if y != TDTDecoder.BLANK:
            pieces.append(tdt.tokens[y])
            dec_out, states = tdt.run_dec(y, states)
            tf += 1
        if skip > 0:
            tf = 0
        if tf >= TDTDecoder.MAX_TOK:
            tf = 0
            skip = 1
        if y == TDTDecoder.BLANK and skip == 0:
            tf = 0
            skip = 1
        t += skip
    return "".join(pieces).replace("\u2581", " ").strip(), joins


class CombinedStreamer:
    """Stateful streaming runner for the combined graph (one utterance at a time)."""

    def __init__(self, sess, tdt: TDTDecoder | None = None):
        self.sess = sess
        self.in_names = [i.name for i in sess.get_inputs()]
        self.out_names = [o.name for o in sess.get_outputs()]
        assert len(self.in_names) == 77, len(self.in_names)
        assert len(self.out_names) == 74, len(self.out_names)
        self.tdt = tdt

    def run(self, mel_norm, Q=16, L=32, mask_mode="chunk_full", decode=True, collect_frames=False):
        mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
        assert mel.ndim == 2 and mel.shape[0] == 128, mel.shape
        T_mel = int(mel.shape[1])
        T_expected = (T_mel + 7) // 8
        conv_state = {f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(NL)}
        past = {}
        for k in range(NL):
            past[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
            past[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
        cache8 = np.zeros((128, 8), dtype=np.float32)
        cache_len = 0
        pos = 0
        first = True
        dec = IncrementalTDT(self.tdt) if decode else None
        frames = []
        rows = []
        while pos < T_mel:
            if first:
                blk = mel[:, pos:pos + 8 * Q]
                window = blk
                sub_start = 0
                first = False
            else:
                blk = mel[:, pos:pos + 8 * Q]
                window = np.concatenate([cache8, blk], axis=1)
                sub_start = 1
            n_new = int(blk.shape[1])
            assert n_new > 0
            T_new = int(math.ceil(window.shape[1] / 8.0)) - sub_start
            T_total = cache_len + T_new
            mask = make_mask(T_new, cache_len, L, mask_mode)
            feeds = {
                "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
                "length": np.array([window.shape[1]], dtype=np.int64),
                "sub_start": np.array([sub_start], dtype=np.int64),
                "attn_mask": mask,
                "cache_len": np.array(cache_len, dtype=np.int64),
            }
            feeds.update(conv_state)
            feeds.update(past)
            t0 = time.perf_counter()
            outs = self.sess.run(None, feeds)
            dt = time.perf_counter() - t0
            d = dict(zip(self.out_names, outs))
            out = d["outputs"]
            assert out.shape == (1, 1024, T_new), (out.shape, T_new, window.shape, sub_start)
            assert int(d["encoded_lengths"][0]) == T_new, (d["encoded_lengths"], T_new)
            for k in range(NL):
                assert d[f"present_key_{k}"].shape == (1, 8, 128, T_total), (k, d[f"present_key_{k}"].shape, T_total)
                assert d[f"present_value_{k}"].shape == (1, 8, T_total, 128), (k, d[f"present_value_{k}"].shape, T_total)
                assert d[f"conv_state_next_{k}"].shape == (1, 1024, 4), (k, d[f"conv_state_next_{k}"].shape)
            chunk_frames = np.ascontiguousarray(out[0].T)  # [T_new,1024]
            t1 = time.perf_counter()
            emitted = dec.feed(chunk_frames) if decode else []
            ddt = time.perf_counter() - t1
            if collect_frames:
                frames.append(chunk_frames.copy())
            rows.append({
                "chunk": len(rows), "mel_pos": pos, "mel_new": n_new, "mel_window": int(window.shape[1]),
                "sub_start": sub_start, "T_new": T_new, "cache_len_before": cache_len, "T_total": T_total,
                "masked_frac": float(mask.mean()), "enc_s": dt, "dec_s": ddt, "tokens_emitted": len(emitted),
            })
            for k in range(NL):
                conv_state[f"conv_state_{k}"] = d[f"conv_state_next_{k}"]
                past[f"past_key_{k}"] = d[f"present_key_{k}"]
                past[f"past_value_{k}"] = d[f"present_value_{k}"]
            cache_len += T_new
            pos += n_new
            if n_new >= 8:
                cache8 = np.ascontiguousarray(blk[:, -8:].copy())
            else:
                cache8 = np.zeros((128, 8), dtype=np.float32)
            del feeds, outs, d
        assert cache_len == T_expected, (cache_len, T_expected)
        res = {
            "frames": cache_len, "n_chunks": len(rows), "rows": rows,
            "enc_s": float(sum(r["enc_s"] for r in rows)),
            "dec_s": float(sum(r["dec_s"] for r in rows)),
        }
        if decode:
            res["text"] = dec.text
            res["raw"] = dec.raw
            res["n_tokens"] = len(dec.trace)
            res["n_joins"] = dec.joins
        if collect_frames:
            res["enc_frames"] = np.concatenate(frames, axis=0) if frames else np.zeros((0, 1024), np.float32)
        return res

    def run_lookahead(self, mel_norm, Q=16, L=32, mask_mode="chunk_full", decode=True, collect_frames=False,
                      lookahead=4, hide_lookahead_keys=False):
        """Experimental variant (requires model built with lookahead_q=Q): each call feeds Q core
        frames plus `lookahead` (<=4) future frames so every core frame's depthwise conv sees its
        full right context. Only the first `core` frames' outputs and KV entries are kept; the
        lookahead frames are recomputed as core frames in the next chunk. Removes the conv
        right-edge boundary error of the as-specified left-only conv cache."""
        mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
        assert mel.ndim == 2 and mel.shape[0] == 128, mel.shape
        T_mel = int(mel.shape[1])
        T_expected = (T_mel + 7) // 8
        conv_state = {f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(NL)}
        past = {}
        for k in range(NL):
            past[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
            past[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
        cache_len = 0
        dec = IncrementalTDT(self.tdt) if decode else None
        frames = []
        rows = []
        while cache_len < T_expected:
            pos_core = 8 * cache_len
            if cache_len == 0:
                start = 0
                sub_start = 0
            else:
                start = pos_core - 8
                sub_start = 1
            end = min(T_mel, pos_core + 8 * (Q + lookahead))
            window = mel[:, start:end]
            n_new = int(window.shape[1]) - (0 if sub_start == 0 else 8)
            E = int(math.ceil(window.shape[1] / 8.0)) - sub_start  # emitted frames incl lookahead
            core = min(Q, E, T_expected - cache_len)
            T_total = cache_len + E
            mask = make_mask(E, cache_len, L, mask_mode)
            if hide_lookahead_keys and E > core:
                mask = mask.copy()
                mask[:, :, :, cache_len + core:] = True
            feeds = {
                "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
                "length": np.array([window.shape[1]], dtype=np.int64),
                "sub_start": np.array([sub_start], dtype=np.int64),
                "attn_mask": mask,
                "cache_len": np.array(cache_len, dtype=np.int64),
            }
            feeds.update(conv_state)
            feeds.update(past)
            t0 = time.perf_counter()
            outs = self.sess.run(None, feeds)
            dt = time.perf_counter() - t0
            d = dict(zip(self.out_names, outs))
            out = d["outputs"]
            assert out.shape == (1, 1024, E), (out.shape, E)
            chunk_frames = np.ascontiguousarray(out[0, :, :core].T)  # [core,1024]
            t1 = time.perf_counter()
            emitted = dec.feed(chunk_frames) if decode else []
            ddt = time.perf_counter() - t1
            if collect_frames:
                frames.append(chunk_frames.copy())
            rows.append({
                "chunk": len(rows), "mel_pos": pos_core, "mel_new": n_new, "mel_window": window.shape[1],
                "sub_start": sub_start, "T_new": E, "core": core, "cache_len_before": cache_len,
                "T_total": T_total, "masked_frac": float(mask.mean()), "enc_s": dt, "dec_s": ddt,
                "tokens_emitted": len(emitted),
            })
            keep = cache_len + core
            for k in range(NL):
                csn = d[f"conv_state_next_{k}"]
                if csn.shape == (1, 1024, 4):
                    conv_state[f"conv_state_{k}"] = csn
                pk = d[f"present_key_{k}"]
                pv = d[f"present_value_{k}"]
                assert pk.shape[:3] == (1, 8, 128) and pv.shape[:2] == (1, 8), (pk.shape, pv.shape)
                past[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, :keep])
                past[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, :keep, :])
            cache_len += core
            del feeds, outs, d
        assert cache_len == T_expected, (cache_len, T_expected)
        res = {
            "frames": cache_len, "n_chunks": len(rows), "rows": rows,
            "enc_s": float(sum(r["enc_s"] for r in rows)),
            "dec_s": float(sum(r["dec_s"] for r in rows)),
        }
        if decode:
            res["text"] = dec.text
            res["raw"] = dec.raw
            res["n_tokens"] = len(dec.trace)
            res["n_joins"] = dec.joins
        if collect_frames:
            res["enc_frames"] = np.concatenate(frames, axis=0) if frames else np.zeros((0, 1024), np.float32)
        return res


# ============================ frontend / data ============================

_FB = None


def mel_frontend(x):
    """sherpa 128-mel (frost.frontend.sherpa_mel) + per-feature population norm over the utterance
    (same as sherpa NemoNormalizePerFeature / experiments/chunked_masked_stream.mel_window)."""
    global _FB
    from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel

    if _FB is None:
        _FB = librosa_fb(128)
    raw = sherpa_logmel(np.asarray(x, dtype=np.float32), fb=_FB, normalize="none")
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


LIBRI_DIR = TMP / "librispeech"
LIBRI_SETS = (("test-clean", "test.clean.parquet", 60), ("test-other", "test.other.parquet", 30))


def load_libri_mels(clean_n=60, other_n=30, verbose=True):
    """Same stride subset as experiments/causal_mask_libri.py (row indices 0, stride, 2*stride, ...).
    Streams parquet batches to keep RAM low. Returns {set_name: [ {idx,text,mel,dur_s}, ... ]}."""
    import io
    import pyarrow.parquet as pq
    import soundfile as sf

    out = {}
    for sname, fname, n in (("test-clean", "test.clean.parquet", clean_n), ("test-other", "test.other.parquet", other_n)):
        path = LIBRI_DIR / fname
        pf = pq.ParquetFile(path)
        total = pf.metadata.num_rows
        stride = max(1, total // n)
        wanted = set()
        rows_meta = []
        i = 0
        while len(rows_meta) < n and i < total:
            wanted.add(i)
            rows_meta.append(i)
            i += stride
        rows = []
        g = 0
        for batch in pf.iter_batches(batch_size=4, columns=["audio", "text"]):
            audios = batch.column("audio").to_pylist()
            texts = batch.column("text").to_pylist()
            for j in range(len(texts)):
                gi = g + j
                if gi in wanted:
                    raw = audios[j]
                    b = raw["bytes"] if isinstance(raw, dict) else raw
                    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                    if x.ndim > 1:
                        x = x[:, 0]
                    assert sr == 16000, sr
                    x = np.asarray(x, dtype=np.float32)
                    mel = mel_frontend(x)
                    rows.append({"set": sname, "idx": gi, "text": texts[j], "mel": mel,
                                 "dur_s": len(x) / 16000.0, "n_samples": int(len(x))})
            g += len(texts)
            if g > max(wanted):
                break
        rows.sort(key=lambda r: r["idx"])
        assert len(rows) == n, (sname, len(rows), n)
        out[sname] = rows
        if verbose:
            print(f"[data] {sname}: {len(rows)} utts, stride={stride}/{total}, total audio {sum(r['dur_s'] for r in rows):.1f}s, "
                  f"frames {sum((r['mel'].shape[1] + 7) // 8 for r in rows)}", flush=True)
    return out
