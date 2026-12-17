"""Graph-level optimization prototypes for the stateful streaming encoder (temp-only research).

No repo edits; models built in memory only. Variants are applied on top of
frost.stream.stateful_encoder.build_patched_model(lookahead_q=16).
"""
from __future__ import annotations
import gc, os, sys, time, threading, shutil, json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
GOPT = TMP / "graph_opt"
LOCK = TMP / "heavy_eval.lock"
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import onnx
from onnx import helper, numpy_helper, TensorProto
from frost.stream import stateful_encoder as se

NL = 24
LOCK_STALE_S = 15 * 60
LOCK_MAX_WAIT_S = 40 * 60


def log(msg, logfile=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------- lock (same mkdir+heartbeat protocol) ----------------
class HeavyLock:
    def __init__(self):
        self.stop_evt = threading.Event(); self.thread = None; self.acquired = False

    @staticmethod
    def _age():
        try:
            age = time.time() - LOCK.stat().st_mtime
            hb = LOCK / "hb"
            if hb.exists():
                age = min(age, time.time() - hb.stat().st_mtime)
            return age
        except FileNotFoundError:
            return None

    def _hb_loop(self):
        while not self.stop_evt.wait(5.0):
            try:
                (LOCK / "hb").write_text(f"{time.time():.3f} {os.getpid()}\n", encoding="utf-8")
                os.utime(LOCK, None)
            except Exception:
                pass

    def acquire(self):
        t0 = time.time(); last = 0.0
        while True:
            try:
                os.makedirs(LOCK)
                (LOCK / "hb").write_text(f"{time.time():.3f} {os.getpid()}\n", encoding="utf-8")
                self.acquired = True
                self.thread = threading.Thread(target=self._hb_loop, daemon=True); self.thread.start()
                log("lock acquired")
                return
            except FileExistsError:
                age = self._age()
                if age is None: continue
                if age > LOCK_STALE_S:
                    log(f"lock stale ({age:.0f}s), removing"); shutil.rmtree(LOCK, ignore_errors=True); continue
                if time.time() - t0 > LOCK_MAX_WAIT_S:
                    raise TimeoutError("lock wait exceeded")
                if time.time() - last > 20:
                    log(f"waiting for heavy_eval.lock (holder hb age {age:.0f}s, waited {time.time()-t0:.0f}s)")
                    last = time.time()
                time.sleep(2.0)

    def release(self):
        if not self.acquired: return
        self.stop_evt.set()
        if self.thread is not None: self.thread.join(timeout=2.0)
        shutil.rmtree(LOCK, ignore_errors=True); self.acquired = False
        log("lock released")


# ---------------- ORT helpers ----------------
def make_session(model, threads=2):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads); so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = True; so.enable_mem_pattern = True
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    t0 = time.perf_counter()
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    return sess, round(time.perf_counter() - t0, 2)


def bench(sess, feeds, warmup=3, n=12):
    outs = None
    for _ in range(warmup):
        outs = sess.run(None, feeds)
    gc.collect()
    times = []
    was = gc.isenabled(); gc.disable()
    try:
        for _ in range(n):
            outs = None
            t0 = time.perf_counter_ns()
            outs = sess.run(None, feeds)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        if was: gc.enable()
    a = np.asarray(times)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "min": round(float(a.min()), 2), "max": round(float(a.max()), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2),
            "times_ms": [round(float(x), 2) for x in a]}, outs


def cmp_outputs(ref_list, out_list, names):
    """Compare outputs by name lists; returns summary + per-name max diff (only diffs listed)."""
    n_id = 0; max_abs = 0.0; diffs = {}; shape_mismatch = []
    for nm, a, b in zip(names, ref_list, out_list):
        if a.shape != b.shape or a.dtype != b.dtype:
            shape_mismatch.append((nm, tuple(a.shape), tuple(b.shape), str(a.dtype), str(b.dtype)))
            continue
        if np.array_equal(a, b):
            n_id += 1; continue
        if a.dtype.kind == "f":
            d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            max_abs = max(max_abs, d)
            # cosine
            af = a.astype(np.float64).ravel(); bf = b.astype(np.float64).ravel()
            den = (np.linalg.norm(af) * np.linalg.norm(bf)) or 1.0
            cos = float(np.dot(af, bf) / den)
            diffs[nm] = {"max_abs": d, "cos": cos, "n_diff_elems": int(np.count_nonzero(a != b))}
        else:
            diffs[nm] = {"max_int_diff": int(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))))}
    return {"n_outputs": len(names), "n_bit_identical": n_id, "n_diff": len(diffs),
            "bit_identical_all": (len(diffs) == 0 and len(shape_mismatch) == 0),
            "shape_mismatch": shape_mismatch[:4], "max_abs_diff_float": max_abs,
            "diff_sample": dict(list(diffs.items())[:4])}


def hash_outputs(outs, names):
    """SHA256 digest + shape for each output (exact bitwise identity check without storing tensors)."""
    import hashlib
    res = {}
    for nm, a in zip(names, outs):
        a = np.ascontiguousarray(a)
        res[nm] = [list(a.shape), str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest()[:32]]
    return res


def cmp_hashes(ref_h, outs, names):
    """Compare current outputs against stored hashes; returns list of mismatching names."""
    cur = hash_outputs(outs, names)
    bad = [nm for nm in names if cur.get(nm) != ref_h.get(nm)]
    return bad, cur


def make_feed(E, conv, past_key, past_value, *, past=128, left=128, seed=7, core_keep=None, extra=None):
    rng = np.random.default_rng(seed * 1000 + E)
    T_mel = se.SUBSAMPLE + se.SUBSAMPLE * E
    audio = np.ascontiguousarray(rng.standard_normal((1, se.N_MELS, T_mel)).astype(np.float32))
    mask = se.make_attn_mask(E, past, left, "chunk_full")
    f = {"audio_signal": audio, "length": np.array([T_mel], dtype=np.int64),
         "sub_start": np.array([1], dtype=np.int64), "attn_mask": mask,
         "cache_len": np.array(past, dtype=np.int64)}
    f.update(conv); f.update(past_key); f.update(past_value)
    if core_keep is not None:
        f["core_keep"] = np.array(core_keep, dtype=np.int64)
    if extra:
        f.update(extra)
    return f


def build_base_arrays(seed=1234):
    rng = np.random.default_rng(seed)
    conv = {f"conv_state_{k}": np.ascontiguousarray((rng.standard_normal((1, 1024, 4)) * 0.5).astype(np.float32))
            for k in range(se.NL)}
    pk = {f"past_key_{k}": np.ascontiguousarray((rng.standard_normal((1, 8, 128, 128)) * 0.5).astype(np.float32))
          for k in range(se.NL)}
    pv = {f"past_value_{k}": np.ascontiguousarray((rng.standard_normal((1, 8, 128, 128)) * 0.5).astype(np.float32))
          for k in range(se.NL)}
    return conv, pk, pv


# ---------------- graph helpers ----------------
def node_by_name(g, name):
    hits = [n for n in g.node if n.name == name]
    assert len(hits) == 1, (name, len(hits))
    return hits[0]


def by_output(g):
    d = {}
    for n in g.node:
        for o in n.output:
            if o: d[o] = n
    return d


def get_init(g, name):
    for t in g.initializer:
        if t.name == name:
            return numpy_helper.to_array(t)
    raise KeyError(name)


def consumer(g, tensor, op_type=None):
    hits = [n for n in g.node if tensor in n.input]
    assert len(hits) == 1, (tensor, [(n.name, n.op_type) for n in hits])
    if op_type is not None:
        assert hits[0].op_type == op_type, (tensor, hits[0].name, hits[0].op_type)
    return hits[0]


def remove_nodes(g, names):
    names = set(names)
    keep = [n for n in g.node if n.name not in names]
    del g.node[:]; g.node.extend(keep)


def topo_sort(model):
    """Deterministic topological sort of graph nodes (stable on original indices)."""
    import heapq
    g = model.graph
    nodes = list(g.node)
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            if o: prod[o] = i
    indeg = [0] * len(nodes); children = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        deps = set()
        for x in n.input:
            if x and x in prod and prod[x] != i:
                deps.add(prod[x])
        indeg[i] = len(deps)
        for d in deps: children[d].append(i)
    h = [i for i in range(len(nodes)) if indeg[i] == 0]; heapq.heapify(h)
    order = []
    while h:
        i = heapq.heappop(h); order.append(i)
        for j in children[i]:
            indeg[j] -= 1
            if indeg[j] == 0: heapq.heappush(h, j)
    assert len(order) == len(nodes), f"cycle in graph: {len(order)}/{len(nodes)}"
    new_nodes = [nodes[i] for i in order]
    del g.node[:]; g.node.extend(new_nodes)
    return model


def prune_dead(model, required_names=None):
    """Keep only nodes/initializers/value_info reachable from graph outputs (plus required_names)."""
    g = model.graph
    prod = by_output(g)
    roots = [o.name for o in g.output] + list(required_names or [])
    # also keep graph inputs don't need nodes
    visited = set(); stack = list(roots)
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or id(n) in visited: continue
        visited.add(id(n))
        for x in n.input:
            if x: stack.append(x)
    keep_nodes = [n for n in g.node if id(n) in visited]
    used = set()
    for n in keep_nodes:
        for x in n.input:
            if x: used.add(x)
    keep_inits = [t for t in g.initializer if t.name in used]
    keep_vi = [v for v in g.value_info if v.name in used]
    del g.node[:]; g.node.extend(keep_nodes)
    del g.initializer[:]; g.initializer.extend(keep_inits)
    del g.value_info[:]; g.value_info.extend(keep_vi)
    topo_sort(model)
    return model


# ---------------- Variant 1: linear_pos caching ----------------
def apply_linpos(model):
    """Replace per-layer linear_pos projection (DQL + MatMulInteger + Cast + Mul) by graph inputs.

    Adds 24 float inputs linear_pos_{k} [1, T_rel, 1024] (same layout as the original
    /layers.k/self_attn/linear_pos/MatMul_output_0). Removes the pos_enc slice/DQL + 24
    projection chains and prunes the 41 MB pos buffer + 25 MB projection weights.
    """
    g = model.graph
    for k in range(NL):
        g.input.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, "T_rel", 1024]))
        p = f"/layers.{k}/self_attn/"
        src = p + "linear_pos/MatMul_output_0"
        n_rew = 0
        for n in g.node:
            for i, x in enumerate(n.input):
                if x == src:
                    n.input[i] = f"linear_pos_{k}"; n_rew += 1
        assert n_rew >= 1, (k, n_rew)
        if k == 0:
            # only layer 0's Shape_1 reads the pos_enc slice shape; layers 1..23 reuse these shape tensors
            sh1 = node_by_name(g, p + "Shape_1")
            assert sh1.op_type == "Shape" and list(sh1.input) == ["/pos_enc/Slice_output_0"], (k, sh1.op_type, list(sh1.input))
            sh1.input[0] = "linear_pos_0"
    prune_dead(model)
    return model


def extract_linpos_params(model):
    """Extract pos buffer + per-layer linear_pos weights/scales/zps from a (patched) model."""
    g = model.graph
    bo = by_output(g)
    consts = {}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    buf = consts["onnx::Slice_1244"]
    params = []
    for k in range(NL):
        p = f"/layers.{k}/self_attn/linear_pos/"
        mm = node_by_name(g, p + "MatMul_quant")
        assert mm.op_type == "MatMulInteger"
        sm = node_by_name(g, p + "MatMul_quant_scales_mul")
        assert mm.input[0] == "/pos_enc/Slice_output_0_quantized"
        params.append({"W": get_init(g, mm.input[1]), "wzp": get_init(g, mm.input[3]),
                       "wscale": get_init(g, sm.input[1])})
    return buf, params


def build_linpos_prefix_model(buf, params):
    """Tiny ONNX graph computing the 24 cached linear_pos tensors for a given T_total."""
    nodes = []
    inits = [numpy_helper.from_array(np.asarray(buf, dtype=np.float32), "pos_buffer"),
             numpy_helper.from_array(np.array([0], dtype=np.int64), "axes0"),
             numpy_helper.from_array(np.array([1], dtype=np.int64), "axes1"),
             numpy_helper.from_array(np.array([1], dtype=np.int64), "steps1")]
    nodes.append(helper.make_node("Constant", [], ["c5000"], value=numpy_helper.from_array(np.array(5000, dtype=np.int64), "c5000_v"), name="c5000"))
    nodes.append(helper.make_node("Constant", [], ["c4999"], value=numpy_helper.from_array(np.array(4999, dtype=np.int64), "c4999_v"), name="c4999"))
    # Same as original: Sub(5000, T_total); Add(5000, T_total); Sub(Add, 1)
    nodes.append(helper.make_node("Sub", ["c5000", "T_total"], ["starts"], name="pos_starts"))
    nodes.append(helper.make_node("Add", ["c5000", "T_total"], ["add5000"], name="pos_add"))
    nodes.append(helper.make_node("Constant", [], ["c1"], value=numpy_helper.from_array(np.array(1, dtype=np.int64), "c1_v"), name="c1"))
    nodes.append(helper.make_node("Sub", ["add5000", "c1"], ["ends"], name="pos_ends"))
    nodes.append(helper.make_node("Unsqueeze", ["starts", "axes0"], ["su"], name="pos_su"))
    nodes.append(helper.make_node("Unsqueeze", ["ends", "axes0"], ["eu"], name="pos_eu"))
    nodes.append(helper.make_node("Slice", ["pos_buffer", "su", "eu", "axes1", "steps1"], ["pos_slice"], name="pos_slice"))
    nodes.append(helper.make_node("DynamicQuantizeLinear", ["pos_slice"], ["pos_q", "pos_scale", "pos_zp"], name="pos_dql"))
    outputs = []
    for k, pr in enumerate(params):
        W = numpy_helper.from_array(np.asarray(pr["W"], dtype=np.uint8), f"W_{k}")
        wz = numpy_helper.from_array(np.asarray(pr["wzp"], dtype=np.uint8), f"wzp_{k}")
        ws = numpy_helper.from_array(np.asarray(pr["wscale"], dtype=np.float32), f"wscale_{k}")
        inits.extend([W, wz, ws])
        nodes.append(helper.make_node("MatMulInteger", ["pos_q", f"W_{k}", "pos_zp", f"wzp_{k}"], [f"mm_{k}"], name=f"linpos_mm_{k}"))
        nodes.append(helper.make_node("Cast", [f"mm_{k}"], [f"mmf_{k}"], to=TensorProto.FLOAT, name=f"linpos_cast_{k}"))
        nodes.append(helper.make_node("Mul", ["pos_scale", f"wscale_{k}"], [f"sm_{k}"], name=f"linpos_sm_{k}"))
        nodes.append(helper.make_node("Mul", [f"mmf_{k}", f"sm_{k}"], [f"linear_pos_{k}"], name=f"linpos_out_{k}"))
        outputs.append(helper.make_tensor_value_info(f"linear_pos_{k}", TensorProto.FLOAT, [1, "T_rel", 1024]))
    graph = helper.make_graph(nodes, "linpos_prefix",
                              [helper.make_tensor_value_info("T_total", TensorProto.INT64, [])], outputs, initializer=inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    return m


class LinPosCache:
    """Lazily computes + caches the 24 linear_pos tensors per T_total via a tiny ORT session.

    Bounded LRU (max_entries) keeps memory in check: one entry is 24*(2*T_total-1)*1024*4 bytes
    (32.9 MB at T_total=168, 7.8 MB at T_total=40); max_entries=10 costs <= ~330 MB worst case,
    ~150-180 MB for the ramp values 40..152 (+168).
    """
    def __init__(self, prefix_model_bytes, threads=2, max_tail_entries=2, pin_base=40, pin_mod=16):
        import onnxruntime as ort
        from collections import OrderedDict
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads); so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = True; so.enable_mem_pattern = True
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(prefix_model_bytes, sess_options=so, providers=["CPUExecutionProvider"])
        self.out_names = [o.name for o in self.sess.get_outputs()]
        # cache policy: "structured" T_total values (ramp/steady for Q=16,A=24: 40, 56, 72, ..., 168)
        # are pinned (9 entries, <=183 MB); everything else goes into a tiny LRU (2 entries) for tails.
        self.pin_base = pin_base; self.pin_mod = pin_mod
        self.max_tail_entries = int(max_tail_entries)
        self.pinned = {}
        self.tail = OrderedDict()
        self.compute_ms = {}       # total ms spent computing this T_total in the main session
        self.compute_count = {}
        self.evictions = 0
        self.last_compute_s = 0.0
        self.hits = 0; self.misses = 0

    def _is_pinned(self, T_total):
        return self.pin_base is not None and T_total >= self.pin_base and (T_total - self.pin_base) % self.pin_mod == 0

    def get(self, T_total):
        T_total = int(T_total)
        self.last_compute_s = 0.0
        if T_total in self.pinned:
            self.hits += 1; return self.pinned[T_total]
        if T_total in self.tail:
            self.tail.move_to_end(T_total); self.hits += 1; return self.tail[T_total]
        self.misses += 1
        t0 = time.perf_counter()
        outs = self.sess.run(self.out_names, {"T_total": np.array(T_total, dtype=np.int64)})
        self.last_compute_s = time.perf_counter() - t0
        ms = self.last_compute_s * 1000.0
        self.compute_ms[T_total] = round(self.compute_ms.get(T_total, 0.0) + ms, 2)
        self.compute_count[T_total] = self.compute_count.get(T_total, 0) + 1
        arrs = [np.ascontiguousarray(o) for o in outs]
        if self._is_pinned(T_total):
            self.pinned[T_total] = arrs
        else:
            self.tail[T_total] = arrs
            while len(self.tail) > self.max_tail_entries:
                self.tail.popitem(last=False); self.evictions += 1
        return arrs

    def entries(self):
        return len(self.pinned) + len(self.tail)

    def cache_bytes(self):
        tot = 0
        for d in (self.pinned, self.tail):
            for arrs in d.values():
                tot += sum(a.nbytes for a in arrs)
        return tot


# ---------------- Variant 2: depthwise conv replacements ----------------
def apply_dw(model, kind):
    """Replace the per-layer depthwise int8 conv chain with an alternative.

    kind:
      'fp32_conv'    : dequantized float weights + Conv(pads=[0,4], group=1024) on unquantized conv_in
      'exact_intconv': DQL(quantized input) -> exact-int float Conv(w_adj) -> Mul(scale_x*w_scale) + bias
                       (bit-exact: integer products/sums < 2^24 are exact in fp32)
      'exact_shift'  : bit-exact 9-tap float shift-mul-add with w_adj (no Conv)
    """
    g = model.graph
    bo = by_output(g)
    rm = []
    add = []
    for k in range(NL):
        p = f"/layers.{k}/conv/depthwise_conv/"
        ci = node_by_name(g, p + "Conv_quant")
        assert ci.op_type == "ConvInteger", (k, ci.op_type)
        dql = bo[ci.input[0]]; pad = bo[dql.input[0]]
        assert dql.op_type == "DynamicQuantizeLinear" and pad.op_type == "Pad", (k, pad.op_type, dql.op_type)
        xq, xscale, xzp = dql.output
        cast = consumer(g, ci.output[0], "Cast")
        out_mul = consumer(g, cast.output[0], "Mul")
        smul = bo[out_mul.input[1]]; assert smul.op_type == "Mul", (k, smul.op_type)
        bias_add = consumer(g, out_mul.output[0], "Add")
        assert bias_add.output[0] == p + "Conv_output_0", (k, list(bias_add.output))
        bias_reshape = bo[bias_add.input[1]]
        assert bias_reshape.op_type == "Reshape", (k, bias_reshape.op_type)
        conv_in = pad.input[0]; assert conv_in == f"convsub/conv_in_{k}", (k, conv_in)
        w = get_init(g, ci.input[1]); wzp = get_init(g, ci.input[3]); wscale = get_init(g, smul.input[1])
        bias = get_init(g, bias_reshape.input[0])
        w = np.asarray(w); wzp = np.asarray(wzp); wscale = np.asarray(wscale); bias = np.asarray(bias)
        w_adj = w.astype(np.float32) - float(wzp)      # exact small integers as float32
        w_deq = w_adj * np.float32(wscale)             # dequantized float weights
        w_adj_init = f"gopt/dw/{k}/w_adj"; bias_init = f"gopt/dw/{k}/bias"
        bias3 = bias.astype(np.float32).reshape(1, 1024, 1)   # same broadcast shape as original Reshape bias
        if kind == "fp32_conv":
            g.initializer.append(numpy_helper.from_array(w_deq.astype(np.float32), f"gopt/dw/{k}/w_deq"))
            g.initializer.append(numpy_helper.from_array(bias3, bias_init))
            add.append(helper.make_node("Conv", [conv_in, f"gopt/dw/{k}/w_deq", bias_init], [p + "Conv_output_0"],
                                        name=f"gopt/dw/{k}/conv_fp32", group=1024, kernel_shape=[9], pads=[0, 4], strides=[1], dilations=[1]))
            rm += [pad.name, dql.name, ci.name, cast.name, smul.name, out_mul.name, bias_add.name]
        elif kind == "exact_intconv":
            g.initializer.append(numpy_helper.from_array(w_adj.astype(np.float32), w_adj_init))
            g.initializer.append(numpy_helper.from_array(bias3, bias_init))
            # keep pad + dql + smul; add Cast/Sub/Conv/Mul/Add
            add.append(helper.make_node("Cast", [xq], [f"gopt/dw/{k}/xq_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_xq"))
            add.append(helper.make_node("Cast", [xzp], [f"gopt/dw/{k}/zp_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_zp"))
            add.append(helper.make_node("Sub", [f"gopt/dw/{k}/xq_f", f"gopt/dw/{k}/zp_f"], [f"gopt/dw/{k}/x_adj"], name=f"gopt/dw/{k}/sub_zp"))
            add.append(helper.make_node("Conv", [f"gopt/dw/{k}/x_adj", w_adj_init], [f"gopt/dw/{k}/acc"],
                                        name=f"gopt/dw/{k}/conv_exact", group=1024, kernel_shape=[9], pads=[0, 0], strides=[1], dilations=[1]))
            add.append(helper.make_node("Mul", [f"gopt/dw/{k}/acc", smul.output[0]], [f"gopt/dw/{k}/scaled"], name=f"gopt/dw/{k}/mul_scale"))
            add.append(helper.make_node("Add", [f"gopt/dw/{k}/scaled", bias_init], [p + "Conv_output_0"], name=f"gopt/dw/{k}/add_bias"))
            rm += [ci.name, cast.name, out_mul.name, bias_add.name]
        elif kind == "exact_shift":
            # bit-exact 9-tap shift-mul-add on dequantized-interval integer values in fp32
            # x_adj = Cast(xq)-zp [1,1024,E+8]; acc = sum_j x_adj[:,:,j:j+E] * w_adj[:,0,j] (broadcast [1,1024,1])
            g.initializer.append(numpy_helper.from_array(bias3, bias_init))
            add.append(helper.make_node("Cast", [xq], [f"gopt/dw/{k}/xq_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_xq"))
            add.append(helper.make_node("Cast", [xzp], [f"gopt/dw/{k}/zp_f"], to=TensorProto.FLOAT, name=f"gopt/dw/{k}/cast_zp"))
            add.append(helper.make_node("Sub", [f"gopt/dw/{k}/xq_f", f"gopt/dw/{k}/zp_f"], [f"gopt/dw/{k}/x_adj"], name=f"gopt/dw/{k}/sub_zp"))
            acc = None
            for j in range(9):
                g.initializer.append(numpy_helper.from_array(np.array([j], dtype=np.int64), f"gopt/dw/{k}/s{j}"))
                end_j = int(np.iinfo(np.int64).max) if j == 8 else (j - 8)
                g.initializer.append(numpy_helper.from_array(np.array([end_j], dtype=np.int64), f"gopt/dw/{k}/e{j}"))
                g.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), f"gopt/dw/{k}/ax{j}"))
                g.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.int64), f"gopt/dw/{k}/st{j}"))
                g.initializer.append(numpy_helper.from_array(w_adj[:, 0, j].reshape(1, 1024, 1).astype(np.float32), f"gopt/dw/{k}/wj{j}"))
                add.append(helper.make_node("Slice", [f"gopt/dw/{k}/x_adj", f"gopt/dw/{k}/s{j}", f"gopt/dw/{k}/e{j}", f"gopt/dw/{k}/ax{j}", f"gopt/dw/{k}/st{j}"],
                                            [f"gopt/dw/{k}/xj{j}"], name=f"gopt/dw/{k}/slice{j}"))
                add.append(helper.make_node("Mul", [f"gopt/dw/{k}/xj{j}", f"gopt/dw/{k}/wj{j}"], [f"gopt/dw/{k}/pj{j}"], name=f"gopt/dw/{k}/mul{j}"))
                if acc is None:
                    acc = f"gopt/dw/{k}/pj{j}"
                else:
                    add.append(helper.make_node("Add", [acc, f"gopt/dw/{k}/pj{j}"], [f"gopt/dw/{k}/ac{j}"], name=f"gopt/dw/{k}/add{j}"))
                    acc = f"gopt/dw/{k}/ac{j}"
            add.append(helper.make_node("Mul", [acc, smul.output[0]], [f"gopt/dw/{k}/scaled"], name=f"gopt/dw/{k}/mul_scale"))
            add.append(helper.make_node("Add", [f"gopt/dw/{k}/scaled", bias_init], [p + "Conv_output_0"], name=f"gopt/dw/{k}/add_bias"))
            rm += [ci.name, cast.name, out_mul.name, bias_add.name]
        else:
            raise ValueError(kind)
    remove_nodes(g, rm)
    g.node.extend(add)
    # prune everything now dead (bias_reshape etc. stay if used; removed nodes' orphan inputs vanish)
    prune_dead(model)
    return model


# ---------------- Variant 3: bounded KV outputs inside graph ----------------
def apply_kv_bound(model, core_q=16, W=128):
    """Output only the bounded last keep=min(W, cache_len+core_keep) KV frames; attention still uses full T_total.

    Adds graph input core_keep (int64 scalar: core frames kept this chunk = runner's `core`);
    present_key_k / present_value_k become the bounded slice outputs (shape [1,8,128,keep] / [1,8,keep,128]).
    """
    g = model.graph
    bo = by_output(g)
    g.input.append(helper.make_tensor_value_info("core_keep", TensorProto.INT64, []))
    inits = [
        ("kvb/keep_max", np.array([W], dtype=np.int64)),
        ("kvb/axes0", np.array([0], dtype=np.int64)),
        ("kvb/axis3", np.array([3], dtype=np.int64)),
        ("kvb/axis2", np.array([2], dtype=np.int64)),
        ("kvb/steps", np.array([1], dtype=np.int64)),
    ]
    for nm, arr in inits:
        g.initializer.append(numpy_helper.from_array(arr, nm))
    new_nodes = [
        helper.make_node("Add", ["cache_len", "core_keep"], ["kvb/ends_s"], name="kvb/ends_s"),
        helper.make_node("Unsqueeze", ["kvb/ends_s", "kvb/axes0"], ["kvb/ends_u"], name="kvb/ends_u"),
        helper.make_node("Min", ["kvb/ends_u", "kvb/keep_max"], ["kvb/keep_u"], name="kvb/keep_u"),
        helper.make_node("Sub", ["kvb/ends_u", "kvb/keep_u"], ["kvb/starts_u"], name="kvb/starts_u"),
    ]
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        ck = node_by_name(g, f"kvcache/Concat_key_{k}")
        cv = node_by_name(g, f"kvcache/Concat_value_{k}")
        assert ck.op_type == "Concat" and list(ck.output) == [f"present_key_{k}"], (k, list(ck.output))
        assert cv.op_type == "Concat" and list(cv.output) == [f"present_value_{k}"], (k, list(cv.output))
        ck.output[0] = f"kvcache/k_full_{k}"
        cv.output[0] = f"kvcache/v_full_{k}"
        mm1 = node_by_name(g, p + "MatMul_1"); mm2 = node_by_name(g, p + "MatMul_2")
        assert mm1.input[1] == f"present_key_{k}" and mm2.input[1] == f"present_value_{k}", (k, list(mm1.input), list(mm2.input))
        mm1.input[1] = f"kvcache/k_full_{k}"; mm2.input[1] = f"kvcache/v_full_{k}"
        new_nodes.append(helper.make_node("Slice", [f"kvcache/k_full_{k}", "kvb/starts_u", "kvb/ends_u", "kvb/axis3", "kvb/steps"],
                                          [f"present_key_{k}"], name=f"kvb/slice_key_{k}"))
        new_nodes.append(helper.make_node("Slice", [f"kvcache/v_full_{k}", "kvb/starts_u", "kvb/ends_u", "kvb/axis2", "kvb/steps"],
                                          [f"present_value_{k}"], name=f"kvb/slice_value_{k}"))
    g.node.extend(new_nodes)
    # update output shapes
    for o in g.output:
        if o.name.startswith("present_key_"):
            o.type.tensor_type.shape.dim[3].dim_param = "T_keep"
        elif o.name.startswith("present_value_"):
            o.type.tensor_type.shape.dim[2].dim_param = "T_keep"
    return model


# ---------------- Variant 4: remove all-False mask Where/Cast in self-attention ----------------
def apply_nomask(model):
    """Remove self-attn mask Where + Where_1 + Cast_1 + Cast_2 (identity when attn_mask all-False)."""
    g = model.graph
    bo = by_output(g)
    rm = []
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        wh = node_by_name(g, p + "Where"); wh1 = node_by_name(g, p + "Where_1")
        c1 = node_by_name(g, p + "Cast_1"); c2 = node_by_name(g, p + "Cast_2")
        assert wh.op_type == "Where" and wh1.op_type == "Where"
        assert list(wh.input) == [c1.output[0], wh.input[1], wh.input[2]] and list(wh1.input) == [c2.output[0], wh1.input[1], wh1.input[2]]
        assert list(c1.input) == ["attn_mask"] and list(c2.input) == ["attn_mask"], (k, list(c1.input), list(c2.input))
        # softmax input -> Div output (wh.input[2]); MatMul_2 probs input -> Softmax output (wh1.input[2])
        soft = consumer(g, wh.output[0]); assert soft.op_type == "Softmax", (k, soft.op_type)
        soft.input[0] = wh.input[2]
        mm2 = node_by_name(g, p + "MatMul_2"); assert mm2.input[0] == wh1.output[0], (k, list(mm2.input))
        mm2.input[0] = wh1.input[2]
        rm += [wh.name, wh1.name, c1.name, c2.name]
    remove_nodes(g, rm)
    prune_dead(model)
    return model


# ---------------- model assembly ----------------
def build_model_bytes(transforms=(), lookahead_q=16, verbose=False):
    """Load raw encoder, apply stateful patch + transforms, serialize and return (bytes, extra_info)."""
    t0 = time.perf_counter()
    model = se.build_patched_model(lookahead_q=lookahead_q, verbose=verbose, check=False)
    extra = {}
    for tr in transforms:
        t1 = time.perf_counter()
        if tr == "linpos":
            apply_linpos(model)
        elif tr == "nomask":
            apply_nomask(model)
        elif tr == "kv":
            apply_kv_bound(model, core_q=lookahead_q, W=128)
        elif tr.startswith("dw:"):
            apply_dw(model, tr.split(":", 1)[1])
        else:
            raise ValueError(tr)
        extra[tr + "_s"] = round(time.perf_counter() - t1, 2)
    t_prune = time.perf_counter()
    prune_dead(model)
    extra["prune_s"] = round(time.perf_counter() - t_prune, 2)
    onnx.checker.check_model(model)
    b = model.SerializeToString()
    extra["bytes_mb"] = round(len(b) / 1e6, 1)
    extra["n_inputs"] = len(model.graph.input); extra["n_outputs"] = len(model.graph.output)
    extra["n_nodes"] = len(model.graph.node)
    extra["build_s"] = round(time.perf_counter() - t0, 2)
    del model
    gc.collect()
    return b, extra
