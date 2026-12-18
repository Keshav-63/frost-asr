"""Exact graph-transform library for wave-9 engine research (temp-only).

All transforms operate on a patched ONNX ModelProto graph (from
frost.stream.stateful_encoder.build_patched_model / _build_patched_model_ex) or on
the pre_encode-only sub-model (same node names).  Each transform is designed to be
bit-exact (same integer/float arithmetic) or a pure layout change.
"""
from __future__ import annotations
import gc
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import w9lib as W

NL = 24


def _init_map(g):
    return {t.name: t for t in g.initializer}


def _rm(g, names):
    names = set(names)
    keep = [n for n in g.node if n.name not in names]
    del g.node[:]
    g.node.extend(keep)


def _rewire(g, old, new):
    n_rew = 0
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == old:
                n.input[i] = new
                n_rew += 1
    return n_rew


# ---------------------------------------------------------------------------
# 1. linear_pos pre-transpose: cache layout [1, 8, 128, T_rel]; removes Reshape_3 + Transpose_3
# ---------------------------------------------------------------------------
def xf_linpos_pretranspose(model, prune=True):
    g = model.graph
    for k in range(NL):
        p = f"/layers.{k}/self_attn/"
        r3 = W.node_by_name(g, p + "Reshape_3")
        t3 = W.node_by_name(g, p + "Transpose_3")
        mm = W.node_by_name(g, p + "MatMul")
        assert r3.op_type == "Reshape" and t3.op_type == "Transpose" and mm.op_type == "MatMul"
        assert list(r3.input)[0] == f"linear_pos_{k}" and list(t3.input)[0] == r3.output[0] and t3.output[0] in list(mm.input)
        idx = list(mm.input).index(t3.output[0])
        mm.input[idx] = f"linear_pos_{k}"
        _rm(g, [r3.name, t3.name])
    for vi in g.input:
        if vi.name.startswith("linear_pos_"):
            dims = vi.type.tensor_type.shape.dim
            assert len(dims) == 3, (vi.name, len(dims))
            tdim = dims[1].dim_param or int(dims[1].dim_value)
            del dims[:]
            for v in (1, 8, 128):
                d = dims.add(); d.dim_value = v
            d = dims.add()
            if isinstance(tdim, str) and tdim:
                d.dim_param = tdim
            else:
                d.dim_value = int(tdim)
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 2. layer pointwise ConvInteger(1x1, group=1) -> MatMulInteger(W[M,C], x[C,T])
# ---------------------------------------------------------------------------
def xf_layer_pm_mmi(model, prune=True):
    g = model.graph
    inits = _init_map(g)
    if "gopt/pm/axes0" not in inits:
        g.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "gopt/pm/axes0"))
    prod = W.by_output(g)
    add = []
    rm = []
    for k in range(NL):
        for which in ("pointwise_conv1", "pointwise_conv2"):
            p = f"/layers.{k}/conv/{which}/"
            ci = W.node_by_name(g, p + "Conv_quant")
            assert ci.op_type == "ConvInteger", (k, which, ci.op_type)
            xq, wn, xzp, wzp = ci.input
            wt = inits[wn]
            w_arr = numpy_helper.to_array(wt)
            assert w_arr.ndim == 3 and w_arr.shape[2] == 1 and w_arr.dtype == np.uint8, (wn, w_arr.shape, w_arr.dtype)
            M, C, _ = w_arr.shape
            # in-place 2D dims (same raw bytes)
            del wt.dims[:]
            wt.dims.extend([M, C])
            # sanity: to_array works after dims change
            tag = f"gopt/pm/{k}/{which}"
            x2 = f"{tag}/x2d"
            mm = f"{tag}/mmi_out"
            add.append(helper.make_node("Squeeze", [xq, "gopt/pm/axes0"], [x2], name=f"{tag}/squeeze"))
            add.append(helper.make_node("MatMulInteger", [wn, x2, wzp, xzp], [mm], name=f"{tag}/mmi"))
            add.append(helper.make_node("Unsqueeze", [mm, "gopt/pm/axes0"], [ci.output[0]], name=f"{tag}/unsqueeze"))
            rm.append(ci.name)
    _rm(g, rm)
    g.node.extend(add)
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 3. depthwise exact rewrite for pre_encode conv.2 / conv.5 (3x3 stride 2 depthwise, group=256)
# ---------------------------------------------------------------------------
def xf_pre_dw_exact(model, prune=True):
    g = model.graph
    inits = _init_map(g)
    prod = W.by_output(g)
    add = []
    rm = []
    for which in ("conv.2", "conv.5"):
        p = f"/pre_encode/conv/{which}/"
        ci = W.node_by_name(g, p + "Conv_quant")
        assert ci.op_type == "ConvInteger", ci.name
        dql = prod[ci.input[0]]
        assert dql.op_type == "DynamicQuantizeLinear", (ci.name, dql.op_type)
        xq, xscale, xzp = dql.output
        cast = [n for n in g.node if ci.output[0] in n.input]
        assert len(cast) == 1 and cast[0].op_type == "Cast", (ci.name, [(n.name, n.op_type) for n in cast])
        cast = cast[0]
        out_mul = [n for n in g.node if cast.output[0] in n.input]
        assert len(out_mul) == 1 and out_mul[0].op_type == "Mul", (ci.name, [(n.name, n.op_type) for n in out_mul])
        out_mul = out_mul[0]
        bias_add = [n for n in g.node if out_mul.output[0] in n.input]
        assert len(bias_add) == 1 and bias_add[0].op_type == "Add", (ci.name, [(n.name, n.op_type) for n in bias_add])
        bias_add = bias_add[0]
        assert bias_add.output[0] == p + "Conv_output_0", (bias_add.output, p)
        bias_reshape = prod[bias_add.input[1]]
        assert bias_reshape.op_type == "Reshape", (bias_reshape.op_type, bias_reshape.name)
        scales_mul = prod[out_mul.input[1]]
        assert scales_mul.op_type == "Mul", (scales_mul.op_type, scales_mul.name)
        w = np.asarray(numpy_helper.to_array(inits[ci.input[1]]))      # [256,1,3,3] uint8
        wzp = np.asarray(numpy_helper.to_array(inits[ci.input[3]]))
        wscale = np.asarray(numpy_helper.to_array(inits[scales_mul.input[1]]))
        bias = np.asarray(numpy_helper.to_array(inits[bias_reshape.input[0]]))  # [256] float32
        assert w.shape == (256, 1, 3, 3) and w.dtype == np.uint8
        w_adj = (w.astype(np.float32) - float(wzp)).astype(np.float32)
        bias3 = bias.astype(np.float32).reshape(1, 256, 1, 1)
        w_name = f"gopt/predw/{which}/w_adj"
        b_name = f"gopt/predw/{which}/bias"
        g.initializer.append(numpy_helper.from_array(w_adj, w_name))
        g.initializer.append(numpy_helper.from_array(bias3, b_name))
        tag = f"gopt/predw/{which}"
        add.append(helper.make_node("Cast", [xq], [f"{tag}/xq_f"], to=TensorProto.FLOAT, name=f"{tag}/cast_xq"))
        add.append(helper.make_node("Cast", [xzp], [f"{tag}/zp_f"], to=TensorProto.FLOAT, name=f"{tag}/cast_zp"))
        add.append(helper.make_node("Sub", [f"{tag}/xq_f", f"{tag}/zp_f"], [f"{tag}/x_adj"], name=f"{tag}/sub_zp"))
        add.append(helper.make_node("Conv", [f"{tag}/x_adj", w_name], [f"{tag}/acc"], name=f"{tag}/conv_exact",
                                    group=256, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2], dilations=[1, 1]))
        add.append(helper.make_node("Mul", [f"{tag}/acc", scales_mul.output[0]], [f"{tag}/scaled"], name=f"{tag}/mul_scale"))
        add.append(helper.make_node("Add", [f"{tag}/scaled", b_name], [p + "Conv_output_0"], name=f"{tag}/add_bias"))
        rm += [ci.name, cast.name, out_mul.name, bias_add.name]
    _rm(g, rm)
    g.node.extend(add)
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 4. pre_encode conv.3 / conv.6 (1x1, group=1, 4D) -> MatMulInteger on flattened [C, H*W]
# ---------------------------------------------------------------------------
def xf_pre_pm_mmi(model, prune=True):
    g = model.graph
    inits = _init_map(g)
    prod = W.by_output(g)
    add = []
    rm = []
    for which in ("conv.3", "conv.6"):
        p = f"/pre_encode/conv/{which}/"
        ci = W.node_by_name(g, p + "Conv_quant")
        assert ci.op_type == "ConvInteger", ci.name
        xq, wn, xzp, wzp = ci.input
        wt = inits[wn]
        w_arr = numpy_helper.to_array(wt)
        assert w_arr.ndim == 4 and w_arr.shape[2] == 1 and w_arr.shape[3] == 1 and w_arr.dtype == np.uint8, (wn, w_arr.shape)
        M, C = int(w_arr.shape[0]), int(w_arr.shape[1])
        del wt.dims[:]
        wt.dims.extend([M, C])
        tag = f"gopt/prepm/{which}"
        flat_shape = f"{tag}/flat_shape"
        r2_init = f"{tag}/head"
        idx_init = f"{tag}/hw_idx"
        g.initializer.append(numpy_helper.from_array(np.array([C, -1], dtype=np.int64), flat_shape))
        g.initializer.append(numpy_helper.from_array(np.array([1, M], dtype=np.int64), r2_init))
        g.initializer.append(numpy_helper.from_array(np.array([2, 3], dtype=np.int64), idx_init))
        add.append(helper.make_node("Reshape", [xq, flat_shape], [f"{tag}/x2d"], name=f"{tag}/reshape_flat"))
        add.append(helper.make_node("MatMulInteger", [wn, f"{tag}/x2d", wzp, xzp], [f"{tag}/mmi_out"], name=f"{tag}/mmi"))
        add.append(helper.make_node("Shape", [xq], [f"{tag}/xshape"], name=f"{tag}/shape"))
        add.append(helper.make_node("Gather", [f"{tag}/xshape", idx_init], [f"{tag}/hw"], name=f"{tag}/gather_hw", axis=0))
        add.append(helper.make_node("Concat", [r2_init, f"{tag}/hw"], [f"{tag}/out_shape"], name=f"{tag}/concat_shape", axis=0))
        add.append(helper.make_node("Reshape", [f"{tag}/mmi_out", f"{tag}/out_shape"], [ci.output[0]], name=f"{tag}/reshape_out"))
        rm.append(ci.name)
    _rm(g, rm)
    g.node.extend(add)
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 5. pre_encode mask removal (valid when length == audio width, always true in the module)
# ---------------------------------------------------------------------------
PRE_MASK_MULS = ["Mul_7", "Mul_9", "Mul_13", "Mul_15", "Mul_17", "Mul_21", "Mul_23", "Mul_25"]


def xf_pre_nomask(model, prune=True):
    g = model.graph
    prod = W.by_output(g)
    for nm in PRE_MASK_MULS:
        full = f"/pre_encode/conv/{nm}"
        n = W.node_by_name(g, full)
        assert n.op_type == "Mul", (nm, n.op_type)
        src = n.input[0]
        # sanity: the other input is produced by an Expand (broadcast mask)
        exp_prod = prod.get(n.input[1])
        assert exp_prod is None or exp_prod.op_type in ("Expand", "Cast", "Constant"), (nm, exp_prod.op_type if exp_prod else None, n.input[1])
        # input[0] must be the feature map (not shape-related): its producer exists
        p0 = prod.get(src)
        assert p0 is not None and p0.op_type not in ("Equal", "Where", "Cast", "Unsqueeze", "Expand", "Range", "Less"), (nm, src, p0.op_type)
        n_rew = _rewire(g, n.output[0], src)
        assert n_rew >= 1, (nm, n_rew)
        _rm(g, [n.name])
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 5b. DQL + MatMulInteger + Cast + Mul  ->  DQL + com.microsoft.MatMulIntegerToFloat
#     (bit-identical in ORT 1.22; micro-verified) for the DQMM-fused layers (FFN linears, attn linear_out, pre out)
# ---------------------------------------------------------------------------
def xf_dqmm_mmitf(model, prune=True, scope="all"):
    from collections import defaultdict
    g = model.graph
    prod = W.by_output(g)
    cons = defaultdict(list)
    for n in g.node:
        for x in n.input:
            if x:
                cons[x].append(n)
    add = []; rm = []; count = 0
    for mm in list(g.node):
        if mm.op_type != "MatMulInteger":
            continue
        nm = mm.name
        if scope == "ffn" and "/feed_forward" not in nm:
            continue
        dql = prod.get(mm.input[0])
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            continue
        xq, xscale, xzp = dql.output
        if mm.input[2] != xzp:
            continue
        cc = cons.get(mm.output[0], [])
        if len(cc) != 1 or cc[0].op_type != "Cast":
            continue
        cast = cc[0]
        if int([a.i for a in cast.attribute if a.name == "to"][0]) != TensorProto.FLOAT:
            continue
        mc = cons.get(cast.output[0], [])
        if len(mc) != 1 or mc[0].op_type != "Mul":
            continue
        out_mul = mc[0]
        oi = 1 if out_mul.input[0] == cast.output[0] else 0
        sm = prod.get(out_mul.input[oi])
        if sm is None or sm.op_type != "Mul":
            continue
        ws = [x for x in sm.input if x != xscale]
        if len(ws) != 1:
            continue
        wscale = ws[0]; w = mm.input[1]; wzp = mm.input[3]
        tag = f"gopt/mmitf/{nm.replace('/', '_')}"
        add.append(helper.make_node("MatMulIntegerToFloat", [xq, w, xscale, wscale, xzp, wzp], [out_mul.output[0]],
                                    name=tag, domain="com.microsoft"))
        rm += [mm.name, cast.name, out_mul.name, sm.name]
        count += 1
    if not count:
        return model
    ops = [(o.domain, o.version) for o in model.opset_import]
    if not any(d == "com.microsoft" for d, _ in ops):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    _rm(g, rm)
    g.node.extend(add)
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 5c. static batch-1 shape folding: Reshape(x, Concat([Unsqueeze(Gather(Shape(y),0)), const...]))
#     -> Reshape(x, constant [1, ...])  (graph batch is always 1: audio/conv_state/past_kv/linear_pos all B=1)
# ---------------------------------------------------------------------------
def xf_static_b1(model, prune=True):
    g = model.graph
    prod = W.by_output(g)
    inits = _init_map(g)
    const_cache = {}

    def as_const(name):
        if name in const_cache:
            return const_cache[name]
        if name in inits:
            wt = inits[name]
            if wt.data_type in (TensorProto.INT64, TensorProto.INT32):
                arr = np.asarray(numpy_helper.to_array(wt)).astype(np.int64).ravel()
                if arr.size <= 16:
                    const_cache[name] = arr
                    return arr
            return None
        n = prod.get(name)
        if n is not None and n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = np.asarray(numpy_helper.to_array(a.t))
                    if arr.dtype in (np.int64, np.int32) and arr.size <= 16:
                        arr = arr.astype(np.int64).ravel()
                        const_cache[name] = arr
                        return arr
        return None

    def is_batch1(name):
        n = prod.get(name)
        if n is None or n.op_type != "Unsqueeze":
            return False
        g0 = prod.get(n.input[0])
        if g0 is None or g0.op_type != "Gather":
            return False
        sh = prod.get(g0.input[0])
        if sh is None or sh.op_type != "Shape":
            return False
        idx = as_const(g0.input[1])
        if idx is None or idx.size != 1 or int(idx[0]) != 0:
            return False
        if len(n.input) > 1:
            ax = as_const(n.input[1])
            if ax is None or list(ax) != [0]:
                return False
        return True

    cnt = 0
    for n in list(g.node):
        if n.op_type != "Reshape":
            continue
        sc = prod.get(n.input[1])
        if sc is None or sc.op_type != "Concat":
            continue
        vals = []; ok = True
        for x in sc.input:
            c = as_const(x)
            if c is not None and c.size == 1:
                vals.append(int(c[0])); continue
            if is_batch1(x):
                vals.append(1); continue
            ok = False; break
        if not ok or not vals or vals[0] != 1:
            continue
        iname = f"gopt/b1shape/{cnt}"
        g.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), iname))
        n.input[1] = iname
        cnt += 1
    if prune:
        W.prune_dead(model)
    return model


# ---------------------------------------------------------------------------
# 6. combined full-graph builder helper
# ---------------------------------------------------------------------------
def apply_full_transforms(model, names):
    """Apply transforms by name (order matters: linpos pt first, then dw/pw/mm, then pre stuff, then prune)."""
    for nm in names:
        if nm == "linpos_pt":
            xf_linpos_pretranspose(model, prune=False)
        elif nm == "pm_mmi":
            xf_layer_pm_mmi(model, prune=False)
        elif nm == "pre_dw":
            xf_pre_dw_exact(model, prune=False)
        elif nm == "pre_pm":
            xf_pre_pm_mmi(model, prune=False)
        elif nm == "pre_nomask":
            xf_pre_nomask(model, prune=False)
        elif nm == "dqmm_mmitf":
            xf_dqmm_mmitf(model, prune=False)
        elif nm == "dqmm_mmitf_ffn":
            xf_dqmm_mmitf(model, prune=False, scope="ffn")
        elif nm == "static_b1":
            xf_static_b1(model, prune=False)
        else:
            raise ValueError(nm)
    W.prune_dead(model)
    W.topo_sort(model)
    return model
