#!/usr/bin/env python3
"""Exp 1.3 part 3: exact in-memory post-softmax PC-Softmax / Mean-Field v_bg graph transform.

This module replaces the closed virtual-mean-KV dead end (a virtual key would need a
relative-position term and cache plumbing) with an algebraically identical *post-softmax*
output transform.  For active pre-softmax logits ``s_i`` (``K = W_act`` keys) the probe
reference in :mod:`experiments.exp13_pc_softmax_probe` computes::

    S       = sum_i exp(s_i - s_max)                  # active softmax denominator
    w       = exp(b_pc - s_max)                       # stabilized background weight
    b_pc    = log(m) + mu_bg + 0.5 * sigma_bg**2
    m       = max(0, T_ref - W_act)
    out     = sum_i softmax(s)_i v_i                  # ordinary attention output
    pc_out  = (S * out + [mean_field] w * v_bg_mean) / (S + w)
            = out / (1 + r) + (r / (1 + r)) * [v_bg_mean or 0],   r = w / S

The task brief writes this shorthand as ``out/(1+D) + D/(1+D)*v_bg`` with
``D = exp(b_pc - s_max)``.  The shorthand is exact only when ``D`` denotes the
*relative* denominator mass ``r = w / S`` (the background probability is ``r/(1+r)``);
``w`` itself is the unnormalized stabilized weight and would not match
``exp13_pc_softmax_probe.pc_attention`` whenever ``S != 1``.  The graph below computes
``S`` from the same scores and uses ``r``; pure tests pin exact parity against the
probe's NumPy reference.

Actual exported attention subgraph (verified read-only on opset-17 models)
--------------------------------------------------------------------------
``models-native/parakeet06b-v2/encoder.int8.onnx`` (mask-capable export) and the
patched stateful graph (``graph_opts=("linpos_cache","linpos_pt","dw_exact","nomask",
"pre_nomask","conv_halo")``) both have per layer ``k``::

    /layers.k/self_attn/Add_2 + Slice_3 -> Div -> [Where(mask, -10000, .)] -> Softmax(axis=-1)
        -> [Where_1(mask, 0, .)] -> MatMul_2(probabilities, value) -> Transpose_6(perm=[0,2,1,3])
        -> Reshape_8 [B, T_new, 1024] -> DynamicQuantizeLinear -> linear_out

* scores / Softmax input: ``[B, 8, T_new, T_total]`` float32 (``Div_output_0``; symbolic
  batch/query/key dims, static head axis 8); the masked export wraps it in ``Where``.
* value input to ``MatMul_2``: stock ``Transpose_output_0`` ``[B, 8, T_total, 128]``;
  stateful ``present_value_k`` graph output ``[B, 8, T_total, 128]``.
* ``MatMul_2`` output: ``[B, 8, T_new, 128]`` (not a declared value_info in the export);
  ``Transpose_6`` ``[0, 2, 1, 3]`` -> ``[B, T_new, 8, 128]`` -> ``Reshape_8`` -> 3-D
  ``[B, T_new, 1024]``.  The transform inserts between ``MatMul_2`` and ``Transpose_6``.

The transform adds two scalar graph inputs (same pattern as Exp 2C):

* ``exp13c_pc_enable`` (BOOL scalar): ``False`` makes ``Where`` select the original
  ``MatMul_2`` output tensor exactly (graph-level bypass / U24 parity).
* ``exp13c_pc_T_ref`` (INT64 scalar): reference future horizon; the graph computes
  ``W_act = Shape(scores)[3]`` and ``m = max(0, T_ref - W_act)``.  Feed
  ``T_ref = T_total + (reference_future - active_future)`` (= ``T_total + 18`` for
  Q8/A6 and MT-KV h=6).  ``m=0`` is also an exact no-op through ``Where``.

Mask handling: the nomask stateful graph is the default live graph and is transformed
without qualification.  For the mask-capable export, any ``True`` entry in the mask
tensors feeding ``Where``/``Where_1`` forces an exact original-output bypass for that
whole graph call (so masked fill values never enter the top-15% trim).  Consequently
per-row PC-Softmax under a partial mask is *not* applied; this is recorded as a guarded
mode (never silently approximated).

BLOCKED cases (raised as :class:`PCSoftmaxGraphBlocked`, never faked): opset < 13,
unexpected Softmax axis, missing/unrecognized ``Div -> Softmax -> MatMul_2`` chain,
non-4-D scores/value or static head/head-dim conflict, ``MatMul_2`` output as graph output
or consumed by something other than ``Transpose_6([0,2,1,3]) -> Reshape_8 -> rank-3``.
Runtime pre-softmax scores must be finite (the live nomask/conv_halo contract; masked
exports are guarded above).

ORT adapter contract
--------------------
``create_executor()`` returns ``executor(target=..., variant=..., hook=...)`` for
``experiments/exp13_pc_softmax_probe.py --ort-adapter experiments.exp13c_pc_softmax_graph:create_executor``.
The factory performs no ORT/model work; the executor does all heavy work under the
caller's ``HeavyLock``.  It builds stock and transformed stateful encoder sessions with
``graph_opts=("linpos_cache","linpos_pt","dw_exact","nomask","pre_nomask","conv_halo")``,
injects ``exp13c_pc_enable`` / ``exp13c_pc_T_ref`` through a session proxy, evaluates the
Q8/A6 canary pair (zero + mean-halo; 12 utterances), Libri90 MT-KV h=6, and a U24
exact-off guard, and returns pooled integer count fields for the probe.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"

NL = 24
N_HEADS = 8
HEAD_DIM = 128
ENC_DIM = 1024
LATE_LAYERS = tuple(range(18, 24))
ALL_LAYERS = tuple(range(NL))

# Probe constants (pinned equal to exp13_pc_softmax_probe by tests).
TRIM_FRACTION = 0.15
SIGMA_SCALE = 1.25
SIGMA_CAP = 3.0
REFERENCE_FUTURE = 24
ACTIVE_FUTURE = 6

PC_ENABLE_INPUT = "exp13c_pc_enable"
PC_T_REF_INPUT = "exp13c_pc_T_ref"
PC_GRAPH_INPUTS = (PC_ENABLE_INPUT, PC_T_REF_INPUT)
NODE_PREFIX = "exp13c/pc"
CONST_PREFIX = "exp13c/pc/const"
TRANSFORM_VERSION = "exp13c_pc_postsoftmax_v1"

# Shared scalar initializer names.
_C_TRIM = f"{CONST_PREFIX}/trim_fraction"
_C_SIGMA_SCALE = f"{CONST_PREFIX}/sigma_scale"
_C_SIGMA_CAP = f"{CONST_PREFIX}/sigma_cap"
_C_HALF = f"{CONST_PREFIX}/half"
_C_ONE = f"{CONST_PREFIX}/one"
_C_ZERO_F = f"{CONST_PREFIX}/zero_f"
_C_ZERO_I64 = f"{CONST_PREFIX}/zero_i64"
_C_IDX3 = f"{CONST_PREFIX}/idx3"
_C_AXES_LAST = f"{CONST_PREFIX}/axes_last"
_C_AXES2 = f"{CONST_PREFIX}/axes2"
_C_AXES0 = f"{CONST_PREFIX}/axes0"

_STATIC_INITIALIZERS = {
    _C_TRIM: (np.asarray(TRIM_FRACTION, dtype=np.float32), "trim_fraction"),
    _C_SIGMA_SCALE: (np.asarray(SIGMA_SCALE, dtype=np.float32), "sigma_scale"),
    _C_SIGMA_CAP: (np.asarray(SIGMA_CAP, dtype=np.float32), "sigma_cap"),
    _C_HALF: (np.asarray(0.5, dtype=np.float32), "half"),
    _C_ONE: (np.asarray(1.0, dtype=np.float32), "one"),
    _C_ZERO_F: (np.asarray(0.0, dtype=np.float32), "zero_f"),
    _C_ZERO_I64: (np.asarray(0, dtype=np.int64), "zero_i64"),
    _C_IDX3: (np.asarray(3, dtype=np.int64), "idx3"),
    _C_AXES_LAST: (np.asarray([-1], dtype=np.int64), "axes_last"),
    _C_AXES2: (np.asarray([2], dtype=np.int64), "axes2"),
    _C_AXES0: (np.asarray([0], dtype=np.int64), "axes0"),
}


class PCSoftmaxGraphBlocked(RuntimeError):
    """Raised when an attention layer cannot be transformed exactly; never approximated."""


# ---------------------------------------------------------------------------
# Pure NumPy post-softmax reference (matches exp13_pc_softmax_probe.pc_attention)
# ---------------------------------------------------------------------------
def _normalize_layers(layers: Optional[Sequence[int] | str]) -> tuple:
    if layers is None:
        return LATE_LAYERS
    if isinstance(layers, str):
        if layers.lower() == "all":
            return ALL_LAYERS
        raise ValueError(f"layers string must be 'all' or a sequence of layer ids, got {layers!r}")
    out = tuple(sorted(set(int(k) for k in layers)))
    if not out or any(k < 0 or k >= NL for k in out):
        raise ValueError(f"layers must be a nonempty subset of 0..{NL - 1}; got {out}")
    return out


def pc_graph_feeds(*, enabled: bool, T_ref: int) -> dict:
    """Scalar feeds for the two PC-Softmax graph inputs."""
    t_ref = int(T_ref)
    if t_ref < 0:
        raise ValueError(f"T_ref must be >= 0, got {t_ref}")
    return {
        PC_ENABLE_INPUT: np.asarray(bool(enabled), dtype=np.bool_),
        PC_T_REF_INPUT: np.asarray(t_ref, dtype=np.int64),
    }


def pc_post_softmax_attention(scores, values, *, T_ref: Optional[int] = None,
                              missing_future: int = 0, mean_field: bool = False,
                              enabled: bool = True) -> dict:
    """Vectorized post-softmax PC-Softmax reference (float64).

    ``scores`` has shape ``[..., Q, K]`` and ``values`` has shape ``[..., K, D]``
    (broadcastable leading dims).  The returned ``pc_out`` is algebraically identical
    to looping :func:`experiments.exp13_pc_softmax_probe.pc_attention` over each query
    row with ``T_ref = K + missing_future`` and the same active value matrix.
    """
    x = np.asarray(scores, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] < 1:
        raise ValueError(f"scores must have shape [..., Q, K] with K >= 1, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("active logits must be finite; masked/inactive keys must be removed before PC-Softmax")
    if v.ndim < 2 or v.shape[-2] != x.shape[-1]:
        raise ValueError(f"values must have shape [..., K={x.shape[-1]}, D], got {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError("active values must be finite")
    k = int(x.shape[-1])
    t_ref = (k + int(missing_future)) if T_ref is None else int(T_ref)
    if t_ref < 0:
        raise ValueError(f"T_ref must be >= 0, got {t_ref}")
    try:
        np.broadcast_shapes(x.shape[:-2], v.shape[:-2])
    except ValueError as exc:
        raise ValueError(f"score/value leading dims do not broadcast: {x.shape}, {v.shape}") from exc
    m = max(0, t_ref - k)

    s_max = np.max(x, axis=-1, keepdims=True)
    exp_scores = np.exp(x - s_max)
    active_sum = exp_scores.sum(axis=-1, keepdims=True)
    probs = exp_scores / active_sum
    out = np.einsum("...qk,...kd->...qd", probs, v)

    n_trim = int(math.floor(TRIM_FRACTION * k))
    ordered = np.sort(x, axis=-1)
    trimmed = ordered[..., : k - n_trim]
    mu = trimmed.mean(axis=-1, keepdims=True)
    sigma = np.minimum(SIGMA_CAP, SIGMA_SCALE * trimmed.std(axis=-1, ddof=0, keepdims=True))
    v_bg_mean = v.mean(axis=-2)
    if m > 0:
        b_pc = math.log(m) + mu + 0.5 * sigma * sigma
        weight = np.exp(b_pc - s_max)
    else:
        b_pc = None
        weight = np.zeros_like(s_max)
    relative_mass = weight / active_sum
    scale = 1.0 / (1.0 + relative_mass)
    bias = relative_mass / (1.0 + relative_mass)
    if enabled and m > 0:
        if mean_field:
            pc_out = scale * out + bias * v_bg_mean[..., None, :]
        else:
            pc_out = scale * out
    else:
        pc_out = out.copy()
    return {
        "out": out,
        "pc_out": pc_out,
        "probabilities": probs,
        "s_max": s_max,
        "active_sum": active_sum,
        "mu_bg": mu,
        "sigma_bg": sigma,
        "b_pc": b_pc,
        "weight": weight,
        "relative_mass": relative_mass,
        "scale": scale,
        "bias": bias,
        "v_bg_mean": v_bg_mean,
        "m": int(m),
        "T_ref": int(t_ref),
        "W_act": int(k),
        "n_trimmed_top": int(n_trim),
        "mean_field": bool(mean_field),
        "enabled": bool(enabled),
    }


# ---------------------------------------------------------------------------
# ONNX graph audit (lazy onnx import; no ORT)
# ---------------------------------------------------------------------------
def _opset_version(model) -> int:
    versions = [int(o.version) for o in model.opset_import if (o.domain or "") in ("", "ai.onnx")]
    if not versions:
        raise ValueError("model has no ai.onnx opset_import")
    return max(versions)


def _shape_info(vi) -> Optional[dict]:
    if vi is None:
        return None
    tt = vi.type.tensor_type
    declared = bool(tt.HasField("shape"))
    dims = []
    for d in tt.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(str(d.dim_param))
        else:
            dims.append("?")
    try:
        from onnx import TensorProto

        dtype_name = TensorProto.DataType.Name(int(tt.elem_type))
    except Exception:  # noqa: BLE001 - audit convenience only
        dtype_name = str(int(tt.elem_type))
    return {
        "dtype": int(tt.elem_type), "dtype_name": dtype_name,
        "shape": dims, "rank": (len(dims) if declared else None),
        "shape_declared": declared,
    }


def _static_dim(info: Optional[dict], axis: int) -> Optional[int]:
    if not info:
        return None
    shape = info.get("shape") or []
    if not shape:
        return None
    idx = axis if axis >= 0 else len(shape) + axis
    if idx < 0 or idx >= len(shape):
        return None
    val = shape[idx]
    return int(val) if isinstance(val, int) else None


def _get_attr(node, name: str, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == 1:  # FLOAT
                return float(a.f)
            if a.type == 2:  # INT
                return int(a.i)
            if a.type == 7:  # INTS
                return list(a.ints)
            if a.type == 3:  # STRING
                return a.s.decode("utf-8", "replace")
            return a
    return default


def _constant_scalar(node) -> Optional[float]:
    if node is None or node.op_type != "Constant":
        return None
    try:
        from onnx import numpy_helper

        for a in node.attribute:
            if a.name == "value" and a.type == 4:  # TENSOR
                arr = numpy_helper.to_array(a.t)
                if arr.size == 1:
                    return float(arr.reshape(-1)[0])
    except Exception:  # noqa: BLE001 - optional audit field
        return None
    return None


class _GraphView:
    """Read-only lookup tables over a GraphProto."""

    def __init__(self, model, opset: int):
        self.model = model
        self.graph = model.graph
        self.opset = int(opset)
        self.by_name = {}
        for n in self.graph.node:
            if n.name:
                self.by_name[n.name] = n
        self.producer_of = {}
        self.consumers_of: dict[str, list] = {}
        for n in self.graph.node:
            for o in n.output:
                if o:
                    self.producer_of[o] = n
            for i in n.input:
                if i:
                    self.consumers_of.setdefault(i, []).append(n)
        self.vi: dict[str, Any] = {}
        for vi in list(self.graph.value_info) + list(self.graph.input) + list(self.graph.output):
            self.vi[vi.name] = vi
        self.graph_outputs = {o.name for o in self.graph.output}
        self.graph_inputs = {i.name for i in self.graph.input}

    def named(self, name: str):
        node = self.by_name.get(name)
        if node is None:
            return None
        hits = [n for n in self.graph.node if n.name == name]
        return node if len(hits) == 1 else None

    def consumers(self, tensor: str) -> list:
        return list(self.consumers_of.get(tensor, []))


def _audit_layer(view: _GraphView, layer: int) -> dict:
    """Audit one layer's attention subgraph without mutating it."""
    p = f"/layers.{layer}/self_attn/"
    blockers: list[str] = []
    detail: dict[str, Any] = {
        "layer": int(layer), "status": "BLOCKED", "reason": "", "pattern": None,
        "mask_guarded": False, "blockers": blockers,
        "opset": int(view.opset),
        "softmax": None, "scores": None, "value": None, "matmul2": None,
        "output_layout": None, "mask": None,
        "multi_head": {"heads": N_HEADS, "head_dim": HEAD_DIM, "reshape": "Transpose_6[0,2,1,3] -> Reshape_8 [B,T_new,1024]"},
    }
    if view.opset < 13:
        blockers.append(f"opset {view.opset} < 13: Softmax axis semantics and TopK/ReduceMean lowering require opset >= 13")

    softmax = view.named(p + "Softmax")
    if softmax is None:
        blockers.append(f"missing unique node {p + 'Softmax'!r}")
    elif softmax.op_type != "Softmax":
        blockers.append(f"{p + 'Softmax'!r} is {softmax.op_type}, expected Softmax")
    if softmax is None or softmax.op_type != "Softmax":
        detail["reason"] = "; ".join(blockers)
        return detail
    if len(softmax.input) != 1 or len(softmax.output) != 1:
        blockers.append(f"{softmax.name}: expected 1 input / 1 output, got {list(softmax.input)} -> {list(softmax.output)}")
        detail["reason"] = "; ".join(blockers)
        return detail
    axis = _get_attr(softmax, "axis", -1)
    s_in = softmax.input[0]
    s_out = softmax.output[0]
    detail["softmax"] = {
        "name": softmax.name, "op_type": softmax.op_type, "axis": int(axis),
        "input": s_in, "input_info": _shape_info(view.vi.get(s_in)),
        "output": s_out, "output_info": _shape_info(view.vi.get(s_out)),
    }
    if int(axis) not in (-1, 3):
        blockers.append(f"{softmax.name}: axis={axis} is not the last (key) axis of a rank-4 score tensor")

    pin = view.producer_of.get(s_in)
    mask_pattern = False
    div_out = None
    prob_source = None
    mask_tensors: list[str] = []
    if pin is None:
        blockers.append(f"Softmax input {s_in!r} has no producer")
    elif pin.op_type == "Where" and pin.name == p + "Where":
        mask_pattern = True
        if len(pin.input) != 3:
            blockers.append(f"{pin.name}: expected 3 inputs, got {list(pin.input)}")
        else:
            mask_tensors.append(pin.input[0])
            fill = view.producer_of.get(pin.input[1])
            div_out = pin.input[2]
            detail["mask"] = {
                "pre_where": pin.name, "mask_tensor": pin.input[0],
                "mask_info": _shape_info(view.vi.get(pin.input[0])),
                "fill_tensor": pin.input[1], "fill_value": _constant_scalar(fill),
                "post_where": None, "post_fill_tensor": None, "post_fill_value": None,
            }
        div = view.producer_of.get(div_out) if div_out else None
        if div is None or div.op_type != "Div" or div.name != p + "Div":
            blockers.append(f"{p + 'Where'}: expected third input produced by {p + 'Div'}, got "
                            f"{div.name if div is not None else None} ({div.op_type if div is not None else None})")
            div_out = None
        cons_s = view.consumers(s_out)
        if len(cons_s) != 1 or cons_s[0].op_type != "Where" or cons_s[0].name != p + "Where_1":
            blockers.append(f"{softmax.name}: expected unique consumer {p + 'Where_1'}, got "
                            f"{[(c.name, c.op_type) for c in cons_s]}")
        else:
            wh1 = cons_s[0]
            if len(wh1.input) != 3 or wh1.input[2] != s_out:
                blockers.append(f"{wh1.name}: expected [mask, fill, {s_out}] wiring, got {list(wh1.input)}")
            else:
                mask_tensors.append(wh1.input[0])
                post_fill = view.producer_of.get(wh1.input[1])
                if detail["mask"] is not None:
                    detail["mask"].update({
                        "post_where": wh1.name, "post_fill_tensor": wh1.input[1],
                        "post_fill_value": _constant_scalar(post_fill),
                    })
                prob_source = wh1.output[0]
    elif pin.op_type == "Div" and pin.name == p + "Div":
        div_out = s_in
        prob_source = s_out
    else:
        blockers.append(f"{softmax.name}: unrecognized pre-softmax producer {pin.name!r} ({pin.op_type}); "
                        "expected Div (nomask) or Where(mask, fill, Div)")

    # Div <- Add_2 (content + rel-pos scores)
    if div_out is not None:
        div = view.producer_of.get(div_out)
        add2 = view.producer_of.get(div.input[0]) if div is not None and len(div.input) >= 1 else None
        if add2 is None or add2.op_type != "Add" or add2.name != p + "Add_2":
            blockers.append(f"{p + 'Div'}: expected input[0] produced by {p + 'Add_2'}, got "
                            f"{add2.name if add2 is not None else None} ({add2.op_type if add2 is not None else None})")
        scores_info = _shape_info(view.vi.get(div_out))
        if scores_info is None or scores_info.get("rank") != 4:
            blockers.append(f"scores tensor {div_out!r} must declare rank 4 [B,8,T_new,T_total], got "
                            f"{None if scores_info is None else scores_info.get('shape')}")
        else:
            if scores_info.get("dtype") != 1:
                blockers.append(f"scores tensor {div_out!r} must be float32 (ONNX FLOAT=1), got dtype "
                                f"{scores_info.get('dtype_name')}")
            head = _static_dim(scores_info, 1)
            if head is not None and head != N_HEADS:
                blockers.append(f"scores tensor {div_out!r} static head dim {head} != {N_HEADS}")
        if mask_pattern and s_in in view.vi:
            s_in_info = _shape_info(view.vi.get(s_in))
            if s_in_info is not None and s_in_info.get("rank") is not None and s_in_info.get("rank") != 4:
                blockers.append(f"softmax input {s_in!r} must be rank 4, got {s_in_info.get('shape')}")
        detail["scores"] = {
            "softmax_input": s_in, "softmax_input_info": _shape_info(view.vi.get(s_in)),
            "source": div_out, "source_info": scores_info,
            "pre_softmax_producer": pin.name if pin is not None else None,
            "add2": add2.name if add2 is not None else None,
        }

    # probabilities -> MatMul_2 -> Transpose_6 -> Reshape_8
    mm2 = view.named(p + "MatMul_2")
    if prob_source is None:
        pass  # structural blocker already recorded
    elif mm2 is None or mm2.op_type != "MatMul":
        blockers.append(f"missing unique MatMul node {p + 'MatMul_2'!r}")
    else:
        cons_prob = view.consumers(prob_source)
        if len(cons_prob) != 1 or cons_prob[0].name != mm2.name or list(mm2.input)[:1] != [prob_source]:
            blockers.append(f"{mm2.name}: expected unique consumer of probability tensor {prob_source!r} "
                            f"with input[0]=={prob_source!r}; got consumers "
                            f"{[(c.name, list(c.input)) for c in cons_prob]} and inputs {list(mm2.input)}")
        if len(mm2.input) != 2:
            blockers.append(f"{mm2.name}: expected 2 inputs (probabilities, values), got {list(mm2.input)}")
        else:
            value_tensor = mm2.input[1]
            value_info = _shape_info(view.vi.get(value_tensor))
            if value_info is None or value_info.get("rank") != 4:
                blockers.append(f"value tensor {value_tensor!r} must declare rank 4 [B,8,T_total,128], got "
                                f"{None if value_info is None else value_info.get('shape')}")
            else:
                if value_info.get("dtype") != 1:
                    blockers.append(f"value tensor {value_tensor!r} must be float32 (ONNX FLOAT=1), got dtype "
                                    f"{value_info.get('dtype_name')}")
                vh = _static_dim(value_info, 1)
                vd = _static_dim(value_info, 3)
                if vh is not None and vh != N_HEADS:
                    blockers.append(f"value tensor {value_tensor!r} static head dim {vh} != {N_HEADS}")
                if vd is not None and vd != HEAD_DIM:
                    blockers.append(f"value tensor {value_tensor!r} static head dim {vd} != {HEAD_DIM}")
            detail["value"] = {"tensor": value_tensor, "info": value_info}
        mm2_out = mm2.output[0] if mm2.output else ""
        detail["matmul2"] = {
            "name": mm2.name, "inputs": list(mm2.input), "output": mm2_out,
            "output_info": _shape_info(view.vi.get(mm2_out)),
        }
        if mm2_out in view.graph_outputs:
            blockers.append(f"{mm2.name} output {mm2_out!r} is a graph output; cannot rewire uniquely")
        cons_out = view.consumers(mm2_out)
        if len(cons_out) != 1:
            blockers.append(f"{mm2.name} output {mm2_out!r}: expected exactly one consumer, got "
                            f"{[(c.name, c.op_type) for c in cons_out]}")
        else:
            tr = cons_out[0]
            perm = _get_attr(tr, "perm", None)
            if tr.op_type != "Transpose" or tr.name != p + "Transpose_6" or perm != [0, 2, 1, 3]:
                blockers.append(f"{mm2.name}: expected consumer {p + 'Transpose_6'} with perm=[0,2,1,3], got "
                                f"{tr.name} ({tr.op_type}, perm={perm})")
            else:
                tr_out = tr.output[0]
                cons_tr = view.consumers(tr_out)
                reshape = None
                reshape_info = None
                if len(cons_tr) == 1 and cons_tr[0].op_type == "Reshape" and cons_tr[0].name == p + "Reshape_8":
                    reshape = cons_tr[0]
                    reshape_info = _shape_info(view.vi.get(reshape.output[0]))
                    if reshape_info is None or reshape_info.get("rank") != 3:
                        blockers.append(f"{reshape.name}: output {reshape.output[0]!r} must declare rank 3 "
                                        f"[B,T_new,1024], got {None if reshape_info is None else reshape_info.get('shape')}")
                else:
                    blockers.append(f"{p + 'Transpose_6'}: expected unique consumer {p + 'Reshape_8'}, got "
                                    f"{[(c.name, c.op_type) for c in cons_tr]}")
                detail["output_layout"] = {
                    "transpose": tr.name, "perm": perm, "transpose_output": tr_out,
                    "transpose_output_info": _shape_info(view.vi.get(tr_out)),
                    "reshape": reshape.name if reshape is not None else None,
                    "reshape_output": reshape.output[0] if reshape is not None else None,
                    "reshape_output_info": reshape_info,
                }
    if mask_pattern:
        # de-duplicate mask tensors while preserving order
        seen = []
        for m in mask_tensors:
            if m not in seen:
                seen.append(m)
        detail["mask_tensors"] = seen
        detail["mask_guarded"] = True
        detail["pattern"] = "mask_guarded"
    else:
        detail["mask_guarded"] = False
        detail["pattern"] = "nomask" if not blockers else detail["pattern"]

    detail["status"] = "SUPPORTED" if not blockers else "BLOCKED"
    detail["reason"] = "; ".join(blockers)
    return detail


def audit_pc_softmax_graph(model, *, layers: Optional[Sequence[int] | str] = None,
                           mean_field: bool = False) -> dict:
    """Audit the real attention subgraph for the selected layers (read-only)."""
    selected = _normalize_layers(layers)
    opset = _opset_version(model)
    view = _GraphView(model, opset)
    details = {str(k): _audit_layer(view, k) for k in selected}
    supported = [k for k in selected if details[str(k)]["status"] == "SUPPORTED"]
    blocked = [{"layer": k, "reason": details[str(k)]["reason"]} for k in selected
               if details[str(k)]["status"] != "SUPPORTED"]
    status = "SUPPORTED" if not blocked else "BLOCKED"
    return {
        "experiment_id": "exp13c_pc_softmax_graph",
        "transform_version": TRANSFORM_VERSION,
        "status": status,
        "opset": opset,
        "layers": list(selected),
        "supported_layers": supported,
        "blocked_layers": blocked,
        "mean_field": bool(mean_field),
        "layer_details": details,
        "formula": {
            "active_logits": "s_i (Softmax input, key axis last)",
            "active_sum": "S = sum_i exp(s_i - s_max)",
            "raw_weight": "w = exp(b_pc - s_max), b_pc = log(m) + mu_bg + 0.5*sigma_bg^2",
            "relative_mass": "r = w / S",
            "output_transform": "out' = out/(1+r) + (r/(1+r))*v_bg_mean (mean_field) | out/(1+r) (v0)",
            "m": "max(0, T_ref - W_act), W_act = Shape(scores)[3]",
            "post_softmax_shorthand_note": "task shorthand out/(1+D)+D/(1+D)v_bg is exact with D=r=w/S; "
                                           "literal D=w disagrees with exp13_pc_softmax_probe.pc_attention when S!=1",
        },
        "blocked_modes": [
            "partial_mask_rows: mask-capable graphs bypass the transform for any call whose mask has a True "
            "entry; masked fill values (-10000) are never included in the top-15% trim (no per-row active-mask rewrite)",
            "nonfinite_runtime_scores: -inf/NaN active logits are outside the finite-active contract and are not "
            "sanitized by the graph; nomask live graphs with attn_mask all-False produce finite scores",
        ],
    }


# ---------------------------------------------------------------------------
# Graph transform
# ---------------------------------------------------------------------------
def _topo_sort(model) -> None:
    """Stable deterministic topological sort after inserting nodes (same as Exp 2C)."""
    import heapq

    graph = model.graph
    nodes = list(graph.node)
    producer = {}
    for i, node in enumerate(nodes):
        for output in node.output:
            if output:
                producer[output] = i
    indegree = [0] * len(nodes)
    children = [[] for _ in nodes]
    for i, node in enumerate(nodes):
        deps = {producer[x] for x in node.input if x in producer and producer[x] != i}
        indegree[i] = len(deps)
        for dep in deps:
            children[dep].append(i)
    ready = [i for i, degree in enumerate(indegree) if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for child in children[i]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)
    if len(order) != len(nodes):
        raise RuntimeError(f"cycle in transformed graph ({len(order)}/{len(nodes)} nodes sorted)")
    del graph.node[:]
    graph.node.extend(nodes[i] for i in order)


def _add_input_once(model, value_info) -> None:
    if any(i.name == value_info.name for i in model.graph.input):
        raise RuntimeError(f"Exp 13C graph input {value_info.name!r} already exists; transform is not idempotent")
    model.graph.input.append(value_info)


def _add_initializer_once(model, tensor) -> None:
    if any(t.name == tensor.name for t in model.graph.initializer):
        raise RuntimeError(f"Exp 13C initializer {tensor.name!r} already exists")
    model.graph.initializer.append(tensor)


def _tag(model, key: str, value: dict) -> None:
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = json.dumps(value, sort_keys=True)


def _reduce_input_node(op: str, data: str, out: str, *, axes: Sequence[int], keepdims: int,
                       opset: int, name: str, init_names: set, add_init, init_prefix: str):
    """Build ReduceMean/ReduceMax/ReduceSum for opset 17 (axes attr/input) and 18+."""
    from onnx import helper

    if op == "ReduceSum":
        axes_name = f"{init_prefix}/axes_{name.split('/')[-1]}"
        if axes_name not in init_names:
            add_init(axes_name, np.asarray(list(axes), dtype=np.int64))
            init_names.add(axes_name)
        return helper.make_node(op, [data, axes_name], [out], keepdims=int(keepdims), name=name)
    if opset >= 18:
        axes_name = f"{init_prefix}/axes_{name.split('/')[-1]}"
        if axes_name not in init_names:
            add_init(axes_name, np.asarray(list(axes), dtype=np.int64))
            init_names.add(axes_name)
        return helper.make_node(op, [data, axes_name], [out], keepdims=int(keepdims), name=name)
    return helper.make_node(op, [data], [out], axes=[int(a) for a in axes], keepdims=int(keepdims), name=name)


def apply_pc_softmax_graph(model, *, layers: Optional[Sequence[int] | str] = None,
                           mean_field: bool = False, check: bool = True):
    """Insert exact post-softmax PC-Softmax output transforms into ``model`` in memory.

    Returns the same ``model``.  No ORT session is created and no file is written.
    ``layers=None`` selects :data:`LATE_LAYERS` (L18..23); ``layers="all"`` selects all
    ``L0..23``.  ``mean_field=True`` adds ``(r/(1+r)) * mean_active(values)``.
    """
    from onnx import TensorProto, helper, numpy_helper

    selected = _normalize_layers(layers)
    opset = _opset_version(model)
    view = _GraphView(model, opset)
    audit = {k: _audit_layer(view, k) for k in selected}
    blocked = [(k, audit[k]["reason"]) for k in selected if audit[k]["status"] != "SUPPORTED"]
    if blocked:
        raise PCSoftmaxGraphBlocked(
            "PC-Softmax graph transform BLOCKED: " + "; ".join(f"layer {k}: {r}" for k, r in blocked))
    if any(i.name in PC_GRAPH_INPUTS for i in model.graph.input):
        raise RuntimeError("Exp 13C graph inputs already exist; transform is not idempotent")
    if any(n.name.startswith(NODE_PREFIX + "/") for n in model.graph.node) or \
            any(n.name.startswith(CONST_PREFIX + "/") for n in model.graph.initializer):
        raise RuntimeError("Exp 13C node/initializer namespace already present; transform is not idempotent")

    _add_input_once(model, helper.make_tensor_value_info(PC_ENABLE_INPUT, TensorProto.BOOL, []))
    _add_input_once(model, helper.make_tensor_value_info(PC_T_REF_INPUT, TensorProto.INT64, []))

    init_names = {t.name for t in model.graph.initializer}

    def add_init(name: str, arr: np.ndarray) -> None:
        t = numpy_helper.from_array(np.asarray(arr), name)
        _add_initializer_once(model, t)
        init_names.add(name)

    for name, (arr, _label) in _STATIC_INITIALIZERS.items():
        add_init(name, arr)

    added_nodes = []
    for k in selected:
        d = audit[k]
        p = f"/layers.{k}/self_attn/"
        stem = f"{NODE_PREFIX}/l{k}"
        softmax = view.named(p + "Softmax")
        mm2 = view.named(p + "MatMul_2")
        scores = softmax.input[0]
        out = mm2.output[0]
        value = mm2.input[1]
        mask_tensors = list(d.get("mask_tensors") or []) if d.get("mask_guarded") else []

        def t(tag: str) -> str:
            return f"{stem}/{tag}"

        def node(tag: str, op: str, inputs: Sequence[str], outputs: Sequence[str], **attrs):
            added_nodes.append(helper.make_node(op, list(inputs), list(outputs),
                                                name=f"{stem}/node/{tag}", **attrs))

        # ---- m = max(0, T_ref - W_act) ----
        node("shape", "Shape", [scores], [t("shape")])
        node("w_act", "Gather", [t("shape"), _C_IDX3], [t("w_act")])
        node("m_raw", "Sub", [PC_T_REF_INPUT, t("w_act")], [t("m_raw")])
        node("m", "Max", [t("m_raw"), _C_ZERO_I64], [t("m")])
        node("m_f", "Cast", [t("m")], [t("m_f")], to=TensorProto.FLOAT)
        node("m_pos", "Greater", [t("m_f"), _C_ZERO_F], [t("m_pos")])
        node("m_safe", "Where", [t("m_pos"), t("m_f"), _C_ONE], [t("m_safe")])
        # Log(m_safe) is finite for m=0 (m_safe=1); Where selects 0.0 when m=0.
        node("log_m_safe", "Log", [t("m_safe")], [t("log_m_safe")])
        node("log_m_gate", "Where", [t("m_pos"), t("log_m_safe"), _C_ZERO_F], [t("log_m")])

        # ---- trim count: floor(0.15 * W_act), keep W_act - n_trim smallest logits ----
        node("w_act_f", "Cast", [t("w_act")], [t("w_act_f")], to=TensorProto.FLOAT)
        node("trim_count_f", "Mul", [t("w_act_f"), _C_TRIM], [t("trim_count_f")])
        node("trim_count_floor", "Floor", [t("trim_count_f")], [t("trim_count_floor")])
        node("n_trim", "Cast", [t("trim_count_floor")], [t("n_trim")], to=TensorProto.INT64)
        node("k_keep", "Sub", [t("w_act"), t("n_trim")], [t("k_keep")])
        node("k_keep_1d", "Unsqueeze", [t("k_keep"), _C_AXES0], [t("k_keep_1d")])
        node("topk", "TopK", [scores, t("k_keep_1d")], [t("topk_vals"), t("topk_idx")],
             axis=3, largest=0, sorted=0)

        # ---- mu_bg / sigma_bg on trimmed logits ----
        if opset < 18:
            node("mu", "ReduceMean", [t("topk_vals")], [t("mu")], axes=[-1], keepdims=1)
        else:
            added_nodes.append(_reduce_input_node(
                "ReduceMean", t("topk_vals"), t("mu"), axes=[-1], keepdims=1, opset=opset,
                name=f"{stem}/node/mu", init_names=init_names, add_init=add_init, init_prefix=CONST_PREFIX))
        node("centered", "Sub", [t("topk_vals"), t("mu")], [t("centered")])
        node("sq", "Mul", [t("centered"), t("centered")], [t("sq")])
        if opset < 18:
            node("var", "ReduceMean", [t("sq")], [t("var")], axes=[-1], keepdims=1)
        else:
            added_nodes.append(_reduce_input_node(
                "ReduceMean", t("sq"), t("var"), axes=[-1], keepdims=1, opset=opset,
                name=f"{stem}/node/var", init_names=init_names, add_init=add_init, init_prefix=CONST_PREFIX))
        node("std", "Sqrt", [t("var")], [t("std")])
        node("sigma_raw", "Mul", [t("std"), _C_SIGMA_SCALE], [t("sigma_raw")])
        node("sigma", "Min", [t("sigma_raw"), _C_SIGMA_CAP], [t("sigma")])
        node("sigma_sq", "Mul", [t("sigma"), t("sigma")], [t("sigma_sq")])
        node("half_sigma_sq", "Mul", [t("sigma_sq"), _C_HALF], [t("half_sigma_sq")])
        node("b_pc_no_log", "Add", [t("mu"), t("half_sigma_sq")], [t("b_pc_no_log")])
        node("b_pc", "Add", [t("log_m"), t("b_pc_no_log")], [t("b_pc")])

        # ---- s_max, weight w = exp(b_pc - s_max), active_sum S ----
        if opset < 18:
            node("s_max", "ReduceMax", [scores], [t("s_max")], axes=[-1], keepdims=1)
        else:
            added_nodes.append(_reduce_input_node(
                "ReduceMax", scores, t("s_max"), axes=[-1], keepdims=1, opset=opset,
                name=f"{stem}/node/s_max", init_names=init_names, add_init=add_init, init_prefix=CONST_PREFIX))
        node("exp_arg", "Sub", [t("b_pc"), t("s_max")], [t("exp_arg")])
        node("weight_raw", "Exp", [t("exp_arg")], [t("weight_raw")])
        node("weight", "Where", [t("m_pos"), t("weight_raw"), _C_ZERO_F], [t("weight")])
        node("scores_centered", "Sub", [scores, t("s_max")], [t("scores_centered")])
        node("exp_scores", "Exp", [t("scores_centered")], [t("exp_scores")])
        # ReduceSum takes axes as an input since opset 13; _C_AXES_LAST = int64[-1].
        node("active_sum", "ReduceSum", [t("exp_scores"), _C_AXES_LAST], [t("active_sum")], keepdims=1)

        # ---- relative denominator mass r = w / S; scale = 1/(1+r); bias = r/(1+r) ----
        node("rel_mass", "Div", [t("weight"), t("active_sum")], [t("rel_mass")])
        node("one_plus_r", "Add", [t("rel_mass"), _C_ONE], [t("one_plus_r")])
        node("scale", "Div", [_C_ONE, t("one_plus_r")], [t("scale")])
        node("scaled_out", "Mul", [out, t("scale")], [t("scaled_out")])
        transformed = t("scaled_out")
        if mean_field:
            node("bias", "Div", [t("rel_mass"), t("one_plus_r")], [t("bias")])
            if opset < 18:
                node("v_bg_mean", "ReduceMean", [value], [t("v_bg_mean")], axes=[2], keepdims=1)
            else:
                added_nodes.append(_reduce_input_node(
                    "ReduceMean", value, t("v_bg_mean"), axes=[2], keepdims=1, opset=opset,
                    name=f"{stem}/node/v_bg_mean", init_names=init_names, add_init=add_init,
                    init_prefix=CONST_PREFIX))
            node("bg_term", "Mul", [t("v_bg_mean"), t("bias")], [t("bg_term")])
            node("transformed", "Add", [t("scaled_out"), t("bg_term")], [t("transformed")])
            transformed = t("transformed")

        # ---- exact bypass: enable AND m>0 AND (mask graph: no mask entry True) ----
        active_cond = t("active_enable_m")
        node("active_enable_m", "And", [PC_ENABLE_INPUT, t("m_pos")], [active_cond])
        if mask_tensors:
            any_names = []
            for idx, mask_tensor in enumerate(mask_tensors):
                node(f"mask_{idx}_f", "Cast", [mask_tensor], [t(f"mask_{idx}_f")], to=TensorProto.FLOAT)
                # Reduce all axes (omitted axes) to a scalar max; works for rank-4 bool mask tensors.
                node(f"mask_{idx}_max", "ReduceMax", [t(f"mask_{idx}_f")], [t(f"mask_{idx}_max")], keepdims=0)
                node(f"mask_{idx}_any", "Greater", [t(f"mask_{idx}_max"), _C_ZERO_F], [t(f"mask_{idx}_any")])
                any_names.append(t(f"mask_{idx}_any"))
            if len(any_names) == 1:
                any_mask = any_names[0]
            else:
                cur = any_names[0]
                for idx, other in enumerate(any_names[1:]):
                    out_name = t(f"mask_any_{idx}")
                    node(f"mask_any_{idx}", "Or", [cur, other], [out_name])
                    cur = out_name
                any_mask = cur
            node("mask_ok", "Not", [any_mask], [t("mask_ok")])
            node("active", "And", [active_cond, t("mask_ok")], [t("active")])
            final_cond = t("active")
        else:
            final_cond = active_cond
        node("pc_out", "Where", [final_cond, transformed, out], [t("pc_out")])

        # Rewire every consumer of MatMul_2's output to the gated output.
        hits = 0
        for n in model.graph.node:
            for i, x in enumerate(n.input):
                if x == out:
                    n.input[i] = t("pc_out")
                    hits += 1
        if hits != 1:
            raise RuntimeError(f"layer {k}: expected exactly one consumer edge for {out!r}, rewired {hits}")

    model.graph.node.extend(added_nodes)
    _tag(model, "frost.exp13c.pc_softmax", {
        "transform_version": TRANSFORM_VERSION,
        "layers": list(selected),
        "mean_field": bool(mean_field),
        "opset": opset,
        "graph_inputs": list(PC_GRAPH_INPUTS),
        "cache_shape_changed": False,
        "formula": "out' = out/(1+r) + [mean_field] (r/(1+r))*mean_active(values); r = exp(b_pc-s_max)/S",
    })
    _topo_sort(model)
    if check:
        import onnx

        onnx.checker.check_model(model)
    return model


# Backward-friendly alias.
apply_pc_softmax = apply_pc_softmax_graph


# ---------------------------------------------------------------------------
# Runtime feed plumbing (pure; no ORT import)
# ---------------------------------------------------------------------------
@dataclass
class PCScalarFeedConfig:
    """Mutable scalar feed state shared by a transformed session proxy and encoder."""

    enabled: bool = True
    missing_future: int = REFERENCE_FUTURE - ACTIVE_FUTURE

    def __post_init__(self) -> None:
        self.configure(enabled=self.enabled, missing_future=self.missing_future)

    def configure(self, *, enabled: bool, missing_future: int) -> None:
        mf = int(missing_future)
        if mf < 0:
            raise ValueError(f"missing_future must be >= 0, got {mf}")
        self.enabled = bool(enabled)
        self.missing_future = mf

    def feeds(self, raw_feeds: Mapping[str, Any]) -> dict:
        if "attn_mask" not in raw_feeds:
            raise RuntimeError("PC scalar feeds require attn_mask in the encoder feed dictionary to derive T_total")
        mask = np.asarray(raw_feeds["attn_mask"])
        if mask.ndim != 4 or mask.shape[3] < 1:
            raise RuntimeError(f"attn_mask must be [B,1,T_new,T_total] with T_total>=1, got {mask.shape}")
        t_total = int(mask.shape[3])
        return pc_graph_feeds(enabled=self.enabled, T_ref=t_total + int(self.missing_future))


def merge_pc_feeds(feeds: Mapping[str, Any], config: Optional[PCScalarFeedConfig]) -> dict:
    """Return a copy of ``feeds`` with the PC scalar inputs merged in."""
    out = dict(feeds)
    if config is not None:
        out.update(config.feeds(feeds))
    return out


class PCFeedSession:
    """Session proxy: hides PC scalar inputs from stock shape guards and feeds them per run."""

    def __init__(self, session, feed_config: PCScalarFeedConfig):
        self._session = session
        self.feed_config = feed_config

    def get_inputs(self):
        return [i for i in self._session.get_inputs() if i.name not in PC_GRAPH_INPUTS]

    def run(self, output_names, feeds):
        return self._session.run(output_names, merge_pc_feeds(feeds, self.feed_config))

    def __getattr__(self, name):
        return getattr(self._session, name)


# ---------------------------------------------------------------------------
# Parameter-free adapter accounting helpers (pure; testable without ORT)
# ---------------------------------------------------------------------------
def aggregate_q8a6_counts(baseline_by_key: Mapping[str, Mapping[str, bool]],
                          variant_by_key: Mapping[str, Mapping[str, bool]],
                          *, arms: Sequence[str] = ("q8a6_zero", "q8a6_halo")) -> dict:
    """Pool Q8/A6 collapse rescue counts over 12 canary utterances.

    An utterance is a baseline collapse if *either* Q8/A6 arm (zero-pad or mean-halo)
    collapses; it is rescued iff both variant arms complete without collapse.
    """
    arms = tuple(arms)
    base_keys = set(baseline_by_key)
    var_keys = set(variant_by_key)
    if base_keys != var_keys:
        raise ValueError(f"baseline/variant key sets differ: {sorted(base_keys ^ var_keys)[:5]}")
    rows = len(base_keys)
    base_collapsed = {k: any(bool(baseline_by_key[k].get(a, False)) for a in arms) for k in base_keys}
    var_collapsed = {k: any(bool(variant_by_key[k].get(a, False)) for a in arms) for k in base_keys}
    rescued = sum(1 for k in base_keys if base_collapsed[k] and not var_collapsed[k])
    new_collapses = sum(1 for k in base_keys if (not base_collapsed[k]) and var_collapsed[k])
    return {
        "rows": int(rows),
        "baseline_collapses": int(sum(1 for k in base_keys if base_collapsed[k])),
        "rescued": int(rescued),
        "variant_collapses": int(sum(1 for k in base_keys if var_collapsed[k])),
        "variant_new_collapses": int(new_collapses),
        "baseline_arm_collapses": {a: int(sum(1 for k in base_keys if baseline_by_key[k].get(a, False)))
                                   for a in arms},
        "variant_arm_collapses": {a: int(sum(1 for k in base_keys if variant_by_key[k].get(a, False)))
                                  for a in arms},
    }


def u24_regression(baseline: Mapping[str, Any], variant: Mapping[str, Any]) -> bool:
    """U24 regression: token sequence differs or variant WER edits exceed baseline."""
    if list(baseline.get("ids") or []) != list(variant.get("ids") or []):
        return True
    return int(variant.get("edits", 0)) > int(baseline.get("edits", 0))


# ---------------------------------------------------------------------------
# ORT adapter (all ORT/model work is lazy and happens only inside the executor call)
# ---------------------------------------------------------------------------
_PCMTKV_CLASS = None


def _get_pc_mtkv_encoder_class():
    """Build/cache the MTKVEncoder subclass that injects PC scalar feeds (lazy mtkv import)."""
    global _PCMTKV_CLASS
    if _PCMTKV_CLASS is not None:
        return _PCMTKV_CLASS
    from experiments import mtkv_proto as mtkv

    class PCMTKVEncoder(mtkv.MTKVEncoder):
        """MTKVEncoder that adds PC scalar feeds on both IOBinding and plain session.run paths."""

        def __init__(self, session, *args, **kwargs):
            self._pc_feed_config = getattr(session, "feed_config", None)
            super().__init__(session, *args, **kwargs)
            if self._pc_feed_config is not None and self.use_iobinding:
                try:
                    import onnxruntime as ort

                    real = getattr(session, "_session", session)
                    if isinstance(real, ort.InferenceSession):
                        # Proxy hides the extra graph inputs from the stock shape guard, so parent
                        # __init__ could not isinstance-check; enable its IOBinding fast path here.
                        self._io_enabled = True
                        self._io_slots.clear()
                except Exception:  # noqa: BLE001 - keep plain run fallback
                    self._io_enabled = False

        def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
            return super()._io_run(merge_pc_feeds(feeds, self._pc_feed_config), E, T_total)

    _PCMTKV_CLASS = PCMTKVEncoder
    return PCMTKVEncoder


class PCSoftmaxExecutor:
    """Heavy lock-guarded executor compatible with exp13_pc_softmax_probe.run_ort_driver."""

    def __init__(self, *, model_dir: Optional[str | Path] = None, cache_dir: Optional[str | Path] = None,
                 threads: int = 2, layers: Optional[Sequence[int] | str] = None,
                 libri90_limit: Optional[int] = None, canary_keys: Optional[Sequence[str]] = None,
                 include_u24_guard: bool = True, verbose: bool = False):
        self.model_dir = None if model_dir is None else str(model_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (TMP / "wave16" / "exp13c_onnx_cache")
        self.threads = int(threads)
        if self.threads < 1:
            raise ValueError("threads must be >= 1")
        self.layers = _normalize_layers(layers)
        self.libri90_limit = None if libri90_limit is None else int(libri90_limit)
        if self.libri90_limit is not None and self.libri90_limit < 1:
            raise ValueError("libri90_limit must be >= 1 or None")
        self.canary_keys = None if canary_keys is None else tuple(str(k) for k in canary_keys)
        self.include_u24_guard = bool(include_u24_guard)
        self.verbose = bool(verbose)
        self._baseline: dict[str, Any] = {"u24": {}}

    # -- dataset / decoder helpers ------------------------------------------
    def _load_items(self, e1a, mtkv, dataset: str):
        if dataset == "canaries":
            keys = self.canary_keys if self.canary_keys is not None else list(mtkv.CANARY_12)
            items = e1a.load_dataset_items(ROOT, TMP, "canaries", keys=keys, limit=None)
        elif dataset == "libri90":
            items = e1a.load_dataset_items(ROOT, TMP, "libri90", keys=None, limit=self.libri90_limit)
        else:
            raise ValueError(f"unknown adapter dataset {dataset!r}")
        if not items:
            raise RuntimeError(f"adapter loaded no clips for dataset {dataset!r}")
        for item in items:
            if item.get("is_normalized"):
                raise ValueError(f"{dataset}:{item.get('key')} is pre-normalized; exp13c adapter requires raw log-mel")
        return items

    @staticmethod
    def _raw_item(item):
        raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
        if raw.ndim != 2 or raw.shape[0] != 128:
            raise ValueError(f"raw_mel must be [128,n], got {raw.shape}")
        key = str(item["key"])
        ref = str(item.get("ref") or "")
        dur_s = float(item.get("dur_s") or raw.shape[1] / 100.0)
        return key, ref, dur_s, raw

    def _graph_opts(self, se) -> tuple:
        return tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)

    def _encoder_path(self, se) -> Path:
        return se.resolve_model_paths(self.model_dir).encoder

    def _attach_linpos(self, se, sess, linpos_params, *, graph_opts, lookahead_q: int):
        cache = None
        if linpos_params is not None:
            buf, params = linpos_params
            pretranspose = "linpos_pt" in graph_opts
            pm = se._build_linpos_prefix_model(buf, params, pretranspose=pretranspose)
            del buf, params
            gc.collect()
            prefix_bytes = pm.SerializeToString()
            del pm
            gc.collect()
            try:
                cache = se.LinPosCache(prefix_bytes, threads=self.threads, pin_base=int(lookahead_q) + 24,
                                       pin_mod=int(lookahead_q), pretranspose=pretranspose)
            finally:
                del prefix_bytes
                gc.collect()
        sess._frost_core_q = int(lookahead_q)
        sess._frost_graph_opts = tuple(graph_opts)
        sess._frost_linpos_cache = cache
        return sess

    def _build_stock_session(self, se, *, lookahead_q: int):
        graph_opts = self._graph_opts(se)
        return se.build_encoder_session(
            self._encoder_path(se), lookahead_q=int(lookahead_q), threads=self.threads,
            cache_dir=self.cache_dir / f"base_la{int(lookahead_q)}", verbose=self.verbose,
            check=True, graph_opts=graph_opts)

    def _build_transformed_session(self, se, *, lookahead_q: int, mean_field: bool):
        import onnx

        graph_opts = self._graph_opts(se)
        encoder_path = self._encoder_path(se)
        src_stat = Path(encoder_path).stat()
        tag_material = "|".join([
            TRANSFORM_VERSION, f"la{int(lookahead_q)}", "+".join(graph_opts),
            "layers=" + ",".join(str(k) for k in self.layers),
            f"mean_field={int(bool(mean_field))}",
            f"src={src_stat.st_size}:{src_stat.st_mtime_ns}",
        ])
        tag = hashlib.sha1(tag_material.encode("utf-8")).hexdigest()[:12]
        out_dir = self.cache_dir / "transformed"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"exp13c_pc_{'mf' if mean_field else 'v0'}_la{int(lookahead_q)}_{tag}.onnx"

        base_dir = self.cache_dir / "base_patched"
        base_model, extras = se._build_patched_encoder_bundle(
            encoder_path, lookahead_q=int(lookahead_q), cache_dir=base_dir, verbose=self.verbose,
            check=False, graph_opts=graph_opts, direct_path=True)
        linpos_params = extras.get("linpos_params")
        extras["linpos_params"] = None

        if not out_path.exists() or out_path.stat().st_size <= 10_000_000:
            t0 = time.perf_counter()
            if isinstance(base_model, Path):
                model = onnx.load(str(base_model), load_external_data=False)
            else:
                model = onnx.ModelProto.FromString(base_model)
            apply_pc_softmax_graph(model, layers=self.layers, mean_field=bool(mean_field), check=False)
            data = model.SerializeToString()
            del model
            gc.collect()
            tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}")
            tmp.write_bytes(data)
            del data
            gc.collect()
            os.replace(tmp, out_path)
            if self.verbose:
                print(f"[exp13c] transformed encoder cached -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, "
                      f"{time.perf_counter() - t0:.1f}s)", flush=True)
        else:
            if self.verbose:
                print(f"[exp13c] using cached transformed encoder {out_path}", flush=True)
        del base_model
        gc.collect()

        real = se.create_ort_session(str(out_path), threads=self.threads, arena=True)
        self._attach_linpos(se, real, linpos_params, graph_opts=graph_opts, lookahead_q=int(lookahead_q))
        linpos_params = None
        return PCFeedSession(real, PCScalarFeedConfig())

    # -- target evaluators ---------------------------------------------------
    def _eval_u24(self, se, mtkv, e1a, decoder, wn, items, session, *, enabled: bool, missing_future: int) -> dict:
        cfg = getattr(session, "feed_config", None)
        if cfg is not None:
            cfg.configure(enabled=enabled, missing_future=missing_future)
        results = {}
        for item in items:
            key, ref, _dur_s, raw = self._raw_item(item)
            base = mtkv.run_u24_baseline(session, decoder, raw, core_q=16, lookahead=24, keep_frames=False)
            wc = e1a.wer_counts(ref, base["committed_text"], wn)
            results[key] = {
                "ids": [int(x) for x in base["committed_ids"]],
                "edits": int(wc["edits"]), "words": int(wc["words"]),
                "text": str(base["committed_text"]),
            }
        return results

    def _eval_q8a6(self, se, e2e, decoder, wn, items, session, *, enabled: bool, missing_future: int) -> dict:
        cfg = getattr(session, "feed_config", None)
        if cfg is not None:
            cfg.configure(enabled=enabled, missing_future=missing_future)
        enc = se.StatefulParakeetEncoder(
            session, core_q=8, lookahead=6, left_cache=128, cache_window=128, mask_mode="chunk_full",
            hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
        arms = ("q8a6_zero", "q8a6_halo")
        results = {}
        try:
            for item in items:
                key, ref, dur_s, raw = self._raw_item(item)
                per_arm = {}
                for arm in arms:
                    spec = e2e.ARMS[arm]
                    row = e2e.run_direct(enc, decoder, raw, spec, key=key, ref=ref, dur_s=dur_s, wn=wn)
                    per_arm[arm] = bool(row["collapsed"])
                results[key] = per_arm
        finally:
            del enc
            gc.collect()
        return results

    def _eval_mtkv_h6(self, se, e2e, mtkv, e1a, decoder, wn, items, session, *,
                      enabled: bool, missing_future: int) -> dict:
        cfg = getattr(session, "feed_config", None)
        if cfg is not None:
            cfg.configure(enabled=enabled, missing_future=missing_future)
        EncCls = _get_pc_mtkv_encoder_class()
        enc = EncCls(
            session, core_q=16, lookahead=24, left_cache=128, cache_window=128, mask_mode="chunk_full",
            hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
        engine = mtkv.MTKVEngine(
            enc, decoder, q_tick=4, q_commit=16, a_commit=24, a_min=6, preview_mode="auto",
            keep_commit_frames=False, horizons=(6,))
        edits = words = rows = 0
        try:
            for item in items:
                key, ref, dur_s, raw = self._raw_item(item)
                base = engine.run_utterance(raw, key=key, ref=ref, dur_s=dur_s)
                base["config_a_min"] = int(engine.a_min)
                probe6 = e2e.tile_mtkv_probe(base, 6)
                wc = e1a.wer_counts(ref, probe6["text"], wn)
                edits += int(wc["edits"])
                words += int(wc["words"])
                rows += 1
        finally:
            del engine, enc
            gc.collect()
        return {"edits": int(edits), "words": int(words), "rows": int(rows)}

    # -- public executor contract -------------------------------------------
    def __call__(self, *, target: str, variant: str, hook) -> dict:
        from experiments import exp13_pc_softmax_probe as pc

        if target not in pc.TARGETS:
            raise ValueError(f"unknown target {target!r}; expected one of {pc.TARGETS}")
        if variant not in pc.VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {pc.VARIANTS}")
        hook_variant = getattr(hook, "variant", None)
        if hook_variant != variant:
            raise ValueError(f"hook.variant={hook_variant!r} does not match variant={variant!r}")
        active = getattr(hook, "active_future", None)
        reference = getattr(hook, "reference_future", None)
        if active is None or reference is None:
            raise ValueError("hook must expose active_future and reference_future")
        missing_future = max(0, int(reference) - int(active))

        # All heavy imports happen here, inside the caller's HeavyLock.
        from experiments import exp1a_lookahead as e1a
        from experiments import exp2e_negative_control as e2e
        from experiments import mtkv_proto as mtkv
        from frost.stream import stateful_encoder as se

        decoder = se.TDTDecoder(self.model_dir, threads=self.threads)
        wn = e1a.get_whisper_normalizer()
        try:
            if target == "q8a6":
                return self._run_q8a6_target(se, e2e, mtkv, e1a, decoder, wn, variant=variant,
                                             missing_future=missing_future)
            return self._run_mtkv_h6_target(se, e2e, mtkv, e1a, decoder, wn, variant=variant,
                                            missing_future=missing_future)
        finally:
            del decoder
            gc.collect()

    def _run_q8a6_target(self, se, e2e, mtkv, e1a, decoder, wn, *, variant: str, missing_future: int) -> dict:
        items = self._load_items(e1a, mtkv, "canaries")
        canary_keys = {str(it["key"]) for it in items}

        if "q8a6" not in self._baseline:
            session8 = self._build_stock_session(se, lookahead_q=8)
            try:
                self._baseline["q8a6"] = self._eval_q8a6(
                    se, e2e, decoder, wn, items, session8, enabled=False, missing_future=0)
            finally:
                del session8
                gc.collect()
        if self.include_u24_guard and "canaries" not in self._baseline["u24"]:
            session16 = self._build_stock_session(se, lookahead_q=16)
            try:
                self._baseline["u24"]["canaries"] = self._eval_u24(
                    se, mtkv, e1a, decoder, wn, items, session16, enabled=False, missing_future=0)
            finally:
                del session16
                gc.collect()

        mean_field = variant == "mean_field"
        session8v = self._build_transformed_session(se, lookahead_q=8, mean_field=mean_field)
        try:
            variant_q8a6 = self._eval_q8a6(
                se, e2e, decoder, wn, items, session8v, enabled=True, missing_future=missing_future)
        finally:
            del session8v
            gc.collect()
        agg = aggregate_q8a6_counts(self._baseline["q8a6"], variant_q8a6)

        u24_reg = 0
        if self.include_u24_guard:
            session16v = self._build_transformed_session(se, lookahead_q=16, mean_field=mean_field)
            try:
                variant_u24 = self._eval_u24(
                    se, mtkv, e1a, decoder, wn, items, session16v, enabled=False, missing_future=0)
            finally:
                del session16v
                gc.collect()
            base_u24 = self._baseline["u24"]["canaries"]
            u24_reg = sum(1 for k in canary_keys
                          if u24_regression(base_u24[k], variant_u24.get(k, {})))

        return {
            "q8a6_rows": agg["rows"],
            "q8a6_baseline_collapses": agg["baseline_collapses"],
            "q8a6_rescued": agg["rescued"],
            "u24_regressions": int(u24_reg),
            "u24_guard_rows": (len(canary_keys) if self.include_u24_guard else 0),
            "q8a6_variant_collapses": agg["variant_collapses"],
            "q8a6_variant_new_collapses": agg["variant_new_collapses"],
            "q8a6_zero_baseline_collapses": agg["baseline_arm_collapses"].get("q8a6_zero", 0),
            "q8a6_halo_baseline_collapses": agg["baseline_arm_collapses"].get("q8a6_halo", 0),
            "q8a6_zero_variant_collapses": agg["variant_arm_collapses"].get("q8a6_zero", 0),
            "q8a6_halo_variant_collapses": agg["variant_arm_collapses"].get("q8a6_halo", 0),
            "u24_guard_enabled": int(self.include_u24_guard),
        }

    def _run_mtkv_h6_target(self, se, e2e, mtkv, e1a, decoder, wn, *, variant: str, missing_future: int) -> dict:
        items = self._load_items(e1a, mtkv, "libri90")
        keys = {str(it["key"]) for it in items}

        if "mtkv_h6" not in self._baseline or (self.include_u24_guard and "libri90" not in self._baseline["u24"]):
            session16 = self._build_stock_session(se, lookahead_q=16)
            try:
                if "mtkv_h6" not in self._baseline:
                    self._baseline["mtkv_h6"] = self._eval_mtkv_h6(
                        se, e2e, mtkv, e1a, decoder, wn, items, session16, enabled=False, missing_future=0)
                if self.include_u24_guard and "libri90" not in self._baseline["u24"]:
                    self._baseline["u24"]["libri90"] = self._eval_u24(
                        se, mtkv, e1a, decoder, wn, items, session16, enabled=False, missing_future=0)
            finally:
                del session16
                gc.collect()

        mean_field = variant == "mean_field"
        session16v = self._build_transformed_session(se, lookahead_q=16, mean_field=mean_field)
        try:
            variant_h6 = self._eval_mtkv_h6(
                se, e2e, mtkv, e1a, decoder, wn, items, session16v, enabled=True,
                missing_future=missing_future)
            u24_reg = 0
            if self.include_u24_guard:
                variant_u24 = self._eval_u24(
                    se, mtkv, e1a, decoder, wn, items, session16v, enabled=False, missing_future=0)
                base_u24 = self._baseline["u24"]["libri90"]
                u24_reg = sum(1 for k in keys
                              if u24_regression(base_u24[k], variant_u24.get(k, {})))
        finally:
            del session16v
            gc.collect()
        base_h6 = self._baseline["mtkv_h6"]
        return {
            "h6_baseline_edits": int(base_h6["edits"]),
            "h6_baseline_words": int(base_h6["words"]),
            "h6_variant_edits": int(variant_h6["edits"]),
            "h6_variant_words": int(variant_h6["words"]),
            "u24_regressions": int(u24_reg),
            "u24_guard_rows": (len(keys) if self.include_u24_guard else 0),
            "h6_rows": int(variant_h6["rows"]),
            "h6_baseline_rows": int(base_h6["rows"]),
            "u24_guard_enabled": int(self.include_u24_guard),
        }


def create_executor(*, model_dir: Optional[str | Path] = None, cache_dir: Optional[str | Path] = None,
                    threads: int = 2, layers: Optional[Sequence[int] | str] = None,
                    libri90_limit: Optional[int] = None, canary_keys: Optional[Sequence[str]] = None,
                    include_u24_guard: bool = True, verbose: bool = False) -> Callable:
    """Factory for ``--ort-adapter experiments.exp13c_pc_softmax_graph:create_executor``.

    No ORT import, model load, lock, or file I/O occurs in the factory; the returned
    executor performs all heavy work inside the probe's ``HeavyLock``.
    """
    return PCSoftmaxExecutor(
        model_dir=model_dir, cache_dir=cache_dir, threads=threads, layers=layers,
        libri90_limit=libri90_limit, canary_keys=canary_keys,
        include_u24_guard=include_u24_guard, verbose=verbose)


__all__ = [
    "NL", "N_HEADS", "HEAD_DIM", "ENC_DIM", "LATE_LAYERS", "ALL_LAYERS",
    "TRIM_FRACTION", "SIGMA_SCALE", "SIGMA_CAP", "REFERENCE_FUTURE", "ACTIVE_FUTURE",
    "PC_ENABLE_INPUT", "PC_T_REF_INPUT", "PC_GRAPH_INPUTS", "NODE_PREFIX", "TRANSFORM_VERSION",
    "PCSoftmaxGraphBlocked", "pc_graph_feeds", "pc_post_softmax_attention",
    "audit_pc_softmax_graph", "apply_pc_softmax_graph", "apply_pc_softmax",
    "PCScalarFeedConfig", "PCFeedSession", "merge_pc_feeds",
    "aggregate_q8a6_counts", "u24_regression", "PCSoftmaxExecutor", "create_executor",
]
