#!/usr/bin/env python3
"""Exp 2C: zero-training attention-logit surgery at ``A = 6``.

This module deliberately separates three different claims:

* ``apply_tail4_logit_penalty`` and ``apply_late_softmax_temperature`` are
  explicit in-memory ONNX graph transforms for plan interventions 1 and 3.
  They change neither tensor ranks nor the KV-cache contract, and scalar
  ``Where`` bypasses make their disabled path select the original logits.
* ``future_mass_softmax`` is a NumPy *reference formula* for plan intervention
  2 (one virtual mean-value slot).  It is useful for testing probability
  bookkeeping, but is not presented as executable encoder surgery.
* ``apply_future_mass_compensation`` is BLOCKED on the actual Parakeet graph.
  Its relative-position logits and exported KV state do not define an exact
  virtual-slot implementation.  The audit raises instead of silently dropping
  the virtual key's relative-position term or appending a cache-poisoning key.

No function in this file creates an ORT session or executes a model.  ONNX is
imported lazily only by graph-transform/audit functions.  NumPy reference math
uses float64 so the unit tests check the formula rather than float32 kernels.
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

import numpy as np

A_MIN = 6
TAIL4_LAYERS = tuple(range(18, 24))
TEMPERATURE_LAYERS = (19, 20)
NL = 24
INT64_MAX = int(np.iinfo(np.int64).max)

TAIL4_LAMBDA_INPUT = "exp2c_tail4_lambda"
TAIL4_ENABLE_INPUT = "exp2c_tail4_enable"
TEMPERATURE_INPUT = "exp2c_inv_temperature"
TEMPERATURE_ENABLE_INPUT = "exp2c_temperature_enable"


# ---------------------------------------------------------------------------
# Pure NumPy attention formulae (no ONNX / ORT dependency)
# ---------------------------------------------------------------------------
def _as_logits(values) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] < 1:
        raise ValueError(f"logits must have shape [..., queries, keys], got {x.shape}")
    if np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("logits may contain -inf masks but not NaN or +inf")
    return x


def softmax_rows(logits) -> np.ndarray:
    """Stable softmax over the final (key) axis; fully masked rows stay zero."""
    x = _as_logits(logits)
    finite = np.isfinite(x)
    any_finite = finite.any(axis=-1, keepdims=True)
    xmax = np.max(np.where(finite, x, -np.inf), axis=-1, keepdims=True)
    xmax = np.where(any_finite, xmax, 0.0)
    exp = np.where(finite, np.exp(x - xmax), 0.0)
    denom = exp.sum(axis=-1, keepdims=True)
    return np.divide(exp, denom, out=np.zeros_like(exp), where=denom > 0.0)


def attention_context(probabilities, values) -> np.ndarray:
    """Contract key probabilities with values ``[..., query, key, dim]``."""
    p = np.asarray(probabilities, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != p.ndim + 1 or v.shape[:-1] != p.shape:
        raise ValueError(f"values shape {v.shape} must be probabilities shape {p.shape} plus [dim]")
    return np.einsum("...k,...kd->...d", p, v)


def mean_kv_content_logits(queries, keys) -> np.ndarray:
    """Return ``q @ mean(K) / sqrt(d)`` for the virtual content logit.

    Queries have shape ``[..., query, dim]`` and keys ``[..., key, dim]``;
    leading batch/head dimensions must broadcast.  The returned shape is
    ``[..., query]``.  Relative-position scoring is deliberately not included.
    """
    q = np.asarray(queries, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    if q.ndim < 2 or k.ndim < 2 or q.shape[-1] != k.shape[-1] or q.shape[-1] < 1:
        raise ValueError(f"queries/keys must share a nonempty final dim; got {q.shape}, {k.shape}")
    if not np.isfinite(q).all() or not np.isfinite(k).all():
        raise ValueError("queries and keys must be finite")
    try:
        mean_k = k.mean(axis=-2)
        return np.matmul(q, mean_k[..., None])[..., 0] / np.sqrt(float(q.shape[-1]))
    except ValueError as exc:
        raise ValueError(f"query/key leading dimensions do not broadcast: {q.shape}, {k.shape}") from exc


def future_mass_softmax(logits, values, virtual_logits, *, beta: float = 0.0,
                        compensation_enabled: bool = True) -> dict:
    """Reference softmax with one optional virtual mean-KV slot.

    ``logits`` are the already computed *real* pre-softmax scores with shape
    ``[..., query, key]``.  ``values`` has shape ``[..., query, key, dim]``;
    key values are normally repeated across queries, as in multi-head
    attention.  ``virtual_logits`` has shape ``[..., query]`` and is the
    content-score contribution supplied by the caller.  The virtual value is
    exactly ``mean(values, axis=key)``.  With compensation enabled::

        z_real = logits
        z_virt = virtual_logits + beta
        [p_real, p_virt] = softmax(concat(z_real, z_virt))
        context = p_real @ values + p_virt * mean(values, axis=key)

    With compensation disabled (the full-future control), this is exactly the
    ordinary real-key softmax and ``p_virt == 0``.  This function intentionally
    takes the virtual logit as an input: it does not invent a relative-position
    score that the encoder plan leaves undefined.
    """
    x = _as_logits(logits)
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != x.ndim + 1 or v.shape[:-1] != x.shape:
        raise ValueError(f"values shape {v.shape} must be logits shape {x.shape} plus [dim]")
    zv = np.asarray(virtual_logits, dtype=np.float64)
    if zv.shape != x.shape[:-1]:
        raise ValueError(f"virtual_logits shape {zv.shape} != {x.shape[:-1]}")
    if not np.isfinite(zv).all():
        raise ValueError("virtual_logits must be finite")
    beta = float(beta)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")

    if not compensation_enabled:
        p_real = softmax_rows(x)
        p_virt = np.zeros(x.shape[:-1], dtype=np.float64)
        context = attention_context(p_real, v)
        return {"probabilities": p_real, "real_probabilities": p_real,
                "virtual_probability": p_virt, "context": context}

    z = np.concatenate([x, (zv + beta)[..., None]], axis=-1)
    p = softmax_rows(z)
    p_real, p_virt = p[..., :-1], p[..., -1]
    mean_v = v.mean(axis=-2)
    context = attention_context(p_real, v) + p_virt[..., None] * mean_v
    return {"probabilities": p, "real_probabilities": p_real,
            "virtual_probability": p_virt, "context": context}


def tail4_logit_penalty(logits, lam: float) -> np.ndarray:
    """Subtract ``lam`` from the final four real-key scores on every row."""
    x = _as_logits(logits)
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("tail-4 lambda must be finite and >= 0")
    out = x.copy()
    out[..., -4:] -= lam
    return out


def late_softmax_temperature(logits, tau: float) -> np.ndarray:
    """Multiply every pre-softmax score by ``1 / tau`` (plan intervention 3)."""
    x = _as_logits(logits)
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("softmax temperature tau must be finite and > 0")
    return x / tau


# ---------------------------------------------------------------------------
# ONNX graph inspection helpers (lazy onnx import; no ORT)
# ---------------------------------------------------------------------------
def _require_a6(lookahead_a: int) -> int:
    a = int(lookahead_a)
    if a != A_MIN:
        raise ValueError(f"Exp 2C is scoped to A={A_MIN}; got A={a}")
    return a


def _layers(layers: Optional[Sequence[int]], default: Sequence[int]) -> tuple:
    out = tuple(sorted(set(int(k) for k in (default if layers is None else layers))))
    if not out or any(k < 0 or k >= NL for k in out):
        raise ValueError(f"layers must be a nonempty subset of 0..{NL - 1}; got {out}")
    return out


def _node(graph, name: str):
    hits = [n for n in graph.node if n.name == name]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one node {name!r}; found {len(hits)}")
    return hits[0]


def _producers(graph) -> dict:
    return {o: n for n in graph.node for o in n.output if o}


def _consumers(graph, tensor: str) -> list:
    return [n for n in graph.node if tensor in n.input]


def _attention_structure(model, layer: int) -> dict:
    """Validate the actual content + relative-position attention chain."""
    p = f"/layers.{layer}/self_attn/"
    names = {suffix: _node(model.graph, p + suffix) for suffix in
             ("MatMul_1", "Slice_3", "Add_2", "Div", "Softmax", "MatMul_2")}
    if names["MatMul_1"].op_type != "MatMul" or names["Add_2"].op_type != "Add":
        raise RuntimeError(f"layer {layer}: unexpected content-logit nodes")
    if names["Slice_3"].op_type != "Slice" or names["Div"].op_type != "Div":
        raise RuntimeError(f"layer {layer}: unexpected relative-position/scale nodes")
    if list(names["Add_2"].input) != [p + "MatMul_1_output_0", p + "Slice_3_output_0"]:
        raise RuntimeError(f"layer {layer}: Add_2 is not content + relative-position logits: "
                           f"{list(names['Add_2'].input)}")
    if list(names["Div"].input)[0] != names["Add_2"].output[0]:
        raise RuntimeError(f"layer {layer}: Div does not consume Add_2")
    if names["Softmax"].op_type != "Softmax" or names["MatMul_2"].op_type != "MatMul":
        raise RuntimeError(f"layer {layer}: missing Softmax/value MatMul")
    present_k = f"present_key_{layer}"
    present_v = f"present_value_{layer}"
    if list(names["MatMul_1"].input)[1] != present_k or list(names["MatMul_2"].input)[1] != present_v:
        raise RuntimeError(f"layer {layer}: attention does not consume the exported present KV tensors")
    output_names = {o.name for o in model.graph.output}
    if present_k not in output_names or present_v not in output_names:
        raise RuntimeError(f"layer {layer}: present KV tensors are not graph outputs")
    names["present_key"] = present_k
    names["present_value"] = present_v
    return names


def _topo_sort(model) -> None:
    """Stable deterministic topological sort after inserting graph nodes."""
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
        raise RuntimeError(f"Exp 2C graph input {value_info.name!r} already exists; transform is not idempotent")
    model.graph.input.append(value_info)


def _add_initializer_once(model, tensor) -> None:
    if any(t.name == tensor.name for t in model.graph.initializer):
        raise RuntimeError(f"Exp 2C initializer {tensor.name!r} already exists")
    model.graph.initializer.append(tensor)


def _finish_transform(model, *, check: bool) -> None:
    _topo_sort(model)
    if check:
        import onnx
        onnx.checker.check_model(model)


def _pre_softmax_consumer(model, div, layer: int) -> object:
    consumers = _consumers(model.graph, div.output[0])
    if len(consumers) != 1:
        raise RuntimeError(f"layer {layer}: expected one Div-output consumer, got "
                           f"{[(n.name, n.op_type) for n in consumers]}")
    consumer = consumers[0]
    p = f"/layers.{layer}/self_attn/"
    if consumer.op_type == "Where" and consumer.name == p + "Where":
        # Mask-capable reference graph: Div is the unmasked (third) Where input.
        if list(consumer.input)[2] != div.output[0]:
            raise RuntimeError(f"layer {layer}: mask Where does not consume Div as input 2")
    elif consumer.op_type == "Softmax" and consumer.name == p + "Softmax":
        pass  # nomask graph
    elif consumer.name.startswith("exp2c/") and consumer.op_type == "Where":
        pass  # another Exp 2C transform already inserted its scalar bypass
    else:
        raise RuntimeError(f"layer {layer}: unrecognized pre-softmax consumer "
                           f"{consumer.name} ({consumer.op_type})")
    return consumer


def _rewire_single_input(node, old: str, new: str, layer: int) -> None:
    hits = [i for i, x in enumerate(node.input) if x == old]
    if len(hits) != 1:
        raise RuntimeError(f"layer {layer}: expected one input edge {old!r} at {node.name}")
    node.input[hits[0]] = new


def _tag(model, key: str, value: dict) -> None:
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = json.dumps(value, sort_keys=True)


def apply_tail4_logit_penalty(model, *, lookahead_a: int = A_MIN,
                              layers: Optional[Sequence[int]] = None,
                              check: bool = True):
    """Insert plan intervention 1 into an in-memory patched encoder ModelProto.

    For each selected layer, the transform inserts::

        prefix = scores[..., 0:T_total-4]
        tail   = scores[..., T_total-4:T_total] - exp2c_tail4_lambda
        adjusted = Concat(prefix, tail, axis=3)
        scores_out = Where(exp2c_tail4_enable, adjusted, scores)

    It runs before the existing attention mask (when present), so hard masks
    retain their original semantics.  ``enable=False`` selects the original
    score tensor exactly.  The runner must disable it for spine commits and for
    tail chunks without lookahead.  Returns the same ``model`` for convenient
    chaining; no ORT session is created.
    """
    from onnx import TensorProto, helper, numpy_helper

    a = _require_a6(lookahead_a)
    selected = _layers(layers, TAIL4_LAYERS)
    _add_input_once(model, helper.make_tensor_value_info(TAIL4_LAMBDA_INPUT, TensorProto.FLOAT, []))
    _add_input_once(model, helper.make_tensor_value_info(TAIL4_ENABLE_INPUT, TensorProto.BOOL, []))
    constants = {
        "prefix_starts": [0], "prefix_ends": [-4], "tail_starts": [-4],
        "tail_ends": [INT64_MAX], "axes": [3],
    }
    for suffix, vals in constants.items():
        _add_initializer_once(model, numpy_helper.from_array(
            np.asarray(vals, dtype=np.int64), f"exp2c/tail4/{suffix}"))

    added = []
    for k in selected:
        structure = _attention_structure(model, k)
        div = structure["Div"]
        consumer = _pre_softmax_consumer(model, div, k)
        src = div.output[0]
        stem = f"exp2c/tail4/l{k}"
        prefix, tail, penalized, joined, gated = (f"{stem}/{x}" for x in
                                                   ("prefix", "tail", "penalized", "joined", "scores"))
        added.extend([
            helper.make_node("Slice", [src, "exp2c/tail4/prefix_starts", "exp2c/tail4/prefix_ends",
                                       "exp2c/tail4/axes"], [prefix], name=f"{stem}/slice_prefix"),
            helper.make_node("Slice", [src, "exp2c/tail4/tail_starts", "exp2c/tail4/tail_ends",
                                       "exp2c/tail4/axes"], [tail], name=f"{stem}/slice_tail"),
            helper.make_node("Sub", [tail, TAIL4_LAMBDA_INPUT], [penalized], name=f"{stem}/subtract_lambda"),
            helper.make_node("Concat", [prefix, penalized], [joined], name=f"{stem}/concat", axis=3),
            helper.make_node("Where", [TAIL4_ENABLE_INPUT, joined, src], [gated], name=f"{stem}/scalar_bypass"),
        ])
        _rewire_single_input(consumer, src, gated, k)
    model.graph.node.extend(added)
    _tag(model, "frost.exp2c.tail4", {"A": a, "layers": list(selected), "cache_shape_changed": False})
    _finish_transform(model, check=check)
    return model


def apply_late_softmax_temperature(model, *, lookahead_a: int = A_MIN,
                                   layers: Optional[Sequence[int]] = None,
                                   check: bool = True):
    """Insert plan intervention 3 (default L19/L20) with scalar exact bypass.

    The original pre-softmax score tensor is multiplied by graph input
    ``exp2c_inv_temperature``.  Feed ``1/tau`` and enable only on the ephemeral
    probe; ``exp2c_temperature_enable=False`` selects the original tensor.
    """
    from onnx import TensorProto, helper

    a = _require_a6(lookahead_a)
    selected = _layers(layers, TEMPERATURE_LAYERS)
    _add_input_once(model, helper.make_tensor_value_info(TEMPERATURE_INPUT, TensorProto.FLOAT, []))
    _add_input_once(model, helper.make_tensor_value_info(TEMPERATURE_ENABLE_INPUT, TensorProto.BOOL, []))
    added = []
    for k in selected:
        structure = _attention_structure(model, k)
        div = structure["Div"]
        consumer = _pre_softmax_consumer(model, div, k)
        src = div.output[0]
        stem = f"exp2c/temperature/l{k}"
        scaled, gated = f"{stem}/scaled", f"{stem}/scores"
        added.extend([
            helper.make_node("Mul", [src, TEMPERATURE_INPUT], [scaled], name=f"{stem}/multiply_inverse_tau"),
            helper.make_node("Where", [TEMPERATURE_ENABLE_INPUT, scaled, src], [gated],
                             name=f"{stem}/scalar_bypass"),
        ])
        _rewire_single_input(consumer, src, gated, k)
    model.graph.node.extend(added)
    _tag(model, "frost.exp2c.temperature", {"A": a, "layers": list(selected), "cache_shape_changed": False})
    _finish_transform(model, check=check)
    return model


def tail4_feeds(lam: float, *, enabled: bool, lookahead_a: int = A_MIN) -> dict:
    """NumPy scalar feeds for :func:`apply_tail4_logit_penalty`."""
    _require_a6(lookahead_a)
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("tail-4 lambda must be finite and >= 0")
    return {TAIL4_LAMBDA_INPUT: np.asarray(lam, dtype=np.float32),
            TAIL4_ENABLE_INPUT: np.asarray(bool(enabled), dtype=np.bool_)}


def temperature_feeds(tau: float, *, enabled: bool, lookahead_a: int = A_MIN) -> dict:
    """NumPy scalar feeds for :func:`apply_late_softmax_temperature`."""
    _require_a6(lookahead_a)
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("softmax temperature tau must be finite and > 0")
    return {TEMPERATURE_INPUT: np.asarray(1.0 / tau, dtype=np.float32),
            TEMPERATURE_ENABLE_INPUT: np.asarray(bool(enabled), dtype=np.bool_)}


# ---------------------------------------------------------------------------
# Virtual mean-KV: explicit structural BLOCKED audit
# ---------------------------------------------------------------------------
def audit_future_mass_compensation(model, *, lookahead_a: int = A_MIN) -> dict:
    """Return an auditable BLOCKED report for the plan's virtual mean-KV slot.

    The blocker is a missing mathematical/graph contract, not a claim that all
    virtual-token mechanisms are impossible.  Exact execution needs a defined
    relative-position logit for the synthetic key and a cache contract that
    keeps the virtual key out of ``present_key/value``.  Neither exists in the
    plan or the actual graph.
    """
    a = _require_a6(lookahead_a)
    evidence = []
    for k in range(NL):
        s = _attention_structure(model, k)
        evidence.append({
            "layer": k,
            "content_plus_relpos": list(s["Add_2"].input),
            "pre_softmax_scale": s["Div"].name,
            "softmax": s["Softmax"].name,
            "value_matmul": s["MatMul_2"].name,
            "cache_outputs": [s["present_key"], s["present_value"]],
        })
    reason = (
        "BLOCKED virtual mean-KV at A=6: every real logit is "
        "/layers.k/self_attn/Add_2(MatMul_1 content + Slice_3 relative-position) followed by Div -> "
        "Softmax and MatMul_2(present_value_k). Appending a synthetic key to present_key/value_k "
        "changes their declared T_total outputs and would feed a virtual frame back into the KV cache; "
        "inserting only a post-Add_2 virtual logit instead would omit the virtual key's relative-position "
        "term, whose coordinate is undefined by the plan. An exact transform therefore requires a new "
        "virtual-relative-position definition plus separate non-exported virtual KV plumbing. No such "
        "approximation is applied."
    )
    return {
        "status": "BLOCKED", "experiment_id": "exp2c_virtual_mean_kv", "A": a,
        "reason": reason, "layers_inspected": len(evidence), "evidence": evidence,
        "required_unblock_contract": [
            "define the virtual key's relative-position coordinate/logit for every query",
            "compute virtual K/V without changing present_key/value outputs or future cache inputs",
            "preserve masked real rows and define full-future/scalar-bypass behavior",
        ],
    }


def apply_future_mass_compensation(model, *, lookahead_a: int = A_MIN,
                                   beta: float = 0.0):
    """Mark virtual mean-KV surgery BLOCKED; never substitute an approximation."""
    _require_a6(lookahead_a)
    beta = float(beta)
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    report = audit_future_mass_compensation(model, lookahead_a=lookahead_a)
    raise FutureMassGraphBlocked(report["reason"])


class FutureMassGraphBlocked(RuntimeError):
    """Raised when virtual mean-KV cannot be expressed by the actual graph contract."""


__all__ = [
    "A_MIN", "TAIL4_LAYERS", "TEMPERATURE_LAYERS", "FutureMassGraphBlocked",
    "softmax_rows", "attention_context", "mean_kv_content_logits", "future_mass_softmax", "tail4_logit_penalty",
    "late_softmax_temperature", "apply_tail4_logit_penalty", "apply_late_softmax_temperature",
    "tail4_feeds", "temperature_feeds", "audit_future_mass_compensation",
    "apply_future_mass_compensation",
]
