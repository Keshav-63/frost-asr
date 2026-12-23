#!/usr/bin/env python3
"""Exp 1.2 (M2-S2): minimum-phase / causal DWConv weight surgery.

The ``build-models`` command is deliberately pure ONNX + NumPy work.  It does
not import or initialize ONNX Runtime and never takes ``heavy_eval.lock``.
The ``eval`` command is the separately-gated, resumable Libri90+canaries
protocol for a later runner.

Why the saved models are combined ``dw_exact`` graphs
----------------------------------------------------
The source ConvInteger initializers are dequantized in float64 with their
*stored* scalar/per-channel scales and zero points.  The transformed kernels
are written to the float ``gopt/dw/<layer>/w_adj`` initializers consumed by
``stateful_encoder.py``'s ``dw_exact`` Conv.  Dividing by the stored weight
scale here preserves that graph's existing activation-scale * weight-scale
multiplication and avoids a second lossy int8 quantization of the DSP result.
The activation DQL, biases, decoder, and joiner are unchanged.

For an ONNX causal Conv, weight index j reads offset j-8.  A conventional
minimum-phase FIR h_mp[0..8] (current to past) is therefore REVERSED before it
is stored.  Arms a/b retain their original offsets -4..0 in the last five
slots.  Transformed layers use eight left-history frames and no right pad;
arm_d intentionally leaves unselected layers on the stock centered -4..+4
geometry.  The custom runner below supports those mixed 8/4-frame states.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import logging
import math
import mmap
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE16 = TMP / "wave16"
DEFAULT_SOURCE = ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx"
DEFAULT_MODELS = WAVE16 / "models"
DEFAULT_ERF = ROOT / "results" / "wave16_erf_alpha.json"
DEFAULT_OUT = ROOT / "results" / "wave16_exp12_minphase.json"
DEFAULT_CKPT = WAVE16 / "exp12_minphase_ckpt"
ARMS = ("arm_a", "arm_b", "arm_c", "arm_d")
LOOKAHEADS = (0, 2, 4, 6)
ATTENTION_MODES = ("causal", "offline")
ARM_D_THRESHOLD = 0.25
N_LAYERS = 24
N_CHANNELS = 1024
KERNEL_SIZE = 9
CAUSAL_STATE = 8
STOCK_STATE = 4
GRAPH_OPTS = ("dw_exact", "pre_nomask")  # mask-capable; no linpos dependency in the saved variants
DW_NODE_RE = re.compile(r"^/layers\.(\d+)/conv/depthwise_conv/Conv_quant$")
LOG = logging.getLogger(__name__)

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402

HeavyLock = e1a.HeavyLock


# ---------------------------------------------------------------------------
# Pure DSP / quantization
# ---------------------------------------------------------------------------
def to_min_phase_fir(h: np.ndarray, n_fft: int = 512) -> np.ndarray:
    """Length-K centered/mixed-phase FIR -> length-K causal minimum-phase FIR.

    This is the plan's real-cepstrum lifter, including its magnitude floor,
    finite-K truncation, L2 normalization, and dtype-preserving return.  Sign
    polarity is deliberately NOT flipped: a center-tap/first-tap sign mismatch
    is logged so the later accuracy arms can diagnose GLU/residual polarity.
    """
    h = np.asarray(h)
    if h.ndim != 1 or not np.issubdtype(h.dtype, np.floating):
        raise TypeError("h must be a one-dimensional real floating array")
    if h.size < 1 or h.size % 2 != 1:
        raise ValueError(f"h must have odd nonzero length, got {h.shape}")
    n_fft = int(n_fft)
    if n_fft < 2 * len(h) or n_fft % 2:
        raise ValueError(f"n_fft must be even and >= 2*K ({2 * len(h)}), got {n_fft}")
    if not np.all(np.isfinite(h)):
        raise ValueError("h contains NaN/Inf")
    K = len(h)
    if np.allclose(h, 0.0, atol=1e-12):
        return np.zeros_like(h)
    H = np.fft.rfft(h, n=n_fft)
    mag = np.maximum(np.abs(H), 1e-8)
    log_mag = np.log(mag)
    # Real cepstrum via full FFT inverse.
    full_log_mag = np.concatenate([log_mag, log_mag[-2:0:-1]])
    cep = np.fft.ifft(full_log_mag).real
    # Causal minimum-phase lifter.
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1:n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    H_mp = np.exp(np.fft.fft(cep * win))
    h_mp = np.fft.ifft(H_mp).real[:K]
    # Preserve original L2 energy & sign of peak tap (helps match SiLU/GLU polarity!).
    src_norm = np.linalg.norm(h)
    dst_norm = np.linalg.norm(h_mp)
    if dst_norm > 1e-12:
        h_mp *= (src_norm / dst_norm)
    if np.sign(h[K // 2]) != np.sign(h_mp[0]) and abs(h[K // 2]) > 1e-8:
        # Keep the plan's polarity A/B visible without changing the DSP result.
        LOG.info(
            "min-phase sign-polarity flip: source_center=% .9g destination_first=% .9g; sign left unchanged",
            float(h[K // 2]), float(h_mp[0]),
        )
    return h_mp.astype(h.dtype)


def naive_truncate(h: np.ndarray) -> np.ndarray:
    """Arm_a: return h[-(K-1)/2..0], i.e. source indices 0..K//2."""
    h = np.asarray(h)
    if h.ndim < 1 or h.shape[-1] < 1 or h.shape[-1] % 2 != 1:
        raise ValueError(f"expected an odd final kernel dimension, got {h.shape}")
    return np.array(h[..., : h.shape[-1] // 2 + 1], copy=True)


def energy_preserving_fold(h: np.ndarray) -> np.ndarray:
    """Arm_b fold: h_fold[4-k] = h[4-k] + h[4+k], k=1..4.

    The plan's fold preserves the kernel sum (DC gain), not its L2 norm in
    general; no additional normalization is applied.
    """
    h = np.asarray(h)
    if h.ndim < 1 or h.shape[-1] < 1 or h.shape[-1] % 2 != 1:
        raise ValueError(f"expected an odd final kernel dimension, got {h.shape}")
    center = h.shape[-1] // 2
    out = np.array(h[..., : center + 1], copy=True)
    for k in range(1, center + 1):
        out[..., center - k] = h[..., center - k] + h[..., center + k]
    return out


def _channel_kernels(weights: np.ndarray) -> tuple[np.ndarray, bool]:
    w = np.asarray(weights)
    squeezed = bool(w.ndim == 3 and w.shape[1] == 1)
    if squeezed:
        w = w[:, 0, :]
    if w.ndim != 2 or w.shape[1] != KERNEL_SIZE:
        raise ValueError(f"expected [C,9] or [C,1,9], got {w.shape}")
    if not np.issubdtype(w.dtype, np.floating) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite real floating arrays")
    return w, squeezed


def causal_onnx_weights(weights: np.ndarray, arm: str, *, n_fft: int = 512) -> np.ndarray:
    """Transform [C,1,9] or [C,9] into ONNX causal offsets [-8..0].

    arm_c reverses current-to-past h_mp for ONNX cross-correlation.  Arms a/b
    right-align their five taps, preserving their original -4..0 alignment.
    """
    w, squeezed = _channel_kernels(weights)
    work = w.astype(np.float64, copy=False)
    if arm == "arm_a":
        out = np.zeros_like(work)
        out[:, -5:] = naive_truncate(work)
    elif arm == "arm_b":
        out = np.zeros_like(work)
        out[:, -5:] = energy_preserving_fold(work)
    elif arm == "arm_c":
        mp = np.stack([to_min_phase_fir(row, n_fft=n_fft) for row in work], axis=0)
        out = mp[..., ::-1]
    else:
        raise ValueError(f"causal_onnx_weights accepts arm_a/arm_b/arm_c, got {arm!r}")
    out = out.astype(w.dtype, copy=False)
    return out[:, None, :] if squeezed else out


def _broadcast_quant_param(value, reference: np.ndarray, *, channel_axis: int = 0,
                           name: str = "parameter") -> np.ndarray:
    arr = np.asarray(value)
    if arr.size == 1:
        return arr.reshape(())
    if arr.ndim == 1:
        axis = channel_axis if channel_axis >= 0 else reference.ndim + channel_axis
        if not 0 <= axis < reference.ndim or arr.shape[0] != reference.shape[axis]:
            raise ValueError(f"{name} length/shape does not match channel_axis={channel_axis}")
        shape = [1] * reference.ndim
        shape[axis] = arr.shape[0]
        return arr.reshape(shape)
    try:
        np.broadcast_shapes(arr.shape, reference.shape)
    except ValueError as exc:
        raise ValueError(f"{name} shape {arr.shape} cannot broadcast to {reference.shape}") from exc
    return arr


def dequantize(quantized: np.ndarray, scale, zero_point=0, *, channel_axis: int = 0) -> np.ndarray:
    """Exact affine dequantization in float64 for scalar/axis-0 parameters."""
    q = np.asarray(quantized)
    if q.dtype not in (np.dtype(np.uint8), np.dtype(np.int8)):
        raise TypeError(f"expected uint8/int8 weights, got {q.dtype}")
    s = _broadcast_quant_param(scale, q, channel_axis=channel_axis, name="scale").astype(np.float64)
    zp = _broadcast_quant_param(zero_point, q, channel_axis=channel_axis, name="zero_point")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("quantization scales must be finite and strictly positive")
    return (q.astype(np.float64) - zp.astype(np.float64)) * s


def requantize(weights: np.ndarray, scale, zero_point=0, *, dtype=np.uint8,
               channel_axis: int = 0) -> np.ndarray:
    """Round-to-nearest-even affine quantization with stored scale/zero point."""
    w = np.asarray(weights, dtype=np.float64)
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.uint8), np.dtype(np.int8)):
        raise TypeError(f"expected uint8/int8 output dtype, got {dt}")
    s = _broadcast_quant_param(scale, w, channel_axis=channel_axis, name="scale").astype(np.float64)
    zp = _broadcast_quant_param(zero_point, w, channel_axis=channel_axis, name="zero_point")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("quantization scales must be finite and strictly positive")
    info = np.iinfo(dt)
    q = np.rint(w / s + zp.astype(np.float64))
    return np.clip(q, info.min, info.max).astype(dt)


def future_l2_share(weights: np.ndarray) -> Optional[float]:
    """Step-0.4 ratio future indices 5..8 energy / all nine-tap energy."""
    w, _ = _channel_kernels(weights)
    w64 = w.astype(np.float64, copy=False)
    total = float(np.sum(w64 * w64))
    if total <= 0.0:
        return None
    return float(np.sum(w64[:, 5:] * w64[:, 5:]) / total)


def resolve_arm_d_layers(kernels: Sequence[np.ndarray], erf_path: str | Path = DEFAULT_ERF,
                         *, threshold: float = ARM_D_THRESHOLD) -> tuple[list[int], dict]:
    """Use Step-0.4's selected list when present, else compute the same ratio."""
    path = Path(erf_path)
    shares = [future_l2_share(w) for w in kernels]
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
        selected = [int(x) for x in doc["exp_1_2_arm_d"]["selected_layers"]]
        return selected, {
            "source": str(path.resolve()), "source_used": True,
            "rule": "Step 0.4 exp_1_2_arm_d.selected_layers (strict future_L2/total_L2 < 0.25)",
            "threshold": float(doc["exp_1_2_arm_d"].get("threshold", threshold)),
            "computed_future_l2_shares": shares,
        }
    selected = [i for i, share in enumerate(shares) if share is not None and share < threshold]
    return selected, {
        "source": str(path.resolve()), "source_used": False,
        "rule": "computed from exact int8 dequantization: strict future_L2/total_L2 < threshold",
        "threshold": float(threshold), "computed_future_l2_shares": shares,
    }


# ---------------------------------------------------------------------------
# Static ONNX extraction + weight/padding surgery (no ORT)
# ---------------------------------------------------------------------------
def _single_consumer(consumers: dict, tensor_name: str, op_type: str):
    hits = [n for n in consumers.get(tensor_name, []) if n.op_type == op_type]
    if len(hits) != 1:
        raise ValueError(f"expected one {op_type} consumer of {tensor_name}")
    return hits[0]


def extract_dwconv_specs(model) -> list[dict]:
    """Read all 24 source quantized tensors and their exact scale/zp chain."""
    from onnx import numpy_helper

    g = model.graph
    inits = {t.name: t for t in g.initializer}
    producers = {o: n for n in g.node for o in n.output if o}
    consumers: dict[str, list] = {}
    for node in g.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)
    specs = []
    for node in g.node:
        match = DW_NODE_RE.match(node.name)
        if node.op_type != "ConvInteger" or match is None:
            continue
        layer = int(match.group(1))
        q = np.array(numpy_helper.to_array(inits[node.input[1]]), copy=True)
        if q.shape != (N_CHANNELS, 1, KERNEL_SIZE):
            raise ValueError(f"unexpected {node.name} weight shape {q.shape}")
        zp_name = node.input[3] if len(node.input) > 3 and node.input[3] else None
        zp = (np.array(numpy_helper.to_array(inits[zp_name]), copy=True) if zp_name
              else np.array(0, dtype=q.dtype))
        dql = producers.get(node.input[0])
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            raise ValueError(f"missing activation DQL for {node.name}")
        cast = _single_consumer(consumers, node.output[0], "Cast")
        out_mul = _single_consumer(consumers, cast.output[0], "Mul")
        combined_names = [x for x in out_mul.input if x != cast.output[0]]
        combined = producers.get(combined_names[0])
        if combined is None or combined.op_type != "Mul" or dql.output[1] not in combined.input:
            raise ValueError(f"cannot recover weight scale for {node.name}")
        scale_names = [x for x in combined.input if x != dql.output[1]]
        if len(scale_names) != 1:
            raise ValueError(f"ambiguous weight scale for {node.name}")
        scale_name = scale_names[0]
        scale = np.array(numpy_helper.to_array(inits[scale_name]), copy=True)
        specs.append({
            "layer": layer, "node_name": node.name, "weight_name": node.input[1],
            "zero_point_name": zp_name, "scale_name": scale_name,
            "q": q, "zero_point": zp, "scale": scale,
        })
    specs.sort(key=lambda x: x["layer"])
    if [x["layer"] for x in specs] != list(range(N_LAYERS)):
        raise ValueError(f"expected DWConv layers 0..23, got {[x['layer'] for x in specs]}")
    return specs


def read_dwconv_specs(encoder_path: str | Path) -> list[dict]:
    import onnx

    model = onnx.load(str(encoder_path), load_external_data=False)
    try:
        return extract_dwconv_specs(model)
    finally:
        del model
        gc.collect()


def _set_last_dim(value_info, width: int) -> None:
    dims = value_info.type.tensor_type.shape.dim
    if len(dims) != 3:
        raise ValueError(f"expected rank-3 conv state, got {value_info.name}")
    dims[-1].dim_value = int(width)
    dims[-1].ClearField("dim_param")


def apply_arm_to_combined_model(model, specs: Sequence[dict], arm: str, *,
                                arm_d_layers: Sequence[int] = (), n_fft: int = 512,
                                core_q: int = 16) -> dict:
    """Patch a ``se._build_patched_model_ex(..., GRAPH_OPTS)`` ModelProto."""
    import onnx
    from onnx import numpy_helper

    if arm not in ARMS:
        raise ValueError(arm)
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    nodes = {n.name: n for n in g.node}
    graph_inputs = {x.name: x for x in g.input}
    graph_outputs = {x.name: x for x in g.output}
    selected = set(int(x) for x in arm_d_layers)
    reports = []
    for spec in specs:
        layer = int(spec["layer"])
        transformed = arm in ("arm_a", "arm_b", "arm_c") or (arm == "arm_d" and layer in selected)
        if not transformed:
            reports.append({"layer": layer, "transformed": False, "state_width": STOCK_STATE})
            continue
        source_w = dequantize(spec["q"], spec["scale"], spec["zero_point"])
        dsp_arm = "arm_c" if arm == "arm_d" else arm
        causal_w = causal_onnx_weights(source_w, dsp_arm, n_fft=n_fft)
        scale = _broadcast_quant_param(spec["scale"], source_w, name="scale").astype(np.float64)
        # dw_exact computes Conv(x_adj, w_adj) * (x_scale * w_scale).
        w_adj = (causal_w / scale).astype(np.float32)
        if not np.all(np.isfinite(w_adj)):
            raise FloatingPointError(f"non-finite transformed weight at layer {layer}")
        weight_name = f"gopt/dw/{layer}/w_adj"
        if weight_name not in inits:
            raise KeyError(f"missing dw_exact initializer {weight_name}")
        inits[weight_name].CopyFrom(numpy_helper.from_array(w_adj, weight_name))

        pad = nodes[f"/layers.{layer}/conv/depthwise_conv/Pad"]
        pads_name = f"exp12/layer{layer}/causal_pads"
        g.initializer.append(numpy_helper.from_array(np.zeros(6, dtype=np.int64), pads_name))
        pad.input[1] = pads_name  # eight history values come from conv_state; no right pad
        state_end_name = f"exp12/layer{layer}/state_end"
        g.initializer.append(numpy_helper.from_array(
            np.array([int(core_q) + CAUSAL_STATE], dtype=np.int64), state_end_name))
        state_slice = nodes[f"convsub/state_slice_{layer}"]
        state_slice.input[2] = state_end_name
        _set_last_dim(graph_inputs[f"conv_state_{layer}"], CAUSAL_STATE)
        _set_last_dim(graph_outputs[f"conv_state_next_{layer}"], CAUSAL_STATE)

        src_center = source_w[:, 0, KERNEL_SIZE // 2]
        dst_first = causal_w[:, 0, -1]  # h_mp[0] after ONNX reversal
        flips = int(np.count_nonzero((np.sign(src_center) != np.sign(dst_first)) & (np.abs(src_center) > 1e-8)))
        src_energy = float(np.sum(source_w * source_w))
        dst_energy = float(np.sum(causal_w * causal_w))
        energy_error = abs(dst_energy - src_energy) / src_energy if src_energy > 0 else 0.0
        max_mag_scaled_error = 0.0
        for before, after in zip(source_w[:, 0, :], causal_w[:, 0, :]):
            if not np.any(before) and not np.any(after):
                continue
            m0 = np.abs(np.fft.rfft(before, n=n_fft))
            m1 = np.abs(np.fft.rfft(after, n=n_fft))
            max_mag_scaled_error = max(max_mag_scaled_error,
                                       float(np.max(np.abs(m1 - m0)) / max(float(np.max(m0)), 1e-12)))
        reports.append({
            "layer": layer, "transformed": True, "dsp_arm": dsp_arm, "state_width": CAUSAL_STATE,
            "future_l2_share": future_l2_share(source_w), "sign_polarity_flips": flips,
            "source_l2_energy": src_energy, "destination_l2_energy": dst_energy,
            "relative_l2_energy_error": energy_error,
            "max_magnitude_error_over_source_peak": max_mag_scaled_error,
        })
    return {
        "arm": arm, "graph_opts": list(GRAPH_OPTS), "core_q": int(core_q),
        "causal_layers": [r["layer"] for r in reports if r["transformed"]],
        "stock_centered_layers": [r["layer"] for r in reports if not r["transformed"]],
        "sign_polarity_flips": int(sum(r.get("sign_polarity_flips", 0) for r in reports)),
        "max_relative_l2_energy_error": max((r.get("relative_l2_energy_error", 0.0) for r in reports), default=0.0),
        "max_magnitude_error_over_source_peak": max((r.get("max_magnitude_error_over_source_peak", 0.0) for r in reports), default=0.0),
        "layers": reports,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def variant_path(models_dir: str | Path, arm: str) -> Path:
    if arm not in ARMS:
        raise ValueError(arm)
    return Path(models_dir) / f"encoder_{arm}_q16_dw_exact.onnx"


def _read_varint(buf, pos: int, end: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while pos < end and shift < 70:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("invalid/truncated protobuf varint")


def _length_delimited_fields(buf, start: int, end: int):
    """Yield (field_number, payload_start, payload_end) for wire-type-2 fields."""
    pos = int(start)
    while pos < end:
        key, pos = _read_varint(buf, pos, end)
        field, wire = key >> 3, key & 7
        if wire == 0:
            _value, pos = _read_varint(buf, pos, end)
        elif wire == 1:
            pos += 8
        elif wire == 2:
            size, pos = _read_varint(buf, pos, end)
            payload_start, payload_end = pos, pos + size
            if payload_end > end:
                raise ValueError("truncated protobuf length-delimited field")
            yield field, payload_start, payload_end
            pos = payload_end
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
    if pos != end:
        raise ValueError("protobuf field overruns parent")


def source_initializer_raw_spans(source: str | Path) -> dict[str, tuple[int, int]]:
    """Locate TensorProto.raw_data byte spans without parsing/copying 650 MB.

    ONNX ModelProto.graph is field 7, GraphProto.initializer field 5,
    TensorProto.name field 8, and TensorProto.raw_data field 9.  The offsets
    allow variants to reference immutable source weights as ordinary ONNX
    external data; every referenced byte is verified before externalization.
    """
    spans: dict[str, tuple[int, int]] = {}
    with Path(source).open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        graphs = [x for x in _length_delimited_fields(buf, 0, len(buf)) if x[0] == 7]
        if len(graphs) != 1:
            raise ValueError("source ONNX does not have exactly one ModelProto.graph")
        _field, gs, ge = graphs[0]
        for field, ts, te in _length_delimited_fields(buf, gs, ge):
            if field != 5:
                continue
            name = None
            raw_span = None
            for tensor_field, ps, pe in _length_delimited_fields(buf, ts, te):
                if tensor_field == 8:
                    name = bytes(buf[ps:pe]).decode("utf-8")
                elif tensor_field == 9:
                    raw_span = (int(ps), int(pe - ps))
            if name is not None and raw_span is not None:
                spans[name] = raw_span
    if not spans:
        raise ValueError(f"no inline initializer raw_data found in {source}")
    return spans


def externalize_shared_initializers(model, source: str | Path, models_dir: str | Path,
                                    *, min_bytes: int = 1024 * 1024) -> dict:
    """Reference unchanged source tensors instead of duplicating them per arm.

    New/modified dw_exact tensors are absent from the source span map and stay
    inline.  Only graph initializers >= min_bytes are candidates; a full byte
    comparison is mandatory before a tensor becomes external.
    """
    from onnx import TensorProto

    source = Path(source).resolve()
    models_dir = Path(models_dir).resolve()
    # ONNX checker/ORT reject parent escapes and multiply-linked files.  Keep
    # ONE regular shared source copy in the variant directory; all four small
    # graphs reference its byte spans.  Never copy over a hard link in place.
    source_link = models_dir / "encoder_source_external.int8.onnx"
    if source_link.exists() and os.path.samefile(source, source_link):
        source_link.unlink()  # removes only this directory's link, never source bytes
    if source_link.exists():
        if source_link.stat().st_size != source.stat().st_size or source_link.stat().st_nlink != 1:
            raise ValueError(f"unexpected existing shared source file {source_link}")
    else:
        source_tmp = source_link.with_name(source_link.name + f".tmp{os.getpid()}")
        shutil.copyfile(source, source_tmp)
        os.replace(source_tmp, source_link)
    spans = source_initializer_raw_spans(source)
    location = source_link.name
    count = nbytes = 0
    with source.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for tensor in model.graph.initializer:
            if not tensor.HasField("raw_data") or len(tensor.raw_data) < min_bytes:
                continue
            span = spans.get(tensor.name)
            if span is None:
                continue
            offset, length = span
            if length != len(tensor.raw_data) or bytes(buf[offset:offset + length]) != tensor.raw_data:
                raise ValueError(f"source byte verification failed for {tensor.name}")
            del tensor.external_data[:]
            tensor.data_location = TensorProto.EXTERNAL
            for key, value in (("location", location), ("offset", offset), ("length", length)):
                entry = tensor.external_data.add()
                entry.key, entry.value = key, str(value)
            tensor.ClearField("raw_data")
            count += 1
            nbytes += length
    return {"shared_source_location": location, "shared_source_copy": True,
            "externalized_initializer_count": count,
            "externalized_source_bytes": nbytes, "source_bytes_verified": True,
            "modified_dwconv_weights_inline": True}


def build_models(*, source: str | Path = DEFAULT_SOURCE, models_dir: str | Path = DEFAULT_MODELS,
                 erf_path: str | Path = DEFAULT_ERF, arms: Sequence[str] = ARMS,
                 n_fft: int = 512, overwrite: bool = False) -> dict:
    """Build encoder arm variants sequentially to bound RAM/disk high-water marks."""
    import onnx

    source = Path(source).resolve()
    models_dir = Path(models_dir).resolve()
    if source.parent == models_dir or models_dir == (ROOT / "models-native" / "parakeet06b-v2").resolve():
        raise ValueError("refusing to write into models-native")
    arms = list(arms)
    if not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        raise ValueError(f"invalid arm list {arms}")
    outputs = [variant_path(models_dir, a) for a in arms]
    if not overwrite:
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise FileExistsError(f"variant exists (use --overwrite only for exp12 outputs): {existing}")
    models_dir.mkdir(parents=True, exist_ok=True)
    # Large unchanged tensors are external links; reserve 64 MiB/variant for
    # graph structure, Constant attributes, and inline modified tensors.
    projected = sum(64 * 1024**2 for p in outputs if overwrite or not p.exists())
    free = shutil.disk_usage(models_dir).free
    if free - projected < 2 * 1024**3:
        raise RuntimeError(f"disk preflight failed: free={free / 1024**3:.2f} GiB, projected writes={projected / 1024**3:.2f} GiB")

    specs = read_dwconv_specs(source)
    kernels = [dequantize(s["q"], s["scale"], s["zero_point"]) for s in specs]
    arm_d_layers, selection = resolve_arm_d_layers(kernels, erf_path)
    source_sha = sha256_file(source)
    manifest = {
        "schema_version": 1, "experiment_id": "exp12_minphase_dwconv",
        "measurement_label": "MEASURED_STATIC_WEIGHT_SURGERY",
        "source": {"path": str(source), "sha256": source_sha, "size_bytes": source.stat().st_size},
        "weight_path": "dw_exact float Conv: float64 dequant -> per-channel DSP -> float32 w_adj=(kernel/weight_scale)",
        "requantized_int8": False,
        "onnx_storage": "combined stateful Q=16 graph, 77 inputs / 74 outputs, no linpos cache, mask-capable; large unchanged initializers reference source ONNX external-data byte spans, modified DWConv tensors inline",
        "causal_convention": "ONNX indices 0..8 = offsets -8..0; h_mp reversed before storage; arms a/b right-aligned -4..0",
        "arm_d_selection": {**selection, "selected_layers": arm_d_layers},
        "n_fft": int(n_fft), "variants": {},
    }
    for arm, output in zip(arms, outputs):
        print(f"[exp12] building {arm} -> {output}", flush=True)
        model, _extras = se._build_patched_model_ex(
            source, lookahead_q=16, verbose=False, check=False, graph_opts=GRAPH_OPTS)
        report = apply_arm_to_combined_model(model, specs, arm, arm_d_layers=arm_d_layers,
                                             n_fft=n_fft, core_q=16)
        external = externalize_shared_initializers(model, source, models_dir)
        temporary = output.with_name(output.name + f".tmp{os.getpid()}")
        onnx.save_model(model, str(temporary), save_as_external_data=False)
        del model, _extras
        gc.collect()
        # Path-based checking resolves the local source hard link and avoids
        # serializing another full inline model copy in RAM.
        onnx.checker.check_model(str(temporary))
        os.replace(temporary, output)
        report.update({"path": str(output), "size_bytes": output.stat().st_size,
                       "sha256": sha256_file(output), "external_data": external})
        manifest["variants"][arm] = report
        print(f"[exp12] {arm}: causal={report['causal_layers']} flips={report['sign_polarity_flips']} "
              f"size={output.stat().st_size / 1e6:.1f} MB", flush=True)
        free_now = shutil.disk_usage(models_dir).free
        if free_now < 2 * 1024**3:
            raise RuntimeError(f"disk floor violated after {arm}: {free_now / 1024**3:.2f} GiB")
    manifest_path = models_dir / "exp12_models_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[exp12] wrote {manifest_path}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Later ORT driver: true q-L <= key <= q+A attention + mixed conv states
# ---------------------------------------------------------------------------
def causal_lookahead_mask(T_new: int, past_len: int, left_cache: Optional[int], lookahead: int) -> np.ndarray:
    """Bool [1,1,T_new,T_total], True=masked; allowed q-L <= k <= q+A."""
    T_new, past_len, lookahead = int(T_new), int(past_len), int(lookahead)
    if T_new < 1 or past_len < 0 or lookahead < 0:
        raise ValueError("invalid attention geometry")
    total = past_len + T_new
    k = np.arange(total, dtype=np.int64)[None, :]
    q = past_len + np.arange(T_new, dtype=np.int64)[:, None]
    allow = k <= (q + lookahead)
    if left_cache is not None and int(left_cache) >= 0:
        allow &= k >= (q - int(left_cache))
    return (~allow)[None, None, :, :].astype(np.bool_)


def exp12_single_shot_encode(session, mel_norm: np.ndarray) -> np.ndarray:
    """single_shot_encode equivalent with per-layer 8/4 conv-state widths."""
    in_names = [i.name for i in session.get_inputs()]
    out_names = [o.name for o in session.get_outputs()]
    if len(in_names) != 77 or len(out_names) != 74 or "linear_pos_0" in in_names:
        raise ValueError("expected an exp12 77-input/74-output combined graph without linpos")
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    if mel.ndim != 2 or mel.shape[0] != se.N_MELS:
        raise ValueError(f"mel_norm must be [128,T], got {mel.shape}")
    T_mel = int(mel.shape[1])
    T_new = (T_mel + se.SUBSAMPLE - 1) // se.SUBSAMPLE
    feeds = {
        "audio_signal": np.ascontiguousarray(mel[None]), "length": np.array([T_mel], dtype=np.int64),
        "sub_start": np.array([0], dtype=np.int64),
        "attn_mask": np.zeros((1, 1, T_new, T_new), dtype=np.bool_),
        "cache_len": np.array(0, dtype=np.int64),
    }
    widths = {i.name: int(i.shape[-1]) for i in session.get_inputs() if i.name.startswith("conv_state_")}
    for k in range(N_LAYERS):
        feeds[f"conv_state_{k}"] = np.zeros((1, se.ENC_DIM, widths[f"conv_state_{k}"]), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    d = dict(zip(out_names, session.run(None, feeds)))
    out = d["outputs"]
    if out.shape != (1, se.ENC_DIM, T_new) or int(d["encoded_lengths"][0]) != T_new:
        raise RuntimeError(f"offline output geometry {out.shape} / {d['encoded_lengths']} vs T={T_new}")
    return np.ascontiguousarray(out[0].T)


class Exp12StatefulEncoder(se.StatefulParakeetEncoder):
    """Plain-run stateful encoder supporting mixed 8/4 causal conv states.

    IOBinding is intentionally disabled: the stock preallocator hard-codes
    four-tap conv outputs.  dw_exact remains active in the ONNX graph.
    """

    def __init__(self, session, **kwargs):
        infos = {i.name: i for i in session.get_inputs()}
        self.conv_state_widths = tuple(int(infos[f"conv_state_{k}"].shape[-1]) for k in range(N_LAYERS))
        if any(w not in (4, 8) for w in self.conv_state_widths):
            raise ValueError(f"unexpected exp12 conv states {self.conv_state_widths}")
        kwargs["use_iobinding"] = False
        kwargs["mask_mode"] = "exp12_causal_lookahead"
        kwargs["hide_lookahead_keys"] = False
        kwargs["conv_halo"] = "none"
        super().__init__(session, **kwargs)

    def reset(self) -> None:
        super().reset()
        self._conv_state = {
            f"conv_state_{k}": np.zeros((1, se.ENC_DIM, self.conv_state_widths[k]), dtype=np.float32)
            for k in range(N_LAYERS)
        }

    def _run_chunk(self, T_expected: Optional[int]):
        from frost.frontend.sherpa_mel import N_FFT

        lookahead = int(self._lookahead_for_chunk())
        emitted_before = int(self.cache_len)
        pos_core = se.SUBSAMPLE * emitted_before
        if emitted_before == 0:
            start_mel, sub_start = 0, 0
        else:
            start_mel, sub_start = pos_core - se.SUBSAMPLE, 1
        end_mel = min(self.n_mel, pos_core + se.SUBSAMPLE * (self.core_q + lookahead))
        a, b = start_mel - self._mel_start, end_mel - self._mel_start
        if a < 0 or b > self._mel.shape[1] or b <= a:
            raise RuntimeError("invalid exp12 mel window")
        window = np.ascontiguousarray(self._mel[:, a:b])
        E = int(math.ceil(window.shape[1] / float(se.SUBSAMPLE))) - sub_start
        core = min(self.core_q, E) if T_expected is None else min(self.core_q, E, T_expected - emitted_before)
        if E <= 0 or core <= 0:
            raise RuntimeError(f"invalid exp12 chunk E={E} core={core}")
        past_len = int(self.past_len)
        T_total = past_len + E
        mask = causal_lookahead_mask(E, past_len, self.left_cache, lookahead)
        audio = np.ascontiguousarray(window[None].astype(np.float32))
        length_arr = np.array([window.shape[1]], dtype=np.int64)
        feeds = {
            "audio_signal": audio, "length": length_arr,
            "sub_start": np.array([sub_start], dtype=np.int64), "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),
        }
        feeds.update(self._conv_state)
        feeds.update(self._past_key)
        feeds.update(self._past_value)
        t0 = time.perf_counter()
        d = dict(zip(self.out_names, self.session.run(None, feeds)))
        enc_s = time.perf_counter() - t0
        out = d["outputs"]
        if out.shape != (1, se.ENC_DIM, E) or int(d["encoded_lengths"][0]) != E:
            raise RuntimeError(f"exp12 output geometry {out.shape} / {d['encoded_lengths']} vs E={E}")
        frames = np.ascontiguousarray(out[0, :, :core].T)
        emitted_after = emitted_before + core
        keep = past_len + core
        if self.cache_window is not None:
            keep = min(keep, self.cache_window)
        lo, hi = past_len + core - keep, past_len + core
        for k in range(N_LAYERS):
            csn = d[f"conv_state_next_{k}"]
            width = self.conv_state_widths[k]
            if csn.shape == (1, se.ENC_DIM, width):
                self._conv_state[f"conv_state_{k}"] = np.array(csn, dtype=np.float32, copy=True, order="C")
            else:
                if csn.ndim != 3 or csn.shape[:2] != (1, se.ENC_DIM) or not (0 <= csn.shape[2] < width):
                    raise RuntimeError(f"bad conv_state_next_{k} shape {csn.shape}")
                if T_expected is None or emitted_after != T_expected:
                    raise RuntimeError(f"short conv state outside final tail: {csn.shape}")
            pk, pv = d[f"present_key_{k}"], d[f"present_value_{k}"]
            self._past_key[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
            self._past_value[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
        audio_ready_s = ((end_mel - 1) * se.MEL_HOP + N_FFT // 2) / float(se.SAMPLE_RATE)
        rec = se.ChunkResult(
            chunk=self.n_chunks, frames=frames, core=core, T_new=E, sub_start=sub_start,
            cache_len_before=past_len, cache_len_after=keep, pos_core=pos_core, T_total=T_total,
            window_start_mel=start_mel, window_end_mel=end_mel, window_mel=int(window.shape[1]),
            audio_ready_s=audio_ready_s, masked_frac=float(mask.mean()), enc_s=enc_s,
            emitted_before=emitted_before, emitted_after=emitted_after, conv_halo_scale=0.0)
        self.n_chunks += 1
        self.cache_len = emitted_after
        self.past_len = keep
        new_start = se.SUBSAMPLE * emitted_after - se.SUBSAMPLE
        drop = new_start - self._mel_start
        if drop > 0:
            self._mel = np.ascontiguousarray(self._mel[:, drop:])
            self._mel_start = new_start
        if self._mel.shape[1] >= se.SUBSAMPLE:
            self._cache8 = np.ascontiguousarray(self._mel[:, :se.SUBSAMPLE].copy())
        else:
            self._cache8 = np.zeros((se.N_MELS, se.SUBSAMPLE), dtype=np.float32)
            if self._mel.shape[1]:
                self._cache8[:, se.SUBSAMPLE - self._mel.shape[1]:] = self._mel
        return rec


def open_variant_session(path: str | Path, *, threads: int = 2):
    session = se.create_ort_session(str(path), threads=int(threads))
    session._frost_core_q = 16
    session._frost_graph_opts = GRAPH_OPTS
    session._frost_linpos_cache = None
    return session


def run_offline_pass(session, decoder, raw_mel: np.ndarray, *, key: str, ref: str,
                     dur_s: float, arm: str, lookahead: int, dataset: str, wn=None) -> dict:
    norm = e2e.normalized_running_mel(raw_mel, 16, lookahead)
    t0 = time.perf_counter()
    frames = exp12_single_shot_encode(session, norm)
    t1 = time.perf_counter()
    text, n_joins, trace = se.batch_tdt(decoder, frames, return_trace=True)
    t2 = time.perf_counter()
    empty = not bool((text or "").strip())
    loop = e2e._loop_4gram(text)
    reasons = (["empty"] if empty else []) + (["loop_4gram"] if loop else [])
    wer = e1a.wer_counts(ref, text, wn)
    return {
        "row_id": exp12_row_id(dataset, key, arm, lookahead, "offline"),
        "dataset": dataset, "key": key, "arm": arm, "A": int(lookahead), "attention": "offline",
        "ref": ref, "dur_s": float(dur_s), "evaluation_text": text, "committed_text": text,
        "committed_ids": [int(x["token"]) for x in trace], "wer": wer, "committed_wer": wer,
        "collapsed": bool(reasons), "collapse_reasons": reasons, "empty": empty, "loop_4gram": loop,
        "collapse_flagged": False, "enc_s": t1 - t0, "dec_s": t2 - t1, "wall_s": t2 - t0,
        "n_joins": int(n_joins), "chunks": [], "chunk_ms_list": [],
        "normalizer": f"running_aligned_Q16_A{int(lookahead)}", "rescue": "off", "final_pass": "off",
    }


def exp12_row_id(dataset: str, key: str, arm: str, lookahead: int, attention: str) -> str:
    return f"{dataset}:{key}:{arm}:A{int(lookahead)}:{attention}"


class Exp12Checkpoint(e1a.Checkpoint):
    def load_rows(self) -> dict:
        rows = {}
        if not self.rows_path.exists():
            return rows
        for line in self.rows_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except Exception:  # tolerate an interrupted final append
                continue
            if "row_id" in row:
                rows[str(row["row_id"])] = row
        return rows


def _pooled_wer(rows: Sequence[dict]) -> Optional[float]:
    edits = sum(int((r.get("wer") or {}).get("edits", 0)) for r in rows)
    words = sum(int((r.get("wer") or {}).get("words", 0)) for r in rows)
    penalty = sum(int((r.get("wer") or {}).get("penalty", 0)) for r in rows)
    return round(100.0 * (edits + penalty) / words, 5) if words else None


def _condition_rows(rows: Sequence[dict], arm: str, lookahead: int, attention: str,
                    dataset: Optional[str] = None) -> list[dict]:
    return [r for r in rows if r.get("arm") == arm and int(r.get("A", -1)) == int(lookahead)
            and r.get("attention") == attention and (dataset is None or r.get("dataset") == dataset)]


def aggregate_exp12(rows: Sequence[dict], *, arms: Sequence[str] = ARMS,
                    lookaheads: Sequence[int] = LOOKAHEADS,
                    attention_modes: Sequence[str] = ATTENTION_MODES,
                    expected_dataset_counts: Optional[dict] = None,
                    runtime: Optional[dict] = None, error: Optional[str] = None) -> dict:
    """Aggregate conditions and evaluate the exact PASS/KILL gate fields."""
    rows = list(rows)
    expected_dataset_counts = dict(expected_dataset_counts or {})
    conditions = {}
    for arm in arms:
        for a in lookaheads:
            for attention in attention_modes:
                selected = _condition_rows(rows, arm, a, attention)
                libri = [r for r in selected if r.get("dataset") == "libri90"]
                canary = [r for r in selected if r.get("dataset") == "canaries"]
                audio_s = sum(float(r.get("dur_s") or 0) for r in selected)
                wall_s = sum(float(r.get("wall_s") or 0) for r in selected)
                conditions[f"{arm}:A{a}:{attention}"] = {
                    "arm": arm, "A": int(a), "attention": attention, "n_rows": len(selected),
                    "libri90_n": len(libri), "canaries_n": len(canary),
                    "libri90_wer_percent": _pooled_wer(libri), "canaries_wer_percent": _pooled_wer(canary),
                    "all_wer_percent": _pooled_wer(selected),
                    "canary_collapse_count": sum(bool(r.get("collapsed")) for r in canary),
                    "canary_collapse_keys": [str(r.get("key")) for r in canary if r.get("collapsed")],
                    "e2e_rtf": round(wall_s / audio_s, 6) if audio_s > 0 else None,
                }
    comparisons = []
    for candidate in ("arm_c", "arm_d"):
        if candidate not in arms:
            continue
        for a in (4, 6):
            if a not in lookaheads or "causal" not in attention_modes:
                continue
            cand = _condition_rows(rows, candidate, a, "causal", "libri90")
            base_a = _condition_rows(rows, "arm_a", a, "causal", "libri90")
            base_b = _condition_rows(rows, "arm_b", a, "causal", "libri90")
            cw, aw, bw = _pooled_wer(cand), _pooled_wer(base_a), _pooled_wer(base_b)
            cut_a = aw - cw if aw is not None and cw is not None else None
            cut_b = bw - cw if bw is not None and cw is not None else None
            cand_can = _condition_rows(rows, candidate, a, "causal", "canaries")
            ref_can = {(r["dataset"], r["key"]) for r in
                       _condition_rows(rows, "arm_a", a, "causal", "canaries") if r.get("collapsed")}
            new_collapses = [str(r["key"]) for r in cand_can if r.get("collapsed")
                             and (r["dataset"], r["key"]) not in ref_can]
            enough = all(len(x) == expected_dataset_counts.get("libri90", len(x)) for x in (cand, base_a, base_b))
            enough = enough and len(cand_can) == expected_dataset_counts.get("canaries", len(cand_can))
            qualifies = bool(enough and cut_a is not None and cut_b is not None
                             and cut_a >= 3.0 and cut_b >= 1.0 and not new_collapses)
            comparisons.append({
                "candidate": candidate, "A": int(a), "candidate_wer": cw, "arm_a_wer": aw, "arm_b_wer": bw,
                "wer_cut_vs_naive_arm_a_pp": cut_a, "wer_cut_vs_arm_b_pp": cut_b,
                "new_canary_collapses_vs_arm_a": new_collapses, "complete_for_gate": enough,
                "pass_this_point": qualifies,
            })
    offline_kill = []
    for arm in ("arm_c", "arm_d"):
        if arm not in arms or "offline" not in attention_modes:
            continue
        for a in lookaheads:
            offline = _condition_rows(rows, arm, a, "offline", "libri90")
            wer = _pooled_wer(offline)
            expected = expected_dataset_counts.get("libri90", len(offline))
            if len(offline) == expected and wer is not None and wer > 15.0:
                offline_kill.append({"arm": arm, "A": int(a), "libri90_offline_wer": wer})
    expected_total = sum(expected_dataset_counts.values())
    full_protocol = (set(arms) == set(ARMS) and set(lookaheads) == set(LOOKAHEADS)
                     and set(attention_modes) == set(ATTENTION_MODES) and expected_total > 0
                     and all(c["n_rows"] == expected_total for c in conditions.values()))
    kill = bool(offline_kill)
    passed = bool(full_protocol and any(x["pass_this_point"] for x in comparisons) and not kill)
    verdict = "KILL" if kill else ("PASS" if passed else ("INCOMPLETE" if not full_protocol and not error else "FAIL"))
    if error:
        verdict = "KILL" if kill else "ERROR"
    return {
        "schema_version": 1, "experiment_id": "exp12_minphase_dwconv", "track": "M2-S2",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "measurement_label": "MEASURED" if rows else "NOT_MEASURED",
        "dataset": {"name": "libri90+canaries", "expected_dataset_counts": expected_dataset_counts,
                    "expected_n_utts_per_condition": expected_total, "scorer": "whisper_proxy"},
        "runtime": runtime or {}, "config": {"arms": list(arms), "A": list(lookaheads),
                    "attention_modes": list(attention_modes), "Q": 16, "L": 128, "W": 128,
                    "attention": "causal q-L <= key <= q+A; offline all-False mask",
                    "graph_opts": list(GRAPH_OPTS), "normalizer": "running_aligned_Q16_A"},
        "conditions": conditions, "pass_comparisons": comparisons,
        "pass_gate": {"causal_A4_or_A6_wer_cut_vs_naive_pp": 3.0, "wer_cut_vs_arm_b_pp": 1.0,
                      "new_canary_collapses": 0, "qualifying_points": [x for x in comparisons if x["pass_this_point"]]},
        "kill_gate": {"offline_libri90_wer_percent_strictly_greater_than": 15.0, "events": offline_kill},
        "full_protocol_complete": full_protocol, "gate_verdict": verdict,
        "error": error, "notes": "WER values are percent. Canary 'new' collapses are relative to arm_a at the same A/mask. No fallback/rescue/final pass.",
    }


def _load_work(args):
    datasets = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    keys = [x.strip() for x in str(args.keys).split(",") if x.strip()] or None
    work = []
    for ds in datasets:
        for item in e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(args.limit or None)):
            if item.get("is_normalized"):
                raise ValueError(f"exp12 requires raw log-mel, got {ds}:{item.get('key')}")
            work.append((ds, item))
    if not work:
        raise ValueError("no utterances selected")
    return datasets, work


def run_eval(args) -> int:
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    lookaheads = [int(x) for x in args.lookahead.split(",") if x.strip()]
    attention_modes = [x.strip() for x in args.attention.split(",") if x.strip()]
    if any(a not in ARMS for a in arms) or any(a not in LOOKAHEADS for a in lookaheads) \
            or any(m not in ATTENTION_MODES for m in attention_modes):
        raise ValueError("invalid --arms/--lookahead/--attention")
    datasets, work = _load_work(args)
    print(f"[exp12-eval] clips={len(work)} arms={arms} A={lookaheads} attention={attention_modes}", flush=True)
    if args.dry_run:
        return 0
    counts = {ds: sum(1 for d, _ in work if d == ds) for ds in datasets}
    signature = {
        "schema": 1, "experiment_id": "exp12_minphase_dwconv", "datasets": datasets,
        "keys": [f"{ds}:{it['key']}" for ds, it in work], "arms": arms, "A": lookaheads,
        "attention": attention_modes, "threads": int(args.threads), "Q": 16, "L": 128, "W": 128,
        "models": {a: str(variant_path(args.models_dir, a)) for a in arms},
    }
    ckpt = Exp12Checkpoint(Path(args.ckpt_dir), signature)
    done = ckpt.load_rows()
    expected_ids = {exp12_row_id(ds, str(it["key"]), arm, a, attention)
                    for ds, it in work for arm in arms for a in lookaheads for attention in attention_modes}
    done = {k: v for k, v in done.items() if k in expected_ids}
    runtime = {"threads": int(args.threads), "ort_version": None, "cold_start_s": None,
               "contention_flag": False}
    error = None
    try:
        if len(done) < len(expected_ids):
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                runtime["contention_flag"] = bool(lock.wait_s > 1.0)
                import onnxruntime as ort

                runtime["ort_version"] = str(ort.__version__)
                build0 = time.perf_counter()
                decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
                wn = e1a.get_whisper_normalizer()
                for arm in arms:
                    pending_arm = [rid for rid in expected_ids if f":{arm}:" in rid and rid not in done]
                    if not pending_arm:
                        continue
                    path = variant_path(args.models_dir, arm)
                    session = open_variant_session(path, threads=int(args.threads))
                    runner = Exp12StatefulEncoder(session, core_q=16, lookahead=0,
                                                  left_cache=128, cache_window=128)
                    for a in lookaheads:
                        for attention in attention_modes:
                            for ds, item in work:
                                rid = exp12_row_id(ds, str(item["key"]), arm, a, attention)
                                if rid in done:
                                    continue
                                raw = np.ascontiguousarray(item["raw_mel"], dtype=np.float32)
                                key, ref = str(item["key"]), str(item.get("ref") or "")
                                dur = float(item.get("dur_s") or raw.shape[1] / 100.0)
                                if attention == "offline":
                                    row = run_offline_pass(session, decoder, raw, key=key, ref=ref, dur_s=dur,
                                                           arm=arm, lookahead=a, dataset=ds, wn=wn)
                                else:
                                    spec = e2e.ArmSpec(f"{arm}_A{a}", "tiny", 16, a, "none")
                                    row = e2e.run_direct(runner, decoder, raw, spec, key=key, ref=ref,
                                                         dur_s=dur, wn=wn)
                                    row.update({"row_id": rid, "dataset": ds, "arm": arm, "A": int(a),
                                                "attention": "causal", "Q": 16})
                                ckpt.append(row)
                                done[rid] = row
                                print(f"[exp12-eval] {len(done)}/{len(expected_ids)} {rid} "
                                      f"WER={row['wer']['wer']} collapsed={row['collapsed']}", flush=True)
                    del runner, session
                    gc.collect()
                runtime["cold_start_s"] = round(time.perf_counter() - build0, 3)
                del decoder
                gc.collect()
    except Exception as exc:  # always materialize partial results for resume/diagnosis
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    result = aggregate_exp12(done.values(), arms=arms, lookaheads=lookaheads,
                             attention_modes=attention_modes, expected_dataset_counts=counts,
                             runtime=runtime, error=error)
    result["ckpt_dir"] = str(args.ckpt_dir)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[exp12-eval] wrote {out} verdict={result['gate_verdict']} rows={len(done)}", flush=True)
    return 1 if error else 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-models", help="pure static DSP + ONNX weight surgery; no ORT/lock")
    build.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    build.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    build.add_argument("--erf", type=Path, default=DEFAULT_ERF)
    build.add_argument("--arms", default=",".join(ARMS))
    build.add_argument("--n-fft", type=int, default=512)
    build.add_argument("--overwrite", action="store_true", help="replace only exp12 temp variant outputs")
    ev = sub.add_parser("eval", help="later ORT protocol; acquires HeavyLock")
    ev.add_argument("--datasets", default="libri90,canaries")
    ev.add_argument("--keys", default="")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--arms", default=",".join(ARMS))
    ev.add_argument("--lookahead", default=",".join(str(x) for x in LOOKAHEADS))
    ev.add_argument("--attention", default=",".join(ATTENTION_MODES))
    ev.add_argument("--threads", type=int, default=2)
    ev.add_argument("--model-dir", default=str(ROOT / "models-native" / "parakeet06b-v2"),
                    help="stock decoder/joiner/tokens directory")
    ev.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    ev.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ev.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT)
    ev.add_argument("--lock-max-wait", type=float, default=None)
    ev.add_argument("--dry-run", action="store_true", help="load dataset/work only; no ORT or lock")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "build-models":
        build_models(source=args.source, models_dir=args.models_dir, erf_path=args.erf,
                     arms=[x.strip() for x in args.arms.split(",") if x.strip()],
                     n_fft=args.n_fft, overwrite=args.overwrite)
        return 0
    if args.command == "eval":
        return run_eval(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
