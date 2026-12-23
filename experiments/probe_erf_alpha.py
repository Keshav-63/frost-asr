#!/usr/bin/env python3
"""Step 0.4: static DWConv future-tap energy, kurtosis, and impulse tails.

This is a pure ONNX graph/initializer and NumPy analysis.  It never imports
onnxruntime and never constructs an InferenceSession.

For ONNX's cross-correlation convention, a K=9 weight at index ``j`` reads the
input at encoder-frame offset ``j - 4``.  Thus future taps +1..+4 are weight
indices 5..8, while past/current taps -4..0 are indices 0..4.  The measured
per-layer residual future-tap gain proxy is

    alpha_l = ||dequant(W_l)[+1..+4]||_F^2
              / ||dequant(W_l)[-4..0]||_F^2.

The full encoder ERF cannot be recovered from these weights alone: attention,
pointwise channel mixing, GLU/SiLU, residual branches, and subsampling are not
linear depthwise convolutions.  The 24-layer tails below are therefore DERIVED
diagnostics for explicitly limited propagation models.  We report a primary
cascade of normalized per-layer tap-energy profiles and two secondary
same-channel amplitude cascades (raw and unit-L2 per layer, using ordinary
discrete convolution).  None is represented as the full encoder ERF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENCODER = REPO_ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "wave16_erf_alpha.json"
TAIL_RADII = (2, 4, 6, 8, 12, 16, 24)
ARM_D_THRESHOLD = 0.25
EXPECTED_LAYERS = tuple(range(24))
DW_NODE_RE = re.compile(r"^/layers\.(\d+)/conv/depthwise_conv/Conv_quant$")


def _broadcast_quant_param(
    value: np.ndarray | float | int,
    reference: np.ndarray,
    *,
    channel_axis: int,
    name: str,
) -> np.ndarray:
    """Broadcast a scalar or ONNX axis-0 per-channel parameter to ``reference``."""
    arr = np.asarray(value)
    if arr.size == 1:
        return arr.reshape(())
    if arr.ndim == 1:
        axis = channel_axis if channel_axis >= 0 else reference.ndim + channel_axis
        if not 0 <= axis < reference.ndim:
            raise ValueError(f"invalid {name} channel_axis={channel_axis} for {reference.shape}")
        if arr.shape[0] != reference.shape[axis]:
            raise ValueError(
                f"{name} length {arr.shape[0]} does not match axis {axis} of {reference.shape}"
            )
        shape = [1] * reference.ndim
        shape[axis] = arr.shape[0]
        return arr.reshape(shape)
    try:
        np.broadcast_shapes(arr.shape, reference.shape)
    except ValueError as exc:
        raise ValueError(f"{name} shape {arr.shape} cannot broadcast to {reference.shape}") from exc
    return arr


def dequantize(
    quantized: np.ndarray,
    scale: np.ndarray | float,
    zero_point: np.ndarray | float | int = 0,
    *,
    channel_axis: int = 0,
) -> np.ndarray:
    """Exactly apply ONNX affine dequantization in float64.

    Scalar parameters and already-broadcast tensors work directly.  A 1-D
    non-scalar scale/zero-point is interpreted as per-channel along
    ``channel_axis`` (axis 0 for ONNX ``[C_out, C_in/group, ...]`` weights).
    """
    q = np.asarray(quantized)
    if q.dtype not in (np.dtype(np.uint8), np.dtype(np.int8)):
        raise TypeError(f"expected uint8/int8 quantized weights, got {q.dtype}")
    s = _broadcast_quant_param(scale, q, channel_axis=channel_axis, name="scale").astype(np.float64)
    zp = _broadcast_quant_param(zero_point, q, channel_axis=channel_axis, name="zero_point")
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("quantization scales must be finite and strictly positive")
    return (q.astype(np.float64) - zp.astype(np.float64)) * s


def _channel_taps(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    if w.ndim != 2 or w.shape[1] < 1 or w.shape[1] % 2 != 1:
        raise ValueError(f"expected [channels, odd_K] or [channels, 1, odd_K], got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain NaN/Inf")
    return w


def kurtosis_across_taps(weights: np.ndarray) -> dict:
    """Population Pearson kurtosis across taps, after per-channel centering.

    Normal data have Pearson kurtosis 3 and excess kurtosis 0.  Per-channel
    values are undefined for zero-variance channels and reported as ``None`` in
    JSON.  The pooled value combines per-channel-centered second/fourth moments
    across all channels and taps, so high-energy channels have greater weight.
    """
    w = _channel_taps(weights)
    centered = w - w.mean(axis=1, keepdims=True)
    m2_channels = np.mean(centered**2, axis=1)
    m4_channels = np.mean(centered**4, axis=1)
    channel_kurtosis = np.full(w.shape[0], np.nan, dtype=np.float64)
    valid = m2_channels > 0.0
    channel_kurtosis[valid] = m4_channels[valid] / (m2_channels[valid] ** 2)
    pooled_m2 = float(np.mean(centered**2))
    pooled_m4 = float(np.mean(centered**4))
    pooled = pooled_m4 / (pooled_m2**2) if pooled_m2 > 0.0 else None
    observed = channel_kurtosis[valid]

    def number(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    return {
        "pearson_pooled": None if pooled is None else float(pooled),
        "excess_pooled": None if pooled is None else float(pooled - 3.0),
        "channel_pearson_mean": number(np.mean(observed)) if observed.size else None,
        "channel_pearson_median": number(np.median(observed)) if observed.size else None,
        "channel_pearson_min": number(np.min(observed)) if observed.size else None,
        "channel_pearson_max": number(np.max(observed)) if observed.size else None,
        "zero_variance_channels": int(np.count_nonzero(~valid)),
        "channel_pearson_values": channel_kurtosis,
    }


def layer_tap_metrics(weights: np.ndarray, *, threshold: float = ARM_D_THRESHOLD) -> dict:
    """Measure future/past/current L2 energy and signed kernel asymmetry."""
    w = _channel_taps(weights)
    center = w.shape[1] // 2
    offsets = np.arange(-center, center + 1, dtype=np.float64)
    energy_by_tap = np.sum(w**2, axis=0)
    future_mask = offsets > 0
    past_mask = offsets < 0
    center_mask = offsets == 0
    future_l2 = float(np.sum(energy_by_tap[future_mask]))
    past_l2 = float(np.sum(energy_by_tap[past_mask]))
    current_l2 = float(np.sum(energy_by_tap[center_mask]))
    total_l2 = float(np.sum(energy_by_tap))
    alpha = future_l2 / total_l2 if total_l2 > 0.0 else None
    past_future_l2 = past_l2 + future_l2
    signed_asymmetry = (future_l2 - past_l2) / past_future_l2 if past_future_l2 > 0.0 else None
    centroid = float(np.sum(energy_by_tap * offsets) / total_l2) if total_l2 > 0.0 else None

    channel_total = np.sum(w**2, axis=1)
    channel_future = np.sum(w[:, center + 1 :] ** 2, axis=1)
    valid_channels = channel_total > 0.0
    channel_alpha = np.full(w.shape[0], np.nan, dtype=np.float64)
    channel_alpha[valid_channels] = channel_future[valid_channels] / channel_total[valid_channels]
    observed_alpha = channel_alpha[valid_channels]
    kurtosis = kurtosis_across_taps(w)
    kurtosis.pop("channel_pearson_values")

    return {
        "alpha_l": alpha,
        "future_l2": future_l2,
        "past_l2": past_l2,
        "current_l2": current_l2,
        "total_l2": total_l2,
        "past_l2_share": past_l2 / total_l2 if total_l2 > 0.0 else None,
        "current_l2_share": current_l2 / total_l2 if total_l2 > 0.0 else None,
        "future_to_past_l2_ratio": future_l2 / past_l2 if past_l2 > 0.0 else None,
        "kernel_asymmetry": {
            "definition": "(future_L2 - past_L2) / (future_L2 + past_L2); current tap excluded",
            "signed_future_past": signed_asymmetry,
            "energy_centroid_offset": centroid,
        },
        "kurtosis": kurtosis,
        "channel_alpha_mean": float(np.mean(observed_alpha)) if observed_alpha.size else None,
        "channel_alpha_median": float(np.median(observed_alpha)) if observed_alpha.size else None,
        "zero_energy_channels": int(np.count_nonzero(~valid_channels)),
        "arm_d_selected": bool(alpha is not None and alpha < threshold),
        "tap_offsets": [int(x) for x in offsets],
        "tap_l2_energy": [float(x) for x in energy_by_tap],
    }


def cascade_impulse(kernels: Sequence[np.ndarray], *, unit_l2_per_layer: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Convolve same-channel kernels, returning centered offsets and responses.

    The returned offsets run from ``-L*(K-1)/2`` to ``+L*(K-1)/2``.  This is an
    exact impulse response of the *restricted linear depthwise-only cascade*,
    not of the complete nonlinear/mixing encoder.
    """
    if not kernels:
        raise ValueError("at least one kernel is required")
    arrays = [_channel_taps(k) for k in kernels]
    if len({layer.shape for layer in arrays}) != 1:
        raise ValueError("all layers must have identical channel/tap shapes")
    stack = np.stack(arrays, axis=0)
    channels, width = stack.shape[1], stack.shape[2]
    center = width // 2
    response = np.ones((channels, 1), dtype=np.float64)
    for layer in stack:
        if unit_l2_per_layer:
            norms = np.linalg.norm(layer, axis=1, keepdims=True)
            layer = np.divide(layer, norms, out=np.zeros_like(layer), where=norms > 0.0)
        previous_width = response.shape[1]
        combined = np.zeros((channels, previous_width + width - 1), dtype=np.float64)
        for tap in range(width):
            combined[:, tap : tap + previous_width] += response * layer[:, tap : tap + 1]
        response = combined
    offsets = np.arange(-center * len(kernels), center * len(kernels) + 1, dtype=np.int64)
    if response.shape[1] != offsets.size:
        raise AssertionError((response.shape, offsets.shape))
    if not np.all(np.isfinite(response)):
        raise FloatingPointError("non-finite value in derived impulse cascade")
    return offsets, response


def impulse_tail_metrics(
    offsets: np.ndarray,
    response: np.ndarray,
    radii: Iterable[int] = TAIL_RADII,
) -> dict:
    """Return strict future/past/two-sided tail L2 energy past each radius."""
    offsets = np.asarray(offsets)
    response = np.asarray(response, dtype=np.float64)
    if offsets.ndim != 1 or response.ndim != 2 or response.shape[1] != offsets.size:
        raise ValueError(f"offset/response mismatch: {offsets.shape} vs {response.shape}")
    power = response**2
    if not np.all(np.isfinite(power)):
        raise FloatingPointError("non-finite value in derived impulse L2 energy")
    total = float(np.sum(power))

    def share(value: float) -> float | None:
        return value / total if total > 0.0 else None

    tails = []
    for radius in radii:
        r = int(radius)
        if r < 0:
            raise ValueError("tail radii must be nonnegative")
        future = float(np.sum(power[:, offsets > r]))
        past = float(np.sum(power[:, offsets < -r]))
        tails.append({
            "R": r,
            "future_tail_l2_energy": future,
            "future_tail_l2_share": share(future),
            "past_tail_l2_energy": past,
            "past_tail_l2_share": share(past),
            "two_sided_tail_l2_energy": future + past,
            "two_sided_tail_l2_share": share(future + past),
        })
    return {"total_l2_energy": total, "tails": tails}


def cascade_l2_energy_profiles(kernels: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Propagate normalized per-layer tap-energy profiles across all layers.

    For layer l, p_l[k] = sum_c(W_l[c,k]^2) / sum_c,j(W_l[c,j]^2).  Convolving
    p_l gives the lag distribution when each layer independently selects a tap
    with probability proportional to its measured L2 energy.  The result is a
    normalized DERIVED energy-propagation diagnostic, not an amplitude impulse
    response and not a full-encoder ERF.  A wholly zero layer is a centered delta.
    """
    if not kernels:
        raise ValueError("at least one kernel is required")
    arrays = [_channel_taps(k) for k in kernels]
    width = arrays[0].shape[1]
    if any(layer.shape[1] != width for layer in arrays):
        raise ValueError("all layers must have the same kernel width")
    profiles = []
    for layer in arrays:
        energy = np.sum(layer**2, axis=0)
        total = float(np.sum(energy))
        if total > 0.0:
            profiles.append(energy / total)
        else:
            profile = np.zeros(width, dtype=np.float64)
            profile[width // 2] = 1.0
            profiles.append(profile)
    mass = np.array([1.0], dtype=np.float64)
    for profile in profiles:
        combined = np.zeros(mass.size + width - 1, dtype=np.float64)
        for tap in range(width):
            combined[tap : tap + mass.size] += mass * profile[tap]
        mass = combined
    center = width // 2
    offsets = np.arange(-center * len(arrays), center * len(arrays) + 1, dtype=np.int64)
    if mass.size != offsets.size or not np.all(np.isfinite(mass)):
        raise FloatingPointError("invalid derived tap-energy profile cascade")
    return offsets, mass


def energy_profile_tail_metrics(
    offsets: np.ndarray,
    mass: np.ndarray,
    radii: Iterable[int] = TAIL_RADII,
) -> dict:
    """Tail sums for a normalized L2-energy propagation profile."""
    offsets = np.asarray(offsets)
    mass = np.asarray(mass, dtype=np.float64)
    if offsets.ndim != 1 or mass.shape != offsets.shape:
        raise ValueError(f"offset/mass mismatch: {offsets.shape} vs {mass.shape}")
    if np.any(mass < 0.0) or not np.all(np.isfinite(mass)):
        raise ValueError("energy profile must be finite and nonnegative")
    total = float(np.sum(mass))

    def share(value: float) -> float | None:
        return value / total if total > 0.0 else None

    tails = []
    for radius in radii:
        r = int(radius)
        if r < 0:
            raise ValueError("tail radii must be nonnegative")
        future = float(np.sum(mass[offsets > r]))
        past = float(np.sum(mass[offsets < -r]))
        tails.append({
            "R": r,
            "future_tail_l2_energy": future,
            "future_tail_l2_share": share(future),
            "past_tail_l2_energy": past,
            "past_tail_l2_share": share(past),
            "two_sided_tail_l2_energy": future + past,
            "two_sided_tail_l2_share": share(future + past),
        })
    return {"total_l2_energy": total, "tails": tails}


def _single_consumer(consumers: dict, tensor_name: str, op_type: str):
    hits = [n for n in consumers.get(tensor_name, []) if n.op_type == op_type]
    if len(hits) != 1:
        raise ValueError(f"expected one {op_type} consumer of {tensor_name}, got {len(hits)}")
    return hits[0]


def load_dwconv_layers(encoder_path: str | Path) -> tuple[list[dict], dict]:
    """Load and exactly dequantize all 24 K=9 DWConv initializers from ONNX."""
    import onnx
    from onnx import numpy_helper

    path = Path(encoder_path)
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output if output}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for input_name in node.input:
            if input_name:
                consumers.setdefault(input_name, []).append(node)

    layers = []
    for node in graph.node:
        match = DW_NODE_RE.match(node.name)
        if node.op_type != "ConvInteger" or match is None:
            continue
        layer_index = int(match.group(1))
        if len(node.input) < 2 or node.input[1] not in initializers:
            raise ValueError(f"missing quantized weight initializer for {node.name}")
        weight_name = node.input[1]
        weight_tensor = initializers[weight_name]
        q = numpy_helper.to_array(weight_tensor)
        if q.shape != (1024, 1, 9):
            raise ValueError(f"unexpected DWConv shape for {weight_name}: {q.shape}")
        attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attributes.get("group") != 1024 or list(attributes.get("kernel_shape", [])) != [9]:
            raise ValueError(f"unexpected depthwise geometry for {node.name}: {attributes}")

        zero_point_name = node.input[3] if len(node.input) > 3 and node.input[3] else None
        if zero_point_name is None:
            zero_point = np.array(0, dtype=q.dtype)
        else:
            zero_point = numpy_helper.to_array(initializers[zero_point_name])

        # ConvInteger has no scale inputs.  This quantized graph multiplies its
        # int32 result by (activation_scale * weight_scale); recover the exact
        # stored weight scale from that producer chain.
        dql = producers.get(node.input[0])
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            raise ValueError(f"missing DynamicQuantizeLinear producer for {node.name}")
        activation_scale_name = dql.output[1]
        cast = _single_consumer(consumers, node.output[0], "Cast")
        output_scale_mul = _single_consumer(consumers, cast.output[0], "Mul")
        combined_names = [name for name in output_scale_mul.input if name != cast.output[0]]
        if len(combined_names) != 1:
            raise ValueError(f"cannot identify combined scale for {node.name}")
        combined_scale = producers.get(combined_names[0])
        if combined_scale is None or combined_scale.op_type != "Mul":
            raise ValueError(f"missing scale-product producer for {node.name}")
        scale_names = [name for name in combined_scale.input if name != activation_scale_name]
        if len(scale_names) != 1 or activation_scale_name not in combined_scale.input:
            raise ValueError(f"cannot separate activation/weight scales for {node.name}")
        scale_name = scale_names[0]
        scale = numpy_helper.to_array(initializers[scale_name])
        weights = dequantize(q, scale, zero_point)
        mode = "per_tensor" if scale.size == 1 else "per_channel_axis_0"
        layers.append({
            "layer": layer_index,
            "node_name": node.name,
            "weight_tensor": weight_name,
            "zero_point_tensor": zero_point_name,
            "scale_tensor": scale_name,
            "weights": weights,
            "quantization": {
                "weight_dtype": str(q.dtype),
                "weight_shape": list(q.shape),
                "mode": mode,
                "scale_shape": list(scale.shape),
                "scale_values": [float(x) for x in scale.reshape(-1)],
                "zero_point_shape": list(zero_point.shape),
                "zero_point_values": [int(x) for x in zero_point.reshape(-1)],
                "dequantization": "float64(scale * (quantized - zero_point))",
            },
        })

    layers.sort(key=lambda item: item["layer"])
    if tuple(item["layer"] for item in layers) != EXPECTED_LAYERS:
        raise ValueError(f"expected exactly layers 0..23, got {[item['layer'] for item in layers]}")
    source = {
        "encoder_path": str(path.resolve()),
        "encoder_size_bytes": path.stat().st_size,
        "onnx_version": onnx.__version__,
        "ir_version": int(model.ir_version),
        "opset_imports": {item.domain: int(item.version) for item in model.opset_import},
    }
    return layers, source


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def future_ranking(layer_results: Sequence[dict]) -> list[dict]:
    ranked = sorted(layer_results, key=lambda item: (-item["alpha_l"], item["layer"]))
    return [
        {
            "rank": rank,
            "layer": item["layer"],
            "alpha_l": item["alpha_l"],
            "weight_tensor": item["weight_tensor"],
        }
        for rank, item in enumerate(ranked, start=1)
    ]


def select_arm_d_layers(layer_results: Sequence[dict], *, threshold: float = ARM_D_THRESHOLD) -> list[int]:
    """Exp 1.2 arm_d uses a strict alpha < threshold selection."""
    return [int(item["layer"]) for item in layer_results if item["alpha_l"] < threshold]


def analyze_encoder(encoder_path: str | Path = DEFAULT_ENCODER) -> dict:
    layers, source = load_dwconv_layers(encoder_path)
    source["encoder_sha256"] = sha256_file(encoder_path)
    kernels = [item["weights"] for item in layers]
    layer_results = []
    for item in layers:
        metrics = layer_tap_metrics(item.pop("weights"))
        layer_results.append({
            "measurement_label": "MEASURED",
            "layer": item["layer"],
            "node_name": item["node_name"],
            "weight_tensor": item["weight_tensor"],
            "zero_point_tensor": item["zero_point_tensor"],
            "scale_tensor": item["scale_tensor"],
            "quantization": item["quantization"],
            **metrics,
        })

    profile_offsets, profile_mass = cascade_l2_energy_profiles(kernels)
    raw_offsets, raw_response = cascade_impulse(kernels, unit_l2_per_layer=False)
    unit_offsets, unit_response = cascade_impulse(kernels, unit_l2_per_layer=True)
    common_active = np.ones(kernels[0].shape[0], dtype=bool)
    for kernel in kernels:
        common_active &= np.sum(kernel**2, axis=(1, 2)) > 0.0
    ranking = future_ranking(layer_results)
    arm_d_layers = select_arm_d_layers(layer_results)
    return {
        "schema_version": 1,
        "step": "0.4",
        "measurement_label": "MEASURED",
        "measurement_scope": (
            "Static ONNX initializer/graph analysis only. Per-layer alpha, asymmetry, and kurtosis "
            "use exact float64 scale+zero_point dequantization. No activations or ORT inference."
        ),
        "source": source,
        "tap_convention": {
            "kernel_size": 9,
            "weight_index_to_frame_offset": "offset = index - 4 (ONNX cross-correlation)",
            "future_indices": [5, 6, 7, 8],
            "future_offsets": [1, 2, 3, 4],
            "past_current_indices": [0, 1, 2, 3, 4],
            "past_current_offsets": [-4, -3, -2, -1, 0],
        },
        "definitions": {
            "alpha_l": "future_L2 / total_L2 = sum(W[:, +1..+4]^2) / sum(W[:, -4..0]^2)",
            "l2_energy": "sum of squared dequantized weights (squared Frobenius norm), not the L2 norm itself",
            "kurtosis": (
                "Population Pearson kurtosis across taps after per-channel mean removal; excess = Pearson - 3. "
                "Pooled moments weight channels by energy; channel summaries exclude zero-variance channels."
            ),
            "alpha_caveat": (
                "alpha_l is an exact static future-tap weight-energy ratio, not an activation-level ERF measurement."
            ),
        },
        "layers": layer_results,
        "future_heavy_ranking": ranking,
        "exp_1_2_arm_d": {
            "rule": "alpha_l < 0.25 (strict)",
            "threshold": ARM_D_THRESHOLD,
            "selected_layers": arm_d_layers,
            "selected_count": len(arm_d_layers),
            "left_untouched_future_heavy_layers": [item["layer"] for item in layer_results if item["layer"] not in arm_d_layers],
        },
        "derived_24_layer_impulse": {
            "measurement_label": "DERIVED",
            "not_full_encoder_erf": True,
            "propagation_model": (
                "Primary aggregate_l2_energy_profiles: normalize each layer's nine channel-summed tap-L2 energies "
                "to a probability profile p_l[k], then convolve all 24 profiles. This is an independent-tap, "
                "energy-weighted lag-propagation estimate. Secondary same-channel variants start with a unit impulse "
                "and convolve each channel through all 24 same-channel kernels. Composite offsets are -96..+96. "
                "Strict future tail means offset > R; past means offset < -R; two-sided means |offset| > R."
            ),
            "recommended_variant": "aggregate_l2_energy_profiles",
            "same_channel_common_nonzero_channels": int(np.count_nonzero(common_active)),
            "same_channel_degeneracy_note": (
                "If no channel is active in every layer, both same-channel cascades have zero total energy and "
                "undefined tail shares. This does NOT imply zero full-encoder ERF because pointwise layers mix channels."
            ),
            "excluded_structure": [
                "self-attention and its data-dependent receptive field",
                "pointwise channel mixing",
                "GLU/SiLU nonlinearities and gating",
                "residual/skip paths",
                "pre_encode subsampling",
                "quantized activation effects and biases",
            ],
            "variants": {
                "aggregate_l2_energy_profiles": {
                    "assumption": (
                        "For each layer, p_l[k] = sum_c(W_l[c,k]^2) / sum_c,j(W_l[c,j]^2). Convolve p_l across "
                        "layers, equivalent to independently selecting each layer's tap with L2-energy-proportional "
                        "probability. Signs/cancellation and channel correlations are intentionally not modeled; "
                        "total normalized energy is one."
                    ),
                    **energy_profile_tail_metrics(profile_offsets, profile_mass),
                },
                "raw_dequantized_same_channel": {
                    "assumption": (
                        "Convolve exact dequantized kernels independently within each channel without rescaling; "
                        "absolute energy is specific to this restricted cascade model."
                    ),
                    **impulse_tail_metrics(raw_offsets, raw_response),
                },
                "unit_l2_per_layer_same_channel": {
                    "assumption": (
                        "Normalize each layer/channel kernel to unit L2 before same-channel propagation to isolate "
                        "temporal spreading from arbitrary gain; zero kernels remain zero."
                    ),
                    **impulse_tail_metrics(unit_offsets, unit_response),
                },
            },
            "offset_min": int(raw_offsets.min()),
            "offset_max": int(raw_offsets.max()),
            "radii": list(TAIL_RADII),
        },
        "headline": {
            "top_future_heavy_layers": ranking[:5],
            "arm_d_selected_count": len(arm_d_layers),
            "arm_d_selected_layers": arm_d_layers,
            "alpha_min": min(item["alpha_l"] for item in layer_results),
            "alpha_max": max(item["alpha_l"] for item in layer_results),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = analyze_encoder(args.encoder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.out)

    print(f"[erf] wrote {args.out} ({len(result['layers'])} exact-dequantized DWConv layers)")
    print("[erf] future-heavy ranking (alpha = future L2 / total L2):")
    for item in result["future_heavy_ranking"]:
        print(f"  {item['rank']:2d}. L{item['layer']:02d} alpha={item['alpha_l']:.9f} {item['weight_tensor']}")
    arm_d = result["exp_1_2_arm_d"]
    print(f"[erf] arm_d alpha < {arm_d['threshold']}: {arm_d['selected_count']} layers {arm_d['selected_layers']}")
    for variant, values in result["derived_24_layer_impulse"]["variants"].items():
        shares = {row["R"]: row["future_tail_l2_share"] for row in values["tails"]}
        print(f"[erf] DERIVED {variant} future-tail shares: {shares}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
