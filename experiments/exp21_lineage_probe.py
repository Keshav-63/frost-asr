#!/usr/bin/env python3
"""Wave 16 / Step 2.1: sibling lineage and representation-alignment probe.

The numerical helpers in this module deliberately have no ONNX, Hugging Face, or
NeMo dependency so they can be tested on small synthetic matrices.  Model-side
code is below the pure helpers; no downloaded checkpoint is committed to the
repository.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
LINEAGE_TMP = TMP / "wave16" / "lineage"
PROBE_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 23)
SIBLINGS = {
    "parakeet-unified-en-0.6b": "nvidia/parakeet-unified-en-0.6b",
    "nemotron-speech-streaming-en-0.6b": "nvidia/nemotron-speech-streaming-en-0.6b",
}


# ---------------------------------------------------------------------------
# Pure numerical helpers (unit-tested without model files)
# ---------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Flattened cosine in float64; reject shape mismatches and zero vectors."""
    aa = np.asarray(a)
    bb = np.asarray(b)
    if aa.shape != bb.shape:
        raise ValueError(f"cosine shape mismatch: {aa.shape} vs {bb.shape}")
    x = np.ascontiguousarray(aa, dtype=np.float64).ravel()
    y = np.ascontiguousarray(bb, dtype=np.float64).ravel()
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        raise ValueError("cosine is undefined for a zero vector")
    return float(np.dot(x, y) / (nx * ny))


def _as_sample_matrix(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be [samples, features], got {a.shape}")
    if a.shape[0] < 2:
        raise ValueError(f"{name} needs at least two samples")
    return a


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Feature-centered linear CKA for two ``[samples, features]`` matrices.

    Centering uses the same sample mean for every feature and makes the score
    invariant to feature offsets.  The implementation is the Gram-matrix form
    ``||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F)``.
    """
    xx = _as_sample_matrix(x, "x")
    yy = _as_sample_matrix(y, "y")
    if xx.shape[0] != yy.shape[0]:
        raise ValueError(f"CKA sample mismatch: {xx.shape[0]} vs {yy.shape[0]}")
    xc = xx - xx.mean(axis=0, keepdims=True)
    yc = yy - yy.mean(axis=0, keepdims=True)
    cross = xc.T @ yc
    numerator = float(np.sum(cross * cross))
    denominator = math.sqrt(float(np.sum((xc.T @ xc) ** 2)) * float(np.sum((yc.T @ yc) ** 2)))
    if denominator == 0.0:
        raise ValueError("CKA is undefined for a constant representation")
    return float(numerator / denominator)


def orthogonal_procrustes(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ``min_Q ||X Q-Y||_F^2/||Y||_F^2`` and its orthogonal ``Q``.

    This is the uncentered objective written in Step 2.1 (no fitted bias or
    scale).  ``X`` and ``Y`` must have identical shapes.
    """
    xx = _as_sample_matrix(x, "x")
    yy = _as_sample_matrix(y, "y")
    if xx.shape != yy.shape:
        raise ValueError(f"Procrustes shape mismatch: {xx.shape} vs {yy.shape}")
    u, singular, vt = np.linalg.svd(xx.T @ yy, full_matrices=False)
    q = u @ vt
    numerator = float(np.sum(xx * xx) + np.sum(yy * yy) - 2.0 * np.sum(singular))
    denominator = float(np.sum(yy * yy))
    if denominator == 0.0:
        raise ValueError("Procrustes residual is undefined for Y=0")
    residual = numerator / denominator
    # Suppress only roundoff-sized excursions outside the mathematical range.
    if -1e-12 < residual < 0.0:
        residual = 0.0
    return float(residual), q


class AlignmentStats:
    """Streaming float64 Gram statistics for CKA and Procrustes."""

    def __init__(self, dim: int):
        self.dim = int(dim)
        if self.dim < 1:
            raise ValueError("dim must be positive")
        self.n = 0
        self.sum_x = np.zeros(self.dim, dtype=np.float64)
        self.sum_y = np.zeros(self.dim, dtype=np.float64)
        self.xx = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.yy = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.xy = np.zeros((self.dim, self.dim), dtype=np.float64)

    def update(self, sibling: np.ndarray, anchor: np.ndarray) -> None:
        x = _as_sample_matrix(sibling, "sibling")
        y = _as_sample_matrix(anchor, "anchor")
        if x.shape != y.shape or x.shape[1] != self.dim:
            raise ValueError(f"alignment update expected equal [N,{self.dim}] matrices, got {x.shape}, {y.shape}")
        self.n += int(x.shape[0])
        self.sum_x += x.sum(axis=0)
        self.sum_y += y.sum(axis=0)
        self.xx += x.T @ x
        self.yy += y.T @ y
        self.xy += x.T @ y

    def linear_cka(self) -> float:
        if self.n < 2:
            raise ValueError("CKA needs at least two accumulated samples")
        n = float(self.n)
        xc_xc = self.xx - np.outer(self.sum_x, self.sum_x) / n
        yc_yc = self.yy - np.outer(self.sum_y, self.sum_y) / n
        xc_yc = self.xy - np.outer(self.sum_x, self.sum_y) / n
        numerator = float(np.sum(xc_yc * xc_yc))
        denominator = math.sqrt(float(np.sum(xc_xc * xc_xc)) * float(np.sum(yc_yc * yc_yc)))
        if denominator <= 0.0:
            raise ValueError("CKA is undefined for a constant representation")
        return float(numerator / denominator)

    def procrustes_residual_mse(self) -> float:
        if self.n < 1:
            raise ValueError("Procrustes needs at least one accumulated sample")
        singular = np.linalg.svd(self.xy, compute_uv=False)
        denominator = float(np.trace(self.yy))
        if denominator == 0.0:
            raise ValueError("Procrustes residual is undefined for Y=0")
        residual = (float(np.trace(self.xx)) + denominator - 2.0 * float(np.sum(singular))) / denominator
        return float(max(0.0, residual) if residual > -1e-12 else residual)


def not_measured(reason: str) -> dict:
    return {"status": "NOT_MEASURED", "reason": str(reason)}


# ---------------------------------------------------------------------------
# NeMo-free, read-only PyTorch ZIP checkpoint reader
# ---------------------------------------------------------------------------
class FileSlice(io.RawIOBase):
    """Seekable bounded view into an existing binary file (used for tar members)."""

    def __init__(self, parent, offset: int, size: int):
        self.parent = parent
        self.offset = int(offset)
        self.size = int(size)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            new = int(offset)
        elif whence == io.SEEK_CUR:
            new = self.pos + int(offset)
        elif whence == io.SEEK_END:
            new = self.size + int(offset)
        else:
            raise ValueError(f"invalid whence {whence}")
        if new < 0:
            raise ValueError("negative seek in FileSlice")
        self.pos = new
        return self.pos

    def read(self, size=-1):
        if self.pos >= self.size:
            return b""
        remaining = self.size - self.pos
        n = remaining if size is None or int(size) < 0 else min(int(size), remaining)
        self.parent.seek(self.offset + self.pos)
        data = self.parent.read(n)
        self.pos += len(data)
        return data


@dataclass(frozen=True)
class StorageType:
    name: str


@dataclass(frozen=True)
class StorageRef:
    dtype: str
    key: str
    numel: int


@dataclass(frozen=True)
class TensorRef:
    storage: StorageRef
    storage_offset: int
    shape: tuple
    stride: tuple


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, metadata=None):
    return TensorRef(storage, int(storage_offset), tuple(int(x) for x in size), tuple(int(x) for x in stride))


def _rebuild_parameter(data, requires_grad=False, backward_hooks=None):
    return data


class SafeTorchUnpickler(pickle.Unpickler):
    """Resolve only storage/tensor records; never import arbitrary pickle globals."""

    _STORAGES = {
        "FloatStorage": ("float32", 4), "DoubleStorage": ("float64", 8),
        "HalfStorage": ("float16", 2), "BFloat16Storage": ("bfloat16", 2),
        "LongStorage": ("int64", 8), "IntStorage": ("int32", 4),
        "ShortStorage": ("int16", 2), "CharStorage": ("int8", 1),
        "ByteStorage": ("uint8", 1), "BoolStorage": ("bool", 1),
    }

    def find_class(self, module, name):
        if module == "torch" and name in self._STORAGES:
            return StorageType(name)
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "collections" and name == "OrderedDict":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage" or not isinstance(pid[1], StorageType):
            raise pickle.UnpicklingError(f"unsupported persistent storage ID: {pid!r}")
        dtype, _itemsize = self._STORAGES[pid[1].name]
        return StorageRef(dtype=dtype, key=str(pid[2]), numel=int(pid[4]))


class NemoCheckpoint:
    """Read config/tokenizer and tensors from a local path or ``hf://`` .nemo."""

    def __init__(self, source):
        self.source = str(source)
        if str(source).startswith("hf://"):
            from huggingface_hub import HfFileSystem
            self._file = HfFileSystem().open(str(source), "rb")
        else:
            self._file = open(str(source), "rb")
        self._tar = tarfile.open(fileobj=self._file, mode="r:")
        self.config_bytes = None
        self.tokenizer_bytes = None
        weights_member = None
        for member in self._tar:
            if member.name.endswith("model_config.yaml"):
                self.config_bytes = self._tar.extractfile(member).read()
            elif member.name.endswith("tokenizer.model"):
                self.tokenizer_bytes = self._tar.extractfile(member).read()
            elif member.name.endswith("model_weights.ckpt"):
                weights_member = member
                break
        if weights_member is None:
            raise FileNotFoundError(f"model_weights.ckpt absent in {source}")
        self._view = FileSlice(self._file, weights_member.offset_data, weights_member.size)
        self._zip = zipfile.ZipFile(self._view, mode="r")
        pkl_names = [n for n in self._zip.namelist() if n.endswith("/data.pkl")]
        if len(pkl_names) != 1:
            raise ValueError(f"expected one PyTorch data.pkl, got {pkl_names}")
        self._prefix = pkl_names[0][:-len("data.pkl")]
        with self._zip.open(pkl_names[0]) as f:
            state = SafeTorchUnpickler(f).load()
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise TypeError(f"expected state-dict mapping, got {type(state)}")
        self.tensors = {str(k): v for k, v in state.items() if isinstance(v, TensorRef)}
        if not self.tensors:
            raise ValueError("no tensor records found in checkpoint")

    def keys(self):
        return self.tensors.keys()

    def shape(self, key: str) -> tuple:
        return tuple(self.tensors[key].shape)

    def get_tensor(self, key: str) -> np.ndarray:
        ref = self.tensors[key]
        # StorageRef stores NumPy dtype names; bfloat16 needs a manual conversion.
        itemsize = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
                    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
                    "uint8": 1, "bool": 1}[ref.storage.dtype]
        expected_stride = []
        running = 1
        for n in reversed(ref.shape):
            expected_stride.insert(0, running)
            running *= int(n)
        if tuple(ref.stride) != tuple(expected_stride):
            raise NotImplementedError(f"non-contiguous tensor {key}: shape={ref.shape}, stride={ref.stride}")
        count = int(np.prod(ref.shape, dtype=np.int64)) if ref.shape else 1
        path = f"{self._prefix}data/{ref.storage.key}"
        with self._zip.open(path) as f:
            offset = int(ref.storage_offset) * itemsize
            if offset:
                f.seek(offset)
            raw = f.read(count * itemsize)
        if len(raw) != count * itemsize:
            raise EOFError(f"short read for {key}: {len(raw)} != {count * itemsize}")
        if ref.storage.dtype == "bfloat16":
            bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            arr = bits.view(np.float32)
        else:
            arr = np.frombuffer(raw, dtype=np.dtype(ref.storage.dtype))
        return np.array(arr.reshape(ref.shape), copy=True)

    def close(self):
        for obj in (self._zip, self._view, self._tar, self._file):
            try:
                obj.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


# ---------------------------------------------------------------------------
# Exact tokenizer / state-dict diagnostics
# ---------------------------------------------------------------------------
def sentencepiece_pieces(model_proto: bytes, n: int = 1024) -> list:
    import sentencepiece as spm
    processor = spm.SentencePieceProcessor(model_proto=bytes(model_proto))
    if processor.get_piece_size() < n:
        raise ValueError(f"tokenizer has only {processor.get_piece_size()} pieces")
    return [processor.id_to_piece(i) for i in range(n)]


def tokenizer_overlap(anchor_proto: bytes, sibling_proto: bytes, n: int = 1024) -> dict:
    import hashlib
    a = sentencepiece_pieces(anchor_proto, n)
    b = sentencepiece_pieces(sibling_proto, n)
    matches = [i for i in range(n) if a[i] == b[i]]
    mismatches = [{"id": i, "anchor": a[i], "sibling": b[i]} for i in range(n) if a[i] != b[i]]
    inventory_overlap = len(set(a) & set(b))
    return {
        "status": "MEASURED", "source": "tokenizer.model SentencePiece id_to_piece",
        "anchor_sha256": hashlib.sha256(anchor_proto).hexdigest(),
        "sibling_sha256": hashlib.sha256(sibling_proto).hexdigest(),
        "tokenizer_files_byte_identical": anchor_proto == sibling_proto,
        "ids": [0, n - 1], "n_compared": n, "n_exact": len(matches),
        "exact_match_pct": round(100.0 * len(matches) / n, 6),
        "piece_inventory_match_pct": round(100.0 * inventory_overlap / n, 6),
        "same_piece_inventory": set(a) == set(b) and len(set(a)) == n and len(set(b)) == n,
        "mismatches": mismatches,
    }


def relevant_shapes(ckpt: NemoCheckpoint) -> dict:
    out = {}
    for key in ckpt.keys():
        if key.startswith(("encoder.pre_encode.", "encoder.layers.", "decoder.prediction.dec_rnn.", "joint.")):
            out[key] = list(ckpt.shape(key))
    return out


def shape_diff(anchor: NemoCheckpoint, sibling: NemoCheckpoint) -> dict:
    a = relevant_shapes(anchor)
    b = relevant_shapes(sibling)
    common = sorted(set(a) & set(b))
    mismatched = [{"name": k, "anchor": a[k], "sibling": b[k]} for k in common if a[k] != b[k]]
    missing = sorted(set(a) - set(b))
    unexpected = sorted(set(b) - set(a))
    groups = {}
    for group, prefix in (("pre_encode", "encoder.pre_encode."), ("layers", "encoder.layers."),
                          ("decoder_dec_rnn", "decoder.prediction.dec_rnn."), ("joint", "joint.")):
        names = sorted(k for k in set(a) | set(b) if k.startswith(prefix))
        groups[group] = {
            "n_union": len(names),
            "n_exact": sum(k in a and k in b and a[k] == b[k] for k in names),
            "n_missing_in_sibling": sum(k in missing for k in names),
            "n_unexpected_in_sibling": sum(k in unexpected for k in names),
            "n_shape_mismatch": sum(k in a and k in b and a[k] != b[k] for k in names),
        }
    return {
        "status": "MEASURED", "anchor_n": len(a), "sibling_n": len(b),
        "n_exact": sum(k in b and a[k] == b[k] for k in common),
        "n_union": len(set(a) | set(b)), "groups": groups,
        "missing_in_sibling": missing, "unexpected_in_sibling": unexpected,
        "shape_mismatches": mismatched,
        "all_exact": not (missing or unexpected or mismatched),
    }


COMPONENT_SUFFIXES = {
    "W_q": ("self_attn.linear_q.weight",),
    "W_k": ("self_attn.linear_k.weight",),
    "W_v": ("self_attn.linear_v.weight",),
    "W_o": ("self_attn.linear_out.weight",),
    "FFN1": ("feed_forward1.linear1.weight", "feed_forward1.linear2.weight"),
    "FFN2": ("feed_forward2.linear1.weight", "feed_forward2.linear2.weight"),
    "DWConv": ("conv.depthwise_conv.weight",),
    "pw1": ("conv.pointwise_conv1.weight",),
    "pw2": ("conv.pointwise_conv2.weight",),
}


def _cosine_accumulate(x: np.ndarray, y: np.ndarray, acc: list) -> None:
    if x.shape != y.shape:
        raise ValueError(f"weight shape mismatch {x.shape} vs {y.shape}")
    xf = np.ascontiguousarray(x, dtype=np.float64).ravel()
    yf = np.ascontiguousarray(y, dtype=np.float64).ravel()
    acc[0] += float(np.dot(xf, yf))
    acc[1] += float(np.dot(xf, xf))
    acc[2] += float(np.dot(yf, yf))


def weight_cosines(anchor: NemoCheckpoint, sibling: NemoCheckpoint, anchor_onnx: Path,
                   quant_cache: Optional[dict] = None) -> dict:
    """Compare sibling fp32 with the actual local int8 anchor, on demand.

    The shipped graph BN-fuses DWConv, so only those tiny raw tensors are read
    from the anchor .nemo.  All other requested matrices are dequantized from
    the supplied local int8 ONNX, avoiding a multi-GB anchor download.
    """
    import onnx
    from onnx.numpy_helper import to_array
    model = onnx.load(str(anchor_onnx), load_external_data=False)
    inits = {x.name: x for x in model.graph.initializer}
    quant_by_key = {}
    for node in model.graph.node:
        if node.op_type not in ("MatMulInteger", "ConvInteger"):
            continue
        key = _node_weight_key(node.name)
        if key is not None:
            quant_by_key[key] = (node.input[1], node.op_type == "MatMulInteger")

    def anchor_tensor(key: str) -> np.ndarray:
        if key.endswith("conv.depthwise_conv.weight"):
            return anchor.get_tensor(key)  # raw, not BN-fused; <40 KiB/layer
        q_name, transpose = quant_by_key[key]
        base = q_name[:-len("_quantized")]
        q = to_array(inits[q_name])
        scale = float(to_array(inits[base + "_scale"]))
        zero_point = float(to_array(inits[base + "_zero_point"]))
        arr = (q.astype(np.float32) - zero_point) * scale
        return arr.T if transpose else arr

    def sibling_tensor(key: str) -> np.ndarray:
        arr = sibling.get_tensor(key)
        if quant_cache is not None and key in quant_by_key and not key.endswith("conv.depthwise_conv.weight"):
            _, transpose = quant_by_key[key]
            quant_cache[key] = quantize_uint8(arr.T if transpose else arr)
        return arr

    per_layer = {}
    all_values = {name: [] for name in COMPONENT_SUFFIXES}
    for layer in range(24):
        row = {}
        for component, suffixes in COMPONENT_SUFFIXES.items():
            acc = [0.0, 0.0, 0.0]
            for suffix in suffixes:
                key = f"encoder.layers.{layer}.{suffix}"
                if key not in anchor.tensors or key not in sibling.tensors:
                    row[component] = None
                    break
                _cosine_accumulate(anchor_tensor(key), sibling_tensor(key), acc)
            else:
                if acc[1] == 0.0 or acc[2] == 0.0:
                    row[component] = None
                else:
                    value = acc[0] / math.sqrt(acc[1] * acc[2])
                    row[component] = float(value)
                    all_values[component].append(float(value))
        per_layer[str(layer)] = row
        if layer % 4 == 3 or layer == 23:
            print(f"[exp21] weight cosine layers 0..{layer} complete", flush=True)
    del model, inits
    summary = {}
    for component, values in all_values.items():
        summary[component] = {
            "n": len(values),
            "mean": float(np.mean(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
    pooled = [v for values in all_values.values() for v in values]
    return {
        "status": "MEASURED",
        "weight_source": "sibling original fp32 .nemo; anchor local int8 ONNX dequantized on demand, except raw fp32 DWConv from anchor .nemo because local ONNX BN-fuses DWConv",
        "approximation_note": "Non-DWConv anchor cosines describe the supplied int8 anchor exactly; they are not claimed to be fp32-checkpoint cosines. Quantization perturbation is part of the actual local model.",
        "FFN_definition": "FFN1/FFN2 pool linear1 and linear2 flattened weights",
        "per_layer": per_layer, "summary": summary,
        "pooled_median": float(np.median(pooled)) if pooled else None,
        "pooled_mean": float(np.mean(pooled)) if pooled else None,
    }


# ---------------------------------------------------------------------------
# Verified sibling-weight injection into the anchor's ONNX encoder topology
# ---------------------------------------------------------------------------
def quantize_uint8(weight: np.ndarray) -> tuple:
    w = np.asarray(weight, dtype=np.float32)
    lo = float(np.min(w))
    hi = float(np.max(w))
    scale = (hi - lo) / 255.0
    if scale == 0.0:
        return np.zeros(w.shape, dtype=np.uint8), np.asarray(1.0, dtype=np.float32), np.asarray(0, dtype=np.uint8)
    zero_point = int(np.round(-lo / scale))
    q = np.clip(np.round(w / scale) + zero_point, 0, 255).astype(np.uint8)
    return q, np.asarray(scale, dtype=np.float32), np.asarray(zero_point, dtype=np.uint8)


def _node_weight_key(node_name: str) -> Optional[str]:
    parts = node_name.strip("/").split("/")
    if parts[0] == "pre_encode":
        if parts[1] == "out":
            return "encoder.pre_encode.out.weight"
        if parts[1] == "conv" and parts[2].startswith("conv."):
            return f"encoder.pre_encode.conv.{parts[2].split('.')[1]}.weight"
    if parts[0].startswith("layers.") and len(parts) >= 3:
        layer = parts[0].split(".", 1)[1]
        module, child = parts[1], parts[2]
        if module == "self_attn" and child in ("linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"):
            return f"encoder.layers.{layer}.self_attn.{child}.weight"
        if module in ("feed_forward1", "feed_forward2") and child in ("linear1", "linear2"):
            return f"encoder.layers.{layer}.{module}.{child}.weight"
        if module == "conv" and child in ("pointwise_conv1", "pointwise_conv2", "depthwise_conv"):
            return f"encoder.layers.{layer}.conv.{child}.weight"
    return None


def _fused_depthwise(ckpt: NemoCheckpoint, key: str) -> tuple:
    prefix = key[:-len("depthwise_conv.weight")]
    weight = ckpt.get_tensor(key)
    gamma = ckpt.get_tensor(prefix + "batch_norm.weight")
    beta = ckpt.get_tensor(prefix + "batch_norm.bias")
    mean = ckpt.get_tensor(prefix + "batch_norm.running_mean")
    var = ckpt.get_tensor(prefix + "batch_norm.running_var")
    scale = gamma / np.sqrt(var + 1e-5)
    fused_weight = weight * scale[:, None, None]
    bias_key = prefix + "depthwise_conv.bias"
    conv_bias = ckpt.get_tensor(bias_key) if bias_key in ckpt.tensors else np.zeros_like(mean)
    fused_bias = beta + (conv_bias - mean) * scale
    return fused_weight.astype(np.float32), fused_bias.astype(np.float32)


def _apply_preencode_xscaling(model, scale: float) -> None:
    """Match NeMo RelPositionalEncoding.xscale: scale x, not pos_emb."""
    import onnx
    source = "/pre_encode/out/Add_output_0"
    producers = {output: node for node in model.graph.node for output in node.output}
    if source not in producers:
        raise KeyError(f"pre-encode activation not found for xscaling: {source}")
    producer = producers[source]
    scale_name = "exp21.preencode_xscale"
    model.graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(scale, dtype=np.float32), scale_name))
    output = source + "_xscaled"
    mul = onnx.helper.make_node("Mul", [source, scale_name], [output], name="/pre_encode/out/exp21_xscale")
    nodes = list(model.graph.node)
    index = next(i for i, node in enumerate(nodes) if node.name == producer.name)
    model.graph.node.insert(index + 1, mul)
    for consumer in model.graph.node:
        if consumer.name in (producer.name, mul.name):
            continue
        for i, value in enumerate(consumer.input):
            if value == source:
                consumer.input[i] = output


def patch_encoder_model(model, ckpt: NemoCheckpoint, *, validate_against_original: bool = False,
                        quant_cache: Optional[dict] = None) -> dict:
    """Patch all encoder weights; optionally prove exact anchor reconstruction.

    MatMul state-dict weights are transposed; Conv weights keep their layout.
    BatchNorm is folded into depthwise Conv with eps=1e-5, exactly matching the
    shipped anchor's preprocessed int8 graph.
    """
    import onnx
    from onnx.numpy_helper import from_array, to_array

    inits = {x.name: x for x in model.graph.initializer}
    originals = {name: np.array(to_array(x), copy=True) for name, x in inits.items()} if validate_against_original else {}
    producers = {output: node for node in model.graph.node for output in node.output}
    report = {"quantized_tensors": 0, "float_tensors": 0, "depthwise_biases": 0, "sibling_bias_nodes": 0,
              "quantized_values_total": 0, "quantized_values_exact": 0,
              "float_max_abs_diff": 0.0}

    def set_array(name: str, arr: np.ndarray):
        arr = np.ascontiguousarray(arr) if np.ndim(arr) else np.asarray(arr)
        if name not in inits:
            raise KeyError(f"ONNX initializer absent: {name}")
        if list(inits[name].dims) != list(arr.shape):
            raise ValueError(f"ONNX/state shape mismatch for {name}: {list(inits[name].dims)} vs {list(arr.shape)}")
        inits[name].CopyFrom(from_array(arr, name))

    # Non-quantized parameters retain their original names in the int8 graph.
    for name in list(inits):
        if name.endswith(("_quantized", "_scale", "_zero_point")) or not name.startswith(("pre_encode.", "layers.")):
            continue
        key = "encoder." + name
        if key not in ckpt.tensors:
            continue
        arr = ckpt.get_tensor(key).astype(np.float32, copy=False)
        set_array(name, arr)
        report["float_tensors"] += 1
        if validate_against_original:
            report["float_max_abs_diff"] = max(report["float_max_abs_diff"], float(np.max(np.abs(arr - originals[name]))))

    def add_sibling_bias(node, key: str):
        """Insert a real bias Add after dequantization when the sibling has one."""
        if not key.startswith("encoder.layers.") or key.endswith("conv.depthwise_conv.weight"):
            return
        bias_key = key[:-len(".weight")] + ".bias"
        if bias_key not in ckpt.tensors:
            return
        if not node.output[0].endswith("_output_quantized"):
            raise ValueError(f"unexpected quantized output for bias insertion: {node.output[0]}")
        float_output = node.output[0][:-len("_output_quantized")]
        producer = producers[float_output]
        bias = ckpt.get_tensor(bias_key).astype(np.float32, copy=False)
        if node.op_type == "ConvInteger":
            bias = bias.reshape(1, -1, 1)
        init_name = "exp21." + bias_key
        init = from_array(np.ascontiguousarray(bias), init_name)
        model.graph.initializer.append(init)
        inits[init_name] = init
        new_output = float_output + "_exp21_bias"
        add = onnx.helper.make_node("Add", [float_output, init_name], [new_output],
                                    name=producer.name + "/exp21_bias_add")
        nodes = list(model.graph.node)
        producer_index = next(i for i, n in enumerate(nodes) if n.name == producer.name)
        model.graph.node.insert(producer_index + 1, add)
        for consumer in model.graph.node:
            if consumer.name in (producer.name, add.name):
                continue
            for i, value in enumerate(consumer.input):
                if value == float_output:
                    consumer.input[i] = new_output
        report["sibling_bias_nodes"] += 1

    quant_nodes = [n for n in model.graph.node if n.op_type in ("MatMulInteger", "ConvInteger")]
    for node in quant_nodes:
        key = _node_weight_key(node.name)
        if key is None:
            continue
        if key not in ckpt.tensors:
            raise KeyError(f"sibling tensor absent for {node.name}: {key}")
        depthwise = key.endswith("conv.depthwise_conv.weight")
        if depthwise:
            weight, fused_bias = _fused_depthwise(ckpt, key)
        else:
            weight = ckpt.get_tensor(key)
        if node.op_type == "MatMulInteger":
            weight = weight.T
        q, scale, zero_point = quantize_uint8(weight)
        q_name = node.input[1]
        if not q_name.endswith("_quantized"):
            raise ValueError(f"unexpected quantized weight input {q_name}")
        base = q_name[:-len("_quantized")]
        set_array(q_name, q)
        set_array(base + "_scale", scale)
        set_array(base + "_zero_point", zero_point)
        report["quantized_tensors"] += 1
        if validate_against_original:
            report["quantized_values_total"] += int(q.size)
            report["quantized_values_exact"] += int(np.count_nonzero(q == originals[q_name]))
            report["float_max_abs_diff"] = max(
                report["float_max_abs_diff"],
                abs(float(scale) - float(originals[base + "_scale"])),
                abs(float(zero_point) - float(originals[base + "_zero_point"])),
            )
        if depthwise:
            prefix = node.name[:-len("/Conv_quant")]
            add = next(n for n in model.graph.node if n.name == prefix + "/Conv_output_0_bias_add")
            reshape = producers[add.input[1]]
            bias_name = reshape.input[0]
            set_array(bias_name, fused_bias)
            report["depthwise_biases"] += 1
            if validate_against_original:
                report["float_max_abs_diff"] = max(
                    report["float_max_abs_diff"], float(np.max(np.abs(fused_bias - originals[bias_name]))))
        add_sibling_bias(node, key)
    encoder_cfg = _encoder_config(ckpt.config_bytes)
    report["preencode_xscale"] = None
    if encoder_cfg.get("xscaling"):
        report["preencode_xscale"] = math.sqrt(int(encoder_cfg["d_model"]))
        _apply_preencode_xscaling(model, float(report["preencode_xscale"]))
    if validate_against_original:
        total = report["quantized_values_total"]
        report["quantized_value_exact_pct"] = 100.0 * report["quantized_values_exact"] / total if total else None
    return report


def add_activation_outputs(model) -> list:
    import onnx
    names = [f"/layers.{layer}/norm_out/LayerNormalization_output_0" for layer in range(24)]
    existing = {x.name for x in model.graph.output}
    for name in names:
        if name not in existing:
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return names + ["outputs"]


def load_libri90_mels(n_clips: int = 20) -> list:
    from experiments.exp1a_lookahead import load_dataset_items
    from frost.stream import stateful_encoder as se
    items = load_dataset_items(ROOT, TMP, "libri90", limit=int(n_clips))
    if len(items) != int(n_clips):
        raise ValueError(f"requested {n_clips} Libri90 clips, found {len(items)}")
    return [{"key": str(it["key"]), "mel": se.normalize_utterance_raw(it["raw_mel"])} for it in items]


def _frame_matrix(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f"activation must be 2-D after batch squeeze, got {x.shape}")
    if x.shape[1] == 1024:
        return np.ascontiguousarray(x)
    if x.shape[0] == 1024:
        return np.ascontiguousarray(x.T)
    raise ValueError(f"activation has no 1024 feature axis: {x.shape}")


def run_activation_alignment(anchor_model, sibling_model: Path, mels: list, *, threads: int = 2) -> dict:
    """Run actual ORT inference under the shared heavy lock and stream Gram stats."""
    import onnxruntime as ort
    from experiments.mtkv_proto import HeavyLock

    output_names = [f"/layers.{layer}/norm_out/LayerNormalization_output_0" for layer in range(24)] + ["outputs"]
    stats = [AlignmentStats(1024) for _ in range(25)]
    clip_rows = []

    def make_session(model_or_bytes):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        source = bytes(model_or_bytes) if isinstance(model_or_bytes, (bytes, bytearray)) else str(model_or_bytes)
        return ort.InferenceSession(source, sess_options=opts, providers=["CPUExecutionProvider"])

    with HeavyLock(verbose=True) as lock:
        anchor = make_session(anchor_model)
        sibling = make_session(sibling_model)
        for index, item in enumerate(mels):
            mel = np.ascontiguousarray(item["mel"], dtype=np.float32)
            feeds = {"audio_signal": mel[None], "length": np.asarray([mel.shape[1]], dtype=np.int64)}
            anchor_out = anchor.run(output_names, feeds)
            sibling_out = sibling.run(output_names, feeds)
            row = {"key": item["key"], "layers": {}}
            for li, (a_arr, s_arr) in enumerate(zip(anchor_out, sibling_out)):
                a = _frame_matrix(a_arr)
                s = _frame_matrix(s_arr)
                n = min(a.shape[0], s.shape[0])
                if n < 2:
                    raise ValueError(f"too few aligned activation frames for {item['key']} layer {li}: {n}")
                label = "post_encoder" if li == 24 else str(li)
                row["layers"][label] = {"anchor_frames": int(a.shape[0]), "sibling_frames": int(s.shape[0]), "used_prefix_frames": int(n)}
                stats[li].update(s[:n], a[:n])
            clip_rows.append(row)
            print(f"[exp21] activation {index + 1}/{len(mels)} {item['key']} frames={row['layers']['post_encoder']['used_prefix_frames']}", flush=True)
        lock_wait_s = float(lock.wait_s)
        del anchor, sibling, anchor_out, sibling_out

    cka_per_layer = {}
    for li, stat in enumerate(stats):
        label = "post_encoder" if li == 24 else str(li)
        cka_per_layer[label] = float(stat.linear_cka())
    layer_values = [cka_per_layer[str(i)] for i in range(24)]
    procrustes = {str(layer): float(stats[layer].procrustes_residual_mse()) for layer in PROBE_LAYERS}
    return {
        "status": "MEASURED", "engine": "onnxruntime.CPUExecutionProvider",
        "n_clips": len(mels), "dataset": "Libri90 first 20 in metadata order" if len(mels) == 20 else "Libri90 prefix",
        "normalization": "exp1a raw log-mel loader + utterance per-feature normalization",
        "alignment": "same clip/layer; prefix frames up to min(T_anchor,T_sibling); all aligned frames used",
        "lock_wait_s": lock_wait_s, "clips": clip_rows,
        "linear_cka": {
            "definition": "feature-centered linear CKA over pooled aligned frames from all clips",
            "per_layer": cka_per_layer,
            "layer_mean": float(np.mean(layer_values)), "layer_median": float(np.median(layer_values)),
            "layer_min": float(np.min(layer_values)), "layer_max": float(np.max(layer_values)),
        },
        "procrustes_residual_mse": {
            "definition": "uncentered min_Q ||H_sib Q-H_anchor||_F^2/||H_anchor||_F^2; Q orthogonal",
            "per_layer": procrustes,
        },
    }


def _json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _encoder_config(config_bytes: bytes) -> dict:
    import yaml
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    return dict(config.get("encoder") or {})


def _plan_graft_verdicts(sibling_name: str, shapes: dict, cosines: dict, vocab_pct: float,
                         activation: dict, encoder_config: dict, same_piece_inventory: bool = False) -> dict:
    cka_mean = ((activation.get("linear_cka") or {}).get("layer_mean") if activation.get("status") == "MEASURED" else None)
    pooled_cos = cosines.get("pooled_median")
    layers_exact = shapes["groups"]["layers"]["n_exact"] == shapes["groups"]["layers"]["n_union"]
    pre_encode_exact = shapes["groups"]["pre_encode"]["n_exact"] == shapes["groups"]["pre_encode"]["n_union"]
    dwconv_complete = all(cosines["per_layer"][str(i)]["DWConv"] is not None for i in range(24))
    g1_cos_values = [cosines["summary"][name]["median"] for name in ("FFN1", "FFN2", "pw1", "pw2")]
    g1_cos = float(np.mean([x for x in g1_cos_values if x is not None])) if any(x is not None for x in g1_cos_values) else None
    g1_basin = bool((g1_cos is not None and g1_cos > 0.30) or (cka_mean is not None and cka_mean > 0.85))
    procrustes_values = list(((activation.get("procrustes_residual_mse") or {}).get("per_layer") or {}).values())
    tokenizer_bridge = vocab_pct >= 98.0 or same_piece_inventory
    g2_ready = activation.get("status") == "MEASURED" and tokenizer_bridge and len(procrustes_values) == len(PROBE_LAYERS)
    architecture_g4 = (
        encoder_config.get("self_attention_model") == "rel_pos" and int(encoder_config.get("n_layers") or 0) == 24
        and int(encoder_config.get("d_model") or 0) == 1024 and int(encoder_config.get("conv_kernel_size") or 0) == 9
        and int(encoder_config.get("feat_in") or 0) == 128
    )
    g1_shapes = bool(pre_encode_exact and dwconv_complete)
    g1_direct = bool(sibling_name.startswith("nemotron-") and g1_basin and g1_shapes)
    g1_hybrid = bool(sibling_name.startswith("nemotron-") and cka_mean is not None and cka_mean > 0.80 and g1_shapes)
    return {
        "G1_causal_pre_encode_dwconv": {
            "unlocked": bool(g1_direct or g1_hybrid), "direct_transplant_unlocked": g1_direct,
            "hybrid_channel_aligned_unlocked": g1_hybrid,
            "applicable_sibling": sibling_name.startswith("nemotron-"),
            "plan_threshold": "direct: mean median cos(FFN1,FFN2,pw1,pw2)>0.30 OR layer-mean CKA>0.85; hybrid: CKA>0.80; both need exact pre_encode/DWConv shapes",
            "cosine_metric": g1_cos, "cka_layer_mean": cka_mean,
            "pre_encode_exact": pre_encode_exact, "dwconv_all_layers_present": dwconv_complete,
        },
        "G2_procrustes_stream_encoder_tdt_head": {
            "unlocked": bool(g2_ready), "plan_threshold": "measured Procrustes diagnostics plus tokenizer exact-ID match>=98% OR a complete unique piece-inventory row map",
            "vocab_exact_match_pct": vocab_pct, "same_piece_inventory": same_piece_inventory,
            "direct_head_attach_viable": vocab_pct >= 98.0,
            "requires_joint_output_row_map": bool(vocab_pct < 98.0 and same_piece_inventory),
            "layer23_residual_mse": ((activation.get("procrustes_residual_mse") or {}).get("per_layer") or {}).get("23"),
            "note": "Unlocks Step 2.2 fitting/evaluation, not an accuracy claim; final graft must pass the Phase 2 WER/latency gate.",
        },
        "G3_depth_scheduled_weight_merge": {
            "unlocked": bool(pooled_cos is not None and pooled_cos > 0.35 and shapes["all_exact"] and vocab_pct >= 98.0),
            "plan_threshold": "pooled median weight cos>0.35; all compared pre_encode/layers/dec_rnn/joint shapes exact; tokenizer>=98% for full-model/head merge",
            "pooled_median_cos": pooled_cos, "layers_exact": layers_exact, "all_shapes_exact": shapes["all_exact"],
            "otherwise": "Git Re-Basin/permutation matching and loss-barrier verification required first",
        },
        "G4_unified_cache_aware": {
            "unlocked": bool(sibling_name.startswith("parakeet-unified-") and architecture_g4),
            "applicable_sibling": sibling_name.startswith("parakeet-unified-"),
            "architecture_compatible_with_frost_patcher": architecture_g4,
            "required_config": {"self_attention_model": "rel_pos", "n_layers": 24, "d_model": 1024, "conv_kernel_size": 9, "feat_in": 128},
            "note": "Architecture unlock only; exact streaming parity and recompute speedup remain Step 2.2 evaluation items.",
        },
    }


def _top_verdicts(shapes: dict, cosines: dict, vocab_pct: float, activation: dict) -> dict:
    pooled_cos = cosines.get("pooled_median")
    cka_mean = ((activation.get("linear_cka") or {}).get("layer_mean") if activation.get("status") == "MEASURED" else None)
    weight_basin = pooled_cos is not None and pooled_cos > 0.50
    activation_basin = cka_mean is not None and cka_mean > 0.85
    layers_exact = shapes["groups"]["layers"]["n_exact"] == shapes["groups"]["layers"]["n_union"]
    same_basin = bool(weight_basin or activation_basin)
    return {
        "same_basin": same_basin,
        "direct_merge_viable": bool(weight_basin and shapes["all_exact"] and vocab_pct >= 98.0),
        "transplant_viable": bool(same_basin and layers_exact),
        "needs_procrustes": bool(not weight_basin),
        "vocab_exact_match_pct": float(vocab_pct),
        "criteria": {
            "same_basin": "pooled median per-layer/component weight cos>0.50 OR layer-mean activation Linear CKA>0.85",
            "direct_merge_viable": "weight-basin criterion AND all compared pre_encode/layers/dec_rnn/joint shapes exact AND vocab>=98%; CKA alone never authorizes weight averaging",
            "transplant_viable": "same_basin AND exact layer shapes; individual graft prerequisites are listed separately",
            "needs_procrustes": "weight-basin criterion not met",
        },
        "evidence": {"pooled_median_weight_cos": pooled_cos, "layer_mean_cka": cka_mean,
                     "weight_basin": weight_basin, "activation_basin": activation_basin, "layers_exact": layers_exact,
                     "all_shapes_exact": shapes["all_exact"]},
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sibling", choices=sorted(SIBLINGS), required=True)
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--skip-activation", action="store_true")
    ap.add_argument("--skip-activation-reason", default="--skip-activation supplied; no ORT inference attempted")
    ap.add_argument("--reuse-weight-results", action="store_true",
                    help="reuse tokenizer/shape/cosine fields from the output JSON and rerun only activation preparation")
    ap.add_argument("--remote-sibling", action="store_true",
                    help="do not write a checkpoint; random-access tensors and keep only one derived sibling ONNX on disk")
    ap.add_argument("--validate-anchor", action="store_true", help="prove exact reconstruction of every anchor encoder tensor")
    ap.add_argument("--out-json", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import gc
    import importlib.util
    import shutil
    import onnx
    from huggingface_hub import HfApi, hf_hub_download

    sibling_name = str(args.sibling)
    requested_repo = SIBLINGS[sibling_name]
    api = HfApi()
    repo_resolution = {"requested": requested_repo, "search_used": None}
    try:
        info = api.model_info(requested_repo, files_metadata=True)
    except Exception as exc:
        candidates = list(api.list_models(search=requested_repo.split("/")[-1], limit=20))
        exact = [m.id for m in candidates if m.id.lower() == requested_repo.lower()]
        nvidia = [m.id for m in candidates if m.id.startswith("nvidia/") and sibling_name in m.id]
        resolved = (exact or nvidia or [None])[0]
        if resolved is None:
            raise RuntimeError(f"HF repo {requested_repo} failed ({exc!r}) and no matching search result exists")
        repo_resolution["search_used"] = [m.id for m in candidates]
        info = api.model_info(resolved, files_metadata=True)
    repo = str(info.id)
    repo_resolution.update({
        "resolved": repo, "sha": str(info.sha), "api_verified": True,
        "files": [{"name": s.rfilename, "size": int(s.size) if s.size is not None else None} for s in info.siblings],
        "provided_onnx_files": [s.rfilename for s in info.siblings if s.rfilename.lower().endswith(".onnx")],
    })
    nemo_files = [s for s in info.siblings if s.rfilename.endswith(".nemo")]
    if len(nemo_files) != 1:
        raise RuntimeError(f"expected one .nemo in {repo}, got {[s.rfilename for s in nemo_files]}")
    nemo_name = str(nemo_files[0].rfilename)
    free_before = shutil.disk_usage("C:/").free / 2**30
    print(f"[exp21] C: free before {sibling_name}: {free_before:.3f} GiB", flush=True)
    if free_before < 3.5 and not args.remote_sibling:
        raise RuntimeError(f"disk guard: C: free {free_before:.3f} GiB < 3.5 GiB")
    memory_only = bool(args.remote_sibling and free_before < 2.48)
    if args.remote_sibling and free_before < 0.2:
        raise RuntimeError(f"remote memory-only mode needs 0.2 GiB free for interpreter operation; free={free_before:.3f} GiB")

    download_dir = LINEAGE_TMP / "downloads" / sibling_name
    model_dir = LINEAGE_TMP / "models"
    download_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    sibling_nemo = None
    anchor_activation_payload = None
    sibling_activation_payload = None
    anchor_activation = model_dir / "anchor_activation.onnx"
    sibling_activation = model_dir / f"{sibling_name}_activation.onnx"
    out_json = Path(args.out_json) if args.out_json else ROOT / "results" / f"wave16_lineage_{sibling_name}.json"
    anchor_source = "hf://models/nvidia/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo"
    result = {
        "experiment_id": "exp21_lineage_probe", "step": "2.1", "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "anchor": {"repo": "nvidia/parakeet-tdt-0.6b-v2", "local_int8": "models-native/parakeet06b-v2",
                   "weight_source": "local int8 ONNX for cosines/activations; remote random-access .nemo only for tokenizer/shapes and tiny raw DWConv tensors"},
        "sibling": repo_resolution,
        "runtime": {"torch_available": bool(importlib.util.find_spec("torch")),
                    "weight_reader": "safe read-only pickle metadata + PyTorch ZIP tensor bytes; no NeMo/torch import"},
        "disk": {"free_gib_before_download": free_before, "rule_gib": 3.5,
                 "source_mode": "remote_random_access_no_checkpoint_file" if args.remote_sibling else "one_local_checkpoint",
                 "remote_mode_min_free_gib_for_disk_onnx": 2.48 if args.remote_sibling else None,
                 "memory_only_no_derived_file": memory_only},
        "activation": not_measured("not run yet"),
    }
    anchor = sibling = None
    try:
        if args.remote_sibling:
            sibling_source = f"hf://models/{repo}/{nemo_name}"
            result["disk"]["checkpoint_file_written"] = False
        else:
            sibling_nemo = Path(hf_hub_download(repo, nemo_name, local_dir=str(download_dir)))
            sibling_source = str(sibling_nemo)
            result["disk"]["downloaded_file"] = str(sibling_nemo)
            result["disk"]["downloaded_bytes"] = int(sibling_nemo.stat().st_size)
        anchor = NemoCheckpoint(anchor_source)
        sibling = NemoCheckpoint(sibling_source)
        result["tokenizer"] = tokenizer_overlap(anchor.tokenizer_bytes, sibling.tokenizer_bytes, 1024)
        result["parameter_shapes"] = shape_diff(anchor, sibling)
        result["sibling_encoder_config"] = _encoder_config(sibling.config_bytes)
        print(f"[exp21] {sibling_name}: tokenizer={result['tokenizer']['exact_match_pct']}% shapes_all_exact={result['parameter_shapes']['all_exact']}", flush=True)
        if args.reuse_weight_results:
            previous = json.loads(out_json.read_text(encoding="utf-8"))
            if previous.get("sibling", {}).get("resolved") != repo or previous.get("weight_cosines", {}).get("status") != "MEASURED":
                raise ValueError(f"no compatible measured weight cosines to reuse in {out_json}")
            result["weight_cosines"] = previous["weight_cosines"]
            result["weight_cosines_reused_from"] = str(out_json)
        else:
            result["weight_cosines"] = weight_cosines(
                anchor, sibling, ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx")
        print(f"[exp21] {sibling_name}: pooled median weight cos={result['weight_cosines']['pooled_median']:.6f}", flush=True)
        vocab_pct = float(result["tokenizer"]["exact_match_pct"])
        result["verdicts"] = _top_verdicts(result["parameter_shapes"], result["weight_cosines"], vocab_pct, result["activation"])
        result["grafts"] = _plan_graft_verdicts(sibling_name, result["parameter_shapes"], result["weight_cosines"], vocab_pct,
                                                result["activation"], result["sibling_encoder_config"], result["tokenizer"]["same_piece_inventory"])
        _json_write(out_json, result)  # required extracted artifacts are saved before weight deletion

        if args.skip_activation:
            result["activation"] = not_measured(str(args.skip_activation_reason))
        else:
            anchor_path = ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx"
            anchor_model = onnx.load(str(anchor_path), load_external_data=False)
            if args.validate_anchor:
                validation_cache = LINEAGE_TMP / "anchor_reconstruction.json"
                if validation_cache.exists():
                    result["anchor_reconstruction"] = json.loads(validation_cache.read_text(encoding="utf-8"))
                    result["anchor_reconstruction"]["loaded_from_cache"] = True
                else:
                    result["anchor_reconstruction"] = patch_encoder_model(anchor_model, anchor, validate_against_original=True)
                    validation_cache.write_text(json.dumps(result["anchor_reconstruction"], indent=1), encoding="utf-8")
                print(f"[exp21] anchor reconstruction exact={result['anchor_reconstruction']['quantized_value_exact_pct']}% "
                      f"float_max_abs={result['anchor_reconstruction']['float_max_abs_diff']}", flush=True)
            if not args.remote_sibling:
                add_activation_outputs(anchor_model)
                onnx.save(anchor_model, str(anchor_activation))
            del anchor_model
            gc.collect()

            sibling_model = onnx.load(str(anchor_path), load_external_data=False)
            result["sibling_weight_injection"] = patch_encoder_model(sibling_model, sibling)
            # Release remote readers and memory-mapped/protobuf temporaries before
            # serializing the ~650 MB graph (peak RAM is tight on this machine).
            sibling.close()
            sibling = None
            anchor.close()
            anchor = None
            add_activation_outputs(sibling_model)
            gc.collect()
            if memory_only:
                sibling_activation_payload = sibling_model.SerializeToString()
            else:
                onnx.save(sibling_model, str(sibling_activation))
            del sibling_model
            gc.collect()
            if args.remote_sibling:
                # Disk mode keeps only one derived >0.6 GB ONNX; memory-only mode
                # writes none and keeps the serialized anchor graph in RAM.
                anchor_model = onnx.load(str(anchor_path), load_external_data=False)
                add_activation_outputs(anchor_model)
                anchor_activation_payload = anchor_model.SerializeToString()
                del anchor_model
                gc.collect()
            result["activation_inference"] = {
                "anchor": "local encoder.int8.onnx with 24 norm_out tensors exposed as extra outputs" + (" (serialized in memory in remote mode)" if args.remote_sibling else ""),
                "sibling": "original fp32 .nemo encoder weights injected into the full-context anchor int8 ONNX topology; MatMul weights transposed, uint8 min/max requantized, BatchNorm folded into DWConv (eps=1e-5), all sibling linear/conv biases inserted, and NeMo xscaling applied after pre_encode when configured",
                "xscaling_source": "NeMo RelPositionalEncoding.forward multiplies x by sqrt(d_model), not pos_emb; https://github.com/NVIDIA-NeMo/Speech/blob/fa60262c18fc7a41f70626ddc7c88ab05da1c644/nemo/collections/asr/parts/submodules/multi_head_attention.py",
                "scope": "actual offline/full-context encoder activations with sibling bias/xscale semantics, not a claim of native cache-aware streaming parity",
                "derived_sibling_onnx_in_memory_only": memory_only, 
                "tokenizer_and_weight_artifacts_saved_before_nemo_delete": str(out_json),
            }
            # Close and delete the downloaded checkpoint before entering ORT.
            if sibling is not None:
                sibling.close()
                sibling = None
            if anchor is not None:
                anchor.close()
                anchor = None
            shutil.rmtree(download_dir, ignore_errors=True)
            if sibling_nemo is not None:
                result["disk"]["downloaded_weights_deleted"] = not sibling_nemo.exists()
            else:
                result["disk"]["downloaded_weights_deleted"] = "NOT_APPLICABLE_NO_CHECKPOINT_FILE"
            mels = load_libri90_mels(args.clips)
            try:
                anchor_activation_source = anchor_activation_payload if args.remote_sibling else anchor_activation
                sibling_activation_source = sibling_activation_payload if memory_only else sibling_activation
                result["activation"] = run_activation_alignment(anchor_activation_source, sibling_activation_source, mels, threads=args.threads)
            except Exception as exc:
                result["activation"] = not_measured(f"ORT/common-topology activation run failed: {type(exc).__name__}: {exc}")
                print(f"[exp21] activation NOT_MEASURED: {exc}", flush=True)
        result["verdicts"] = _top_verdicts(result["parameter_shapes"], result["weight_cosines"], vocab_pct, result["activation"])
        result["grafts"] = _plan_graft_verdicts(sibling_name, result["parameter_shapes"], result["weight_cosines"], vocab_pct,
                                                result["activation"], result["sibling_encoder_config"], result["tokenizer"]["same_piece_inventory"])
        if sibling is not None:
            sibling.close()
            sibling = None
        if anchor is not None:
            anchor.close()
            anchor = None
        if sibling_nemo is not None:
            shutil.rmtree(download_dir, ignore_errors=True)
            result["disk"]["downloaded_weights_deleted"] = not sibling_nemo.exists()
        elif args.remote_sibling:
            result["disk"]["downloaded_weights_deleted"] = "NOT_APPLICABLE_NO_CHECKPOINT_FILE"
        for path in (anchor_activation, sibling_activation):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(f"[exp21] warning: temporary model cleanup deferred: {path}: {exc}", file=sys.stderr)
        result["disk"]["free_gib_after_cleanup"] = shutil.disk_usage("C:/").free / 2**30
        _json_write(out_json, result)
        print(f"[exp21] wrote {out_json}", flush=True)
        return 0
    except Exception as exc:
        if "weight_cosines" in result:
            result["activation"] = not_measured(f"probe aborted before activation completion: {type(exc).__name__}: {exc}")
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            vocab_pct = float(result["tokenizer"]["exact_match_pct"])
            result["verdicts"] = _top_verdicts(result["parameter_shapes"], result["weight_cosines"], vocab_pct, result["activation"])
            result["grafts"] = _plan_graft_verdicts(sibling_name, result["parameter_shapes"], result["weight_cosines"], vocab_pct,
                                                    result["activation"], result["sibling_encoder_config"], result["tokenizer"]["same_piece_inventory"])
            _json_write(out_json, result)
            print(f"[exp21] activation NOT_MEASURED; wrote {out_json}: {exc}", file=sys.stderr, flush=True)
            return 1
        raise
    finally:
        if sibling is not None:
            sibling.close()
        if anchor is not None:
            anchor.close()
        if sibling_nemo is not None and sibling_nemo.exists():
            shutil.rmtree(download_dir, ignore_errors=True)
        for path in (anchor_activation, sibling_activation):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                # ORT can retain a Windows mapping until interpreter shutdown; a
                # later run removes the temporary derivative before recreating it.
                print(f"[exp21] warning: temporary model still mapped: {path}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
