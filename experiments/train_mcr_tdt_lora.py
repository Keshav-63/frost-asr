#!/usr/bin/env python3
"""FENCED Phase 5: Parakeet-TDT LoRA conversion with mode-consistency KD.

This is an implementation of the *FROST Phase 5 adaptation*, not a claim that
arXiv:2604.19079 trained a frozen-teacher TDT student.  The paper trains shared
RNNT parameters in offline and streaming modes and applies RNNT joint KL.
Here, by the master plan's explicit design, a frozen full-context Parakeet-TDT
teacher supervises a dynamic-chunk student, with an additional encoder cosine
term, TDT task loss, and temperature-scaled KL.

Primary sources checked on 2026-12-23:
  * https://arxiv.org/html/2604.19079
  * https://huggingface.co/nvidia/parakeet-unified-en-0.6b/blob/main/README.md
  * NeMo Speech source, commit fa60262c18fc7a41f70626ddc7c88ab05da1c644

The paper's own sampling grid is L=[70], C=[1,2,7,13],
R=[0,1,2,3,5,7,13,26].  The default grid below is instead the plan-required
L=[70,128], Q=[2,4,7,14], R=[0,1,2,4,6].  Q/R/L are frames after x8
subsampling (80 ms/frame).  The paper shares non-causal x8 subsampling between
modes; that is also our default.  Optional causal pre_encode is a plan variant.

No model is loaded and no training is attempted by --dry-run.  Real training
requires CUDA and an explicit phase5_opt_in.  See
 docs/wave16_single_model/mcr_lora_blueprint.md for the remaining GPU gates.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

try:  # NumPy-only unit tests and dry-run must work without PyTorch.
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # pragma: no cover - exercised on the delivery machine.
    torch = None
    F = None
    nn = None


PAPER_URL = "https://arxiv.org/html/2604.19079"
MODEL_CARD_URL = "https://huggingface.co/nvidia/parakeet-unified-en-0.6b/blob/main/README.md"
NEMO_SOURCE_COMMIT = "fa60262c18fc7a41f70626ddc7c88ab05da1c644"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "mcr_tdt_lora_example.yaml"

DEFAULT_CONFIG: dict[str, Any] = {
    "runtime": {
        "seed": 20261223,
        "phase5_opt_in": False,
        "device": "cuda",
        "precision": "bf16",
        "output_dir": "results/wave16_mcr_tdt_lora",
    },
    "model": {
        "pretrained_name": "nvidia/parakeet-tdt-0.6b-v2",
        "local_path": None,
        "expected_layers": 24,
        "expected_conv_kernel": 9,
        "expected_joint_outputs": 1030,
        "expected_tdt_extra_outputs": 5,
    },
    "conversion": {
        "chunk_sizes": [2, 4, 7, 14],
        "right_contexts": [0, 1, 2, 4, 6],
        "left_contexts": [70, 128],
        "offline_probability": 0.20,
        "conv_mode": "dynamic",  # dynamic | causal; offline batches always use original convolution.
        "causal_pre_encode": False,
        "train_pre_encode": False,
    },
    "lora": {
        "rank": 32,
        "alpha": 64.0,
        "dropout": 0.0,
        "include_feed_forward": True,
    },
    "loss": {
        "lambda_enc": 2.0,
        "lambda_kd": 1.0,
        "temperature": 1.5,
        "kd_rescale_t_squared": True,
        "kd_positions_per_chunk": 4096,
        "eps": 1.0e-8,
    },
    "optim": {
        "learning_rate": 2.0e-4,
        "weight_decay": 0.0,
        "betas": [0.9, 0.999],
        "adam_eps": 1.0e-8,
        "max_steps": 20000,
        "warmup_fraction": 0.10,
        "min_lr_fraction": 0.0,
        "grad_clip": 1.0,
        "grad_accum_steps": 1,
        "unfreeze_joint_last_steps": 0,
        "log_every_steps": 10,
        "checkpoint_every_steps": 1000,
        "validate_every_steps": 1000,
        "validation_batches": 8,
    },
    "data": {
        "train_manifests": [],
        "validation_manifests": [],
        "batch_size": 1,
        "validation_batch_size": 1,
        "num_workers": 4,
        "pin_memory": True,
        "use_lhotse": False,
        "min_duration": 0.1,
        "max_duration": 20.0,
        "trim": False,
        "spec_augment": True,
        "teacher_pseudo_labels": False,
        "pseudo_label_only_missing": True,
        "pseudo_label_batch_size": 16,
    },
    "export": {
        "merge_at_end": True,
        "merged_nemo": "results/wave16_mcr_tdt_lora/parakeet_tdt_mcr_merged.nemo",
        "onnx_dir": None,
        "dynamic_int8": True,
    },
}


# ---------------------------------------------------------------------------
# Configuration and plan-level geometry (NumPy-only; imported by unit tests).
# ---------------------------------------------------------------------------


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key not in out:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(value, Mapping) and isinstance(out[key], Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load YAML and strictly merge it over the documented defaults."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is a repo dependency in practice.
        raise RuntimeError("PyYAML is required to read the MCR configuration") from exc
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Configuration root must be a mapping: {cfg_path}")
    cfg = _deep_merge(DEFAULT_CONFIG, raw)
    validate_config(cfg)
    cfg["runtime"]["config_path"] = str(cfg_path.resolve())
    return cfg


def validate_config(cfg: Mapping[str, Any]) -> None:
    conv = cfg["conversion"]
    if not conv["chunk_sizes"] or any(int(q) < 1 for q in conv["chunk_sizes"]):
        raise ValueError("chunk_sizes must contain positive encoder-frame counts")
    if not conv["right_contexts"] or any(int(r) < 0 for r in conv["right_contexts"]):
        raise ValueError("right_contexts must contain non-negative encoder-frame counts")
    if not conv["left_contexts"] or any(int(left) < 0 for left in conv["left_contexts"]):
        raise ValueError("left_contexts must contain non-negative encoder-frame counts")
    if not 0.0 <= float(conv["offline_probability"]) <= 1.0:
        raise ValueError("offline_probability must be in [0,1]")
    if conv["conv_mode"] not in {"dynamic", "causal"}:
        raise ValueError("conversion.conv_mode must be 'dynamic' or 'causal'")
    if conv["causal_pre_encode"] and cfg["export"]["merge_at_end"]:
        raise ValueError("custom causal pre_encode requires export.merge_at_end=false; merged .nemo save is not implemented")
    if int(cfg["lora"]["rank"]) < 1 or float(cfg["lora"]["alpha"]) <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0.0 <= float(cfg["lora"]["dropout"]) < 1.0:
        raise ValueError("LoRA dropout must be in [0,1)")
    if float(cfg["loss"]["temperature"]) <= 0:
        raise ValueError("KD temperature must be positive")
    if int(cfg["loss"]["kd_positions_per_chunk"]) < 1:
        raise ValueError("kd_positions_per_chunk must be positive")
    if int(cfg["optim"]["max_steps"]) < 1 or int(cfg["optim"]["grad_accum_steps"]) < 1:
        raise ValueError("max_steps and grad_accum_steps must be positive")
    if not 0.0 <= float(cfg["optim"]["warmup_fraction"]) < 1.0:
        raise ValueError("warmup_fraction must be in [0,1)")
    if cfg["runtime"]["precision"] not in {"bf16", "fp16", "fp32"}:
        raise ValueError("runtime.precision must be bf16, fp16, or fp32")
    if int(cfg["data"]["batch_size"]) < 1:
        raise ValueError("data.batch_size must be positive")


@dataclass(frozen=True)
class ChunkSpec:
    """One mode sampled per batch; Q/R/L are 80 ms encoder frames."""

    chunk_size: int
    right_context: int
    left_context: int
    offline: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size < 1 or self.right_context < 0 or self.left_context < 0:
            raise ValueError("Invalid chunk geometry")

    @property
    def attention_context(self) -> list[int]:
        return [-1, -1] if self.offline else [self.left_context, self.chunk_size, self.right_context]

    @property
    def latency_ms(self) -> float | None:
        """Paper convention C+R; shared non-causal pre_encode lag is separate."""
        return None if self.offline else 80.0 * (self.chunk_size + self.right_context)


class ChunkSampler:
    """Independent per-batch mode sampling with exact offline probability p."""

    def __init__(self, conversion_config: Mapping[str, Any], seed: int):
        self.chunk_sizes = tuple(int(v) for v in conversion_config["chunk_sizes"])
        self.right_contexts = tuple(int(v) for v in conversion_config["right_contexts"])
        self.left_contexts = tuple(int(v) for v in conversion_config["left_contexts"])
        self.offline_probability = float(conversion_config["offline_probability"])
        self.rng = np.random.default_rng(seed)

    def sample(self) -> ChunkSpec:
        if self.rng.random() < self.offline_probability:
            return ChunkSpec(1, 0, 0, offline=True)
        return ChunkSpec(
            chunk_size=int(self.rng.choice(self.chunk_sizes)),
            right_context=int(self.rng.choice(self.right_contexts)),
            left_context=int(self.rng.choice(self.left_contexts)),
            offline=False,
        )

    def state_dict(self) -> dict[str, Any]:
        return self.rng.bit_generator.state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = copy.deepcopy(dict(state))


def chunk_attention_mask_numpy(
    max_frames: int,
    spec: ChunkSpec,
    lengths: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Return NeMo-convention *allowed* masks [B,T(query),T(key)].

    Every query in chunk c sees keys from max(0,cQ-L) through
    min(T-1,cQ+Q-1+R).  Thus all frames inside the current chunk are visible,
    including within-chunk future frames, but no key beyond R frames past the
    chunk boundary is visible.  Left history is allowed.  Padded queries and
    keys are false, matching NeMo's final padding conjunction.
    """
    if max_frames < 1:
        raise ValueError("max_frames must be positive")
    if lengths is None:
        lengths = [max_frames]
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    if lengths_arr.ndim != 1 or lengths_arr.size < 1:
        raise ValueError("lengths must be a non-empty rank-1 sequence")
    if np.any(lengths_arr < 0) or np.any(lengths_arr > max_frames):
        raise ValueError("lengths outside [0,max_frames]")
    t = np.arange(max_frames, dtype=np.int64)
    if spec.offline:
        allow = np.ones((max_frames, max_frames), dtype=bool)
    else:
        chunk_start = (t // spec.chunk_size) * spec.chunk_size
        lower = np.maximum(0, chunk_start - spec.left_context)
        upper = np.minimum(max_frames - 1, chunk_start + spec.chunk_size - 1 + spec.right_context)
        allow = (t[None, :] >= lower[:, None]) & (t[None, :] <= upper[:, None])
    allow = np.broadcast_to(allow, (lengths_arr.size, max_frames, max_frames)).copy()
    valid = t[None, :] < lengths_arr[:, None]
    allow &= valid[:, :, None] & valid[:, None, :]
    return allow


def _depthwise_weight_3d(weight: np.ndarray) -> np.ndarray:
    w = np.asarray(weight)
    if w.ndim == 3 and w.shape[1] == 1:
        return w
    if w.ndim == 2:
        return w[:, None, :]
    raise ValueError("depthwise weight must have shape [C,1,K] or [C,K]")


def depthwise_conv_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    mode: str = "offline",
    chunk_size: int = 1,
) -> np.ndarray:
    """Reference same-stride depthwise cross-correlation for [B,C,T] input.

    ``offline`` is the original symmetric K=2h+1 convolution. ``dynamic``
    permits h future taps only inside each Q-frame chunk and always permits h
    past taps (including across the left chunk boundary). ``causal`` permits
    no future taps. Padding is zero, as in NeMo CausalConv1D.
    """
    x = np.asarray(x)
    w = _depthwise_weight_3d(weight)
    if x.ndim != 3:
        raise ValueError("x must have shape [B,C,T]")
    batch, channels, frames = x.shape
    if w.shape[0] != channels or w.shape[2] < 1 or w.shape[2] % 2 != 1:
        raise ValueError("expected an odd depthwise kernel with C channels")
    if mode not in {"offline", "dynamic", "causal"}:
        raise ValueError("mode must be offline, dynamic, or causal")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    b = np.zeros((channels,), dtype=x.dtype) if bias is None else np.asarray(bias)
    if b.shape != (channels,):
        raise ValueError("bias must have shape [C]")
    kernel = w.shape[2]
    half = kernel // 2
    out = np.zeros_like(x)

    if mode == "causal":
        spans = [(0, frames, kernel - 1, 0)]
    elif mode == "offline":
        spans = [(0, frames, half, half)]
    else:
        spans = [(start, min(frames, start + chunk_size), half, half)
                 for start in range(0, frames, chunk_size)]

    for start, end, left_pad, right_pad in spans:
        # Dynamic chunks retain real left history, unlike zero-padding each chunk.
        source_start = max(0, start - left_pad) if mode == "dynamic" else start
        segment = x[:, :, source_start:end]
        missing_left = left_pad - (start - source_start)
        segment = np.pad(segment, ((0, 0), (0, 0), (missing_left, right_pad)))
        count = end - start
        for tap in range(kernel):
            out[:, :, start:end] += segment[:, :, tap:tap + count] * w[None, :, 0, tap, None]
        out[:, :, start:end] += b[None, :, None]
    return out


def dynamic_chunk_pack_geometry_numpy(frames: int, chunk_size: int, kernel_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expose the packed Torch implementation's gather geometry for CPU tests.

    Returns chunk starts, source indices [N,Q+K-1], and the valid-source mask.
    The mask deliberately excludes future indices at or after each chunk end.
    """
    if frames < 1 or chunk_size < 1 or kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("invalid packed dynamic-chunk geometry")
    half = kernel_size // 2
    starts = np.arange(0, frames, chunk_size, dtype=np.int64)
    offsets = np.arange(-half, chunk_size + half, dtype=np.int64)
    indices = starts[:, None] + offsets[None, :]
    chunk_ends = np.minimum(starts + chunk_size, frames)
    valid = (indices >= 0) & (indices < chunk_ends[:, None])
    return starts, indices, valid


def merge_lora_numpy(base_weight: np.ndarray, lora_a: np.ndarray, lora_b: np.ndarray,
                     alpha: float, rank: int | None = None) -> np.ndarray:
    """W_merged = W_base + (alpha/r) B @ A; A=[r,in], B=[out,r]."""
    base = np.asarray(base_weight)
    a = np.asarray(lora_a)
    b = np.asarray(lora_b)
    r = a.shape[0] if rank is None else int(rank)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r:
        raise ValueError("invalid LoRA ranks")
    if base.shape != (b.shape[0], a.shape[1]):
        raise ValueError("base/LoRA shapes do not align")
    if r < 1 or not math.isfinite(float(alpha)):
        raise ValueError("rank must be positive and alpha finite")
    delta = (float(alpha) / r) * (b @ a)
    return base + delta.astype(base.dtype, copy=False)


def lora_linear_numpy(x: np.ndarray, base_weight: np.ndarray, lora_a: np.ndarray,
                      lora_b: np.ndarray, alpha: float, bias: np.ndarray | None = None) -> np.ndarray:
    """Unmerged LoRA linear reference, with x's last axis as input features."""
    base_out = np.asarray(x) @ np.asarray(base_weight).T
    if bias is not None:
        base_out = base_out + np.asarray(bias)
    delta = (np.asarray(x) @ np.asarray(lora_a).T) @ np.asarray(lora_b).T
    return base_out + (float(alpha) / np.asarray(lora_a).shape[0]) * delta


def cosine_loss_numpy(student: np.ndarray, teacher: np.ndarray,
                      lengths: Sequence[int] | None = None, eps: float = 1e-8) -> float:
    """Mean 1-cosine over valid [B,T,D] encoder positions; teacher is constant."""
    s = np.asarray(student, dtype=np.float64)
    t = np.asarray(teacher, dtype=np.float64)
    if s.shape != t.shape or s.ndim != 3:
        raise ValueError("student/teacher must both have shape [B,T,D]")
    if lengths is None:
        lengths = [s.shape[1]] * s.shape[0]
    valid = np.arange(s.shape[1])[None, :] < np.asarray(lengths)[:, None]
    numerator = np.sum(s * t, axis=-1)
    denominator = np.linalg.norm(s, axis=-1) * np.linalg.norm(t, axis=-1)
    cosine = numerator / np.maximum(denominator, eps)
    if not np.any(valid):
        return 0.0
    return float(np.mean(1.0 - cosine[valid]))


def lattice_mask_numpy(batch: int, max_time: int, max_label_slots: int,
                       encoded_lengths: Sequence[int], target_lengths: Sequence[int]) -> np.ndarray:
    """Valid RNNT/TDT lattice positions t<T and u<=U (U+1 decoder slots)."""
    if len(encoded_lengths) != batch or len(target_lengths) != batch:
        raise ValueError("length batch mismatch")
    mask = np.zeros((batch, max_time, max_label_slots), dtype=bool)
    for i, (src, tgt) in enumerate(zip(encoded_lengths, target_lengths)):
        if src < 0 or src > max_time or tgt < 0 or tgt + 1 > max_label_slots:
            raise ValueError("invalid source/target lengths")
        mask[i, :src, :tgt + 1] = True
    return mask


def joint_kl_numpy(teacher_logits: np.ndarray, student_logits: np.ndarray, *,
                   temperature: float = 1.5, lattice_mask: np.ndarray | None = None,
                   rescale_t_squared: bool = True) -> float:
    """Mean KL(teacher||student) over valid full joint distributions."""
    teacher = np.asarray(teacher_logits, dtype=np.float64)
    student = np.asarray(student_logits, dtype=np.float64)
    if teacher.shape != student.shape or teacher.ndim != 4:
        raise ValueError("joint logits must both have shape [B,T,U+1,V]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if lattice_mask is None:
        lattice_mask = np.ones(teacher.shape[:3], dtype=bool)
    if lattice_mask.shape != teacher.shape[:3]:
        raise ValueError("lattice mask shape mismatch")
    t = teacher[lattice_mask] / float(temperature)
    s = student[lattice_mask] / float(temperature)
    if t.shape[0] == 0:
        return 0.0
    log_p = t - np.log(np.sum(np.exp(t - np.max(t, axis=-1, keepdims=True)), axis=-1, keepdims=True)) - np.max(t, axis=-1, keepdims=True)
    log_q = s - np.log(np.sum(np.exp(s - np.max(s, axis=-1, keepdims=True)), axis=-1, keepdims=True)) - np.max(s, axis=-1, keepdims=True)
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=-1)
    value = float(np.mean(kl))
    return value * float(temperature) ** 2 if rescale_t_squared else value


def mcr_loss_terms_numpy(task_loss: float, student_hidden: np.ndarray, teacher_hidden: np.ndarray,
                         teacher_logits: np.ndarray, student_logits: np.ndarray, *,
                         encoded_lengths: Sequence[int], target_lengths: Sequence[int],
                         lambda_enc: float = 2.0, lambda_kd: float = 1.0,
                         temperature: float = 1.5, rescale_t_squared: bool = True) -> dict[str, float]:
    """Combine the three plan losses; all returned values are Python scalars."""
    mask = lattice_mask_numpy(student_logits.shape[0], student_logits.shape[1], student_logits.shape[2],
                              encoded_lengths, target_lengths)
    enc = cosine_loss_numpy(student_hidden, teacher_hidden, encoded_lengths)
    kd = joint_kl_numpy(teacher_logits, student_logits, temperature=temperature,
                        lattice_mask=mask, rescale_t_squared=rescale_t_squared)
    total = float(task_loss) + float(lambda_enc) * enc + float(lambda_kd) * kd
    return {"total": total, "task": float(task_loss), "encoder_cosine": enc, "joint_kl": kd}


def numpy_dry_run(seed: int = 20261223) -> dict[str, Any]:
    """Build a tiny 24-DWConv + LoRA student and all losses on random CPU tensors.

    The task term is explicitly a surrogate MSE because TDT requires a real
    tokenizer/alignment kernel.  Encoder cosine, full-joint KL, dynamic
    convolution, and merge arithmetic are the actual reference implementations.
    """
    rng = np.random.default_rng(seed)
    batch, channels, frames, labels, vocab = 2, 4, 12, 3, 11
    x = rng.standard_normal((batch, channels, frames)).astype(np.float64)
    weights = (0.08 * rng.standard_normal((24, channels, 1, 9))).astype(np.float64)
    biases = (0.01 * rng.standard_normal((24, channels))).astype(np.float64)
    spec = ChunkSpec(chunk_size=4, right_context=2, left_context=7)
    teacher = x.copy()
    student = x.copy()
    for weight, bias in zip(weights, biases):
        teacher = np.tanh(depthwise_conv_numpy(teacher, weight, bias, mode="offline")) + 0.1 * teacher
        student = np.tanh(depthwise_conv_numpy(student, weight, bias, mode="dynamic",
                                               chunk_size=spec.chunk_size)) + 0.1 * student
    teacher_h = teacher.transpose(0, 2, 1)
    student_h = student.transpose(0, 2, 1)
    base = (0.1 * rng.standard_normal((channels, channels))).astype(np.float64)
    a = (0.1 * rng.standard_normal((2, channels))).astype(np.float64)
    b = (0.1 * rng.standard_normal((channels, 2))).astype(np.float64)
    student_h = lora_linear_numpy(student_h, base, a, b, alpha=4.0)
    merged = merge_lora_numpy(base, a, b, alpha=4.0)
    merge_error = float(np.max(np.abs(student_h - student.transpose(0, 2, 1) @ merged.T)))
    decoder = rng.standard_normal((batch, labels + 1, channels))
    enc_projection = rng.standard_normal((channels, vocab))
    dec_projection = rng.standard_normal((channels, vocab))
    teacher_logits = (np.einsum("btd,dv->btv", teacher_h, enc_projection)[:, :, None, :]
                      + np.einsum("bud,dv->buv", decoder, dec_projection)[:, None, :, :])
    student_logits = (np.einsum("btd,dv->btv", student_h, enc_projection)[:, :, None, :]
                      + np.einsum("bud,dv->buv", decoder, dec_projection)[:, None, :, :])
    encoded_lengths = [frames - 2, frames]
    target_lengths = [2, labels]
    terms = mcr_loss_terms_numpy(float(np.mean(student_logits ** 2)), student_h, teacher_h,
                                 teacher_logits, student_logits, encoded_lengths=encoded_lengths,
                                 target_lengths=target_lengths)
    if not all(math.isfinite(v) for v in terms.values()) or not math.isfinite(merge_error):
        raise FloatingPointError("NumPy dry-run produced non-finite values")
    return {
        "status": "ok",
        "backend": "numpy",
        "device": "cpu",
        "model_download": False,
        "training_performed": False,
        "dwconv_layers_built": 24,
        "dwconv_kernel": 9,
        "chunk": asdict(spec),
        "hidden_shape": list(student_h.shape),
        "joint_shape": list(student_logits.shape),
        "task_loss_kind": "surrogate_mse_not_tdt",
        "losses": terms,
        "lora_merge_max_abs": merge_error,
    }


# ---------------------------------------------------------------------------
# PyTorch implementation. Definitions are guarded so NumPy-only import works.
# ---------------------------------------------------------------------------


@dataclass
class StreamingContext:
    mode: str = "offline"  # offline | dynamic | causal


if torch is not None:

    def dynamic_chunk_depthwise_conv1d(x: torch.Tensor, weight: torch.Tensor,
                                       bias: torch.Tensor | None, chunk_size: int) -> torch.Tensor:
        """Packed, differentiable DCConv; no future tap crosses a Q boundary.

        Each packed chunk contains Q outputs and K-1 context inputs. Left
        context comes from real history; right context beyond the chunk is
        zero. Advanced indexing is used instead of a Python loop over chunks.
        """
        if x.ndim != 3 or weight.ndim != 3 or weight.shape[1] != 1:
            raise ValueError("expected x[B,C,T] and depthwise weight[C,1,K]")
        batch, channels, frames = x.shape
        kernel = weight.shape[-1]
        if kernel % 2 != 1 or chunk_size < 1 or weight.shape[0] != channels:
            raise ValueError("invalid dynamic depthwise geometry")
        half = kernel // 2
        starts = torch.arange(0, frames, chunk_size, device=x.device)
        offsets = torch.arange(-half, chunk_size + half, device=x.device)
        indices = starts[:, None] + offsets[None, :]
        # The packed window has K-1 extra slots, but future slots at/after
        # this chunk's end must be zero rather than gathered from the next chunk.
        chunk_ends = torch.minimum(starts + chunk_size, torch.full_like(starts, frames))
        valid = (indices >= 0) & (indices < chunk_ends[:, None])
        gathered = x.index_select(-1, indices.clamp(0, frames - 1).reshape(-1))
        gathered = gathered.reshape(batch, channels, starts.numel(), indices.shape[1])
        gathered = gathered * valid[None, None, :, :].to(gathered.dtype)
        packed = gathered.permute(0, 2, 1, 3).reshape(batch * starts.numel(), channels, -1)
        y = F.conv1d(packed, weight, bias, stride=1, padding=0, groups=channels)
        y = y.reshape(batch, starts.numel(), channels, chunk_size).permute(0, 2, 1, 3)
        return y.reshape(batch, channels, starts.numel() * chunk_size)[..., :frames]


    class DynamicChunkDepthwiseConv1d(nn.Conv1d):
        """State-dict-compatible replacement for a NeMo depthwise Conv1d."""

        def __init__(self, original: nn.Conv1d, context: StreamingContext):
            if original.stride != (1,) or original.dilation != (1,) or original.groups != original.in_channels:
                raise ValueError("Phase 5 requires stride-1, dilation-1 depthwise convolutions")
            if original.out_channels != original.in_channels or original.kernel_size[0] % 2 != 1:
                raise ValueError("invalid depthwise convolution")
            super().__init__(original.in_channels, original.out_channels, original.kernel_size,
                             stride=1, padding=0, dilation=1, groups=original.groups,
                             bias=original.bias is not None, device=original.weight.device,
                             dtype=original.weight.dtype)
            self.weight = original.weight
            self.bias = original.bias
            if hasattr(original, "_left_padding"):
                self.original_left = int(original._left_padding)
                self.original_right = int(original._right_padding)
            else:
                self.original_left = self.original_right = int(original.padding[0])
            self.padding = (0,)
            self.context = context

        def forward(self, x: torch.Tensor, cache: torch.Tensor | None = None):
            if cache is not None:
                raise NotImplementedError("training wrapper does not accept streaming caches; use the export path")
            if self.context.mode == "offline":
                x = F.pad(x, (self.original_left, self.original_right))
                return F.conv1d(x, self.weight, self.bias, stride=1, padding=0, groups=self.groups)
            if self.context.mode == "causal":
                x = F.pad(x, (self.kernel_size[0] - 1, 0))
                return F.conv1d(x, self.weight, self.bias, stride=1, padding=0, groups=self.groups)
            if self.context.mode != "dynamic":
                raise ValueError(f"unknown convolution mode {self.context.mode}")
            chunk = getattr(self.context, "chunk_size", None)
            if chunk is None:
                raise RuntimeError("dynamic mode requires StreamingContext.chunk_size")
            return dynamic_chunk_depthwise_conv1d(x, self.weight, self.bias, int(chunk))


    class CausalTimeConv2d(nn.Conv2d):
        """Optional pre_encode conversion: causal in time, original in frequency."""

        def __init__(self, original: nn.Conv2d):
            super().__init__(original.in_channels, original.out_channels, original.kernel_size,
                             stride=original.stride, padding=0, dilation=original.dilation,
                             groups=original.groups, bias=original.bias is not None,
                             device=original.weight.device, dtype=original.weight.dtype)
            self.weight = original.weight
            self.bias = original.bias
            if original.dilation != (1, 1):
                raise NotImplementedError("causal pre_encode currently requires dilation=1")
            pad = original.padding
            self.freq_pad = (int(pad[1]), int(pad[1]))
            self.time_left = int(original.kernel_size[0] - 1)
            self.padding = (0, 0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.pad(x, (self.freq_pad[0], self.freq_pad[1], self.time_left, 0))
            return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


    class LoRALinear(nn.Module):
        """Frozen base Linear plus trainable A/B; zero B gives exact initialization."""

        def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
            super().__init__()
            if rank < 1 or alpha <= 0:
                raise ValueError("invalid LoRA configuration")
            self.base = base
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / self.rank
            self.lora_dropout = nn.Dropout(dropout) if dropout else nn.Identity()
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features,
                                                   device=base.weight.device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank,
                                                   device=base.weight.device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base = self.base(x)
            update = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
            return base + update * self.scaling

        def merged_base(self) -> nn.Linear:
            with torch.no_grad():
                delta = (self.lora_B @ self.lora_A) * self.scaling
                # Merge in fp32, then cast once to the base weight's dtype.
                self.base.weight.add_(delta.to(self.base.weight.dtype))
            return self.base


    class TinyTorchDryRunModel(nn.Module):
        """Optional CPU autograd smoke model; never constructed without --dry-run."""

        def __init__(self):
            super().__init__()
            self.context = StreamingContext("dynamic")
            self.context.chunk_size = 4
            self.convs = nn.ModuleList()
            for _ in range(24):
                conv = nn.Conv1d(4, 4, 9, padding=4, groups=4)
                self.convs.append(DynamicChunkDepthwiseConv1d(conv, self.context))
            self.lora = LoRALinear(nn.Linear(4, 4), rank=2, alpha=4.0, dropout=0.0)
            self.joint_projection = nn.Linear(4, 11)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for conv in self.convs:
                x = torch.tanh(conv(x)) + 0.1 * x
            hidden = self.lora(x.transpose(1, 2))
            logits = self.joint_projection(hidden)
            return hidden, logits


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("This operation requires PyTorch; NumPy --dry-run and unit tests remain available")


def torch_dry_run() -> dict[str, Any]:
    """Build the tiny torch model, compute all differentiable terms, and backprop."""
    _require_torch()
    torch.manual_seed(20261223)
    model = TinyTorchDryRunModel()
    x = torch.randn(2, 4, 12)
    hidden, projected = model(x)
    teacher_hidden = hidden.detach().clone()
    teacher_logits = projected.detach().reshape(2, 12, 1, 11).expand(-1, -1, 4, -1).clone()
    student_logits = projected.reshape(2, 12, 1, 11).expand(-1, -1, 4, -1)
    task = student_logits.square().mean()
    enc = encoder_cosine_loss_torch(hidden, teacher_hidden, torch.tensor([10, 12]))
    mask = lattice_mask_torch(torch.tensor([10, 12]), torch.tensor([2, 3]), 12, 4)
    kd = joint_kl_torch(teacher_logits, student_logits, mask, temperature=1.5,
                        positions_per_chunk=32, rescale_t_squared=True)
    total = task + 2.0 * enc + kd
    total.backward()
    if not torch.isfinite(total) or model.lora.lora_A.grad is None:
        raise RuntimeError("torch dry-run did not produce finite loss and LoRA gradients")
    return {
        "status": "ok", "backend": "torch", "device": "cpu", "model_download": False,
        "training_performed": False, "dwconv_layers_built": 24,
        "hidden_shape": list(hidden.shape), "joint_shape": list(student_logits.shape),
        "losses": {"total": float(total.detach()), "task": float(task.detach()),
                   "encoder_cosine": float(enc.detach()), "joint_kl": float(kd.detach())},
        "task_loss_kind": "surrogate_mse_not_tdt", "backward_smoke": True,
    }


def encoder_cosine_loss_torch(student: torch.Tensor, teacher: torch.Tensor,
                              encoded_lengths: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """student/teacher are [B,T,D]; teacher is detached and reduction is valid-position mean."""
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError("encoder outputs must both be [B,T,D]")
    cosine = F.cosine_similarity(student.float(), teacher.detach().float(), dim=-1, eps=eps)
    frames = torch.arange(student.shape[1], device=student.device)
    valid = frames[None, :] < encoded_lengths.to(student.device)[:, None]
    return ((1.0 - cosine) * valid).sum() / valid.sum().clamp(min=1)


def lattice_mask_torch(encoded_lengths: torch.Tensor, target_lengths: torch.Tensor,
                       max_time: int, max_label_slots: int) -> torch.Tensor:
    device = encoded_lengths.device
    t = torch.arange(max_time, device=device)[None, :, None]
    u = torch.arange(max_label_slots, device=device)[None, None, :]
    return ((t < encoded_lengths[:, None, None])
            & (u <= target_lengths.to(device)[:, None, None]))


def joint_kl_torch(teacher_logits: torch.Tensor, student_logits: torch.Tensor,
                   lattice_mask: torch.Tensor, *, temperature: float,
                   positions_per_chunk: int, rescale_t_squared: bool) -> torch.Tensor:
    """Chunked full-vocabulary KL without materializing full log-softmax tensors.

    TDT's extra duration outputs are intentionally included in V=1030.  The
    frozen teacher is detached.  Invalid lattice positions never contribute.
    """
    if teacher_logits.shape != student_logits.shape or teacher_logits.ndim != 4:
        raise ValueError("teacher/student joint logits must both be [B,T,U+1,V]")
    if lattice_mask.shape != teacher_logits.shape[:3]:
        raise ValueError("invalid lattice mask")
    vocab = teacher_logits.shape[-1]
    teacher_flat = teacher_logits.detach().reshape(-1, vocab)
    student_flat = student_logits.reshape(-1, vocab)
    indices = lattice_mask.reshape(-1).nonzero(as_tuple=False).flatten()
    if indices.numel() == 0:
        return student_logits.sum() * 0.0
    total = student_logits.sum() * 0.0
    for start in range(0, indices.numel(), positions_per_chunk):
        selected = indices[start:start + positions_per_chunk]
        teacher = teacher_flat.index_select(0, selected).float() / temperature
        student = student_flat.index_select(0, selected).float() / temperature
        log_p = F.log_softmax(teacher, dim=-1)
        log_q = F.log_softmax(student, dim=-1)
        total = total + (log_p.exp() * (log_p - log_q)).sum(dim=-1).sum()
    result = total / indices.numel()
    return result * float(temperature) ** 2 if rescale_t_squared else result


def _set_child_module(root: nn.Module, path: str, replacement: nn.Module) -> None:
    pieces = path.split(".")
    parent = root
    for piece in pieces[:-1]:
        parent = getattr(parent, piece)
    setattr(parent, pieces[-1], replacement)


@dataclass
class StudentConversion:
    context: StreamingContext
    adapters: dict[str, Any]
    dynamic_conv_names: list[str]
    causal_pre_encode_names: list[str]


def _target_linears(student: nn.Module, include_feed_forward: bool) -> Iterator[tuple[str, nn.Linear]]:
    for layer_index, layer in enumerate(student.encoder.layers):
        prefix = f"encoder.layers.{layer_index}"
        for leaf in ("linear_q", "linear_k", "linear_v", "linear_out"):
            module = getattr(layer.self_attn, leaf, None)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Missing NeMo Linear target {prefix}.self_attn.{leaf}")
            yield f"{prefix}.self_attn.{leaf}", module
        if include_feed_forward:
            # Parakeet FastConformer has both Macaron FFNs. A generic
            # feed_forward attribute is also accepted for source compatibility.
            ff_names = [name for name in ("feed_forward", "feed_forward1", "feed_forward2")
                        if hasattr(layer, name)]
            if not ff_names:
                raise TypeError(f"No feed_forward module in layer {layer_index}")
            for ff_name in ff_names:
                ff = getattr(layer, ff_name)
                for leaf in ("linear1", "linear2"):
                    module = getattr(ff, leaf, None)
                    if not isinstance(module, nn.Linear):
                        raise TypeError(f"Missing NeMo Linear target {prefix}.{ff_name}.{leaf}")
                    yield f"{prefix}.{ff_name}.{leaf}", module


def convert_student(student: nn.Module, cfg: Mapping[str, Any]) -> StudentConversion:
    """Freeze the student, replace exactly 24 K=9 DWConvs, and attach LoRA."""
    _require_torch()
    expected_layers = int(cfg["model"]["expected_layers"])
    expected_kernel = int(cfg["model"]["expected_conv_kernel"])
    layers = list(student.encoder.layers)
    if len(layers) != expected_layers:
        raise ValueError(f"Expected {expected_layers} encoder layers, found {len(layers)}")
    context = StreamingContext("offline")
    dynamic_names: list[str] = []
    candidates: list[tuple[str, nn.Conv1d]] = []
    for name, module in student.encoder.named_modules():
        if (isinstance(module, nn.Conv1d) and "depthwise_conv" in name
                and module.groups == module.in_channels == module.out_channels):
            candidates.append((f"encoder.{name}", module))
    if len(candidates) != expected_layers:
        raise ValueError(f"Expected {expected_layers} depthwise convolutions, found {len(candidates)}")
    for path, module in candidates:
        if module.kernel_size != (expected_kernel,):
            raise ValueError(f"{path}: expected K={expected_kernel}, found {module.kernel_size}")
        replacement = DynamicChunkDepthwiseConv1d(module, context)
        _set_child_module(student, path, replacement)
        dynamic_names.append(path)

    pre_names: list[str] = []
    if cfg["conversion"]["causal_pre_encode"]:
        if bool(getattr(student.encoder.pre_encode, "is_causal", False)):
            raise ValueError("Base pre_encode is already causal; the v2 conversion expects the non-causal frontend")
        for name, module in list(student.encoder.pre_encode.named_modules()):
            if isinstance(module, nn.Conv2d):
                path = f"encoder.pre_encode.{name}"
                _set_child_module(student, path, CausalTimeConv2d(module))
                pre_names.append(path)
        if not pre_names:
            raise TypeError("causal_pre_encode requires a Conv2d pre_encode stack")

    for parameter in student.parameters():
        parameter.requires_grad_(False)

    adapters: dict[str, LoRALinear] = {}
    lora_cfg = cfg["lora"]
    for path, linear in _target_linears(student, bool(lora_cfg["include_feed_forward"])):
        adapter = LoRALinear(linear, int(lora_cfg["rank"]), float(lora_cfg["alpha"]),
                             float(lora_cfg["dropout"]))
        _set_child_module(student, path, adapter)
        adapters[path] = adapter
    expected_adapters = expected_layers * (6 if lora_cfg["include_feed_forward"] else 4)
    if len(adapters) != expected_adapters:
        raise ValueError(f"Expected {expected_adapters} LoRA adapters, installed {len(adapters)}")

    norm_types = (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)
    for module in student.encoder.modules():
        if isinstance(module, norm_types):
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad_(True)
    for name in dynamic_names:
        module = student.get_submodule(name)
        for parameter in module.parameters(recurse=False):
            parameter.requires_grad_(True)
    if cfg["conversion"]["train_pre_encode"]:
        for parameter in student.encoder.pre_encode.parameters():
            parameter.requires_grad_(True)
    # Frozen TDT anchors: no decoder/joint training and no dropout there.
    student.decoder.eval()
    student.joint.eval()
    return StudentConversion(context, adapters, dynamic_names, pre_names)


def set_student_mode(student: nn.Module, conversion: StudentConversion, spec: ChunkSpec,
                     conv_mode: str) -> None:
    """Set one geometry for NeMo attention and every converted DWConv."""
    encoder = student.encoder
    encoder.att_context_style = "regular" if spec.offline else "chunked_limited_with_rc"
    encoder.att_context_size = spec.attention_context
    encoder.att_context_size_all = [spec.attention_context]
    encoder.att_context_probs = [1.0]
    encoder.conv_context_style = "regular" if spec.offline else "dcc"
    conversion.context.mode = "offline" if spec.offline else conv_mode
    conversion.context.chunk_size = spec.chunk_size


def merge_all_lora(student: nn.Module, conversion: StudentConversion) -> int:
    count = len(conversion.adapters)
    for path, adapter in list(conversion.adapters.items()):
        _set_child_module(student, path, adapter.merged_base())
    conversion.adapters.clear()
    return count


def prepare_nemo_config_for_merged_save(student: nn.Module, cfg: Mapping[str, Any]) -> None:
    """Describe the default non-causal merged offline anchor in `.nemo`.

    NeMo's built-in causal subsampling uses right padding ``stride-1`` and a
    different length/cache contract from our length-preserving time-only
    causal variant. Refuse that optional serialization instead of creating a
    checkpoint whose behavior changes on reload. The default plan frontend is
    non-causal and serializes normally. Streaming export remains a separate stub.
    """
    if cfg["conversion"]["causal_pre_encode"]:
        raise NotImplementedError(
            "Merged .nemo save for custom causal pre_encode is not implemented; "
            "retain the training checkpoint and implement its explicit export/config contract"
        )
    from omegaconf import open_dict
    with open_dict(student.cfg.encoder):
        student.cfg.encoder.att_context_style = "regular"
        student.cfg.encoder.att_context_size = [-1, -1]
        student.cfg.encoder.att_chunk_context_size = None
        student.cfg.encoder.conv_context_style = "regular"
        student.cfg.encoder.causal_downsampling = False


def trainable_report(student: nn.Module, conversion: StudentConversion) -> dict[str, Any]:
    lora_params = sum(p.numel() for adapter in conversion.adapters.values()
                      for p in (adapter.lora_A, adapter.lora_B))
    named = list(student.named_parameters())
    trainable = [(name, p) for name, p in named if p.requires_grad]
    dwconv_weights = sum(p.numel() for name, p in trainable
                         if "depthwise_conv" in name and name.endswith("weight"))
    pre_encode = sum(p.numel() for name, p in trainable if name.startswith("encoder.pre_encode."))
    joint = sum(p.numel() for name, p in trainable if name.startswith("joint."))
    total = sum(p.numel() for _, p in named)
    trainable_count = sum(p.numel() for _, p in trainable)
    return {
        "student_parameters_including_lora": total,
        "trainable_parameters": trainable_count,
        "trainable_percent": 100.0 * trainable_count / total,
        "lora_adapters": len(conversion.adapters),
        "lora_parameters": lora_params,
        "dwconv_layers": len(conversion.dynamic_conv_names),
        "dwconv_kernel_weights_excluding_bias": dwconv_weights,
        "pre_encode_trainable_parameters": pre_encode,
        "joint_trainable_parameters": joint,
        "note": "FastConformer has two Macaron FFNs; actual counts override the plan's approximate LoRA estimate.",
    }


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def load_nemo_model(cfg: Mapping[str, Any], device: torch.device) -> nn.Module:
    """The only checkpoint-loading path; never called by tests or --dry-run."""
    _require_torch()
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError as exc:
        raise RuntimeError(
            "NeMo ASR is required for real conversion. Pin and smoke-test the NeMo/PyTorch "
            f"stack described in the blueprint (source inspected at {NEMO_SOURCE_COMMIT})."
        ) from exc
    if cfg["model"]["local_path"]:
        model = nemo_asr.models.ASRModel.restore_from(restore_path=str(cfg["model"]["local_path"]))
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(model_name=cfg["model"]["pretrained_name"])
    return model.to(device)


def validate_nemo_tdt_contract(student: nn.Module, cfg: Mapping[str, Any]) -> None:
    if len(student.encoder.layers) != int(cfg["model"]["expected_layers"]):
        raise ValueError("unexpected Parakeet encoder depth")
    joint = student.joint
    if bool(getattr(joint, "fuse_loss_wer", False)) or bool(getattr(joint, "uses_turbo_kernel", False)):
        raise ValueError("Full raw TDT logits are required for KD; disable fused loss/turbo joint")
    outputs = int(getattr(joint, "num_classes_with_blank", 0))
    extra = int(getattr(joint, "num_extra_outputs", 0))
    expected_outputs = cfg["model"]["expected_joint_outputs"]
    expected_extra = cfg["model"]["expected_tdt_extra_outputs"]
    if expected_outputs is not None and outputs != int(expected_outputs):
        raise ValueError(f"Expected TDT joint V={expected_outputs}, found {outputs}")
    if expected_extra is not None and extra != int(expected_extra):
        raise ValueError(f"Expected {expected_extra} TDT duration outputs, found {extra}")
    if not hasattr(student.encoder, "_create_masks"):
        raise TypeError("Pinned NeMo encoder lacks the required mask implementation")


def prepare_features(student: nn.Module, signal: torch.Tensor, signal_len: torch.Tensor,
                     use_spec_augment: bool):
    """Preprocess once so teacher and student see exactly the same features."""
    with torch.no_grad():
        processed, processed_len = student.preprocessor(input_signal=signal, length=signal_len)
        if use_spec_augment and student.training and student.spec_augmentation is not None:
            processed = student.spec_augmentation(input_spec=processed, length=processed_len)
    return processed, processed_len


def compute_pair_losses(student: nn.Module, teacher: nn.Module, conversion: StudentConversion,
                        batch: Sequence[torch.Tensor], spec: ChunkSpec, cfg: Mapping[str, Any],
                        device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Frozen offline teacher vs student in `spec`, then TDT + encoder + joint KD."""
    if len(batch) != 4:
        raise ValueError("NeMo training batch must be (signal,signal_len,transcript,transcript_len)")
    signal, signal_len, transcript, transcript_len = batch
    set_student_mode(student, conversion, spec, cfg["conversion"]["conv_mode"])
    processed, processed_len = prepare_features(student, signal, signal_len, cfg["data"]["spec_augment"])
    precision = cfg["runtime"]["precision"]
    with torch.no_grad(), _autocast(device, precision):
        teacher_encoded, teacher_len = teacher.encoder(audio_signal=processed, length=processed_len)
    with _autocast(device, precision):
        student_encoded, student_len = student.encoder(audio_signal=processed, length=processed_len)
    if student_encoded.shape != teacher_encoded.shape or not torch.equal(student_len, teacher_len):
        raise ValueError("Teacher/student encoded shape or lengths differ")
    # One frozen prediction-network pass guarantees that joint KD compares the
    # same label-side states. No gradient is needed through discrete targets.
    with torch.no_grad(), _autocast(device, precision):
        decoder, target_len, _ = student.decoder(targets=transcript, target_length=transcript_len)
        teacher_logits = teacher.joint(encoder_outputs=teacher_encoded, decoder_outputs=decoder)
    with _autocast(device, precision):
        student_logits = student.joint(encoder_outputs=student_encoded, decoder_outputs=decoder)
    if teacher_logits.shape != student_logits.shape or student_logits.ndim != 4:
        raise ValueError("unexpected TDT joint shapes")
    # TDT/WarpRNNT and KL reductions are accumulated in fp32 for stability.
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.detach().float()
    task = student.loss(log_probs=student_logits, targets=transcript,
                        input_lengths=student_len, target_lengths=target_len)
    if task.ndim != 0:
        raise ValueError("TDT loss must use a scalar NeMo reduction (mean_batch recommended)")
    student_h = student_encoded.transpose(1, 2)
    teacher_h = teacher_encoded.transpose(1, 2)
    enc = encoder_cosine_loss_torch(student_h, teacher_h, student_len, float(cfg["loss"]["eps"]))
    lattice = lattice_mask_torch(student_len, target_len, student_logits.shape[1], student_logits.shape[2])
    kd = joint_kl_torch(teacher_logits, student_logits, lattice,
                        temperature=float(cfg["loss"]["temperature"]),
                        positions_per_chunk=int(cfg["loss"]["kd_positions_per_chunk"]),
                        rescale_t_squared=bool(cfg["loss"]["kd_rescale_t_squared"]))
    total = task + float(cfg["loss"]["lambda_enc"]) * enc + float(cfg["loss"]["lambda_kd"]) * kd
    return total, {"total": total.detach(), "task": task.detach(),
                   "encoder_cosine": enc.detach(), "joint_kd": kd.detach()}


# ---------------------------------------------------------------------------
# Manifest preparation and the explicit single-GPU training loop.
# ---------------------------------------------------------------------------


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if "audio_filepath" not in row:
                    raise ValueError(f"{path}:{line_number}: missing audio_filepath")
                rows.append(row)
    return rows


def prepare_pseudo_label_manifest(teacher: nn.Module, source: Path, destination: Path,
                                  only_missing: bool, batch_size: int, num_workers: int) -> None:
    """Offline teacher transcription prepass; never run inside DataLoader workers."""
    rows = _read_manifest(source)
    selected = [i for i, row in enumerate(rows) if not only_missing or not str(row.get("text", "")).strip()]
    for start in range(0, len(selected), batch_size):
        indices = selected[start:start + batch_size]
        paths = []
        for index in indices:
            audio = Path(rows[index]["audio_filepath"])
            if not audio.is_absolute() and (source.parent / audio).exists():
                audio = source.parent / audio
            paths.append(str(audio))
        hypotheses = teacher.transcribe(paths, batch_size=batch_size, num_workers=num_workers,
                                        return_hypotheses=False, verbose=False)
        if len(hypotheses) != len(indices):
            raise RuntimeError("teacher pseudo-label count mismatch")
        for index, hypothesis in zip(indices, hypotheses):
            rows[index]["text"] = hypothesis.text if hasattr(hypothesis, "text") else str(hypothesis)
            rows[index]["pseudo_label_teacher"] = "parakeet-tdt-0.6b-v2-offline"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_training_manifests(teacher: nn.Module, manifests: Sequence[str], split: str,
                               cfg: Mapping[str, Any], output_dir: Path) -> list[str]:
    if not cfg["data"]["teacher_pseudo_labels"]:
        return [str(Path(p).resolve()) for p in manifests]
    resolved = []
    for index, manifest in enumerate(manifests):
        source = Path(manifest).resolve()
        destination = output_dir / "pseudo_labels" / f"{split}_{index}_{source.name}"
        prepare_pseudo_label_manifest(teacher, source, destination,
                                      bool(cfg["data"]["pseudo_label_only_missing"]),
                                      int(cfg["data"]["pseudo_label_batch_size"]),
                                      int(cfg["data"]["num_workers"]))
        resolved.append(str(destination))
    return resolved


def setup_nemo_dataloader(student: nn.Module, manifests: Sequence[str], cfg: Mapping[str, Any],
                          validation: bool):
    if not manifests:
        return None
    from omegaconf import OmegaConf, open_dict
    section = "validation_ds" if validation else "train_ds"
    base = getattr(student.cfg, section, None)
    data_cfg = copy.deepcopy(base) if base is not None else OmegaConf.create({})
    values = {
        "manifest_filepath": manifests[0] if len(manifests) == 1 else list(manifests),
        "batch_size": int(cfg["data"]["validation_batch_size" if validation else "batch_size"]),
        "shuffle": not validation,
        "num_workers": int(cfg["data"]["num_workers"]),
        "pin_memory": bool(cfg["data"]["pin_memory"]),
        "use_lhotse": bool(cfg["data"]["use_lhotse"]),
        "min_duration": float(cfg["data"]["min_duration"]),
        "max_duration": float(cfg["data"]["max_duration"]),
        "trim": bool(cfg["data"]["trim"]),
        "drop_last": not validation,
    }
    with open_dict(data_cfg):
        for key, value in values.items():
            data_cfg[key] = value
    if validation:
        student.setup_validation_data(data_cfg)
        return student._validation_dl
    student.setup_training_data(data_cfg)
    return student._train_dl


def _move_batch(batch: Sequence[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    return [item.to(device, non_blocking=True) if torch.is_tensor(item) else item for item in batch]


def _batch_metrics(metrics: Mapping[str, torch.Tensor], spec: ChunkSpec) -> dict[str, Any]:
    row: dict[str, Any] = {key: float(value.cpu()) for key, value in metrics.items()}
    row.update({"offline": spec.offline, "chunk_size": None if spec.offline else spec.chunk_size,
                "right_context": None if spec.offline else spec.right_context,
                "left_context": None if spec.offline else spec.left_context,
                "latency_ms": spec.latency_ms})
    return row


def _jsonl_append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def save_training_checkpoint(path: Path, student: nn.Module, optimizer, scheduler, scaler,
                             sampler: ChunkSampler, step: int, cfg: Mapping[str, Any]) -> None:
    state = {name: tensor.detach().cpu() for name, tensor in student.state_dict().items()}
    _atomic_torch_save({
        "format": "frost-mcr-tdt-lora-v1",
        "step": step,
        "student_state_dict": state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "chunk_sampler": sampler.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": copy.deepcopy(dict(cfg)),
    }, path)


def load_resume_checkpoint(path: Path, student: nn.Module, optimizer=None, scheduler=None,
                           scaler=None, sampler: ChunkSampler | None = None,
                           device: torch.device | None = None,
                           checkpoint: Mapping[str, Any] | None = None) -> int:
    # Checkpoints are local trusted artifacts. Do not load third-party pickles here.
    if checkpoint is None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "frost-mcr-tdt-lora-v1":
        raise ValueError("not a FROST MCR checkpoint")
    student.load_state_dict(checkpoint["student_state_dict"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if sampler is not None:
        sampler.load_state_dict(checkpoint["chunk_sampler"])
    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if checkpoint.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return int(checkpoint["step"])


def _optimizer_and_schedule(student: nn.Module, cfg: Mapping[str, Any]):
    optim = cfg["optim"]
    parameters = [p for p in student.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("no trainable parameters after PEFT setup")
    optimizer = torch.optim.AdamW(parameters, lr=float(optim["learning_rate"]),
                                  betas=tuple(float(v) for v in optim["betas"]),
                                  eps=float(optim["adam_eps"]), weight_decay=float(optim["weight_decay"]))
    max_steps = int(optim["max_steps"])
    warmup = int(math.ceil(max_steps * float(optim["warmup_fraction"])))
    min_fraction = float(optim["min_lr_fraction"])

    def lr_lambda(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_fraction + (1.0 - min_fraction) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["runtime"]["precision"] == "fp16")
    return optimizer, scheduler, scaler


def run_validation(student: nn.Module, teacher: nn.Module, conversion: StudentConversion,
                   loader, sampler: ChunkSampler, cfg: Mapping[str, Any], device: torch.device,
                   step: int) -> dict[str, Any]:
    if loader is None:
        return {}
    was_training = student.training
    student.eval()
    teacher.eval()
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= int(cfg["optim"]["validation_batches"]):
                break
            # Validation alternates full offline and deterministic plan operating points.
            spec = ChunkSpec(1, 0, 0, offline=True) if index % 2 == 0 else ChunkSpec(7, 0, 70)
            moved = _move_batch(batch, device)
            _, metrics = compute_pair_losses(student, teacher, conversion, moved, spec, cfg, device)
            rows.append(_batch_metrics(metrics, spec))
    if was_training:
        student.train()
        student.decoder.eval()
        student.joint.eval()
    if not rows:
        return {}
    summary = {"step": step, "validation_batches": len(rows)}
    for key in ("total", "task", "encoder_cosine", "joint_kd"):
        summary[key] = float(np.mean([row[key] for row in rows]))
    return summary


def run_training(cfg: Mapping[str, Any], resume: str | None = None) -> dict[str, Any]:
    """Single-process/single-GPU training; deliberately no DDP or laptop fallback."""
    _require_torch()
    if not cfg["runtime"]["phase5_opt_in"]:
        raise PermissionError("FENCED Phase 5: set runtime.phase5_opt_in=true only after user/cloud opt-in")
    if not torch.cuda.is_available():
        raise RuntimeError("Real Phase 5 training requires one CUDA GPU; laptop CPU training is forbidden")
    if cfg["runtime"]["device"] != "cuda":
        raise ValueError("run_training supports only runtime.device=cuda")
    if not cfg["data"]["train_manifests"]:
        raise ValueError("Set data.train_manifests to LibriSpeech 960h JSONL manifests")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    seed = int(cfg["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output_dir = Path(cfg["runtime"]["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    teacher = load_nemo_model(cfg, device)
    student = copy.deepcopy(teacher)
    precision = cfg["runtime"]["precision"]
    if precision != "fp32":
        teacher = teacher.to(dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    validate_nemo_tdt_contract(student, cfg)
    conversion = convert_student(student, cfg)
    student.to(device)
    student.train()
    student.decoder.eval()
    student.joint.eval()
    teacher.eval()
    resume_checkpoint = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    resume_step = int(resume_checkpoint["step"]) if resume_checkpoint is not None else 0
    max_steps = int(cfg["optim"]["max_steps"])
    unfreeze_remaining = int(cfg["optim"]["unfreeze_joint_last_steps"])
    joint_added = bool(unfreeze_remaining and resume_step >= max_steps - unfreeze_remaining)
    if joint_added:
        # The optimizer must contain the joint group before its state is loaded.
        for parameter in student.joint.parameters():
            parameter.requires_grad_(True)
    report = trainable_report(student, conversion)
    print(json.dumps({"event": "peft_parameter_report", **report}, indent=2), flush=True)
    if report["dwconv_layers"] != 24 or report["lora_adapters"] not in {96, 144}:
        raise RuntimeError("PEFT structural preflight failed")
    if hasattr(student.loss, "warmup"):
        student.loss.warmup(device)

    train_manifests = resolve_training_manifests(teacher, cfg["data"]["train_manifests"], "train",
                                                 cfg, output_dir)
    val_manifests = resolve_training_manifests(teacher, cfg["data"]["validation_manifests"], "validation",
                                               cfg, output_dir)
    train_loader = setup_nemo_dataloader(student, train_manifests, cfg, validation=False)
    val_loader = setup_nemo_dataloader(student, val_manifests, cfg, validation=True)
    optimizer, scheduler, scaler = _optimizer_and_schedule(student, cfg)
    sampler = ChunkSampler(cfg["conversion"], seed + 1)
    start_step = load_resume_checkpoint(Path(resume), student, optimizer, scheduler, scaler,
                                        sampler, device, checkpoint=resume_checkpoint) if resume else 0
    del resume_checkpoint
    metrics_path = output_dir / "metrics.jsonl"
    with (output_dir / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(dict(cfg), handle, indent=2)

    accumulation = int(cfg["optim"]["grad_accum_steps"])
    step = start_step
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    while step < max_steps:
        epoch += 1
        for raw_batch in train_loader:
            if step >= max_steps:
                break
            unfreeze_remaining = int(cfg["optim"]["unfreeze_joint_last_steps"])
            if unfreeze_remaining and not joint_added and step >= max_steps - unfreeze_remaining:
                joint_parameters = list(student.joint.parameters())
                for parameter in joint_parameters:
                    parameter.requires_grad_(True)
                optimizer.add_param_group({"params": joint_parameters,
                                           "lr": float(cfg["optim"]["learning_rate"])})
                joint_added = True
                print(json.dumps({"event": "joint_unfrozen", "step": step}), flush=True)
            micro_rows = []
            optimizer.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                spec = sampler.sample()
                batch = _move_batch(raw_batch, device)
                total, metrics = compute_pair_losses(student, teacher, conversion, batch, spec, cfg, device)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"non-finite loss at step={step}, spec={spec}")
                (scaler.scale(total) / accumulation).backward()
                micro_rows.append(_batch_metrics(metrics, spec))
            trainable = [p for p in student.parameters() if p.requires_grad]
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, float(cfg["optim"]["grad_clip"]))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step={step}")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if step % int(cfg["optim"]["log_every_steps"]) == 0 or step == 1:
                row: dict[str, Any] = {"event": "train", "step": step, "epoch": epoch,
                                       "lr": optimizer.param_groups[0]["lr"],
                                       "grad_norm": float(grad_norm.cpu()),
                                       "elapsed_seconds": time.perf_counter() - started,
                                       "micro_batches": len(micro_rows)}
                for key in ("total", "task", "encoder_cosine", "joint_kd"):
                    row[key] = float(np.mean([m[key] for m in micro_rows]))
                row["offline_micro_batches"] = sum(m["offline"] for m in micro_rows)
                _jsonl_append(metrics_path, row)
                print(json.dumps(row), flush=True)
            if step % int(cfg["optim"]["validate_every_steps"]) == 0 and val_loader is not None:
                summary = run_validation(student, teacher, conversion, val_loader, sampler, cfg, device, step)
                if summary:
                    summary["event"] = "validation"
                    _jsonl_append(metrics_path, summary)
                    print(json.dumps(summary), flush=True)
            if step % int(cfg["optim"]["checkpoint_every_steps"]) == 0 or step == max_steps:
                save_training_checkpoint(output_dir / "last.pt", student, optimizer, scheduler,
                                         scaler, sampler, step, cfg)
                if step % (int(cfg["optim"]["checkpoint_every_steps"]) * 5) == 0 or step == max_steps:
                    save_training_checkpoint(output_dir / f"step_{step:07d}.pt", student, optimizer,
                                             scheduler, scaler, sampler, step, cfg)
    final = {"event": "training_complete", "step": step, "output_dir": str(output_dir),
             **trainable_report(student, conversion)}
    if cfg["export"]["merge_at_end"]:
        merged_count = merge_all_lora(student, conversion)
        set_student_mode(student, conversion, ChunkSpec(1, 0, 0, offline=True), "dynamic")
        merged_path = Path(cfg["export"]["merged_nemo"])
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_nemo_config_for_merged_save(student, cfg)
        student.save_to(str(merged_path))
        final["merged_lora_linears"] = merged_count
        final["merged_nemo"] = str(merged_path)
    if cfg["export"]["onnx_dir"]:
        export_single_streaming_onnx(student, Path(cfg["export"]["onnx_dir"]),
                                     dynamic_int8=bool(cfg["export"]["dynamic_int8"]))
    _jsonl_append(metrics_path, final)
    print(json.dumps(final, indent=2), flush=True)
    return final


def run_merge_only(cfg: Mapping[str, Any], checkpoint_path: str, output_nemo: str) -> dict[str, Any]:
    """CPU/GPU-agnostic checkpoint merge; loads base only on explicit invocation."""
    _require_torch()
    device = torch.device("cpu")
    student = load_nemo_model(cfg, device)
    validate_nemo_tdt_contract(student, cfg)
    conversion = convert_student(student, cfg)
    load_resume_checkpoint(Path(checkpoint_path), student, device=device)
    count = merge_all_lora(student, conversion)
    set_student_mode(student, conversion, ChunkSpec(1, 0, 0, offline=True), "dynamic")
    output = Path(output_nemo)
    output.parent.mkdir(parents=True, exist_ok=True)
    prepare_nemo_config_for_merged_save(student, cfg)
    student.save_to(str(output))
    return {"status": "merged", "merged_lora_linears": count, "output_nemo": str(output)}


# ---------------------------------------------------------------------------
# Merge/export utilities and honest verification contract.
# ---------------------------------------------------------------------------


SINGLE_MODEL_VERIFICATION_CHECKLIST = [
    "No LoRALinear modules remain; 144 adapters (or 96 without FFNs) were merged and pre/post-merge outputs match on fixed inputs.",
    "Inference loads only the merged 0.6B student. No teacher, external LM, rescuer, second ASR, or auxiliary neural model is present.",
    "The encoder/decoder/joiner ONNX graphs and cache states all come from that same merged checkpoint; record SHA256 for every artifact.",
    "Eager dynamic-chunk DWConv matches streaming cache output for all 24 K=9 layers, including Q<K and ragged final chunks.",
    "Attention/cache parity passes for every Q in {2,4,7,14}, R in {0,1,2,4,6}, and L in {70,128}; no future key crosses Q+R.",
    "Full-offline parity still works after merge; shared non-causal x8 pre_encode latency is reported separately from 80*(Q+R) ms.",
    "Cache reset and utterance isolation pass; zero audio and long-form ragged tails emit no cross-utterance tokens.",
    "INT8 dynamic quantization is checked against merged FP32 on the same inputs; no FP32 fallback operators are hidden in the latency report.",
    "Held-out Libri90 + long-27 + TV + canaries and full LibriSpeech are evaluated untouched by training or pseudo-label selection.",
    "OASR 8-dataset average: offline <=6.1%, 560 ms streaming <=6.5%, 160 ms streaming <=7.3% (plan targets, not measured here).",
    "AA-WER Streaming passes with the exact single-model artifact and normalizer configuration; report every dataset and failure rather than only the mean.",
    "On i3-1115G4, paced 1.0x live audio meets RTF <=0.16 and measured word-lag targets at threads=1 and threads=2; report RSS/TTFT/p50/p95.",
    "Confirm actual encoder+decoder+joiner INT8 bytes (~622 MB is a plan target), one-model OASR/AA eligibility, and no fallback path.",
]


def dynamic_quantize_int8(onnx_path: str | os.PathLike[str],
                          output_path: str | os.PathLike[str] | None = None) -> Path:
    """Real ORT dynamic INT8 weight quantization for an already-exported graph."""
    source = Path(onnx_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    destination = Path(output_path) if output_path else source.with_name(source.stem + ".int8.onnx")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:  # pragma: no cover - requires cloud export env.
        raise RuntimeError("onnxruntime with quantization support is required") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(source), str(destination), weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=False)
    return destination


def export_single_streaming_onnx(student: nn.Module, output_dir: Path, dynamic_int8: bool = True) -> None:
    """Documented export stub: never emits a fake cache-aware graph.

    Cache-aware input/output signatures and parity must be validated on the
    pinned NeMo/Torch build before this stub is replaced. Dynamic quantization
    itself is implemented separately by dynamic_quantize_int8().
    """
    _require_torch()
    unmerged = [name for name, module in student.named_modules() if isinstance(module, LoRALinear)]
    if unmerged:
        raise ValueError(f"Merge all LoRA adapters before export ({len(unmerged)} remain)")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "blocked_cache_aware_export_not_implemented",
        "nemo_source_inspected": NEMO_SOURCE_COMMIT,
        "required_graphs": ["encoder.onnx", "decoder.onnx", "joiner.onnx"],
        "quantization": "dynamic_int8" if dynamic_int8 else "disabled",
        "single_model_verification_checklist": SINGLE_MODEL_VERIFICATION_CHECKLIST,
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    raise NotImplementedError(
        "Cache-aware single-streaming ONNX export is intentionally a stub. "
        "Implement/validate NeMo cache IO and stateful-vs-eager parity first; see export_manifest.json."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="YAML configuration")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build tiny model+loss on random CPU tensors; no NeMo/model/data download")
    parser.add_argument("--numpy-only", action="store_true", help="Force the NumPy dry-run even if torch exists")
    parser.add_argument("--resume", help="Trusted FROST training checkpoint to resume")
    parser.add_argument("--merge-only", metavar="CHECKPOINT",
                        help="Merge a training checkpoint into the base model without training")
    parser.add_argument("--output-nemo", help="Required with --merge-only")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        result = numpy_dry_run(int(cfg["runtime"]["seed"])) if args.numpy_only or torch is None else torch_dry_run()
        print(json.dumps(result, indent=2))
        return 0
    if args.merge_only:
        if not args.output_nemo:
            raise ValueError("--merge-only requires --output-nemo")
        result = run_merge_only(cfg, args.merge_only, args.output_nemo)
    else:
        result = run_training(cfg, args.resume)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
