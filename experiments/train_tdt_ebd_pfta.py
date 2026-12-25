#!/usr/bin/env python3
"""FENCED Wave-17 Step 7 blueprint: TDT-EBD + PFTA (cloud GPU only, pilot first).

Plan: docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md (v2), Step 7.

WHAT THIS FILE IS
-----------------
A *fenced blueprint* for training a single parakeet-tdt-0.6b-v2-sized model
with emission-behaviour distillation (TDT-EBD) and progressive future-tap
annealing (PFTA).  It contains:

* pure NumPy reference math for every proposed mechanism (BN-unfold,
  beta-annealing 1 -> 0 over the first 20% of steps, dynamic cache-aware
  L=70..128 / Q in {2,4,7} / R in {0,1,2} + 20% offline geometry, TDT Viterbi
  path P* / emitting frames E*, token KL, duration KL, anti-blank hinge,
  LoRA merge, per-channel symmetric INT8 quantization);
* optional PyTorch tensor functions (torch is imported lazily and is NOT
  required to import this module, run the dry-run, or run the unit tests);
* a hardware fence: execution is refused unless the user passes the explicit
  CLI flag ``--authorize-cloud-gpu`` AND CUDA is available.  Laptop/CPU is
  always dry-run only;
* an implemented 100-200 step pilot *driver* (``run_pilot_loop``) plus
  ``PilotRecorder`` / ``summarize_pilot`` that measure utterances/s,
  audio-seconds/wall-second, peak VRAM, blank-rate stability across the beta
  anneal, and project wall time / cost for target audio hours (200 h, 960 h)
  ONLY from measured throughput and an explicit ``usd_per_hour``.  No
  ``$3-12`` or ``4-10 GPU-hours`` figure is promised.

WHAT IS *NOT* IMPLEMENTED (requires NeMo + a pinned GPU stack, see
``NEMO_UNIMPLEMENTED_BOUNDARIES``)
---------------------------------------------------------------------------
This is NOT a working NeMo trainer.  No model is loaded, no NeMo or ONNX
Runtime code runs here, no data is downloaded, and no ONNX graph is exported.
The following hooks are explicit stubs/plans:

* restoring parakeet-tdt-0.6b-v2 and its tokenizer through NeMo;
* installing BN-unfold / PFTA DWConv / LoRA r=16 onto the real NeMo modules;
* driving NeMo chunked-limited attention and cache-aware masks per batch;
* running the frozen teacher to obtain teacher-forced Viterbi P* and E*;
* NeMo's scalar TDT task loss on GPU (the NumPy dry-run uses a clearly
  labelled Viterbi-path NLL reference instead);
* the actual GPU training step closure (what would make the pilot produce
  measured numbers rather than synthetic/unit-test numbers);
* merged ``.nemo`` save, cache-aware ONNX export, and ONNX Runtime
  per-channel symmetric INT8 quantization.

Invoking the authorized cloud-GPU pilot path therefore writes
``pilot_plan.json`` and raises ``NeMoIntegrationRequired`` (CLI exit code 3)
instead of pretending a full trainer works.

Reused patterns from ``experiments/train_mcr_tdt_lora.py`` (not imported and
not edited): strict config merging, ``ChunkSpec``, chunk attention mask,
symmetric depthwise-conv reference, packed dynamic-chunk conv, LoRA merge
math, and the fenced single-GPU stance.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Plan constants and default configuration
# ---------------------------------------------------------------------------

PILOT_MIN_STEPS = 100
PILOT_MAX_STEPS = 200
FRAME_MS = 80.0  # 80 ms encoder frame after x8 subsampling
NOMINAL_MODEL_PARAMS = 600_000_000

REQUIRED_LORA_TARGETS = (
    "linear_q",
    "linear_k",
    "linear_v",
    "linear_out",
    "ffn_linear1",
    "ffn_linear2",
)
ALLOWED_LORA_TARGETS = REQUIRED_LORA_TARGETS

DEFAULT_CONFIG: dict[str, Any] = {
    "runtime": {
        "seed": 20261225,
        "device": "cuda",
        "precision": "bf16",
        "cloud_gpu_only": True,
        "output_dir": "results/wave17_tdt_ebd_pfta",
    },
    "model": {
        "pretrained_name": "nvidia/parakeet-tdt-0.6b-v2",
        "local_path": None,
        "expected_layers": 24,
        "expected_conv_kernel": 9,
        "expected_joint_outputs": 1030,
        "token_logits": 1025,  # 1024 SentencePiece tokens + blank
        "duration_logits": 5,  # TDT duration bins 0..4
        "blank_index": 1024,
        "duration_values": [0, 1, 2, 3, 4],
        "d_model": 1024,
        "d_ff": 4096,
    },
    "conversion": {
        "left_contexts": [70, 128],
        "chunk_sizes": [2, 4, 7],
        "right_contexts": [0, 1, 2],
        "offline_probability": 0.20,
        "pfta": {
            "enabled": True,
            "schedule": "linear",
            "beta_start": 1.0,
            "beta_end": 0.0,
            "anneal_fraction": 0.20,
        },
        "bn_unfold": {
            "enabled": True,
            "eps": 1.0e-5,
            "fold_back_at_export": True,
            "spike_warn_scale": 3.0,
        },
    },
    "trainable": {
        "dwconv": True,
        "bn_unfold_affine": True,
        "norms": True,
        "lora": {
            "enabled": True,
            "rank": 16,
            "alpha": 32.0,
            "dropout": 0.0,
            "ffns_per_layer": 2,
            "targets": list(REQUIRED_LORA_TARGETS),
        },
        "train_decoder": False,
        "train_joiner": False,
    },
    "loss": {
        "lambda_token_kl": 1.0,
        "lambda_dur_kl": 1.0,
        "lambda_anti_blank": 1.0,
        "temperature": 1.0,
        "rescale_t_squared": False,
        "eps": 1.0e-8,
        "anti_blank_hinge": "relu_squared",
    },
    "optim": {
        "learning_rate": 2.0e-4,
        "betas": [0.9, 0.999],
        "adam_eps": 1.0e-8,
        "weight_decay": 0.0,
        "max_steps": 20000,
        "warmup_fraction": 0.10,
        "grad_clip": 1.0,
        "grad_accum_steps": 1,
        "log_every_steps": 10,
    },
    "pilot": {
        "steps": 150,
        "min_steps": PILOT_MIN_STEPS,
        "max_steps": PILOT_MAX_STEPS,
        "usd_per_hour": None,
        "target_audio_hours": [200.0, 960.0],
        "blank_jump_warn": 0.10,
        "blank_rate_collapse_threshold": 0.80,
        "vram_limit_fraction": 0.90,
    },
    "data": {
        "train_manifests": [],
        "batch_size": 1,
        "num_workers": 4,
        "min_duration": 0.4,
        "max_duration": 20.0,
        "spec_augment": True,
    },
    "export": {
        "merged_nemo": "results/wave17_tdt_ebd_pfta/parakeet_tdt_ebd_pfta_merged.nemo",
        "onnx_dir": None,
        "merge_lora_at_export": True,
        "fold_bn_unfold_at_export": True,
        "int8": {
            "scheme": "per_channel_symmetric_int8",
            "weight_dtype": "int8",
            "symmetric": True,
            "per_channel": True,
            "axis": 0,
            "qmax": 127,
            "zero_point": 0,
            "op_types": ["MatMul", "Gemm", "Conv"],
        },
    },
}

NEMO_UNIMPLEMENTED_BOUNDARIES: list[dict[str, str]] = [
    {
        "id": "nemo_environment_and_model_load",
        "detail": (
            "Pinned NeMo/PyTorch restore of nvidia/parakeet-tdt-0.6b-v2 (or local .nemo) and tokenizer; "
            "raw TDT joint logits (disable fused loss/turbo joint); verify 24 layers, K=9 DWConv, joint V=1030."
        ),
    },
    {
        "id": "nemo_bn_unfold_installer",
        "detail": (
            "Replace every encoder BatchNorm1d with a trainable fixed-stat per-channel affine initialized from "
            "running stats; verify exact offline parity and log per-layer max |gamma|/sqrt(var+eps) spikes."
        ),
    },
    {
        "id": "nemo_pfta_conv_installer",
        "detail": (
            "Replace all 24 K=9 depthwise convs with beta-aware dynamic-chunk convs and pass beta_for_step() each "
            "step; verify beta=1 offline parity against the original base model before training."
        ),
    },
    {
        "id": "nemo_lora_r16_attach",
        "detail": (
            "Attach zero-B LoRA r=16 (alpha=32) to Q/K/V/O and both Macaron FFNs using the pinned NeMo attribute "
            "names; freeze all base weights, decoder and joiner; verify init parity."
        ),
    },
    {
        "id": "nemo_dynamic_chunk_attention",
        "detail": (
            "Drive NeMo chunked-limited attention for L in [70,128], Q in {2,4,7}, R in {0,1,2} plus offline "
            "batches; confirm the runtime masks equal chunk_attention_mask_numpy."
        ),
    },
    {
        "id": "nemo_teacher_forced_viterbi",
        "detail": (
            "Run the frozen teacher decoder+joiner with ground-truth targets to obtain teacher logits and the "
            "teacher-forced TDT Viterbi path masks P* and emitting frames E* (NumPy reference: "
            "tdt_viterbi_batch_masks_numpy)."
        ),
    },
    {
        "id": "nemo_tdt_task_loss",
        "detail": (
            "Scalar NeMo TDT task loss on the beta-annealed causal student path (raw TDT logits). The NumPy "
            "dry-run labels its task term as a Viterbi-path NLL reference, not NeMo TDT."
        ),
    },
    {
        "id": "nemo_pilot_step_hook",
        "detail": (
            "GPU training step closure passed to run_pilot_loop: autocast forward, optimizer step, CUDA sync, "
            "torch.cuda.max_memory_allocated, causal/offline blank rates at E* and losses. This closure is what "
            "turns the pilot driver into measured samples/s, peak VRAM, blank stability and cost projections."
        ),
    },
    {
        "id": "nemo_full_training_loop",
        "detail": (
            "Full multi-thousand-step run with NeMo dataloader, manifests, checkpoint/resume and validation; "
            "intentionally not written before the 100-200 step GPU pilot is measured."
        ),
    },
    {
        "id": "nemo_merge_and_onnx_export",
        "detail": (
            "Merged .nemo save, cache-aware encoder/decoder/joiner ONNX export (still a stub in Wave-16), and "
            "ONNX Runtime per-channel symmetric INT8 quantization plus parity; requires the cloud export env."
        ),
    },
]

# ---------------------------------------------------------------------------
# Configuration helpers (NumPy-only)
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
    """Load a JSON config and strictly merge it over DEFAULT_CONFIG."""
    if path is None:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
    else:
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Configuration root must be a mapping: {cfg_path}")
        cfg = _deep_merge(DEFAULT_CONFIG, raw)
    validate_config(cfg)
    return cfg


def _require_int(name: str, value: Any, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    ivalue = int(value)
    if minimum is not None and ivalue < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ivalue}")
    if maximum is not None and ivalue > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {ivalue}")
    return ivalue


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    fvalue = float(value)
    if not math.isfinite(fvalue):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fvalue


def validate_pilot_steps(steps: Any) -> int:
    """The pilot budget is strictly 100-200 optimizer steps."""
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError(f"pilot steps must be an integer in [{PILOT_MIN_STEPS},{PILOT_MAX_STEPS}], got {steps!r}")
    value = int(steps)
    if not PILOT_MIN_STEPS <= value <= PILOT_MAX_STEPS:
        raise ValueError(f"pilot steps must be in [{PILOT_MIN_STEPS},{PILOT_MAX_STEPS}], got {value}")
    return value


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Validate the Step 7 plan contract. Raises ValueError on any deviation."""
    if not isinstance(cfg, Mapping):
        raise ValueError("configuration must be a mapping")
    for section in DEFAULT_CONFIG:
        if section not in cfg or not isinstance(cfg[section], Mapping):
            raise ValueError(f"missing configuration section: {section}")

    runtime = cfg["runtime"]
    if runtime["device"] != "cuda":
        raise ValueError("runtime.device must be 'cuda'; laptop/CPU training is forbidden")
    if runtime["cloud_gpu_only"] is not True:
        raise ValueError("runtime.cloud_gpu_only must be true")
    if runtime["precision"] not in {"bf16", "fp16", "fp32"}:
        raise ValueError("runtime.precision must be bf16, fp16, or fp32")
    _require_int("runtime.seed", runtime["seed"], minimum=0)

    model = cfg["model"]
    layers = _require_int("model.expected_layers", model["expected_layers"], minimum=1)
    kernel = _require_int("model.expected_conv_kernel", model["expected_conv_kernel"], minimum=1)
    if layers != 24:
        raise ValueError("Wave-17 Step 7 targets the 24-layer parakeet-tdt-0.6b-v2 encoder")
    if kernel != 9 or kernel % 2 != 1:
        raise ValueError("model.expected_conv_kernel must be the odd K=9 depthwise kernel")
    token_logits = _require_int("model.token_logits", model["token_logits"], minimum=2)
    duration_logits = _require_int("model.duration_logits", model["duration_logits"], minimum=1)
    joint_outputs = _require_int("model.expected_joint_outputs", model["expected_joint_outputs"], minimum=2)
    if token_logits + duration_logits != joint_outputs:
        raise ValueError("model.token_logits + model.duration_logits must equal model.expected_joint_outputs")
    blank_index = _require_int("model.blank_index", model["blank_index"], minimum=0, maximum=token_logits - 1)
    _ = blank_index
    durations = model["duration_values"]
    if not isinstance(durations, Sequence) or isinstance(durations, (str, bytes)):
        raise ValueError("model.duration_values must be a sequence")
    dvals = [_require_int("model.duration_values[]", d, minimum=0) for d in durations]
    if len(dvals) != duration_logits:
        raise ValueError("len(model.duration_values) must equal model.duration_logits")
    if any(b <= a for a, b in zip(dvals, dvals[1:])):
        raise ValueError("model.duration_values must be strictly increasing")
    _require_int("model.d_model", model["d_model"], minimum=1)
    _require_int("model.d_ff", model["d_ff"], minimum=1)

    conv = cfg["conversion"]
    for key, low, high, allowed in (
        ("left_contexts", 70, 128, None),
        ("chunk_sizes", None, None, {2, 4, 7}),
        ("right_contexts", None, None, {0, 1, 2}),
    ):
        values = conv[key]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) == 0:
            raise ValueError(f"conversion.{key} must be a non-empty sequence")
        for item in values:
            ivalue = _require_int(f"conversion.{key}[]", item)
            if allowed is not None and ivalue not in allowed:
                raise ValueError(f"conversion.{key} entries must be in {sorted(allowed)}, got {ivalue}")
            if low is not None and ivalue < low:
                raise ValueError(f"conversion.{key} entries must be >= {low}, got {ivalue}")
            if high is not None and ivalue > high:
                raise ValueError(f"conversion.{key} entries must be <= {high}, got {ivalue}")
    offline_p = _require_finite("conversion.offline_probability", conv["offline_probability"])
    if not 0.0 <= offline_p <= 1.0:
        raise ValueError("conversion.offline_probability must be in [0,1]")

    pfta = conv["pfta"]
    if pfta["enabled"] is not True:
        raise ValueError("conversion.pfta.enabled must be true for Step 7")
    if pfta["schedule"] != "linear":
        raise ValueError("conversion.pfta.schedule must be 'linear'")
    if not math.isclose(_require_finite("conversion.pfta.beta_start", pfta["beta_start"]), 1.0, abs_tol=1e-12):
        raise ValueError("conversion.pfta.beta_start must be 1.0")
    if not math.isclose(_require_finite("conversion.pfta.beta_end", pfta["beta_end"]), 0.0, abs_tol=1e-12):
        raise ValueError("conversion.pfta.beta_end must be 0.0")
    frac = _require_finite("conversion.pfta.anneal_fraction", pfta["anneal_fraction"])
    if not 0.0 < frac <= 1.0:
        raise ValueError("conversion.pfta.anneal_fraction must be in (0,1]")

    bnu = conv["bn_unfold"]
    if bnu["enabled"] is not True:
        raise ValueError("conversion.bn_unfold.enabled must be true for Step 7")
    if _require_finite("conversion.bn_unfold.eps", bnu["eps"]) <= 0.0:
        raise ValueError("conversion.bn_unfold.eps must be positive")
    if _require_finite("conversion.bn_unfold.spike_warn_scale", bnu["spike_warn_scale"]) <= 0.0:
        raise ValueError("conversion.bn_unfold.spike_warn_scale must be positive")
    if bnu["fold_back_at_export"] is not True:
        raise ValueError("conversion.bn_unfold.fold_back_at_export must be true (zero extra params at export)")

    trainable = cfg["trainable"]
    for key in ("dwconv", "bn_unfold_affine", "norms"):
        if trainable[key] is not True:
            raise ValueError(f"trainable.{key} must be true for Step 7")
    if trainable["train_decoder"] is not False:
        raise ValueError("trainable.train_decoder must be false: decoder stays frozen initially")
    if trainable["train_joiner"] is not False:
        raise ValueError("trainable.train_joiner must be false: joiner stays frozen initially")
    lora = trainable["lora"]
    if lora["enabled"] is not True:
        raise ValueError("trainable.lora.enabled must be true")
    if _require_int("trainable.lora.rank", lora["rank"], minimum=1) != 16:
        raise ValueError("trainable.lora.rank must be 16 for Step 7 (LoRA r=16)")
    if _require_finite("trainable.lora.alpha", lora["alpha"]) <= 0.0:
        raise ValueError("trainable.lora.alpha must be positive")
    dropout = _require_finite("trainable.lora.dropout", lora["dropout"])
    if not 0.0 <= dropout < 1.0:
        raise ValueError("trainable.lora.dropout must be in [0,1)")
    _require_int("trainable.lora.ffns_per_layer", lora["ffns_per_layer"], minimum=1, maximum=2)
    targets = lora["targets"]
    if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)):
        raise ValueError("trainable.lora.targets must be a sequence")
    unknown = [t for t in targets if t not in ALLOWED_LORA_TARGETS]
    if unknown:
        raise ValueError(f"unknown LoRA targets: {unknown}")
    missing = [t for t in REQUIRED_LORA_TARGETS if t not in targets]
    if missing:
        raise ValueError(f"LoRA r=16 must cover Q/K/V/O + FFN; missing {missing}")

    loss = cfg["loss"]
    for key in ("lambda_token_kl", "lambda_dur_kl", "lambda_anti_blank"):
        if _require_finite(f"loss.{key}", loss[key]) < 0.0:
            raise ValueError(f"loss.{key} must be >= 0")
    if _require_finite("loss.temperature", loss["temperature"]) <= 0.0:
        raise ValueError("loss.temperature must be positive")
    if _require_finite("loss.eps", loss["eps"]) <= 0.0:
        raise ValueError("loss.eps must be positive")
    if loss["anti_blank_hinge"] != "relu_squared":
        raise ValueError("loss.anti_blank_hinge must be 'relu_squared'")

    optim = cfg["optim"]
    if _require_finite("optim.learning_rate", optim["learning_rate"]) <= 0.0:
        raise ValueError("optim.learning_rate must be positive")
    betas = optim["betas"]
    if not isinstance(betas, Sequence) or len(betas) != 2:
        raise ValueError("optim.betas must have two entries")
    for b in betas:
        bf = _require_finite("optim.betas[]", b)
        if not 0.0 <= bf < 1.0:
            raise ValueError("optim.betas entries must be in [0,1)")
    if _require_finite("optim.adam_eps", optim["adam_eps"]) <= 0.0:
        raise ValueError("optim.adam_eps must be positive")
    if _require_finite("optim.weight_decay", optim["weight_decay"]) < 0.0:
        raise ValueError("optim.weight_decay must be >= 0")
    _require_int("optim.max_steps", optim["max_steps"], minimum=1)
    wf = _require_finite("optim.warmup_fraction", optim["warmup_fraction"])
    if not 0.0 <= wf < 1.0:
        raise ValueError("optim.warmup_fraction must be in [0,1)")
    if _require_finite("optim.grad_clip", optim["grad_clip"]) <= 0.0:
        raise ValueError("optim.grad_clip must be positive")
    _require_int("optim.grad_accum_steps", optim["grad_accum_steps"], minimum=1)
    _require_int("optim.log_every_steps", optim["log_every_steps"], minimum=1)

    pilot = cfg["pilot"]
    if _require_int("pilot.min_steps", pilot["min_steps"], minimum=1) != PILOT_MIN_STEPS:
        raise ValueError(f"pilot.min_steps must be {PILOT_MIN_STEPS}")
    if _require_int("pilot.max_steps", pilot["max_steps"], minimum=1) != PILOT_MAX_STEPS:
        raise ValueError(f"pilot.max_steps must be {PILOT_MAX_STEPS}")
    validate_pilot_steps(pilot["steps"])
    if pilot["usd_per_hour"] is not None and _require_finite("pilot.usd_per_hour", pilot["usd_per_hour"]) <= 0.0:
        raise ValueError("pilot.usd_per_hour must be positive when supplied (or null)")
    targets_h = pilot["target_audio_hours"]
    if not isinstance(targets_h, Sequence) or isinstance(targets_h, (str, bytes)) or len(targets_h) == 0:
        raise ValueError("pilot.target_audio_hours must be a non-empty sequence")
    for h in targets_h:
        if _require_finite("pilot.target_audio_hours[]", h) <= 0.0:
            raise ValueError("pilot.target_audio_hours entries must be positive")
    for key in ("blank_jump_warn", "blank_rate_collapse_threshold", "vram_limit_fraction"):
        value = _require_finite(f"pilot.{key}", pilot[key])
        if not 0.0 < value <= 1.0:
            raise ValueError(f"pilot.{key} must be in (0,1]")

    data = cfg["data"]
    _require_int("data.batch_size", data["batch_size"], minimum=1)
    _require_int("data.num_workers", data["num_workers"], minimum=0)
    min_d = _require_finite("data.min_duration", data["min_duration"])
    max_d = _require_finite("data.max_duration", data["max_duration"])
    if min_d < 0.0 or max_d <= min_d:
        raise ValueError("data durations must satisfy 0 <= min_duration < max_duration")
    if not isinstance(data["train_manifests"], Sequence) or isinstance(data["train_manifests"], (str, bytes)):
        raise ValueError("data.train_manifests must be a sequence of manifest paths")

    export = cfg["export"]
    int8 = export["int8"]
    if int8["scheme"] != "per_channel_symmetric_int8":
        raise ValueError("export.int8.scheme must be 'per_channel_symmetric_int8'")
    if int8["weight_dtype"] != "int8":
        raise ValueError("export.int8.weight_dtype must be 'int8'")
    if int8["symmetric"] is not True or int8["per_channel"] is not True:
        raise ValueError("export.int8 must be symmetric and per-channel")
    if _require_int("export.int8.axis", int8["axis"], minimum=0) != 0:
        raise ValueError("export.int8.axis must be 0 (output channels)")
    if _require_int("export.int8.qmax", int8["qmax"], minimum=1, maximum=127) != 127:
        raise ValueError("export.int8.qmax must be 127 for symmetric INT8")
    if _require_int("export.int8.zero_point", int8["zero_point"], minimum=0, maximum=0) != 0:
        raise ValueError("export.int8.zero_point must be 0")
    if not isinstance(int8["op_types"], Sequence) or not int8["op_types"]:
        raise ValueError("export.int8.op_types must be a non-empty sequence")


# ---------------------------------------------------------------------------
# Dynamic cache-aware geometry (L=70..128, Q in {2,4,7}, R in {0,1,2})
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkSpec:
    """One sampled geometry; Q/R/L are 80 ms encoder frames after x8 subsampling."""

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
        return None if self.offline else FRAME_MS * (self.chunk_size + self.right_context)


class ChunkGeometrySampler:
    """Independent per-microbatch sampling: 20% offline, else uniform over L/Q/R."""

    def __init__(self, conversion_config: Mapping[str, Any], seed: int):
        self.left_contexts = tuple(int(v) for v in conversion_config["left_contexts"])
        self.chunk_sizes = tuple(int(v) for v in conversion_config["chunk_sizes"])
        self.right_contexts = tuple(int(v) for v in conversion_config["right_contexts"])
        self.offline_probability = float(conversion_config["offline_probability"])
        if not self.left_contexts or not self.chunk_sizes or not self.right_contexts:
            raise ValueError("empty geometry menu")
        if not 0.0 <= self.offline_probability <= 1.0:
            raise ValueError("offline_probability must be in [0,1]")
        self.rng = np.random.default_rng(int(seed))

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
        return copy.deepcopy(self.rng.bit_generator.state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = copy.deepcopy(dict(state))


def chunk_attention_mask_numpy(
    max_frames: int,
    spec: ChunkSpec,
    lengths: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Allowed masks [B, T(query), T(key)] for cache-aware chunked attention.

    Every query in chunk c sees keys from max(0, cQ-L) through
    min(T-1, cQ+Q-1+R).  Within-chunk future keys are visible; no key beyond
    R frames past the chunk boundary is.  Offline sees the whole valid prefix.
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


# ---------------------------------------------------------------------------
# PFTA: Progressive Future-Tap Annealing (beta 1 -> 0 over first 20% steps)
# ---------------------------------------------------------------------------


def anneal_steps_for(max_steps: Any, anneal_fraction: Any = 0.20) -> int:
    """Number of leading steps over which beta decreases linearly from 1 to 0."""
    steps = _require_int("max_steps", max_steps, minimum=1)
    fraction = _require_finite("anneal_fraction", anneal_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("anneal_fraction must be in (0,1]")
    return max(1, int(math.ceil(fraction * steps - 1e-12)))


def beta_for_step(step: Any, max_steps: Any, anneal_fraction: Any = 0.20) -> float:
    """Zero-based optimizer step -> beta in [0,1].

    beta(0) = 1.0; beta decreases linearly to 0.0 at
    step = ceil(anneal_fraction * max_steps) and stays 0 afterwards.  The
    pilot passes its own step budget as max_steps so a 100-200 step pilot
    traverses the full 1 -> 0 anneal.
    """
    s = _require_int("step", step, minimum=0)
    total = anneal_steps_for(max_steps, anneal_fraction)
    return float(max(0.0, 1.0 - float(s) / float(total)))


def beta_schedule_numpy(n_steps: Any, anneal_fraction: Any = 0.20) -> np.ndarray:
    steps = _require_int("n_steps", n_steps, minimum=1)
    return np.asarray([beta_for_step(i, steps, anneal_fraction) for i in range(steps)], dtype=np.float64)


def _depthwise_weight_3d(weight: np.ndarray) -> np.ndarray:
    w = np.asarray(weight)
    if w.ndim == 3 and w.shape[1] == 1:
        return w
    if w.ndim == 2:
        return w[:, None, :]
    raise ValueError("depthwise weight must have shape [C,1,K] or [C,K]")


def pfta_dwconv_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    chunk_size: int,
    beta: float = 1.0,
    mode: str = "dynamic",
) -> np.ndarray:
    """Reference K-tap depthwise conv with PFTA future-tap scaling.

    * ``offline``: original symmetric same-stride convolution (full future).
    * ``dynamic``: cache-aware chunked conv.  Past/center taps use real left
      history; future taps inside the current chunk are multiplied by
      ``beta``; future taps beyond the chunk end are zero.
    * ``causal``: center-aligned left-only conv with zero future taps.  It is
      exactly the beta=0 limit of ``dynamic`` for every chunk_size (output t
      depends only on x[t-K//2 .. t], zero-padded on the left).

    Unlike minimum-phase conversion, no tap is sign-flipped or L2-rescaled:
    past and center taps are bit-identical for every beta, and only future
    taps (index > K//2) are scaled, which is what preserves GLU polarity.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError("x must have shape [B,C,T]")
    batch, channels, frames = x_arr.shape
    w = _depthwise_weight_3d(weight).astype(np.float64, copy=True)
    if w.shape[0] != channels or w.shape[2] < 1 or w.shape[2] % 2 != 1:
        raise ValueError("expected an odd depthwise kernel with C channels")
    if mode not in {"offline", "dynamic", "causal"}:
        raise ValueError("mode must be offline, dynamic, or causal")
    cs = _require_int("chunk_size", chunk_size, minimum=1)
    beta_f = _require_finite("beta", beta)
    if not 0.0 <= beta_f <= 1.0:
        raise ValueError("beta must be in [0,1]")
    b = np.zeros((channels,), dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
    if b.shape != (channels,):
        raise ValueError("bias must have shape [C]")
    kernel = w.shape[2]
    half = kernel // 2
    if frames == 0:
        return np.zeros_like(x_arr)
    w_use = w.copy()
    if mode == "causal":
        # Zero future taps but keep the original center alignment/delay.
        if half + 1 < kernel:
            w_use[:, 0, half + 1:] = 0.0
    elif mode == "dynamic":
        if half + 1 < kernel:
            w_use[:, 0, half + 1:] *= beta_f
    out = np.zeros_like(x_arr)
    if mode == "causal":
        # Left pad half zeros; right pad half slots are multiplied by zeroed future taps.
        spans = [(0, frames, half, half)]
    elif mode == "offline":
        spans = [(0, frames, half, half)]
    else:
        spans = [(start, min(frames, start + cs), half, half) for start in range(0, frames, cs)]
    for start, end, left_pad, right_pad in spans:
        # Dynamic keeps real left history across chunk boundaries; causal starts at 0.
        source_start = max(0, start - left_pad) if mode in {"dynamic", "causal"} else start
        segment = x_arr[:, :, source_start:end]
        missing_left = left_pad - (start - source_start)
        segment = np.pad(segment, ((0, 0), (0, 0), (missing_left, right_pad)))
        count = end - start
        for tap in range(kernel):
            out[:, :, start:end] += segment[:, :, tap:tap + count] * w_use[None, :, 0, tap, None]
        out[:, :, start:end] += b[None, :, None]
    return out


def future_tap_diagnostics_numpy(weight: np.ndarray) -> dict[str, Any]:
    """Fraction of K-tap kernel energy sitting in future taps (index > K//2)."""
    w = _depthwise_weight_3d(weight).astype(np.float64)
    if w.shape[2] < 3 or w.shape[2] % 2 != 1:
        raise ValueError("expected an odd kernel of size >= 3")
    half = w.shape[2] // 2
    energy = np.sum(w ** 2, axis=(1, 2))
    future_energy = np.sum(w[:, :, half + 1:] ** 2, axis=(1, 2))
    fraction = future_energy / np.maximum(energy, 1e-30)
    return {
        "future_energy_fraction_mean": float(np.mean(fraction)),
        "future_energy_fraction_max": float(np.max(fraction)),
        "per_channel": fraction.tolist(),
    }


# ---------------------------------------------------------------------------
# BN-unfold: BatchNorm1d -> explicit fixed-stat per-channel affine
# ---------------------------------------------------------------------------


def bn_unfold_affine_numpy(
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent per-channel affine: y = x * scale + shift.

    scale = gamma / sqrt(running_var + eps)
    shift = beta - running_mean * scale

    The trainer keeps scale/shift as trainable parameters (norm group) with
    NO batch statistics and NO running-stat updates; initialization is exact
    with respect to the original BatchNorm in eval mode.
    """
    g = np.asarray(gamma, dtype=np.float64)
    b = np.asarray(beta, dtype=np.float64)
    m = np.asarray(running_mean, dtype=np.float64)
    v = np.asarray(running_var, dtype=np.float64)
    if g.ndim != 1 or g.size == 0:
        raise ValueError("gamma must be a non-empty rank-1 array")
    if b.shape != g.shape or m.shape != g.shape or v.shape != g.shape:
        raise ValueError("gamma/beta/running_mean/running_var must share shape [C]")
    if np.any(v < 0.0):
        raise ValueError("running_var must be non-negative")
    eps_f = _require_finite("eps", eps)
    if eps_f <= 0.0:
        raise ValueError("eps must be positive")
    scale = g / np.sqrt(v + eps_f)
    shift = b - m * scale
    return scale, shift


def bn_unfold_forward_numpy(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply the unfolded affine to x [B,C,T] (or [...,C] with channel last)."""
    x_arr = np.asarray(x, dtype=np.float64)
    scale, shift = bn_unfold_affine_numpy(gamma, beta, running_mean, running_var, eps)
    if x_arr.ndim == 3 and x_arr.shape[1] == scale.size:
        return x_arr * scale[None, :, None] + shift[None, :, None]
    if x_arr.ndim >= 1 and x_arr.shape[-1] == scale.size:
        return x_arr * scale + shift
    raise ValueError("x channel dimension does not match affine length")


def fold_bn_unfold_into_conv_numpy(
    weight: np.ndarray,
    bias: np.ndarray | None,
    scale: np.ndarray,
    shift: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold the per-channel affine into the preceding depthwise conv.

    y = scale * conv(x; W, b) + shift == conv(x; W * scale, b * scale + shift).
    Exact at export; adds zero params and zero FLOPs.
    """
    w = _depthwise_weight_3d(weight).astype(np.float64, copy=True)
    channels = w.shape[0]
    s = np.asarray(scale, dtype=np.float64)
    t = np.asarray(shift, dtype=np.float64)
    if s.shape != (channels,) or t.shape != (channels,):
        raise ValueError("scale and shift must have shape [C]")
    b = np.zeros((channels,), dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
    if b.shape != (channels,):
        raise ValueError("bias must have shape [C]")
    w_folded = w * s[:, None, None]
    b_folded = b * s + t
    return w_folded, b_folded


def bn_unfold_layer_diagnostics(
    layer_gamma: Sequence[np.ndarray],
    layer_running_var: Sequence[np.ndarray],
    *,
    eps: float = 1e-5,
    spike_warn_scale: float = 3.0,
    layer_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Per-layer max/mean |BN scale| and spike flags.

    Wave-17 recon reported scale spikes at L01 (4.07) and L22 (7.52); nothing
    is hard-coded here: the caller supplies the real BN parameters and gets
    flagged layers plus the exact affine initialization.
    """
    eps_f = _require_finite("eps", eps)
    warn = _require_finite("spike_warn_scale", spike_warn_scale)
    if eps_f <= 0.0 or warn <= 0.0:
        raise ValueError("eps and spike_warn_scale must be positive")
    if len(layer_gamma) != len(layer_running_var):
        raise ValueError("layer_gamma and layer_running_var length mismatch")
    if layer_names is not None and len(layer_names) != len(layer_gamma):
        raise ValueError("layer_names length mismatch")
    rows = []
    spike_layers: list[int] = []
    overall: list[float] = []
    for idx, (g, v) in enumerate(zip(layer_gamma, layer_running_var)):
        g_arr = np.asarray(g, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if g_arr.ndim != 1 or g_arr.size == 0 or g_arr.shape != v_arr.shape:
            raise ValueError(f"layer {idx}: gamma/running_var must be matching non-empty [C] arrays")
        if np.any(v_arr < 0.0):
            raise ValueError(f"layer {idx}: negative running_var")
        abs_scale = np.abs(g_arr) / np.sqrt(v_arr + eps_f)
        max_scale = float(np.max(abs_scale))
        row = {
            "layer_index": idx,
            "layer_name": str(layer_names[idx]) if layer_names is not None else f"L{idx:02d}",
            "max_abs_scale": max_scale,
            "mean_abs_scale": float(np.mean(abs_scale)),
            "spike": bool(max_scale >= warn),
        }
        rows.append(row)
        overall.append(max_scale)
        if row["spike"]:
            spike_layers.append(idx)
    return {
        "layers": rows,
        "spike_layers": spike_layers,
        "max_abs_scale": max(overall) if overall else None,
        "spike_warn_scale": warn,
        "eps": eps_f,
    }


# ---------------------------------------------------------------------------
# LoRA merge, trainable estimate, per-channel symmetric INT8
# ---------------------------------------------------------------------------


def merge_lora_numpy(
    base_weight: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    alpha: float,
    rank: int | None = None,
) -> np.ndarray:
    """W_merged = W_base + (alpha/r) B @ A; A=[r,in], B=[out,r]."""
    base = np.asarray(base_weight)
    a = np.asarray(lora_a)
    b = np.asarray(lora_b)
    r = a.shape[0] if rank is None else int(rank)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != r or b.shape[1] != r:
        raise ValueError("invalid LoRA ranks")
    if base.ndim != 2 or base.shape != (b.shape[0], a.shape[1]):
        raise ValueError("base/LoRA shapes do not align")
    if r < 1 or not math.isfinite(float(alpha)):
        raise ValueError("rank must be positive and alpha finite")
    delta = (float(alpha) / float(r)) * (b @ a)
    return base + delta.astype(base.dtype, copy=False)


def lora_linear_numpy(
    x: np.ndarray,
    base_weight: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    alpha: float,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Unmerged LoRA linear reference, last axis of x is input features."""
    x_arr = np.asarray(x)
    base = np.asarray(base_weight)
    base_out = x_arr @ base.T
    if bias is not None:
        base_out = base_out + np.asarray(bias)
    a = np.asarray(lora_a)
    b = np.asarray(lora_b)
    if a.ndim != 2 or a.shape[1] != x_arr.shape[-1] or b.shape != (base.shape[0], a.shape[0]):
        raise ValueError("LoRA/base shapes do not align with x")
    delta = (x_arr @ a.T) @ b.T
    return base_out + (float(alpha) / float(a.shape[0])) * delta


def estimate_trainable_parameters(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Arithmetic estimate for the ~1.3% trainable set; real counts override.

    Plan text says '~1.3%: 24 DWConv (221K), norms (~100K), LoRA r=16 on
    Q/K/V/O + FFN (~8M)'.  For d_model=1024, d_ff=4096, r=16:
      * Q/K/V/O LoRA = 3,145,728;
      * FFN LoRA = 3,932,160 per Macaron FFN -> 7,864,320 for the two FFNs
        that Parakeet FastConformer actually has (one-FFN count matches the
        plan's ~8M / ~1.3%).
    """
    model = cfg["model"]
    trainable = cfg["trainable"]
    lora = trainable["lora"]
    d_model = int(model["d_model"])
    d_ff = int(model["d_ff"])
    layers = int(model["expected_layers"])
    kernel = int(model["expected_conv_kernel"])
    rank = int(lora["rank"])
    ffns = int(lora["ffns_per_layer"])
    if lora["enabled"]:
        lora_attn_total = layers * 4 * 2 * rank * d_model
        # Each FFN has two Linears: r*(d_model+d_ff) + r*(d_ff+d_model).
        lora_ffn_per_ffn = 2 * rank * (d_model + d_ff)
        lora_ffn_total = layers * ffns * lora_ffn_per_ffn
    else:
        lora_attn_total = 0
        lora_ffn_total = 0
        lora_ffn_per_ffn = 0
    lora_total = lora_attn_total + lora_ffn_total
    dwconv_weights = layers * d_model * kernel if trainable["dwconv"] else 0
    dwconv_bias = layers * d_model if trainable["dwconv"] else 0
    layer_norms = 5 * 2 * d_model * layers if trainable["norms"] else 0  # norm_ff1/ff2/self_att/conv/out
    bn_unfold_affine = 2 * d_model * layers if trainable["bn_unfold_affine"] else 0
    norms_total = layer_norms + bn_unfold_affine
    total = lora_total + dwconv_weights + dwconv_bias + norms_total
    one_ffn_total = (
        lora_attn_total
        + layers * 1 * lora_ffn_per_ffn
        + dwconv_weights
        + dwconv_bias
        + norms_total
    )
    return {
        "lora_attn_parameters": lora_attn_total,
        "lora_ffn_parameters": lora_ffn_total,
        "lora_parameters": lora_total,
        "dwconv_kernel_weights": dwconv_weights,
        "dwconv_bias": dwconv_bias,
        "layer_norm_parameters": layer_norms,
        "bn_unfold_affine_parameters": bn_unfold_affine,
        "norms_parameters": norms_total,
        "trainable_parameters": total,
        "trainable_percent_of_600m": 100.0 * total / NOMINAL_MODEL_PARAMS,
        "single_ffn_reference_trainable_parameters": one_ffn_total,
        "single_ffn_reference_percent_of_600m": 100.0 * one_ffn_total / NOMINAL_MODEL_PARAMS,
        "decoder_trainable_parameters": 0,
        "joiner_trainable_parameters": 0,
        "note": (
            "Plan's ~8M LoRA / ~1.3% matches one FFN per layer; Parakeet FastConformer has two Macaron FFNs, "
            "so the 2-FFN estimate is ~11.0M LoRA. Norms count 5 LayerNorms + BN-unfold affine per layer "
            "(~295K) rather than the plan's rough ~100K. Decoder/joiner stay frozen. Actual loaded-model "
            "parameter counts must override this estimate."
        ),
    }


def per_channel_symmetric_int8_quantize_numpy(
    weight: np.ndarray,
    axis: int = 0,
    qmax: int = 127,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel symmetric INT8 quantization (zero point 0, range [-qmax, qmax]).

    Returns (q_int8, scale_float32) where scale has keepdims shape along ``axis``
    so that ``dequant = q.astype(float32) * scale`` broadcasts directly.
    """
    w = np.asarray(weight)
    if w.ndim < 1 or w.size == 0:
        raise ValueError("weight must be a non-empty array")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise ValueError("axis must be an integer")
    ax = int(axis)
    if not -w.ndim <= ax < w.ndim:
        raise ValueError("axis out of range")
    ax = ax % w.ndim
    qmax_i = _require_int("qmax", qmax, minimum=1, maximum=127)
    reduce_axes = tuple(i for i in range(w.ndim) if i != ax)
    max_abs = np.max(np.abs(w.astype(np.float64)), axis=reduce_axes, keepdims=True) if reduce_axes else np.abs(w.astype(np.float64))
    scale = (max_abs / float(qmax_i)).astype(np.float32)
    scale = np.where(scale == 0.0, np.float32(1.0), scale).astype(np.float32)
    scaled = w.astype(np.float64) / scale.astype(np.float64)
    q = np.clip(np.rint(scaled), -qmax_i, qmax_i).astype(np.int8)
    return q, scale


def int8_dequantize_numpy(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float32) * np.asarray(scale, dtype=np.float32)


def int8_quantization_report_numpy(weight: np.ndarray, axis: int = 0) -> dict[str, Any]:
    w = np.asarray(weight, dtype=np.float64)
    q, scale = per_channel_symmetric_int8_quantize_numpy(weight, axis=axis)
    deq = int8_dequantize_numpy(q, scale).astype(np.float64)
    err = deq - w
    denom = max(float(np.linalg.norm(w)), 1e-30)
    per_channel_max = np.max(np.abs(w), axis=0) if w.ndim == 2 else None
    return {
        "scheme": "per_channel_symmetric_int8",
        "shape": list(w.shape),
        "scale_shape": list(scale.shape),
        "scale_dtype": str(scale.dtype),
        "q_dtype": str(q.dtype),
        "q_min": int(q.min()),
        "q_max": int(q.max()),
        "zero_point": 0,
        "max_abs_error": float(np.max(np.abs(err))),
        "mean_abs_error": float(np.mean(np.abs(err))),
        "relative_l2_error": float(np.linalg.norm(err) / denom),
        "scale_max_per_channel": float(np.max(per_channel_max)) if per_channel_max is not None else float(np.max(np.abs(w))),
    }


# ---------------------------------------------------------------------------
# TDT Viterbi path P* / emitting frames E* and loss references (NumPy)
# ---------------------------------------------------------------------------


def _log_softmax_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    shifted = x_arr - np.max(x_arr, axis=axis, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def split_tdt_logits_numpy(
    logits: np.ndarray,
    token_logits: int = 1025,
    duration_logits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(logits)
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    if arr.ndim < 1 or arr.shape[-1] != tl + dl:
        raise ValueError(f"expected last dimension token_logits+duration_logits={tl + dl}, got {arr.shape}")
    return arr[..., :tl], arr[..., tl:tl + dl]


def tdt_viterbi_path_numpy(
    token_logprobs: np.ndarray,
    duration_logprobs: np.ndarray,
    targets: Sequence[int] | np.ndarray,
    duration_values: Sequence[int] | np.ndarray,
    blank_index: int,
) -> dict[str, Any]:
    """Reference teacher-forced TDT Viterbi alignment for one utterance.

    Inputs are log-probabilities [T, U+1, V_tok] and [T, U+1, D] with U =
    len(targets).  States are (t, u); blank transitions advance t with d > 0
    (d = 0 blanks are forbidden to prevent self-loops); token targets[u]
    advance u and t by d >= 0.  The optimal path from (0,0) to (T,U) yields
    P* (source lattice positions visited) and E* (positions emitting a token).
    """
    tok = np.asarray(token_logprobs, dtype=np.float64)
    dur = np.asarray(duration_logprobs, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    dvals = [int(v) for v in np.asarray(duration_values).tolist()]
    if tok.ndim != 3 or dur.ndim != 3:
        raise ValueError("token_logprobs [T,U+1,V] and duration_logprobs [T,U+1,D] are required")
    if tok.shape[:2] != dur.shape[:2]:
        raise ValueError("token/duration lattice shapes differ")
    frames, slots, vocab = tok.shape
    if tgt.ndim != 1 or slots != tgt.size + 1:
        raise ValueError("token_logprobs slots must equal len(targets)+1")
    if dur.shape[2] != len(dvals) or not dvals:
        raise ValueError("duration_values must match the duration-logprob dimension")
    if any(d < 0 for d in dvals):
        raise ValueError("duration values must be non-negative")
    if isinstance(blank_index, bool) or not isinstance(blank_index, (int, np.integer)):
        raise ValueError("blank_index must be an integer")
    blank = int(blank_index)
    if not 0 <= blank < vocab:
        raise ValueError("blank_index out of range")
    if np.any((tgt < 0) | (tgt >= vocab) | (tgt == blank)):
        raise ValueError("target tokens must be valid non-blank token ids")
    if not (np.all(np.isfinite(tok)) and np.all(np.isfinite(dur))):
        raise ValueError("log-probabilities must be finite")

    u_total = int(tgt.size)
    neg_inf = -np.inf
    dp = np.full((frames + 1, slots), neg_inf, dtype=np.float64)
    prev_t = np.full((frames + 1, slots), -1, dtype=np.int64)
    prev_u = np.full((frames + 1, slots), -1, dtype=np.int64)
    emit_label = np.full((frames + 1, slots), -1, dtype=np.int64)
    emit_d = np.full((frames + 1, slots), -1, dtype=np.int64)
    dp[0, 0] = 0.0
    for t in range(frames):
        for u in range(slots):
            cur = dp[t, u]
            if not np.isfinite(cur):
                continue
            # blank: must advance time (d > 0)
            for di, d in enumerate(dvals):
                if d <= 0:
                    continue
                nt = t + d
                if nt > frames:
                    continue
                cand = cur + tok[t, u, blank] + dur[t, u, di]
                if cand > dp[nt, u]:
                    dp[nt, u] = cand
                    prev_t[nt, u] = t
                    prev_u[nt, u] = u
                    emit_label[nt, u] = blank
                    emit_d[nt, u] = d
            # token target[u]: advances u and t by d >= 0
            if u < u_total:
                label = int(tgt[u])
                for di, d in enumerate(dvals):
                    nt = t + d
                    if nt > frames:
                        continue
                    cand = cur + tok[t, u, label] + dur[t, u, di]
                    if cand > dp[nt, u + 1]:
                        dp[nt, u + 1] = cand
                        prev_t[nt, u + 1] = t
                        prev_u[nt, u + 1] = u
                        emit_label[nt, u + 1] = label
                        emit_d[nt, u + 1] = d
    if frames == 0 and u_total != 0:
        raise ValueError("no valid TDT Viterbi path reaches (T=0, U>0)")
    if frames > 0 and not np.isfinite(dp[frames, u_total]):
        raise ValueError("no valid TDT Viterbi path reaches (T,U)")

    steps: list[tuple[int, int, int, int]] = []
    t, u = frames, u_total
    guard = 0
    while not (t == 0 and u == 0):
        guard += 1
        if guard > frames + u_total + 2:
            raise RuntimeError("Viterbi backtrace did not terminate")
        pt, pu = int(prev_t[t, u]), int(prev_u[t, u])
        if pt < 0 or pu < 0:
            raise RuntimeError("broken Viterbi backpointer")
        steps.append((pt, pu, int(emit_label[t, u]), int(emit_d[t, u])))
        t, u = pt, pu
    steps.reverse()

    path_mask = np.zeros((frames, slots), dtype=bool)
    emit_mask = np.zeros((frames, slots), dtype=bool)
    for pt, pu, label, _d in steps:
        path_mask[pt, pu] = True
        if label != blank:
            emit_mask[pt, pu] = True
    return {
        "steps": steps,
        "positions": [(pt, pu) for pt, pu, _, _ in steps],
        "path_mask": path_mask,
        "emit_mask": emit_mask,
        "score": float(dp[frames, u_total]),
        "emissions": [(pt, pu, label, d) for pt, pu, label, d in steps if label != blank],
        "target_length": u_total,
    }


def tdt_viterbi_batch_masks_numpy(
    token_logprobs: np.ndarray,
    duration_logprobs: np.ndarray,
    targets: np.ndarray,
    target_lengths: Sequence[int] | np.ndarray,
    duration_values: Sequence[int] | np.ndarray,
    blank_index: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Batch reference for teacher-forced Viterbi P*/E* masks [B,T,Umax+1]."""
    tok = np.asarray(token_logprobs, dtype=np.float64)
    dur = np.asarray(duration_logprobs, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    lengths = np.asarray(target_lengths, dtype=np.int64)
    if tok.ndim != 4 or dur.ndim != 4:
        raise ValueError("token_logprobs [B,T,U+1,V] and duration_logprobs [B,T,U+1,D] are required")
    if tok.shape[:3] != dur.shape[:3]:
        raise ValueError("token/duration batch lattice shapes differ")
    batch, frames, slots, _vocab = tok.shape
    if tgt.ndim != 2 or tgt.shape[0] != batch:
        raise ValueError("targets must have shape [B,Umax]")
    if lengths.ndim != 1 or lengths.shape[0] != batch:
        raise ValueError("target_lengths must have shape [B]")
    if np.any(lengths < 0) or np.any(lengths > tgt.shape[1]) or np.any(lengths + 1 > slots):
        raise ValueError("target_lengths outside target/slot shapes")
    path_mask = np.zeros((batch, frames, slots), dtype=bool)
    emit_mask = np.zeros((batch, frames, slots), dtype=bool)
    paths: list[dict[str, Any]] = []
    for b in range(batch):
        u_len = int(lengths[b])
        result = tdt_viterbi_path_numpy(
            tok[b, :, :u_len + 1, :],
            dur[b, :, :u_len + 1, :],
            tgt[b, :u_len],
            duration_values,
            blank_index,
        )
        path_mask[b, :, :u_len + 1] = result["path_mask"]
        emit_mask[b, :, :u_len + 1] = result["emit_mask"]
        paths.append(result)
    return path_mask, emit_mask, paths


def viterbi_path_nll_numpy(
    student_logits: np.ndarray,
    paths: Sequence[Mapping[str, Any]],
    duration_values: Sequence[int] | np.ndarray,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    blank_index: int = 1024,
) -> float:
    """Reference task surrogate: mean NLL of the teacher Viterbi steps only.

    This is deliberately NOT the full TDT forward-backward loss; the real
    trainer must call NeMo's TDT loss.  It exists so the dry-run/test can
    exercise a finite, correctly shaped task term.
    """
    logits = np.asarray(student_logits, dtype=np.float64)
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    if logits.ndim != 4 or logits.shape[-1] != tl + dl:
        raise ValueError("student_logits must be [B,T,U+1,token_logits+duration_logits]")
    if len(paths) != logits.shape[0]:
        raise ValueError("paths batch size mismatch")
    dvals = [int(d) for d in duration_values]
    if len(dvals) != dl or len(set(dvals)) != len(dvals):
        raise ValueError("duration_values must be unique and match duration_logits")
    d_index = {d: i for i, d in enumerate(dvals)}
    total = 0.0
    count = 0
    for b, result in enumerate(paths):
        for t, u, label, d in result["steps"]:
            if not (0 <= t < logits.shape[1] and 0 <= u < logits.shape[2]):
                raise ValueError("path position outside logits lattice")
            if not 0 <= int(label) < tl or int(d) not in d_index:
                raise ValueError("path label/duration outside logits")
            tok_lp = _log_softmax_numpy(logits[b, t, u, :tl])
            dur_lp = _log_softmax_numpy(logits[b, t, u, tl:tl + dl])
            total += -(tok_lp[int(label)] + dur_lp[d_index[int(d)]])
            count += 1
    if count == 0:
        return 0.0
    return float(total / count)


def _validate_joint_pair(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    mask: np.ndarray,
    token_logits: int,
    duration_logits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(logits_a, dtype=np.float64)
    b = np.asarray(logits_b, dtype=np.float64)
    m = np.asarray(mask)
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    if a.shape != b.shape:
        raise ValueError(f"logit shapes differ: {a.shape} vs {b.shape}")
    if a.ndim < 2 or a.shape[-1] != tl + dl:
        raise ValueError(f"logits must end in token_logits+duration_logits={tl + dl}, got shape {a.shape}")
    if m.dtype != bool or m.shape != a.shape[:-1]:
        raise ValueError(f"mask must be bool with shape {a.shape[:-1]}, got {m.shape}/{m.dtype}")
    return a, b, m


def token_kl_numpy(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    path_mask: np.ndarray,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    temperature: float = 1.0,
    rescale_t_squared: bool = False,
) -> float:
    """Mean KL(teacher token distribution || student token distribution) on P*."""
    t, s, mask = _validate_joint_pair(teacher_logits, student_logits, path_mask, token_logits, duration_logits)
    temp = _require_finite("temperature", temperature)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if not np.any(mask):
        return 0.0
    tl = int(token_logits)
    t_tok = t[..., :tl][mask] / temp
    s_tok = s[..., :tl][mask] / temp
    log_p = _log_softmax_numpy(t_tok, axis=-1)
    log_q = _log_softmax_numpy(s_tok, axis=-1)
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=-1)
    value = float(np.mean(kl))
    return value * (temp ** 2) if rescale_t_squared else value


def duration_kl_numpy(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    emit_mask: np.ndarray,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    temperature: float = 1.0,
    rescale_t_squared: bool = False,
) -> float:
    """Mean KL(teacher duration || student duration) on emitting frames E*."""
    t, s, mask = _validate_joint_pair(teacher_logits, student_logits, emit_mask, token_logits, duration_logits)
    temp = _require_finite("temperature", temperature)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if not np.any(mask):
        return 0.0
    tl, dl = int(token_logits), int(duration_logits)
    t_dur = t[..., tl:tl + dl][mask] / temp
    s_dur = s[..., tl:tl + dl][mask] / temp
    log_p = _log_softmax_numpy(t_dur, axis=-1)
    log_q = _log_softmax_numpy(s_dur, axis=-1)
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=-1)
    value = float(np.mean(kl))
    return value * (temp ** 2) if rescale_t_squared else value


def anti_blank_hinge_numpy(
    causal_logits: np.ndarray,
    offline_logits: np.ndarray,
    emit_mask: np.ndarray,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    blank_index: int = 1024,
) -> float:
    """Mean over E* of [log p_blk(causal) - log p_blk(offline)]_+^2."""
    c, o, mask = _validate_joint_pair(causal_logits, offline_logits, emit_mask, token_logits, duration_logits)
    tl = int(token_logits)
    blank = _require_int("blank_index", blank_index, minimum=0, maximum=tl - 1)
    if not np.any(mask):
        return 0.0
    logp_c = _log_softmax_numpy(c[..., :tl][mask], axis=-1)[:, blank]
    logp_o = _log_softmax_numpy(o[..., :tl][mask], axis=-1)[:, blank]
    hinge = np.maximum(logp_c - logp_o, 0.0)
    return float(np.mean(hinge ** 2))


def tdt_ebd_loss_terms_numpy(
    task_loss: float,
    teacher_logits: np.ndarray,
    student_logits_causal: np.ndarray,
    student_logits_offline: np.ndarray,
    path_mask: np.ndarray,
    emit_mask: np.ndarray,
    cfg: Mapping[str, Any],
) -> dict[str, float]:
    """L_TDT + lambda_token_kl*KL_tok + lambda_dur_kl*KL_dur + lambda_anti_blank*hinge."""
    task = _require_finite("task_loss", task_loss)
    model = cfg["model"]
    loss_cfg = cfg["loss"]
    tl = int(model["token_logits"])
    dl = int(model["duration_logits"])
    blank = int(model["blank_index"])
    temp = float(loss_cfg["temperature"])
    rescale = bool(loss_cfg["rescale_t_squared"])
    tk = token_kl_numpy(
        teacher_logits, student_logits_causal, path_mask,
        token_logits=tl, duration_logits=dl, temperature=temp, rescale_t_squared=rescale,
    )
    dk = duration_kl_numpy(
        teacher_logits, student_logits_causal, emit_mask,
        token_logits=tl, duration_logits=dl, temperature=temp, rescale_t_squared=rescale,
    )
    hg = anti_blank_hinge_numpy(
        student_logits_causal, student_logits_offline, emit_mask,
        token_logits=tl, duration_logits=dl, blank_index=blank,
    )
    total = (
        task
        + float(loss_cfg["lambda_token_kl"]) * tk
        + float(loss_cfg["lambda_dur_kl"]) * dk
        + float(loss_cfg["lambda_anti_blank"]) * hg
    )
    terms = {"total": float(total), "task": float(task), "token_kl": float(tk),
             "duration_kl": float(dk), "anti_blank": float(hg)}
    if not all(math.isfinite(v) for v in terms.values()):
        raise FloatingPointError(f"non-finite TDT-EBD loss terms: {terms}")
    return terms


# ---------------------------------------------------------------------------
# Lazy PyTorch helpers (never imported at module import time)
# ---------------------------------------------------------------------------

_TORCH_CACHE: Any = "unset"


def get_torch() -> Any:
    """Lazily import PyTorch; returns None when it is not installed."""
    global _TORCH_CACHE
    if _TORCH_CACHE == "unset":
        try:
            import torch as _torch  # local import keeps module import light
            _TORCH_CACHE = _torch
        except Exception:  # pragma: no cover - depends on environment
            _TORCH_CACHE = None
    return _TORCH_CACHE


def torch_available() -> bool:
    return get_torch() is not None


def require_torch() -> Any:
    torch = get_torch()
    if torch is None:
        raise RuntimeError("PyTorch is required for this operation; NumPy dry-run and unit tests do not need it")
    return torch


def split_tdt_logits_torch(logits: Any, token_logits: int = 1025, duration_logits: int = 5) -> tuple[Any, Any]:
    require_torch()
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    if logits.ndim < 1 or int(logits.shape[-1]) != tl + dl:
        raise ValueError(f"expected last dimension {tl + dl}, got {tuple(logits.shape)}")
    return logits[..., :tl], logits[..., tl:tl + dl]


def bn_unfold_forward_torch(x: Any, scale: Any, shift: Any) -> Any:
    """x [B,C,T] with trainable per-channel scale/shift [C]."""
    require_torch()
    return x * scale[None, :, None] + shift[None, :, None]


def pfta_dynamic_chunk_depthwise_conv1d_torch(
    x: Any,
    weight: Any,
    bias: Any,
    chunk_size: int,
    beta: float,
) -> Any:
    """Packed differentiable dynamic-chunk DWConv with future taps scaled by beta.

    Matches pfta_dwconv_numpy(..., mode='dynamic', beta=beta): real left
    history across chunk boundaries, future taps zeroed at/after each chunk
    end, and only taps with index > K//2 multiplied by beta.
    """
    torch = require_torch()
    fn = torch.nn.functional
    if x.ndim != 3 or weight.ndim != 3 or int(weight.shape[1]) != 1:
        raise ValueError("expected x[B,C,T] and depthwise weight[C,1,K]")
    batch, channels, frames = (int(v) for v in x.shape)
    kernel = int(weight.shape[-1])
    cs = _require_int("chunk_size", chunk_size, minimum=1)
    beta_f = _require_finite("beta", beta)
    if not 0.0 <= beta_f <= 1.0:
        raise ValueError("beta must be in [0,1]")
    if kernel % 2 != 1 or int(weight.shape[0]) != channels:
        raise ValueError("invalid dynamic depthwise geometry")
    if frames == 0:
        return x
    half = kernel // 2
    w = weight.to(dtype=x.dtype)
    if beta_f != 1.0 and half + 1 < kernel:
        tap_scale = torch.ones(kernel, device=x.device, dtype=w.dtype)
        tap_scale[half + 1:] = beta_f
        w = w * tap_scale[None, None, :]
    starts = torch.arange(0, frames, cs, device=x.device)
    offsets = torch.arange(-half, cs + half, device=x.device)
    indices = starts[:, None] + offsets[None, :]
    chunk_ends = torch.minimum(starts + cs, torch.full_like(starts, frames))
    valid = (indices >= 0) & (indices < chunk_ends[:, None])
    gathered = x.index_select(-1, indices.clamp(0, frames - 1).reshape(-1))
    gathered = gathered.reshape(batch, channels, starts.numel(), indices.shape[1])
    gathered = gathered * valid[None, None, :, :].to(gathered.dtype)
    packed = gathered.permute(0, 2, 1, 3).reshape(batch * starts.numel(), channels, -1)
    b = None if bias is None else bias.to(dtype=gathered.dtype)
    y = fn.conv1d(packed, w, b, stride=1, padding=0, groups=channels)
    y = y.reshape(batch, starts.numel(), channels, cs).permute(0, 2, 1, 3)
    return y.reshape(batch, channels, starts.numel() * cs)[..., :frames]


def token_kl_torch(
    teacher_logits: Any,
    student_logits: Any,
    path_mask: Any,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    temperature: float = 1.0,
    rescale_t_squared: bool = False,
) -> Any:
    torch = require_torch()
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    temp = _require_finite("temperature", temperature)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError("teacher/student logits shapes differ")
    if int(teacher_logits.shape[-1]) != tl + dl:
        raise ValueError("logits last dimension must equal token_logits+duration_logits")
    if tuple(path_mask.shape) != tuple(teacher_logits.shape[:-1]) or path_mask.dtype != torch.bool:
        raise ValueError("path_mask must be bool with shape logits.shape[:-1]")
    t_tok = teacher_logits.detach()[..., :tl][path_mask].float()
    s_tok = student_logits[..., :tl][path_mask].float()
    if int(t_tok.shape[0]) == 0:
        return student_logits.sum() * 0.0
    log_p = torch.log_softmax(t_tok / temp, dim=-1)
    log_q = torch.log_softmax(s_tok / temp, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
    return kl * (temp ** 2) if rescale_t_squared else kl


def duration_kl_torch(
    teacher_logits: Any,
    student_logits: Any,
    emit_mask: Any,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    temperature: float = 1.0,
    rescale_t_squared: bool = False,
) -> Any:
    torch = require_torch()
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    temp = _require_finite("temperature", temperature)
    if temp <= 0.0:
        raise ValueError("temperature must be positive")
    if tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError("teacher/student logits shapes differ")
    if int(teacher_logits.shape[-1]) != tl + dl:
        raise ValueError("logits last dimension must equal token_logits+duration_logits")
    if tuple(emit_mask.shape) != tuple(teacher_logits.shape[:-1]) or emit_mask.dtype != torch.bool:
        raise ValueError("emit_mask must be bool with shape logits.shape[:-1]")
    t_dur = teacher_logits.detach()[..., tl:tl + dl][emit_mask].float()
    s_dur = student_logits[..., tl:tl + dl][emit_mask].float()
    if int(t_dur.shape[0]) == 0:
        return student_logits.sum() * 0.0
    log_p = torch.log_softmax(t_dur / temp, dim=-1)
    log_q = torch.log_softmax(s_dur / temp, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()
    return kl * (temp ** 2) if rescale_t_squared else kl


def anti_blank_hinge_torch(
    causal_logits: Any,
    offline_logits: Any,
    emit_mask: Any,
    *,
    token_logits: int = 1025,
    duration_logits: int = 5,
    blank_index: int = 1024,
) -> Any:
    torch = require_torch()
    tl = _require_int("token_logits", token_logits, minimum=1)
    dl = _require_int("duration_logits", duration_logits, minimum=1)
    blank = _require_int("blank_index", blank_index, minimum=0, maximum=tl - 1)
    if tuple(causal_logits.shape) != tuple(offline_logits.shape):
        raise ValueError("causal/offline logits shapes differ")
    if int(causal_logits.shape[-1]) != tl + dl:
        raise ValueError("logits last dimension must equal token_logits+duration_logits")
    if tuple(emit_mask.shape) != tuple(causal_logits.shape[:-1]) or emit_mask.dtype != torch.bool:
        raise ValueError("emit_mask must be bool with shape logits.shape[:-1]")
    if bool(emit_mask.any()):
        c_tok = causal_logits[..., :tl][emit_mask].float()
        o_tok = offline_logits.detach()[..., :tl][emit_mask].float()
    else:
        return causal_logits.sum() * 0.0
    logp_c = torch.log_softmax(c_tok, dim=-1)[:, blank]
    logp_o = torch.log_softmax(o_tok, dim=-1)[:, blank]
    hinge = torch.clamp(logp_c - logp_o, min=0.0)
    return hinge.pow(2).mean()


def tdt_ebd_loss_terms_torch(
    task_loss: Any,
    teacher_logits: Any,
    student_logits_causal: Any,
    student_logits_offline: Any,
    path_mask: Any,
    emit_mask: Any,
    cfg: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Differentiable torch counterpart of tdt_ebd_loss_terms_numpy.

    task_loss must be NeMo's scalar TDT loss.  Teacher logits and the
    student-offline anti-blank reference are detached.
    """
    torch = require_torch()
    if not torch.is_tensor(task_loss) or int(task_loss.ndim) != 0:
        raise ValueError("task_loss must be a scalar tensor")
    model = cfg["model"]
    loss_cfg = cfg["loss"]
    tl = int(model["token_logits"])
    dl = int(model["duration_logits"])
    blank = int(model["blank_index"])
    temp = float(loss_cfg["temperature"])
    rescale = bool(loss_cfg["rescale_t_squared"])
    tk = token_kl_torch(teacher_logits, student_logits_causal, path_mask, token_logits=tl,
                        duration_logits=dl, temperature=temp, rescale_t_squared=rescale)
    dk = duration_kl_torch(teacher_logits, student_logits_causal, emit_mask, token_logits=tl,
                           duration_logits=dl, temperature=temp, rescale_t_squared=rescale)
    hg = anti_blank_hinge_torch(student_logits_causal, student_logits_offline, emit_mask,
                                token_logits=tl, duration_logits=dl, blank_index=blank)
    task = task_loss.float()
    total = (
        task
        + float(loss_cfg["lambda_token_kl"]) * tk
        + float(loss_cfg["lambda_dur_kl"]) * dk
        + float(loss_cfg["lambda_anti_blank"]) * hg
    )
    metrics = {
        "total": total.detach(),
        "task": task.detach(),
        "token_kl": tk.detach(),
        "duration_kl": dk.detach(),
        "anti_blank": hg.detach(),
    }
    return total, metrics


def merge_lora_torch(base_weight: Any, lora_a: Any, lora_b: Any, alpha: float) -> Any:
    require_torch()
    if lora_a.ndim != 2 or lora_b.ndim != 2 or int(lora_a.shape[0]) != int(lora_b.shape[1]):
        raise ValueError("invalid LoRA ranks")
    rank = int(lora_a.shape[0])
    if rank < 1 or not math.isfinite(float(alpha)):
        raise ValueError("rank must be positive and alpha finite")
    if tuple(base_weight.shape) != (int(lora_b.shape[0]), int(lora_a.shape[1])):
        raise ValueError("base/LoRA shapes do not align")
    delta = (float(alpha) / float(rank)) * (lora_b.float() @ lora_a.float())
    return (base_weight.float() + delta).to(dtype=base_weight.dtype)


# ---------------------------------------------------------------------------
# Hardware fence (explicit flag + CUDA required; laptop/CPU dry-run only)
# ---------------------------------------------------------------------------


class CloudGpuFenceError(PermissionError):
    """Raised when cloud-GPU execution is attempted without authorization or CUDA."""


class NeMoIntegrationRequired(NotImplementedError):
    """Raised when the fenced cloud-GPU path reaches an unimplemented NeMo hook."""

    def __init__(self, message: str, missing: Sequence[str] | None = None):
        super().__init__(message)
        self.missing = list(missing or [])


def detect_cuda_available() -> bool:
    """Lazy CUDA probe; False when PyTorch is absent or CUDA is unavailable."""
    torch = get_torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - environment dependent
        return False


def decide_execution(
    *,
    authorize_cloud_gpu: bool,
    cuda_available: bool,
    pilot: bool,
    pilot_steps: Any = None,
) -> dict[str, Any]:
    """Pure execution-fence decision used by the CLI and unit tests."""
    if not authorize_cloud_gpu:
        return {
            "mode": "dry_run",
            "allowed": False,
            "training_performed": False,
            "reason": "missing_explicit_authorize_cloud_gpu",
            "message": (
                "Laptop/CPU is dry-run only. Cloud GPU execution requires the explicit CLI flag "
                "--authorize-cloud-gpu AND CUDA; without the flag this script never leaves dry-run."
            ),
        }
    if not cuda_available:
        return {
            "mode": "refused",
            "allowed": False,
            "training_performed": False,
            "reason": "cuda_unavailable",
            "message": "Refusing execution: --authorize-cloud-gpu was given but CUDA is not available. Laptop/CPU is dry-run only.",
        }
    if not pilot:
        return {
            "mode": "refused",
            "allowed": False,
            "training_performed": False,
            "reason": "pilot_mode_required_full_training_not_implemented",
            "message": "Only the 100-200 step GPU pilot (--pilot) is planned; full training is not implemented.",
        }
    try:
        steps = validate_pilot_steps(pilot_steps)
    except ValueError as exc:
        return {
            "mode": "refused",
            "allowed": False,
            "training_performed": False,
            "reason": "invalid_pilot_steps",
            "message": str(exc),
        }
    return {
        "mode": "cloud_gpu_pilot",
        "allowed": True,
        "training_performed": False,
        "reason": "authorized_cuda_pilot_requested",
        "pilot_steps": steps,
        "next_boundary": "run_nemo_pilot -> NeMo step hook (unimplemented in this blueprint)",
    }


def assert_cloud_gpu_execution_allowed(*, authorize_cloud_gpu: bool, cuda_available: bool) -> None:
    """Raise CloudGpuFenceError unless explicit authorization AND CUDA are present."""
    if not authorize_cloud_gpu:
        raise CloudGpuFenceError(
            "Fenced cloud-GPU script: refusing execution without explicit --authorize-cloud-gpu. "
            "Laptop/CPU runs are dry-run only."
        )
    if not cuda_available:
        raise CloudGpuFenceError(
            "Fenced cloud-GPU script: refusing execution because CUDA is not available. "
            "Laptop/CPU runs are dry-run only."
        )


# ---------------------------------------------------------------------------
# Pilot driver: 100-200 steps, measures throughput / VRAM / blank stability / cost
# ---------------------------------------------------------------------------

BETA_BIN_ORDER = (
    "beta_[0.75,1.00]",
    "beta_[0.50,0.75)",
    "beta_[0.25,0.50)",
    "beta_(0.00,0.25)",
    "beta_0.00",
)


def _beta_bin_name(beta: float) -> str:
    if beta >= 0.75:
        return BETA_BIN_ORDER[0]
    if beta >= 0.50:
        return BETA_BIN_ORDER[1]
    if beta >= 0.25:
        return BETA_BIN_ORDER[2]
    if beta > 0.0:
        return BETA_BIN_ORDER[3]
    return BETA_BIN_ORDER[4]


class PilotRecorder:
    """Collects per-step pilot measurements; pure Python, no torch/CUDA."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(
        self,
        *,
        step: int,
        beta: float,
        elapsed_seconds: float,
        samples: float,
        audio_seconds: float,
        blank_rate_causal: float,
        blank_rate_offline: float,
        peak_vram_bytes: int | None = None,
        losses: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        step_i = _require_int("step", step, minimum=1)
        beta_f = _require_finite("beta", beta)
        if not 0.0 <= beta_f <= 1.0:
            raise ValueError("beta must be in [0,1]")
        elapsed = _require_finite("elapsed_seconds", elapsed_seconds)
        if elapsed < 0.0:
            raise ValueError("elapsed_seconds must be non-negative")
        samples_f = _require_finite("samples", samples)
        audio_f = _require_finite("audio_seconds", audio_seconds)
        if samples_f < 0.0 or audio_f <= 0.0:
            raise ValueError("samples must be >= 0 and audio_seconds must be > 0")
        bc = _require_finite("blank_rate_causal", blank_rate_causal)
        bo = _require_finite("blank_rate_offline", blank_rate_offline)
        if not 0.0 <= bc <= 1.0 or not 0.0 <= bo <= 1.0:
            raise ValueError("blank rates must be in [0,1]")
        if peak_vram_bytes is not None:
            peak_vram_bytes = _require_int("peak_vram_bytes", peak_vram_bytes, minimum=0)
        clean_losses: dict[str, float] | None = None
        if losses is not None:
            clean_losses = {}
            for key, value in dict(losses).items():
                v = _require_finite(f"losses.{key}", value)
                clean_losses[str(key)] = float(v)
        if self.rows:
            if step_i <= int(self.rows[-1]["step"]):
                raise ValueError("steps must be strictly increasing")
            if elapsed < float(self.rows[-1]["elapsed_seconds"]):
                raise ValueError("elapsed_seconds must be non-decreasing")
        row: dict[str, Any] = {
            "step": step_i,
            "beta": float(beta_f),
            "elapsed_seconds": float(elapsed),
            "samples": float(samples_f),
            "audio_seconds": float(audio_f),
            "blank_rate_causal": float(bc),
            "blank_rate_offline": float(bo),
            "peak_vram_bytes": peak_vram_bytes,
            "losses": clean_losses,
        }
        self.rows.append(row)
        return row


def summarize_pilot(
    rows: Sequence[Mapping[str, Any]],
    *,
    pilot_steps: int | None = None,
    usd_per_hour: float | None = None,
    target_audio_hours: Sequence[float] = (200.0, 960.0),
    blank_jump_warn: float = 0.10,
    blank_rate_collapse_threshold: float = 0.80,
    total_vram_bytes: float | None = None,
    vram_limit_fraction: float = 0.90,
) -> dict[str, Any]:
    """Aggregate pilot rows into throughput, VRAM, blank stability and projections.

    * samples_per_second = utterances (examples) per wall second.
    * audio_seconds_per_wall_second = audio throughput (== audio-hours per
      wall-hour); RTF-equivalent = 1 / audio_seconds_per_wall_second.
    * projected_wall_hours(target H) = H * wall_seconds / total_audio_seconds.
    * projected_cost_usd = projected_wall_hours * usd_per_hour, or None when
      no explicit rate was supplied.  Nothing here is a quote or promise.
    * peak VRAM pressure is flagged only when total_vram_bytes is supplied.
    """
    row_list = [dict(r) for r in rows]
    if not row_list:
        raise ValueError("pilot summary requires at least one logged step")
    rate = None if usd_per_hour is None else _require_finite("usd_per_hour", usd_per_hour)
    if rate is not None and rate <= 0.0:
        raise ValueError("usd_per_hour must be positive when supplied")
    targets_h = [_require_finite("target_audio_hours[]", h) for h in target_audio_hours]
    if not targets_h or any(h <= 0.0 for h in targets_h):
        raise ValueError("target_audio_hours must be non-empty and positive")
    warn = _require_finite("blank_jump_warn", blank_jump_warn)
    collapse_threshold = _require_finite("blank_rate_collapse_threshold", blank_rate_collapse_threshold)
    if not 0.0 < warn <= 1.0 or not 0.0 < collapse_threshold <= 1.0:
        raise ValueError("blank_jump_warn and blank_rate_collapse_threshold must be in (0,1]")
    vram_limit = _require_finite("vram_limit_fraction", vram_limit_fraction)
    if not 0.0 < vram_limit <= 1.0:
        raise ValueError("vram_limit_fraction must be in (0,1]")
    total_vram = None if total_vram_bytes is None else _require_finite("total_vram_bytes", total_vram_bytes)
    if total_vram is not None and total_vram <= 0.0:
        raise ValueError("total_vram_bytes must be positive when supplied")

    bin_values: dict[str, list[tuple[float, float]]] = {name: [] for name in BETA_BIN_ORDER}
    prev_step: int | None = None
    prev_elapsed: float | None = None
    total_samples = 0.0
    total_audio = 0.0
    vram_values: list[float] = []
    betas: list[float] = []
    causal_rates: list[float] = []
    offline_rates: list[float] = []
    for row in row_list:
        step = _require_int("row.step", row["step"], minimum=1)
        beta = _require_finite("row.beta", row["beta"])
        elapsed = _require_finite("row.elapsed_seconds", row["elapsed_seconds"])
        samples = _require_finite("row.samples", row["samples"])
        audio = _require_finite("row.audio_seconds", row["audio_seconds"])
        bc = _require_finite("row.blank_rate_causal", row["blank_rate_causal"])
        bo = _require_finite("row.blank_rate_offline", row["blank_rate_offline"])
        if not 0.0 <= beta <= 1.0:
            raise ValueError("row.beta must be in [0,1]")
        if elapsed < 0.0 or samples < 0.0 or audio <= 0.0:
            raise ValueError("invalid step counts/timing")
        if not 0.0 <= bc <= 1.0 or not 0.0 <= bo <= 1.0:
            raise ValueError("blank rates must be in [0,1]")
        if prev_step is not None and step <= prev_step:
            raise ValueError("rows must have strictly increasing steps")
        if prev_elapsed is not None and elapsed < prev_elapsed:
            raise ValueError("elapsed_seconds must be non-decreasing")
        prev_step, prev_elapsed = step, elapsed
        total_samples += samples
        total_audio += audio
        betas.append(beta)
        causal_rates.append(bc)
        offline_rates.append(bo)
        bin_values[_beta_bin_name(beta)].append((bc, bo))
        if row.get("peak_vram_bytes") is not None:
            pv = _require_finite("row.peak_vram_bytes", row["peak_vram_bytes"])
            if pv < 0.0:
                raise ValueError("peak_vram_bytes must be non-negative")
            vram_values.append(pv)

    wall_seconds = float(row_list[-1]["elapsed_seconds"])
    if wall_seconds <= 0.0:
        raise ValueError("last elapsed_seconds must be positive to compute throughput")
    samples_per_second = total_samples / wall_seconds
    audio_per_wall = total_audio / wall_seconds
    wall_seconds_per_audio_hour = wall_seconds / (total_audio / 3600.0)

    projections = []
    for target in targets_h:
        projected_hours = target * wall_seconds / total_audio
        projections.append({
            "target_audio_hours": float(target),
            "projected_wall_hours": float(projected_hours),
            "projected_cost_usd": None if rate is None else float(projected_hours * rate),
        })

    bins: list[dict[str, Any]] = []
    for name in BETA_BIN_ORDER:
        values = bin_values[name]
        if not values:
            continue
        c_arr = np.asarray([v[0] for v in values], dtype=np.float64)
        o_arr = np.asarray([v[1] for v in values], dtype=np.float64)
        bins.append({
            "bin": name,
            "count": len(values),
            "mean_blank_rate_causal": float(np.mean(c_arr)),
            "max_blank_rate_causal": float(np.max(c_arr)),
            "mean_blank_rate_offline": float(np.mean(o_arr)),
            "mean_blank_rate_gap": float(np.mean(c_arr - o_arr)),
        })
    adjacent = []
    for a, b in zip(bins, bins[1:]):
        adjacent.append({
            "from": a["bin"],
            "to": b["bin"],
            "abs_mean_jump": float(abs(b["mean_blank_rate_causal"] - a["mean_blank_rate_causal"])),
        })
    max_adjacent_bin_jump = max((item["abs_mean_jump"] for item in adjacent), default=0.0)
    logged_jumps = [abs(causal_rates[i] - causal_rates[i - 1]) for i in range(1, len(causal_rates))]
    max_adjacent_logged_jump = max(logged_jumps, default=0.0)
    blank_max = max(causal_rates)
    warnings: list[str] = []
    if blank_max >= collapse_threshold:
        warnings.append("blank_rate_collapse_threshold_exceeded")
    if max_adjacent_bin_jump > warn:
        warnings.append("beta_bin_blank_jump_exceeded")

    peak_vram_bytes = int(max(vram_values)) if vram_values else None
    peak_vram_gib = None if peak_vram_bytes is None else float(peak_vram_bytes / (1024.0 ** 3))
    if total_vram is not None and peak_vram_bytes is not None:
        peak_vram_fraction: float | None = float(peak_vram_bytes / total_vram)
        vram_pressure: bool | None = bool(peak_vram_fraction >= vram_limit)
    else:
        peak_vram_fraction = None
        vram_pressure = None
    summary: dict[str, Any] = {
        "basis": "derived_from_pilot_measurements_not_a_quote",
        "steps_completed": len(row_list),
        "steps_planned": None if pilot_steps is None else int(pilot_steps),
        "first_step": int(row_list[0]["step"]),
        "last_step": int(row_list[-1]["step"]),
        "wall_seconds": wall_seconds,
        "total_samples": float(total_samples),
        "total_audio_seconds": float(total_audio),
        "samples_per_second": float(samples_per_second),
        "audio_seconds_per_wall_second": float(audio_per_wall),
        "audio_hours_per_wall_hour": float(audio_per_wall),
        "wall_seconds_per_audio_hour": float(wall_seconds_per_audio_hour),
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_gib": peak_vram_gib,
        "vram_headroom": {
            "total_vram_bytes": None if total_vram is None else float(total_vram),
            "peak_vram_fraction": peak_vram_fraction,
            "limit_fraction": float(vram_limit),
            "pressure_warn": vram_pressure,
        },
        "beta": {
            "first": float(betas[0]),
            "last": float(betas[-1]),
            "min": float(min(betas)),
            "max": float(max(betas)),
            "nonincreasing": bool(all(betas[i] >= betas[i + 1] - 1e-12 for i in range(len(betas) - 1))),
        },
        "blank_stability": {
            "bins": bins,
            "adjacent_bin_jumps": adjacent,
            "max_adjacent_bin_jump": float(max_adjacent_bin_jump),
            "max_adjacent_logged_jump": float(max_adjacent_logged_jump),
            "blank_rate_first": float(causal_rates[0]),
            "blank_rate_last": float(causal_rates[-1]),
            "blank_rate_min": float(min(causal_rates)),
            "blank_rate_max": float(blank_max),
            "offline_blank_rate_max": float(max(offline_rates)),
            "max_blank_rate_gap": float(max(c - o for c, o in zip(causal_rates, offline_rates))),
            "blank_rate_collapse_threshold": float(collapse_threshold),
            "blank_jump_warn_threshold": float(warn),
            "collapse_detected": bool(blank_max >= collapse_threshold),
            "jump_warn": bool(max_adjacent_bin_jump > warn),
            "stable": len(warnings) == 0,
            "warnings": warnings,
        },
        "cost_projection": {
            "usd_per_hour": rate,
            "targets": projections,
            "note": (
                "No cost is quoted: usd_per_hour was not supplied. Projections are arithmetic extrapolations "
                "from measured pilot throughput, not a guarantee."
                if rate is None
                else "Projected values are arithmetic extrapolations from measured pilot throughput and the "
                     "supplied usd_per_hour, not a quote or guarantee."
            ),
        },
    }
    return summary


def _jsonl_append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def run_pilot_loop(
    *,
    pilot_steps: int,
    anneal_fraction: float,
    cfg: Mapping[str, Any] | None = None,
    step_fn: Callable[[int, float], Mapping[str, Any]],
    output_dir: str | os.PathLike[str] | None = None,
    usd_per_hour: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
    log_every: int | None = None,
    verbose: bool = True,
    total_vram_bytes: float | None = None,
) -> dict[str, Any]:
    """Run a 100-200 step pilot loop around a caller-supplied step closure.

    The loop itself is fully implemented and unit-tested with synthetic step
    closures.  For real training, ``step_fn(step, beta)`` must be the NeMo GPU
    step hook (still unimplemented; see NEMO_UNIMPLEMENTED_BOUNDARIES) and
    must return a mapping with: samples, audio_seconds, blank_rate_causal,
    blank_rate_offline, optional peak_vram_bytes, optional losses.

    ``beta`` is computed with the pilot budget as the schedule horizon, so the
    pilot always traverses beta: 1 -> 0 over its first 20% of steps.
    """
    steps = validate_pilot_steps(pilot_steps)
    frac = _require_finite("anneal_fraction", anneal_fraction)
    if not 0.0 < frac <= 1.0:
        raise ValueError("anneal_fraction must be in (0,1]")
    if not callable(step_fn) or not callable(clock):
        raise TypeError("step_fn and clock must be callable")
    config = copy.deepcopy(DEFAULT_CONFIG) if cfg is None else copy.deepcopy(dict(cfg))
    validate_config(config)
    rate = config["pilot"]["usd_per_hour"] if usd_per_hour is None else _require_finite("usd_per_hour", usd_per_hour)
    if rate is not None and _require_finite("usd_per_hour", rate) <= 0.0:
        raise ValueError("usd_per_hour must be positive when supplied")
    every = int(config["optim"]["log_every_steps"]) if log_every is None else _require_int("log_every", log_every, minimum=1)
    out_path = None if output_dir is None else Path(output_dir)
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        metrics_path = out_path / "metrics.jsonl"
        if metrics_path.exists():
            metrics_path.unlink()
    recorder = PilotRecorder()
    started = float(clock())
    for step in range(1, steps + 1):
        beta = beta_for_step(step - 1, steps, frac)
        metrics = step_fn(step, beta)
        if not isinstance(metrics, Mapping):
            raise TypeError(f"step_fn must return a mapping at step {step}")
        missing = [k for k in ("samples", "audio_seconds", "blank_rate_causal", "blank_rate_offline") if k not in metrics]
        if missing:
            raise KeyError(f"step_fn result at step {step} is missing keys: {missing}")
        elapsed = float(clock()) - started
        row = recorder.record(
            step=step,
            beta=beta,
            elapsed_seconds=elapsed,
            samples=metrics["samples"],
            audio_seconds=metrics["audio_seconds"],
            blank_rate_causal=metrics["blank_rate_causal"],
            blank_rate_offline=metrics["blank_rate_offline"],
            peak_vram_bytes=metrics.get("peak_vram_bytes"),
            losses=metrics.get("losses"),
        )
        if verbose and (step == 1 or step == steps or step % every == 0):
            print(json.dumps({"event": "pilot_step", **row}), flush=True)
        if out_path is not None:
            _jsonl_append(out_path / "metrics.jsonl", {"event": "pilot_step", **row})
    summary = summarize_pilot(
        recorder.rows,
        pilot_steps=steps,
        usd_per_hour=rate,
        target_audio_hours=tuple(float(h) for h in config["pilot"]["target_audio_hours"]),
        blank_jump_warn=float(config["pilot"]["blank_jump_warn"]),
        blank_rate_collapse_threshold=float(config["pilot"]["blank_rate_collapse_threshold"]),
        total_vram_bytes=total_vram_bytes,
        vram_limit_fraction=float(config["pilot"]["vram_limit_fraction"]),
    )
    summary["event"] = "pilot_summary"
    summary["schedule_horizon_steps"] = steps
    summary["anneal_fraction"] = frac
    summary["anneal_steps"] = anneal_steps_for(steps, frac)
    if out_path is not None:
        (out_path / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Export plan (merge + BN-unfold fold-back + per-channel symmetric INT8)
# ---------------------------------------------------------------------------


def build_export_plan(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Plan-only export manifest.  No ONNX graph is exported by this blueprint."""
    config = DEFAULT_CONFIG if cfg is None else cfg
    int8_spec = copy.deepcopy(dict(config["export"]["int8"]))
    return {
        "status": "plan_only_requires_nemo_and_ort_on_cloud_gpu_host",
        "zero_extra_params_after_merge": True,
        "planned_sequence": [
            {
                "step": "merge_lora",
                "implemented_reference": "merge_lora_numpy / merge_lora_torch",
                "implemented_on_cloud": False,
                "detail": "W_base += (alpha/r) B@A for Q/K/V/O + FFN LoRA r=16; remove adapters -> 0 extra params/FLOPs.",
            },
            {
                "step": "fold_bn_unfold_affine",
                "implemented_reference": "fold_bn_unfold_into_conv_numpy",
                "implemented_on_cloud": False,
                "detail": "Fold trained per-channel scale/shift back into the preceding K=9 DWConv weights/bias -> 0 extra params/FLOPs.",
            },
            {
                "step": "save_merged_nemo",
                "implemented_on_cloud": False,
                "requires": "NeMo ASRModel.save_to on the cloud host",
            },
            {
                "step": "export_cache_aware_onnx",
                "implemented_on_cloud": False,
                "requires": "Pinned NeMo/Torch cache-aware encoder/decoder/joiner export; remains an explicit stub (no fake ONNX).",
            },
            {
                "step": "quantize_per_channel_symmetric_int8",
                "implemented_reference": "per_channel_symmetric_int8_quantize_numpy",
                "implemented_on_cloud": False,
                "requires": "ONNX Runtime quantization on the cloud export host; not executed in this blueprint.",
            },
            {
                "step": "parity_and_benchmark",
                "implemented_on_cloud": False,
                "requires": "FP32-vs-INT8 parity, streaming WER/lag/RTF gates; no pass is promised here.",
            },
        ],
        "int8_spec": int8_spec,
        "notes": [
            "Per-channel symmetric INT8: one scale per output channel, zero point 0, signed int8 range [-127, 127].",
            "LoRA merge and BN-unfold fold-back are exact linear refolds; the remaining work is NeMo/ORT plumbing and parity.",
            "PFTA beta=0 streaming DWConv is the center-aligned left-only conv (taps 0..K//2): the cache-aware export must right-align those taps in the K-tap causal window (K//2 left cache) so streaming matches pfta_dwconv_numpy(beta=0), or fold the disabled future taps into zeros.",
        ],
    }


# ---------------------------------------------------------------------------
# Fenced cloud-GPU pilot entry (hits the honest NeMo boundary)
# ---------------------------------------------------------------------------


def build_pilot_manifest(
    cfg: Mapping[str, Any],
    *,
    pilot_steps: int | None = None,
    usd_per_hour: float | None = None,
) -> dict[str, Any]:
    validate_config(cfg)
    steps = validate_pilot_steps(cfg["pilot"]["steps"] if pilot_steps is None else pilot_steps)
    rate = cfg["pilot"]["usd_per_hour"] if usd_per_hour is None else _require_finite("usd_per_hour", usd_per_hour)
    if rate is not None and _require_finite("pilot.usd_per_hour", rate) <= 0.0:
        raise ValueError("usd_per_hour must be positive when supplied")
    frac = float(cfg["conversion"]["pfta"]["anneal_fraction"])
    conv = cfg["conversion"]
    return {
        "event": "pilot_plan",
        "status": "unimplemented_requires_nemo_step_hook",
        "training_performed": False,
        "pilot_steps": steps,
        "schedule_horizon_steps": steps,
        "anneal_fraction": frac,
        "anneal_steps": anneal_steps_for(steps, frac),
        "geometry": {
            "left_contexts": [int(v) for v in conv["left_contexts"]],
            "chunk_sizes": [int(v) for v in conv["chunk_sizes"]],
            "right_contexts": [int(v) for v in conv["right_contexts"]],
            "offline_probability": float(conv["offline_probability"]),
        },
        "loss_weights": {
            "lambda_token_kl": float(cfg["loss"]["lambda_token_kl"]),
            "lambda_dur_kl": float(cfg["loss"]["lambda_dur_kl"]),
            "lambda_anti_blank": float(cfg["loss"]["lambda_anti_blank"]),
        },
        "measures": [
            "samples_per_second (utterances per wall second) and audio_seconds_per_wall_second",
            "peak_vram_bytes via torch.cuda.max_memory_allocated() after CUDA synchronization",
            "blank_rate_causal vs blank_rate_offline at teacher-emitting frames E* across beta bins",
            "projected wall hours for 200 h and 960 h of audio from measured throughput",
            "projected cost only if usd_per_hour is explicitly supplied",
        ],
        "cost_inputs": {
            "usd_per_hour": rate,
            "target_audio_hours": [float(h) for h in cfg["pilot"]["target_audio_hours"]],
            "cost_promised": False,
        },
        "vram_limit_fraction": float(cfg["pilot"]["vram_limit_fraction"]),
        "missing_nemo_hooks": [item["id"] for item in NEMO_UNIMPLEMENTED_BOUNDARIES],
        "note": "No dollar or GPU-hour figure is promised up front; projections require measured pilot throughput.",
    }


def run_nemo_pilot(
    cfg: Mapping[str, Any],
    *,
    pilot_steps: int,
    output_dir: Path,
    usd_per_hour: float | None = None,
) -> dict[str, Any]:
    """Explicit NeMo boundary: writes pilot_plan.json, then refuses to fake a run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_pilot_manifest(cfg, pilot_steps=pilot_steps, usd_per_hour=usd_per_hour)
    (output_dir / "pilot_plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    missing = [item["id"] for item in NEMO_UNIMPLEMENTED_BOUNDARIES]
    raise NeMoIntegrationRequired(
        "Cloud-GPU fence passed and pilot plan written to "
        f"{output_dir / 'pilot_plan.json'}, but no training was performed: the NeMo integration hooks are not "
        "implemented in this Wave-17 Step 7 blueprint. Missing: " + ", ".join(missing),
        missing=missing,
    )


def run_gpu_pilot(
    cfg: Mapping[str, Any],
    *,
    authorize_cloud_gpu: bool,
    cuda_available: bool,
    pilot_steps: int | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    usd_per_hour: float | None = None,
) -> dict[str, Any]:
    """Fenced cloud-GPU pilot entry; refuses before any model/data/output side effect."""
    assert_cloud_gpu_execution_allowed(authorize_cloud_gpu=authorize_cloud_gpu, cuda_available=cuda_available)
    validate_config(cfg)
    steps = validate_pilot_steps(cfg["pilot"]["steps"] if pilot_steps is None else pilot_steps)
    out = Path(output_dir) if output_dir is not None else Path(cfg["runtime"]["output_dir"])
    return run_nemo_pilot(cfg, pilot_steps=steps, output_dir=out, usd_per_hour=usd_per_hour)


# ---------------------------------------------------------------------------
# NumPy-only dry-run (safe on laptop/CPU; imports no torch, NeMo, ORT)
# ---------------------------------------------------------------------------


def numpy_dry_run(
    seed: int = 20261225,
    *,
    cfg: Mapping[str, Any] | None = None,
    pilot_steps: int | None = None,
) -> dict[str, Any]:
    """Validate config and exercise every pure mechanism on tiny random tensors."""
    config = copy.deepcopy(DEFAULT_CONFIG) if cfg is None else copy.deepcopy(dict(cfg))
    validate_config(config)
    steps = validate_pilot_steps(config["pilot"]["steps"] if pilot_steps is None else pilot_steps)
    rng = np.random.default_rng(int(seed))
    model_cfg = config["model"]
    conv_cfg = config["conversion"]
    frac = float(conv_cfg["pfta"]["anneal_fraction"])

    # 1) Geometry sampling and PFTA schedule.
    sampler = ChunkGeometrySampler(conv_cfg, int(seed) + 1)
    drawn = [sampler.sample() for _ in range(2000)]
    offline_fraction = float(np.mean([spec.offline for spec in drawn]))
    streaming = [spec for spec in drawn if not spec.offline]
    anneal_steps = anneal_steps_for(steps, frac)
    schedule = beta_schedule_numpy(steps, frac)
    pilot_schedule = {
        "pilot_steps": steps,
        "anneal_fraction": frac,
        "anneal_steps": anneal_steps,
        "beta_at_step_0": beta_for_step(0, steps, frac),
        "beta_at_half_anneal": beta_for_step(anneal_steps // 2, steps, frac),
        "beta_at_anneal_end": beta_for_step(anneal_steps, steps, frac),
        "beta_at_last_step": beta_for_step(steps - 1, steps, frac),
        "monotone_nonincreasing": bool(np.all(np.diff(schedule) <= 1e-12)),
    }

    # 2) BN-unfold + fold-back + PFTA conv reference over 24 tiny layers.
    layers = int(model_cfg["expected_layers"])
    kernel = int(model_cfg["expected_conv_kernel"])
    channels, frames, q = 8, 32, 4
    x = rng.standard_normal((2, channels, frames)).astype(np.float64)
    gammas = rng.uniform(0.5, 1.5, size=(layers, channels))
    betas_bn = rng.normal(0.0, 0.1, size=(layers, channels))
    means = rng.normal(0.0, 0.1, size=(layers, channels))
    variances = rng.uniform(0.2, 1.0, size=(layers, channels))
    eps = float(conv_cfg["bn_unfold"]["eps"])
    bn_diag = bn_unfold_layer_diagnostics(
        gammas, variances, eps=eps, spike_warn_scale=float(conv_cfg["bn_unfold"]["spike_warn_scale"])
    )
    max_unfold_err = 0.0
    max_fold_err = 0.0
    max_beta1_err = 0.0
    max_beta0_err = 0.0
    future_diag: dict[str, Any] = {}
    for layer in range(layers):
        scale, shift = bn_unfold_affine_numpy(
            gammas[layer], betas_bn[layer], means[layer], variances[layer], eps
        )
        unfolded = bn_unfold_forward_numpy(
            x, gammas[layer], betas_bn[layer], means[layer], variances[layer], eps
        )
        manual_bn = (
            (x - means[layer][None, :, None])
            / np.sqrt(variances[layer][None, :, None] + eps)
            * gammas[layer][None, :, None]
            + betas_bn[layer][None, :, None]
        )
        max_unfold_err = max(max_unfold_err, float(np.max(np.abs(unfolded - manual_bn))))
        weight = 0.15 * rng.standard_normal((channels, 1, kernel))
        bias = 0.01 * rng.standard_normal(channels)
        w_folded, b_folded = fold_bn_unfold_into_conv_numpy(weight, bias, scale, shift)
        y_unfold = pfta_dwconv_numpy(unfolded, weight, bias, chunk_size=q, beta=1.0, mode="offline")
        y_unfold = y_unfold * scale[None, :, None] + shift[None, :, None]
        y_folded = pfta_dwconv_numpy(unfolded, w_folded, b_folded, chunk_size=q, beta=1.0, mode="offline")
        max_fold_err = max(max_fold_err, float(np.max(np.abs(y_unfold - y_folded))))
        if layer == 0:
            future_diag = future_tap_diagnostics_numpy(weight)
            dynamic_one_chunk = pfta_dwconv_numpy(x, weight, bias, chunk_size=frames, beta=1.0, mode="dynamic")
            offline = pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=1.0, mode="offline")
            max_beta1_err = float(np.max(np.abs(dynamic_one_chunk - offline)))
            dynamic_zero = pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=0.0, mode="dynamic")
            causal = pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=0.0, mode="causal")
            max_beta0_err = float(np.max(np.abs(dynamic_zero - causal)))

    # 3) LoRA merge and per-channel symmetric INT8 reference.
    d_in, d_out, rank, alpha = 16, 12, 4, 8.0
    base_w = rng.standard_normal((d_out, d_in))
    lora_a = 0.2 * rng.standard_normal((rank, d_in))
    lora_b = 0.2 * rng.standard_normal((d_out, rank))
    x_lin = rng.standard_normal((3, 5, d_in))
    merged = merge_lora_numpy(base_w, lora_a, lora_b, alpha)
    lora_err = float(np.max(np.abs(lora_linear_numpy(x_lin, base_w, lora_a, lora_b, alpha) - x_lin @ merged.T)))
    int8_report = int8_quantization_report_numpy(merged)

    # 4) TDT Viterbi P*/E* and TDT-EBD losses on a tiny vocab.
    token_logits = 11
    duration_logits = 5
    blank_index = 10
    tiny_cfg = copy.deepcopy(config)
    tiny_cfg["model"].update(
        token_logits=token_logits,
        duration_logits=duration_logits,
        expected_joint_outputs=token_logits + duration_logits,
        blank_index=blank_index,
    )
    validate_config(tiny_cfg)
    bsz, t_frames, targets_arr = 2, 14, np.asarray([[3, 7, 9], [1, 4, 6]], dtype=np.int64)
    target_lengths = np.asarray([2, 3], dtype=np.int64)
    slots = int(targets_arr.shape[1]) + 1
    vocab_total = token_logits + duration_logits
    teacher_logits = rng.standard_normal((bsz, t_frames, slots, vocab_total)) * 0.8
    student_causal = rng.standard_normal((bsz, t_frames, slots, vocab_total)) * 0.8
    student_offline = rng.standard_normal((bsz, t_frames, slots, vocab_total)) * 0.8
    teacher_tok, teacher_dur = split_tdt_logits_numpy(teacher_logits, token_logits, duration_logits)
    path_mask, emit_mask, paths = tdt_viterbi_batch_masks_numpy(
        _log_softmax_numpy(teacher_tok),
        _log_softmax_numpy(teacher_dur),
        targets_arr,
        target_lengths,
        tiny_cfg["model"]["duration_values"],
        blank_index,
    )
    emit_counts = [int(emit_mask[b].sum()) for b in range(bsz)]
    if emit_counts != [int(v) for v in target_lengths]:
        raise RuntimeError(f"Viterbi emitting-frame invariant failed: {emit_counts} vs {target_lengths.tolist()}")
    task_ref = viterbi_path_nll_numpy(
        student_causal, paths, tiny_cfg["model"]["duration_values"],
        token_logits=token_logits, duration_logits=duration_logits, blank_index=blank_index,
    )
    losses = tdt_ebd_loss_terms_numpy(
        task_ref, teacher_logits, student_causal, student_offline, path_mask, emit_mask, tiny_cfg
    )
    if not (math.isfinite(lora_err) and all(math.isfinite(float(v)) for v in losses.values())):
        raise FloatingPointError("NumPy dry-run produced non-finite values")

    return {
        "status": "ok",
        "mode": "dry_run",
        "backend": "numpy",
        "device": "cpu",
        "model_download": False,
        "training_performed": False,
        "cuda_used": False,
        "torch_required": False,
        "fenced": True,
        "fence": {
            "cloud_gpu_only": True,
            "requires_cli_flag": "--authorize-cloud-gpu",
            "requires_cuda": True,
            "laptop_cpu_policy": "dry_run_only",
        },
        "pilot": {
            "steps": steps,
            "min_steps": PILOT_MIN_STEPS,
            "max_steps": PILOT_MAX_STEPS,
            "beta_schedule": pilot_schedule,
            "pilot_driver_status": "run_pilot_loop implemented and unit-tested with synthetic steps; NeMo GPU step hook unimplemented",
            "execution_allowed_in_dry_run": False,
        },
        "geometry": {
            "offline_probability_configured": float(conv_cfg["offline_probability"]),
            "offline_fraction_dry_sample": offline_fraction,
            "chunk_sizes_seen": sorted({spec.chunk_size for spec in streaming}),
            "right_contexts_seen": sorted({spec.right_context for spec in streaming}),
            "left_contexts_seen": sorted({spec.left_context for spec in streaming}),
        },
        "bn_unfold": {
            "layers": layers,
            "max_unfold_equivalence_error": max_unfold_err,
            "max_fold_equivalence_error": max_fold_err,
            "spike_layers_in_random_tiny_diagnostic": bn_diag["spike_layers"],
            "note": "BN-unfold keeps fixed-stat trainable per-channel affine and folds back into DWConv at export (0 extra params).",
        },
        "pfta": {
            "max_beta1_vs_offline_error": max_beta1_err,
            "max_beta0_vs_causal_error": max_beta0_err,
            "future_tap_energy": future_diag,
            "pilot_schedule": pilot_schedule,
            "polarity": "past/center taps unchanged for every beta; only future taps scaled by beta (no sign flip / L2 rescale).",
        },
        "lora_merge_max_abs_error": lora_err,
        "int8": int8_report,
        "losses": losses,
        "loss_shapes": {
            "joint_logits": [bsz, t_frames, slots, vocab_total],
            "path_positions": int(path_mask.sum()),
            "emitting_positions": int(emit_mask.sum()),
            "emitting_counts_per_row": emit_counts,
        },
        "task_loss_kind": "viterbi_path_nll_reference_not_nemo_tdt",
        "trainable_estimate": estimate_trainable_parameters(config),
        "export_plan": build_export_plan(config),
        "nemo_unimplemented_boundaries": copy.deepcopy(NEMO_UNIMPLEMENTED_BOUNDARIES),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default=None, help="Optional JSON config merged over the Step 7 defaults")
    parser.add_argument("--dry-run", action="store_true", help="Force the NumPy CPU dry-run (no torch/NeMo/CUDA)")
    parser.add_argument("--pilot", action="store_true", help="Select the 100-200 step GPU pilot (cloud GPU only)")
    parser.add_argument("--pilot-steps", type=int, default=None, help="Pilot steps in [100,200] (default: config)")
    parser.add_argument(
        "--authorize-cloud-gpu",
        action="store_true",
        help="Explicit user authorization to execute the fenced cloud-GPU pilot; requires CUDA",
    )
    parser.add_argument(
        "--usd-per-hour",
        type=float,
        default=None,
        help="Optional explicit GPU price for cost projection; no default price is assumed",
    )
    parser.add_argument("--output-dir", default=None, help="Override runtime.output_dir for the pilot manifest")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    cuda_probe: Callable[[], bool] | None = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    steps = args.pilot_steps if args.pilot_steps is not None else int(cfg["pilot"]["steps"])
    validate_pilot_steps(steps)

    if args.dry_run or not args.authorize_cloud_gpu:
        result = numpy_dry_run(int(cfg["runtime"]["seed"]), cfg=cfg, pilot_steps=steps)
        if args.dry_run:
            reason = "dry_run_requested"
        else:
            reason = "missing_explicit_authorize_cloud_gpu"
        result["cli"] = {
            "authorize_cloud_gpu_flag": bool(args.authorize_cloud_gpu),
            "pilot_requested": bool(args.pilot),
            "dry_run_flag": bool(args.dry_run),
            "execution_reason": reason,
            "note": "No GPU/NeMo/ORT code executed. Laptop/CPU is dry-run only; pilot training requires --authorize-cloud-gpu plus CUDA.",
        }
        print(json.dumps(result, indent=2))
        return 0

    probe = detect_cuda_available if cuda_probe is None else cuda_probe
    cuda_available = bool(probe())
    decision = decide_execution(
        authorize_cloud_gpu=True,
        cuda_available=cuda_available,
        pilot=bool(args.pilot),
        pilot_steps=steps,
    )
    if not decision["allowed"]:
        print(json.dumps({"status": "refused", **decision, "training_performed": False}, indent=2))
        return 2
    try:
        result = run_gpu_pilot(
            cfg,
            authorize_cloud_gpu=True,
            cuda_available=True,
            pilot_steps=steps,
            output_dir=args.output_dir,
            usd_per_hour=args.usd_per_hour,
        )
    except NeMoIntegrationRequired as exc:
        print(json.dumps({
            "status": "blocked_requires_nemo",
            "mode": "cloud_gpu_pilot",
            "pilot_steps": steps,
            "training_performed": False,
            "error": str(exc),
            "missing": exc.missing,
            "note": "Hardware fence passed, but the NeMo training step hook is not implemented; no training was performed.",
        }, indent=2))
        return 3
    except CloudGpuFenceError as exc:
        print(json.dumps({
            "status": "refused",
            "reason": "fence",
            "training_performed": False,
            "error": str(exc),
        }, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
