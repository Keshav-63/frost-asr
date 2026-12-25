#!/usr/bin/env python3
"""Wave-17 Step 4: JMT-FIR shared-Gram joiner-only probe.

The fitted map is a residual correction to the encoder side of the pre-ReLU
joint state.  If x is the 1024-D encoder hidden state, the stock fp32
(dequantized) joiner computes z = x W_enc + b_enc.  The adapter computes

    z' = z + Phi(x_chunk) V,   Phi = [vec(x_window U), edge_features],

where U contains the first r RIGHT singular vectors of W_enc.T (that is,
``U = Vt[:r].T`` from ``svd(W_enc.T)``).  There is one shared [p,p] Gram for
all 640 outputs, delta=0, and no active-ReLU/channel masks.  The FIR arm uses
Gini predictive-uncertainty weights; the pointwise control uses tau=0 and
unit weights but retains the same four edge inputs.

Calibration is deliberately off-policy: offline greedy teacher predictor
states are paired with the SAME encoder-frame index in the streaming chunks.
Skipped teacher frames are not invented or interpolated.  Consequently the
mandatory pass gate is based on free-running dev_screen pooled OASR WER, never on KL.

Runtime is not the stock stateless one-frame joiner: the temporary fp32 ONNX
joiner receives the current frame, an explicitly clamped chunk window, and
edge features.  This avoids pretending that K>1 temporal context exists in a
[1,1024,1] stock joiner call.  Predictor updates and duration skips use the
production TDT rule and are exercised against a fake decoder in pure tests.

No ORT import/session occurs at module import or in the pure math helpers.
Every real ORT session is created while HeavyLock is held, with ORT 1.22.0,
CPU EP, intra-op threads=2 and inter-op threads=1.  A Step-3 patched-encoder
cache HIT is mandatory: this script never builds/serializes a large encoder.
Only the tiny temporary modified joiner ONNX is serialized.

Exact Step-3 split lists are reused; this script never draws calibration or
screen clips.  Lambda is selected only by free-running pooled OASR WER on calib_dev.
Rank and the pointwise control comparison use pooled OASR WER only on disjoint
dev_screen.  Raw HF and Whisper-proxy WER are separate diagnostics and never
enter any selection, gate, freeze, or locked comparison.
Libri90,
long-27, TV, canaries, and u24_paced22 are inaccessible to fitting/selection.

Typical probe (after Steps 1-3, using Step 3's existing encoder cache)::

    python experiments/exp32_jmt_fir.py probe \
      --step3-json results/wave17_step3_small_e_baseline.json \
      --encoder-cache-dir <Step-3-existing-encoder-cache-dir>

A 20/10 PASS is not sufficient for locked evaluation.  Re-run the probe with
Step-3's exact 180/40 calibration lists, freeze that PASS, then explicitly
unlock the one-shot locked command with its freeze hash.  No command in this
file runs locked evaluation implicitly.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE17 = TMP / "wave17"
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp31_causal_corp as corp  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402

HeavyLock = e1a.HeavyLock

EXPERIMENT_ID = "wave17_step4_jmt_fir_probe_v3_oasr"
SCHEMA_VERSION = 3
DEFAULT_STEP3 = ROOT / "results" / "wave17_step3_small_e_baseline.json"
DEFAULT_OUT = ROOT / "results" / "wave17_step4_jmt_fir_probe.json"
DEFAULT_FROZEN_OUT = ROOT / "results" / "wave17_step4_jmt_fir_frozen.json"
DEFAULT_LOCKED_OUT = ROOT / "results" / "wave17_jmt_fir_locked.json"
DEFAULT_WORK = WAVE17 / "exp32_jmt_fir"
DEFAULT_MODEL_DIR = ROOT / "models-native" / "parakeet06b-v2"

ENC_DIM = 1024
JOINT_DIM = 640
TOKEN_DIM = 1025                 # includes blank=1024
DURATION_DIM = 5
LOGIT_DIM = TOKEN_DIM + DURATION_DIM
BLANK_ID = TOKEN_DIM - 1
RANKS = (32, 64)
MAX_RANK = max(RANKS)
TAU_LEFT = 4
DELTA = 0                       # fixed; no CLI and no sweep
SHARED_MASK_COUNT = 1           # fixed m=1; no per-channel masks
EDGE_DIM = 4
LAM_REL_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
MIN_FREE_BYTES = 2 * 1024 ** 3  # hard >=2 GiB preflight
REQUIRED_ORT_VERSION = "1.22.0"
REQUIRED_THREADS = 2
MIN_DEV_IMPROVEMENT_PP = 2.0
MAX_BLANK_RATE_INCREASE = 0.05  # pre-registered diagnostic explosion guard
MAX_BLANK_RATE = 0.99
MAX_TOKENS_PER_FRAME = 5

CACHE_ARRAYS = (
    "stream_hidden", "bottleneck", "z_stream", "residual", "predictor", "teacher_logits",
    "teacher_frames", "teacher_token_at_join", "chunk_ptr", "chunk_enc_s",
)


class ProbeError(RuntimeError):
    """Base error for an invalid probe contract or unsafe execution."""


class AlignmentError(ProbeError):
    """Teacher/stream frame or predictor-state alignment is invalid."""


class LockedEvalRefused(ProbeError):
    """Locked evidence is not frozen, complete, unused, and authorized."""


# ---------------------------------------------------------------------------
# Generic pure helpers
# ---------------------------------------------------------------------------
def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


def config_hash(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_npz(path: str | Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def disk_space_preflight(path: str | Path, *, min_free_bytes: int = MIN_FREE_BYTES, usage=shutil.disk_usage) -> dict:
    required = int(min_free_bytes)
    if required < MIN_FREE_BYTES:
        raise ValueError(f"JMT-FIR disk floor cannot be lowered below {MIN_FREE_BYTES} bytes")
    p = Path(path)
    probe = p
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = int(usage(str(probe)).free)
    rec = {"path": str(p), "probe_path": str(probe), "free_bytes": free,
           "required_free_bytes": required, "free_gib": free / 1024 ** 3, "ok": free >= required}
    if free < required:
        raise ProbeError(f"disk preflight refused: {probe} has {free / 1024 ** 3:.3f} GiB free; "
                         f"requires >= {required / 1024 ** 3:.3f} GiB")
    return rec


def require_ort_122(version: str) -> str:
    got = str(version)
    if got != REQUIRED_ORT_VERSION:
        raise ProbeError(f"onnxruntime=={REQUIRED_ORT_VERSION} is required, got {got}")
    return got


def stats(values: Sequence[float]) -> dict:
    xs = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {"n": len(xs), "mean": float(np.mean(xs)),
            "p50": float(xs[int(round(0.50 * (len(xs) - 1)))]),
            "p95": float(xs[int(round(0.95 * (len(xs) - 1)))]), "max": float(xs[-1])}


# ---------------------------------------------------------------------------
# Step-3 contract and strict split reuse
# ---------------------------------------------------------------------------
def normalize_pair(value) -> tuple[str, int]:
    if isinstance(value, dict):
        split = value.get("set", value.get("split", value.get("dataset")))
        idx = value.get("idx", value.get("index"))
        if split is None or idx is None:
            raise ValueError(f"bad split item {value!r}")
        value = (split, idx)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("cal:"):
            text = text[4:]
        match = re.fullmatch(r"(test-clean|test-other):(\d+)", text)
        if not match:
            raise ValueError(f"bad Libri pair {value!r}")
        value = (match.group(1), int(match.group(2)))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"bad Libri pair {value!r}")
    split, idx = str(value[0]), int(value[1])
    if split not in ("test-clean", "test-other") or idx < 0:
        raise ValueError(f"bad Libri pair {value!r}")
    return split, idx


def normalize_pairs(values) -> list[tuple[str, int]]:
    if isinstance(values, dict):
        for key in ("items", "keys", "indices", "pairs", "clips"):
            if key in values:
                values = values[key]
                break
    if not isinstance(values, (list, tuple)):
        raise ValueError("split must be a list of (set,idx) pairs")
    return [normalize_pair(v) for v in values]


def validate_split_book(book: dict, held_out: set, *, n_train: Optional[int] = None,
                        n_dev: Optional[int] = None, require_screen30: bool = True) -> dict:
    required = ("calib_train", "calib_dev", "dev_screen")
    if any(k not in book for k in required):
        raise ValueError(f"Step-3 split book must contain {required}")
    out = {k: normalize_pairs(book[k]) for k in required}
    sets = {k: set(v) for k, v in out.items()}
    for k, vals in out.items():
        if len(vals) != len(sets[k]) or not vals:
            raise ValueError(f"duplicate or empty split {k}")
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ka, kb = required[a], required[b]
        overlap = sets[ka] & sets[kb]
        if overlap:
            raise ValueError(f"{ka}/{kb} overlap: {sorted(overlap)[:5]}")
    held = {normalize_pair(v) for v in held_out}
    for k in required:
        overlap = sets[k] & held
        if overlap:
            raise ValueError(f"{k} intersects Libri90/long27/canaries: {sorted(overlap)[:5]}")
    if n_train is not None and len(out["calib_train"]) < int(n_train):
        raise ValueError(f"Step-3 calib_train has {len(out['calib_train'])} < requested {n_train}")
    if n_dev is not None and len(out["calib_dev"]) < int(n_dev):
        raise ValueError(f"Step-3 calib_dev has {len(out['calib_dev'])} < requested {n_dev}")
    if require_screen30:
        screen = out["dev_screen"]
        if len(screen) != 30 or sum(s == "test-clean" for s, _ in screen) != 20:
            raise ValueError("dev_screen must be exactly 30 clips: 20 test-clean + 10 test-other")
        if sum(s == "test-other" for s, _ in screen) != 10:
            raise ValueError("dev_screen must contain 10 test-other clips")
    if n_train is not None:
        out["calib_train"] = out["calib_train"][:int(n_train)]
    if n_dev is not None:
        out["calib_dev"] = out["calib_dev"][:int(n_dev)]
    return out


def _walk_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _walk_dicts(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk_dicts(value)


def _named_values(doc, names: Sequence[str]):
    for d in _walk_dicts(doc):
        for name in names:
            if name in d:
                yield d[name]


def _first_named(doc, names: Sequence[str], default=None):
    return next(iter(_named_values(doc, names)), default)


def parse_geometry(value) -> tuple[int, int]:
    if isinstance(value, str):
        match = re.search(r"[Qq](\d+)[^0-9]+[Aa](\d+)", value)
        if match:
            return int(match.group(1)), int(match.group(2))
    if isinstance(value, dict):
        for key in ("geometry", "config", "selected", "raw_best"):
            if key in value and isinstance(value[key], (dict, str)):
                try:
                    return parse_geometry(value[key])
                except ValueError:
                    pass
        q = value.get("core_q", value.get("Q", value.get("q")))
        a = value.get("lookahead", value.get("A", value.get("a")))
        if q is not None and a is not None:
            q, a = int(q), int(a)
            if q > 0 and a >= 0:
                return q, a
    raise ValueError(f"cannot parse (Q,A) from {value!r}")


def _oasr_wer_percent(value) -> float:
    """Read an explicitly OASR-labeled metric; never infer from raw HF/legacy WER."""
    if isinstance(value, dict):
        scorer = value.get("scorer")
        if scorer is not None and scorer != eval_contract.OASR_SCORER_NAME:
            raise ValueError(f"primary metric scorer must be {eval_contract.OASR_SCORER_NAME}, got {scorer!r}")
        if "pooled_wer_percent" in value:
            return _oasr_wer_percent(value["pooled_wer_percent"])
        if "oasr_wer_percent" in value:
            return _oasr_wer_percent(value["oasr_wer_percent"])
        if "pooled_wer" in value and scorer == eval_contract.OASR_SCORER_NAME:
            return 100.0 * _oasr_wer_percent(value["pooled_wer"])
        if "oasr_wer" in value:
            return _oasr_wer_percent(value["oasr_wer"])
        raise ValueError("metric dict has no pooled OASR WER")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"invalid OASR WER percent {value!r}")
    return number


def extract_step3_contract(doc: dict, *, n_train: int = 20, n_dev: int = 10,
                           held_out: Optional[set] = None) -> dict:
    split_value = _first_named(doc, ("split_book", "splits", "dataset_splits", "split_manifest", "data_splits"))
    if split_value is None:
        # Some runners keep the three lists at top level or under split_discipline.
        for d in _walk_dicts(doc):
            if all(k in d for k in ("calib_train", "calib_dev", "dev_screen")):
                split_value = d
                break
    if split_value is None:
        raise ValueError("Step-3 JSON has no exact calib_train/calib_dev/dev_screen split book")
    book = validate_split_book(split_value, held_out or set(), n_train=n_train, n_dev=n_dev)

    selected = _first_named(doc, ("raw_best_step3_geometry", "raw_best_geometry", "best_raw_geometry",
                                  "selected_raw_geometry", "best_feasible_geometry", "selected_geometry"))
    if selected is None:
        raise ValueError("Step-3 JSON must explicitly identify raw_best_step3_geometry; refusing to re-select")
    q, a = parse_geometry(selected)

    def same_geometry(d):
        try:
            return parse_geometry(d) == (q, a)
        except (ValueError, TypeError):
            return False

    containers = list(_walk_dicts(selected)) if isinstance(selected, dict) else []
    containers += [d for d in _walk_dicts(doc) if d is not selected and same_geometry(d) and d not in containers]
    for key in ("raw_step3_baseline", "raw_baseline", "best_raw_baseline"):
        if isinstance(doc.get(key), dict):
            containers += [d for d in _walk_dicts(doc[key]) if d not in containers]

    def bound_metric(keys, converter):
        # Prefer explicitly pooled/dev_screen fields over generic per-row WER.
        # Multiple different values at the same priority are ambiguous and are
        # refused rather than silently comparing against the wrong geometry.
        for key in keys:
            values = []
            for d in containers:
                if key in d:
                    try:
                        values.append(float(converter(d[key])))
                    except (TypeError, ValueError):
                        continue
            unique = sorted(set(values))
            if len(unique) > 1:
                raise ValueError(f"ambiguous Step-3 {key} values for selected Q{q}/A{a}: {unique[:5]}")
            if unique:
                return unique[0]
        return None

    wer = bound_metric(("raw_dev_screen_oasr_wer_percent", "dev_screen_oasr_wer_percent", "raw_oasr_wer_percent",
                        "oasr_wer_percent", "oasr_wer"), _oasr_wer_percent)
    if wer is None:
        raise ValueError("Step-3 selected raw geometry has no geometry-bound pooled OASR dev_screen WER")
    blank = bound_metric(("dev_screen_blank_rate", "raw_blank_rate", "blank_rate"), float)
    if blank is None or not 0.0 <= blank <= 1.0:
        raise ValueError("Step-3 raw baseline must include geometry-bound blank_rate in [0,1]")
    cache_dir = None
    if isinstance(selected, dict):
        cache_dir = selected.get("encoder_cache_dir", selected.get("cache_dir"))
    memory_only = bool(selected.get("encoder_memory_only") or doc.get("encoder_memory_only"))
    if cache_dir is None and not memory_only:
        cache_dir = _first_named(doc, ("encoder_cache_dir", "geometry_cache_dir", "onnx_cache_dir"))
    return {
        "core_q": q, "lookahead": a, "raw_dev_screen_oasr_wer_percent": float(wer),
        "raw_blank_rate": float(blank), "splits": book, "encoder_cache_dir": cache_dir,
        "encoder_memory_only": memory_only,
        "step3_selected_geometry": to_jsonable(selected),
    }


# ---------------------------------------------------------------------------
# Dequantized joiner and JMT-FIR math
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JoinerWeights:
    W_enc: np.ndarray
    W_pred: np.ndarray
    W_J: np.ndarray
    b_enc: np.ndarray
    b_pred: np.ndarray
    b_J: np.ndarray

    @property
    def enc_dim(self) -> int:
        return int(self.W_enc.shape[0])

    @property
    def joint_dim(self) -> int:
        return int(self.W_enc.shape[1])

    @property
    def logit_dim(self) -> int:
        return int(self.W_J.shape[1])

    @property
    def token_dim(self) -> int:
        return self.logit_dim - DURATION_DIM


def _dequant_initializer(initializers: dict, stem: str) -> np.ndarray:
    q = np.asarray(initializers[stem + "_quantized"])
    scale = float(np.asarray(initializers[stem + "_scale"]).reshape(()))
    zp = float(np.asarray(initializers[stem + "_zero_point"]).reshape(()))
    if not math.isfinite(scale) or scale <= 0 or not 0 <= zp <= 255:
        raise ValueError(f"invalid quantization parameters for {stem}")
    return ((q.astype(np.float32) - np.float32(zp)) * np.float32(scale)).astype(np.float32)


def dequantize_joiner(model_or_path, *, require_real_shapes: bool = True) -> JoinerWeights:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(model_or_path)) if isinstance(model_or_path, (str, Path)) else model_or_path
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    names = ("onnx::MatMul_27", "onnx::MatMul_28", "onnx::MatMul_29")
    for stem in names:
        for suffix in ("_quantized", "_scale", "_zero_point"):
            if stem + suffix not in inits:
                raise ValueError(f"joiner is missing {stem + suffix}")
    w = JoinerWeights(
        W_enc=_dequant_initializer(inits, "onnx::MatMul_27"),
        W_pred=_dequant_initializer(inits, "onnx::MatMul_28"),
        W_J=_dequant_initializer(inits, "onnx::MatMul_29"),
        b_enc=np.asarray(inits["enc.bias"], dtype=np.float32),
        b_pred=np.asarray(inits["pred.bias"], dtype=np.float32),
        b_J=np.asarray(inits["joint_net.2.bias"], dtype=np.float32),
    )
    expected = ((ENC_DIM, JOINT_DIM), (JOINT_DIM, JOINT_DIM), (JOINT_DIM, LOGIT_DIM))
    actual = (w.W_enc.shape, w.W_pred.shape, w.W_J.shape)
    if require_real_shapes and actual != expected:
        raise ValueError(f"joiner weight shapes {actual} != {expected}")
    if not require_real_shapes:
        if w.W_enc.shape[1] != w.W_pred.shape[0] or w.W_pred.shape != (w.joint_dim, w.joint_dim):
            raise ValueError("inconsistent tiny joiner predictor shapes")
        if w.W_J.shape[0] != w.joint_dim or w.logit_dim <= DURATION_DIM:
            raise ValueError("inconsistent tiny joiner output shapes")
    for name in ("b_enc", "b_pred", "b_J"):
        arr = getattr(w, name)
        if arr.ndim != 1 or not np.isfinite(arr).all():
            raise ValueError(f"invalid {name}")
    if w.b_enc.shape != (w.joint_dim,) or w.b_pred.shape != (w.joint_dim,) or w.b_J.shape != (w.logit_dim,):
        raise ValueError("joiner bias shape mismatch")
    for arr in (w.W_enc, w.W_pred, w.W_J):
        if not np.isfinite(arr).all():
            raise ValueError("non-finite dequantized joiner weights")
    return w


def right_singular_bottleneck(W_enc: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(W_enc, dtype=np.float64)
    if W.ndim != 2 or min(W.shape) < 1 or not np.isfinite(W).all():
        raise ValueError("W_enc must be a finite matrix")
    r = int(rank)
    if r < 1 or r > min(W.shape):
        raise ValueError(f"rank {r} outside [1,{min(W.shape)}]")
    _u_left, singular, vt = np.linalg.svd(W.T, full_matrices=False)
    U = np.ascontiguousarray(vt[:r].T, dtype=np.float32)
    if U.shape != (W.shape[0], r):
        raise AssertionError(U.shape)
    return U, singular.astype(np.float64)


def temporal_tau(lookahead: int, pointwise: bool = False) -> tuple[int, int, int]:
    if int(lookahead) < 0:
        raise ValueError("lookahead must be >=0")
    left = 0 if pointwise else TAU_LEFT
    right = 0 if pointwise else min(2, int(lookahead))
    return left, right, left + right + 1


def clamped_window_indices(local_j: int, core: int, tau_left: int, tau_right: int) -> np.ndarray:
    n = int(core)
    if n < 1 or not 0 <= int(local_j) < n:
        raise ValueError(f"local frame {local_j} outside core={n}")
    if int(tau_left) < 0 or int(tau_right) < 0:
        raise ValueError("negative temporal radius")
    # Clamping repeats the actual edge vector.  No zero padding and no access
    # to lookahead, adjacent-chunk history, or future chunks is possible.
    return np.clip(np.arange(int(local_j) - int(tau_left), int(local_j) + int(tau_right) + 1), 0, n - 1)


def edge_features(local_j: int, core_q: int, chunk_index: int) -> np.ndarray:
    j, q, ci = int(local_j), int(core_q), int(chunk_index)
    if q < 1 or j < 0 or ci < 0:
        raise ValueError("bad edge-feature coordinates")
    angle = math.pi * j / q
    return np.asarray([math.sin(angle), math.cos(angle), float(j >= q - 2), float(ci == 0)], dtype=np.float32)


def build_temporal_features(projected_chunks: Sequence[np.ndarray], *, core_q: int, lookahead: int,
                            pointwise: bool = False) -> np.ndarray:
    left, right, k = temporal_tau(lookahead, pointwise)
    if not projected_chunks:
        raise ValueError("at least one chunk is required")
    r = int(np.asarray(projected_chunks[0]).shape[1])
    rows = []
    for ci, chunk in enumerate(projected_chunks):
        x = np.asarray(chunk, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != r or x.shape[0] < 1 or x.shape[0] > int(core_q):
            raise ValueError(f"bad projected chunk {ci}: {x.shape}, rank={r}, Q={core_q}")
        if not np.isfinite(x).all():
            raise ValueError("non-finite projected hidden states")
        for j in range(len(x)):
            window = x[clamped_window_indices(j, len(x), left, right)]
            phi = np.concatenate([window.reshape(-1), edge_features(j, core_q, ci)])
            if phi.shape != (k * r + EDGE_DIM,):
                raise AssertionError(phi.shape)
            rows.append(phi)
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float32))


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("logits must be a finite [N,C] matrix")
    z = x - x.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


def gini_uncertainty_weights(teacher_logits: np.ndarray, *, token_dim: int = TOKEN_DIM) -> np.ndarray:
    logits = np.asarray(teacher_logits)
    if logits.ndim != 2 or logits.shape[1] != int(token_dim) + DURATION_DIM:
        raise ValueError(f"expected [N,{int(token_dim) + DURATION_DIM}] logits, got {logits.shape}")
    p_tok = softmax_rows(logits[:, :int(token_dim)])
    p_dur = softmax_rows(logits[:, int(token_dim):])
    w = ((1.0 - np.sum(p_tok * p_tok, axis=1))
         + 0.5 * (1.0 - np.sum(p_dur * p_dur, axis=1)) + 1e-3)
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("invalid Gini weights")
    return w.astype(np.float64)


def joiner_logits_pairs(weights: JoinerWeights, enc_hidden: np.ndarray, predictor_hidden: np.ndarray,
                        correction: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(enc_hidden, dtype=np.float32)
    u = np.asarray(predictor_hidden, dtype=np.float32)
    if x.ndim == 1:
        x = x[None]
    if u.ndim == 1:
        u = u[None]
    if x.ndim != 2 or u.shape != (len(x), weights.joint_dim) or x.shape[1] != weights.enc_dim:
        raise ValueError(f"bad paired joiner shapes {x.shape}/{u.shape}")
    z = x @ weights.W_enc + weights.b_enc
    if correction is not None:
        c = np.asarray(correction, dtype=np.float32)
        if c.shape != z.shape:
            raise ValueError(f"correction shape {c.shape} != {z.shape}")
        z = z + c
    pred = u @ weights.W_pred + weights.b_pred
    joint = np.maximum(z + pred, 0.0)
    logits = joint @ weights.W_J + weights.b_J
    return np.asarray(logits, dtype=np.float32), np.asarray(z, dtype=np.float32)


class SharedGramAccumulator:
    """The sole m=1 Gram shared by every one of the 640 output channels."""

    def __init__(self, p: int, out_dim: int = JOINT_DIM):
        self.p, self.out_dim = int(p), int(out_dim)
        if self.p < 1 or self.out_dim < 1:
            raise ValueError("bad Gram dimensions")
        self.G = np.zeros((self.p, self.p), dtype=np.float64)
        self.RHS = np.zeros((self.p, self.out_dim), dtype=np.float64)
        self.Gyy = np.zeros(self.out_dim, dtype=np.float64)
        self.weight_sum = 0.0
        self.n_rows = 0

    def update(self, phi: np.ndarray, target: np.ndarray, weight: np.ndarray) -> None:
        x = np.asarray(phi, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        w = np.asarray(weight, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[1] != self.p or y.shape != (len(x), self.out_dim) or len(w) != len(x):
            raise ValueError(f"bad shared-Gram update {x.shape}/{y.shape}/{w.shape}")
        if not len(x) or not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all()):
            raise ValueError("empty or non-finite shared-Gram update")
        if np.any(w <= 0):
            raise ValueError("weights must be strictly positive")
        self.G += (x.T * w) @ x
        self.RHS += (x.T * w) @ y
        self.Gyy += (y * y).T @ w
        self.weight_sum += float(w.sum())
        self.n_rows += len(x)

    def relative_lambda(self, lam_rel: float) -> float:
        rel = float(lam_rel)
        if rel < 0 or not math.isfinite(rel):
            raise ValueError("lam_rel must be finite and >=0")
        scale = float(np.trace(self.G)) / self.p
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Gram has non-positive scale")
        return rel * scale

    def solve(self, lam_rel: float) -> tuple[np.ndarray, float]:
        lam = self.relative_lambda(lam_rel)
        lhs = self.G + lam * np.eye(self.p, dtype=np.float64)
        V = np.linalg.solve(lhs, self.RHS)
        if not np.isfinite(V).all():
            raise ValueError("non-finite ridge solution")
        return V, lam


# ---------------------------------------------------------------------------
# Offline teacher path: exact frame + predictor-state alignment
# ---------------------------------------------------------------------------
def teacher_forced_trace(hidden: np.ndarray, decoder, weights: JoinerWeights) -> dict:
    """Offline greedy teacher with pre-join predictor state at each visited t.

    The returned rows contain ONLY frames visited by the offline duration
    rule.  There is no fabricated predictor state for skipped frames.
    """
    x = np.ascontiguousarray(hidden, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != weights.enc_dim or not len(x):
        raise AlignmentError(f"offline hidden must be [T,{weights.enc_dim}], got {x.shape}")
    d = weights.joint_dim
    token_dim = weights.token_dim
    blank = token_dim - 1
    states = [np.zeros((2, 1, d), dtype=np.float32), np.zeros((2, 1, d), dtype=np.float32)]
    dec_out, states = decoder.run_dec(blank, states)
    t = 0
    tf = 0
    records = []
    pieces = []
    while t < len(x):
        predictor = np.asarray(dec_out, dtype=np.float32).reshape(-1)
        if predictor.shape != (d,):
            raise AlignmentError(f"predictor output shape {dec_out.shape} does not contain {d} values")
        logits, z_off = joiner_logits_pairs(weights, x[t], predictor)
        token_logits = logits[0, :token_dim]
        duration_logits = logits[0, token_dim:]
        y = int(np.argmax(token_logits))
        skip = int(np.argmax(duration_logits))
        records.append({"frame": t, "predictor": predictor.copy(), "logits": logits[0].copy(),
                        "z_off": z_off[0].copy(), "token": y, "duration": skip})
        if y != blank:
            pieces.append(str(decoder.tokens[y]))
            dec_out, states = decoder.run_dec(y, states)
            tf += 1
        if skip > 0:
            tf = 0
        if tf >= MAX_TOKENS_PER_FRAME:
            tf = 0
            skip = 1
        if y == blank and skip == 0:
            tf = 0
            skip = 1
        t += skip
    if not records:
        raise AlignmentError("offline teacher visited zero frames")
    return {
        "frames": np.asarray([r["frame"] for r in records], dtype=np.int64),
        "predictor": np.asarray([r["predictor"] for r in records], dtype=np.float32),
        "logits": np.asarray([r["logits"] for r in records], dtype=np.float32),
        "z_off": np.asarray([r["z_off"] for r in records], dtype=np.float32),
        "token_at_join": np.asarray([r["token"] for r in records], dtype=np.int64),
        "duration_at_join": np.asarray([r["duration"] for r in records], dtype=np.int64),
        "text": se.TDTDecoder.pieces_to_text(pieces),
    }


def aligned_training_target(teacher: dict, stream_hidden: np.ndarray, weights: JoinerWeights) -> dict:
    x = np.asarray(stream_hidden, dtype=np.float32)
    frames = np.asarray(teacher["frames"], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != weights.enc_dim:
        raise AlignmentError("bad streaming hidden shape")
    if DELTA != 0:
        raise AssertionError("Step-4 probe is delta=0 only")
    # TDT duration=0 permits multiple nonblank emissions at the SAME frame.
    # Indices must therefore be nondecreasing, not strictly increasing.
    if len(frames) == 0 or np.any(frames < 0) or np.any(frames >= len(x)) or np.any(np.diff(frames) < 0):
        raise AlignmentError("teacher frame indices are not nondecreasing in-range indices")
    # delta=0: no shift, interpolation, duration expansion, or nearest-frame guess.
    stream_at_teacher = x[frames]
    _logits, z_stream = joiner_logits_pairs(weights, stream_at_teacher, teacher["predictor"])
    residual = np.asarray(teacher["z_off"] - z_stream, dtype=np.float32)
    if residual.shape != (len(frames), weights.joint_dim) or not np.isfinite(residual).all():
        raise AlignmentError("bad residual target")
    return {"z_stream": np.asarray(z_stream, dtype=np.float32), "residual": residual}


# ---------------------------------------------------------------------------
# Raw data, normalization, in-memory-safe encoder setup, feature cache
# ---------------------------------------------------------------------------
def normalized_running_mel(raw_mel: np.ndarray, core_q: int, lookahead: int) -> tuple[np.ndarray, float]:
    raw = np.ascontiguousarray(raw_mel, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw mel must be [128,n], got {raw.shape}")
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(int(core_q), int(lookahead))
    t0 = time.perf_counter()
    body = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    out = body if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([body, tail], axis=1))
    elapsed = time.perf_counter() - t0
    if out.shape != raw.shape:
        raise AlignmentError(f"running normalizer shape {out.shape} != {raw.shape}")
    return out, elapsed


def load_pair_items(book: dict) -> dict[str, list[dict]]:
    out = {}
    for role, pairs in book.items():
        items = []
        by_split = {}
        for split, idx in pairs:
            by_split.setdefault(split, []).append(idx)
        rows = {split: e1a._parquet_rows(split, idxs) for split, idxs in by_split.items()}
        for split, idx in pairs:
            row = rows[split][idx]
            audio = np.asarray(row["audio"], dtype=np.float32)
            t0 = time.perf_counter()
            raw = e1a._raw_logmel(audio)
            frontend_s = time.perf_counter() - t0
            items.append({"key": f"{split}:{idx}", "set": split, "idx": int(idx), "role": role,
                          "ref": str(row.get("text", "")), "dur_s": len(audio) / 16000.0,
                          "raw_mel": np.ascontiguousarray(raw, dtype=np.float32), "frontend_s": frontend_s})
        out[role] = items
    return out


def prepare_normalized_item(item: dict, core_q: int, lookahead: int) -> dict:
    if "norm_mel" not in item:
        mel, seconds = normalized_running_mel(item["raw_mel"], core_q, lookahead)
        item["norm_mel"] = mel
        item["normalizer_s"] = float(seconds)
    return item


def require_encoder_cache_hit(encoder_path: str | Path, cache_dir: str | Path | None, core_q: int,
                              graph_opts: Sequence[str], *, allow_memory_only: bool = False) -> dict:
    """Require an existing graph cache or an explicit in-memory rebuild contract."""
    if cache_dir is None:
        if allow_memory_only:
            return {"memory_only": True, "large_encoder_serialization": False,
                    "encoder_cache_path": None, "encoder_cache_bytes": None}
        raise ProbeError("Step-3 encoder cache directory is required unless memory-only mode is explicit")
    cache = se._cache_file(Path(cache_dir), int(core_q), Path(encoder_path), tuple(graph_opts))
    if not cache.exists() or cache.stat().st_size <= 10_000_000:
        raise ProbeError(f"Step-3 patched encoder cache HIT required (no large serialization allowed): {cache}")
    report = {"encoder_cache_path": str(cache), "encoder_cache_bytes": int(cache.stat().st_size),
              "encoder_cache_sha256": sha256_file(cache), "large_encoder_serialization": False}
    if "linpos_cache" in tuple(graph_opts):
        pos = cache.with_suffix(".linpos.npz")
        if not pos.exists() or pos.stat().st_size <= 1_000_000:
            raise ProbeError(f"Step-3 LinPos cache HIT required: {pos}")
        report["linpos_cache_path"] = str(pos)
        report["linpos_cache_sha256"] = sha256_file(pos)
    return report


def encoder_graph_opts() -> tuple[str, ...]:
    opts = tuple(se.DEFAULT_GRAPH_OPTS)
    return opts if "conv_halo" in opts else opts + ("conv_halo",)


def make_stream_encoder(session, core_q: int, lookahead: int):
    return se.StatefulParakeetEncoder(
        session, core_q=int(core_q), lookahead=int(lookahead), left_cache=128, cache_window=128,
        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True, conv_halo="mean")


def run_stream_hidden(session, norm_mel: np.ndarray, core_q: int, lookahead: int) -> dict:
    enc = make_stream_encoder(session, core_q, lookahead)
    chunks = list(enc.feed_mel(norm_mel)) + list(enc.finish())
    if not chunks:
        raise AlignmentError("streaming encoder emitted zero chunks")
    for expected, ch in enumerate(chunks):
        if int(ch.chunk) != expected or int(ch.emitted_before) != sum(len(c.frames) for c in chunks[:expected]):
            raise AlignmentError("non-contiguous streaming chunk coordinates")
    hidden = [np.ascontiguousarray(ch.frames, dtype=np.float32) for ch in chunks]
    return {"hidden_chunks": hidden, "chunk_ptr": np.asarray([0] + list(np.cumsum([len(x) for x in hidden])), dtype=np.int64),
            "chunk_enc_s": np.asarray([ch.enc_s for ch in chunks], dtype=np.float64), "chunks": chunks}


def feature_signature(item: dict, role: str, core_q: int, lookahead: int, joiner_sha: str, U: np.ndarray) -> dict:
    return {"schema": SCHEMA_VERSION, "experiment": EXPERIMENT_ID, "key": item["key"], "role": role,
            "core_q": int(core_q), "lookahead": int(lookahead), "joiner_sha256": joiner_sha,
            "U_max_sha256": sha256_array(U), "raw_mel_sha256": sha256_array(item["raw_mel"]),
            "max_rank": MAX_RANK, "delta": DELTA, "conv_halo": "mean", "normalizer": "aligned_running"}


class FeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def paths(self, role: str, key: str) -> tuple[Path, Path]:
        safe = key.replace(":", "_")
        base = self.root / role / safe
        return base.with_suffix(".npz"), base.with_suffix(".json")

    def load(self, signature: dict) -> Optional[dict]:
        npz, meta = self.paths(signature["role"], signature["key"])
        if not npz.exists() and not meta.exists():
            return None
        if not npz.exists() or not meta.exists():
            raise ProbeError(f"incomplete feature checkpoint {npz}/{meta}")
        got = json.loads(meta.read_text(encoding="utf-8"))
        if got.get("signature") != signature:
            raise ProbeError(f"feature checkpoint signature mismatch: {meta}; use a fresh work dir")
        with np.load(npz, allow_pickle=False) as z:
            if any(name not in z for name in CACHE_ARRAYS):
                raise ProbeError(f"feature cache missing arrays: {npz}")
            arrays = {name: np.asarray(z[name]) for name in z.files}
        expected_n = len(arrays["teacher_frames"])
        if arrays["stream_hidden"].shape != (int(arrays["chunk_ptr"][-1]), ENC_DIM):
            raise ProbeError("bad cached stream_hidden shape")
        if arrays["bottleneck"].shape != (int(arrays["chunk_ptr"][-1]), MAX_RANK):
            raise ProbeError("bad cached bottleneck shape")
        for name in ("z_stream", "residual", "predictor", "teacher_logits", "teacher_token_at_join"):
            if len(arrays[name]) != expected_n:
                raise ProbeError(f"cached {name} is not teacher-frame aligned")
        if arrays["z_stream"].shape[1] != JOINT_DIM or arrays["residual"].shape != arrays["z_stream"].shape:
            raise ProbeError("bad cached residual shape")
        if arrays["teacher_logits"].shape != (expected_n, LOGIT_DIM):
            raise ProbeError("bad cached teacher logits")
        if np.any(arrays["teacher_frames"] < 0) or np.any(arrays["teacher_frames"] >= len(arrays["bottleneck"])):
            raise ProbeError("cached teacher frame out of range")
        arrays["meta"] = got
        return arrays

    def save(self, signature: dict, arrays: dict, public_meta: Optional[dict] = None) -> None:
        npz, meta = self.paths(signature["role"], signature["key"])
        atomic_npz(npz, **{k: v for k, v in arrays.items() if isinstance(v, np.ndarray)})
        atomic_json(meta, {"signature": signature, "public": public_meta or {}})


def extract_feature_record(item: dict, role: str, session, decoder, weights: JoinerWeights,
                           U_max: np.ndarray, core_q: int, lookahead: int) -> tuple[dict, dict]:
    prepare_normalized_item(item, core_q, lookahead)
    t0 = time.perf_counter()
    offline_hidden = se.single_shot_encode(session, se.normalize_utterance_raw(item["raw_mel"]))
    offline_enc_s = time.perf_counter() - t0
    teacher = teacher_forced_trace(offline_hidden, decoder, weights)
    stream = run_stream_hidden(session, item["norm_mel"], core_q, lookahead)
    stream_hidden = np.ascontiguousarray(np.concatenate(stream["hidden_chunks"], axis=0), dtype=np.float32)
    if stream_hidden.shape != offline_hidden.shape:
        raise AlignmentError(f"offline/stream frame mismatch for {item['key']}: "
                             f"{offline_hidden.shape} vs {stream_hidden.shape}; refusing interpolation")
    target = aligned_training_target(teacher, stream_hidden, weights)
    arrays = {
        "stream_hidden": stream_hidden,
        "bottleneck": np.ascontiguousarray(stream_hidden @ U_max, dtype=np.float32),
        "z_stream": target["z_stream"], "residual": target["residual"],
        "predictor": teacher["predictor"], "teacher_logits": teacher["logits"],
        "teacher_frames": teacher["frames"], "teacher_token_at_join": teacher["token_at_join"],
        "chunk_ptr": stream["chunk_ptr"], "chunk_enc_s": stream["chunk_enc_s"],
    }
    public = {"ref_raw": str(item.get("ref", "")), "teacher_hyp_raw": teacher["text"],
              "teacher_text": teacher["text"], "offline_enc_s": offline_enc_s,
              "stream_enc_s": float(stream["chunk_enc_s"].sum()), "n_frames": len(stream_hidden),
              "n_teacher_joins": len(teacher["frames"]), "normalizer_s": item["normalizer_s"],
              "frontend_s": item.get("frontend_s", 0.0)}
    return arrays, public


def phi_from_cache(cache: dict, rank: int, pointwise: bool, core_q: int, lookahead: int) -> np.ndarray:
    b = np.asarray(cache["bottleneck"][:, :int(rank)], dtype=np.float32)
    ptr = np.asarray(cache["chunk_ptr"], dtype=np.int64)
    chunks = [b[int(ptr[i]):int(ptr[i + 1])] for i in range(len(ptr) - 1)]
    phi = build_temporal_features(chunks, core_q=core_q, lookahead=lookahead, pointwise=pointwise)
    return np.ascontiguousarray(phi[np.asarray(cache["teacher_frames"], dtype=np.int64)])


# ---------------------------------------------------------------------------
# Lambda-on-calib_dev fit and teacher-forced metrics
# ---------------------------------------------------------------------------
def kl_agreement_accumulator(student_logits: np.ndarray, teacher_logits: np.ndarray, token_dim: int) -> dict:
    s = np.asarray(student_logits, dtype=np.float64)
    t = np.asarray(teacher_logits, dtype=np.float64)
    if s.shape != t.shape or s.ndim != 2 or s.shape[1] != token_dim + DURATION_DIM:
        raise ValueError("KL shape mismatch")
    out = {"n": len(s)}
    for name, sl in (("token", slice(0, token_dim)), ("duration", slice(token_dim, None))):
        ps = softmax_rows(s[:, sl])
        pt = softmax_rows(t[:, sl])
        tiny = np.finfo(np.float64).tiny
        kl = np.sum(pt * (np.log(np.maximum(pt, tiny)) - np.log(np.maximum(ps, tiny))), axis=1)
        out[name + "_kl_sum"] = float(kl.sum())
        out[name + "_agree"] = int(np.sum(np.argmax(s[:, sl], axis=1) == np.argmax(t[:, sl], axis=1)))
    return out


def merge_metric_sums(records: Sequence[dict]) -> dict:
    n = sum(int(r["n"]) for r in records)
    if not n:
        raise ValueError("zero teacher-forced rows")
    out = {"n": n}
    for name in ("token", "duration"):
        out[name + "_kl"] = sum(float(r[name + "_kl_sum"]) for r in records) / n
        out[name + "_agreement"] = sum(int(r[name + "_agree"]) for r in records) / n
    out["combined_kl"] = out["token_kl"] + out["duration_kl"]
    return out


def teacher_forced_metrics(caches: Sequence[dict], weights: JoinerWeights, U: np.ndarray, V: Optional[np.ndarray],
                           *, core_q: int, lookahead: int, pointwise: bool) -> dict:
    baseline_records, adapted_records = [], []
    for cache in caches:
        phi = phi_from_cache(cache, U.shape[1], pointwise, core_q, lookahead)
        pred = np.asarray(cache["predictor"], dtype=np.float32)
        teacher = np.asarray(cache["teacher_logits"], dtype=np.float32)
        # Recover x W_enc from cached z by evaluating correction directly in z space.
        z0 = np.asarray(cache["z_stream"], dtype=np.float32)
        pred_joint = pred @ weights.W_pred + weights.b_pred
        base_logits = np.maximum(z0 + pred_joint, 0.0) @ weights.W_J + weights.b_J
        baseline_records.append(kl_agreement_accumulator(base_logits, teacher, weights.token_dim))
        if V is not None:
            correction = phi @ V
            new_logits = np.maximum(z0 + correction + pred_joint, 0.0) @ weights.W_J + weights.b_J
            adapted_records.append(kl_agreement_accumulator(new_logits, teacher, weights.token_dim))
    return {"baseline": merge_metric_sums(baseline_records),
            "adapted": merge_metric_sums(adapted_records) if V is not None else None}


def fit_signature(train: Sequence[dict], dev: Sequence[dict], rank: int, pointwise: bool,
                  core_q: int, lookahead: int, joiner_sha: str) -> dict:
    return {"schema": SCHEMA_VERSION, "experiment": EXPERIMENT_ID, "rank": int(rank),
            "pointwise": bool(pointwise), "tau_left": temporal_tau(lookahead, pointwise)[0],
            "tau_right": temporal_tau(lookahead, pointwise)[1], "delta": DELTA, "m": SHARED_MASK_COUNT,
            "core_q": int(core_q), "lookahead": int(lookahead), "joiner_sha256": joiner_sha,
            "train_keys": [c["meta"]["signature"]["key"] for c in train],
            "dev_keys": [c["meta"]["signature"]["key"] for c in dev],
            "lambda_selection_split": "calib_dev", "lambda_rel_grid": list(LAM_REL_GRID)}


def fit_candidate(train: Sequence[dict], dev: Sequence[dict], weights: JoinerWeights, U_max: np.ndarray,
                  *, rank: int, pointwise: bool, core_q: int, lookahead: int, joiner_sha: str,
                  store_dir: str | Path) -> tuple[dict, dict[str, dict]]:
    """Fit every lambda, but leave selection PENDING free-running calib_dev OASR WER."""
    rank = int(rank)
    if rank not in RANKS:
        raise ValueError(f"rank must be one of {RANKS}")
    U = np.ascontiguousarray(U_max[:, :rank])
    left, right, k = temporal_tau(lookahead, pointwise)
    p = k * rank + EDGE_DIM
    sig = fit_signature(train, dev, rank, pointwise, core_q, lookahead, joiner_sha)
    stem = f"{'pointwise' if pointwise else 'fir'}_r{rank}"
    record_path = Path(store_dir) / f"{stem}.json"
    if record_path.exists():
        rec = json.loads(record_path.read_text(encoding="utf-8"))
        if rec.get("signature") != sig:
            raise ProbeError(f"fit signature mismatch for {stem}; use a fresh work dir")
        arrays_by_lambda = {}
        for cand in rec["lambda_candidates"]:
            model_path = Path(cand["model_path"])
            if not model_path.exists():
                raise ProbeError(f"missing lambda fit artifact {model_path}")
            with np.load(model_path, allow_pickle=False) as z:
                arrays = {"U": np.asarray(z["U"]), "V": np.asarray(z["V"])}
            if arrays["U"].shape != (weights.enc_dim, rank) or arrays["V"].shape != (p, weights.joint_dim):
                raise ProbeError("cached fit array shape mismatch")
            if cand["model_sha256"] != sha256_file(model_path):
                raise ProbeError(f"cached fit hash mismatch for {cand['lambda_id']}")
            if cand["U_sha256"] != sha256_array(arrays["U"]) or cand["V_sha256"] != sha256_array(arrays["V"]):
                raise ProbeError(f"cached fit array hash mismatch for {cand['lambda_id']}")
            arrays_by_lambda[cand["lambda_id"]] = arrays
        return rec, arrays_by_lambda

    gram = SharedGramAccumulator(p, weights.joint_dim)
    gram_wall = 0.0
    for cache in train:
        phi = phi_from_cache(cache, rank, pointwise, core_q, lookahead)
        w = (np.ones(len(phi), dtype=np.float64) if pointwise
             else gini_uncertainty_weights(cache["teacher_logits"], token_dim=weights.token_dim))
        t0 = time.perf_counter()
        gram.update(phi, cache["residual"], w)
        gram_wall += time.perf_counter() - t0
    if gram.n_rows < p:
        raise ProbeError(f"insufficient calib_train rows {gram.n_rows} for p={p}")

    candidates = []
    arrays_by_lambda = {}
    for lambda_index, lam_rel in enumerate(LAM_REL_GRID):
        lambda_id = f"lam{lambda_index:02d}"
        t0 = time.perf_counter()
        V, lam_abs = gram.solve(lam_rel)
        solve_s = time.perf_counter() - t0  # measured, never a promised <0.1 s
        metrics = teacher_forced_metrics(dev, weights, U, V, core_q=core_q, lookahead=lookahead,
                                         pointwise=pointwise)
        arrays = {"U": U.astype(np.float32), "V": V.astype(np.float32)}
        model_path = Path(store_dir) / f"{stem}_{lambda_id}.npz"
        atomic_npz(model_path, **arrays)
        arrays_by_lambda[lambda_id] = arrays
        candidates.append({
            "lambda_id": lambda_id, "lambda_rel": float(lam_rel), "lambda_abs": float(lam_abs),
            "solve_wall_s": float(solve_s), "teacher_forced": metrics,
            "model_path": str(model_path), "model_sha256": sha256_file(model_path),
            "U_sha256": sha256_array(arrays["U"]), "V_sha256": sha256_array(arrays["V"]),
        })
    rec = {
        "candidate_id": stem, "signature": sig, "record_path": str(record_path),
        "rank": rank, "pointwise": bool(pointwise), "tau_left": left, "tau_right": right,
        "K": k, "p": p, "delta": DELTA, "shared_gram_m": SHARED_MASK_COUNT,
        "weighting": "unit" if pointwise else "gini_predictive_uncertainty",
        "lambda_selection": "PENDING free-running pooled oasr_wer on calib_dev ONLY",
        "selected_lambda_id": None, "selected_lambda_rel": None,
        "lambda_candidates": candidates, "gram_wall_s": float(gram_wall),
        "n_train_rows": gram.n_rows, "n_dev_rows": candidates[0]["teacher_forced"]["baseline"]["n"],
        "n_dev_clips": len(dev), "calib_dev": None,
        "actual_solve_wall_time_note": "Measured wall time; the plan's <0.1 s estimate is not asserted.",
    }
    atomic_json(record_path, rec)
    return rec, arrays_by_lambda


def select_lambda_oasr(rec: dict, pooled_by_lambda: dict[str, dict]) -> dict:
    """Select lambda ONLY by free-running pooled OASR WER on calib_dev."""
    expected = {c["lambda_id"] for c in rec["lambda_candidates"]}
    if set(pooled_by_lambda) != expected:
        raise ProbeError(f"calib_dev OASR lambda grid incomplete for {rec['candidate_id']}")
    for lambda_id, pool in pooled_by_lambda.items():
        if int(pool["n_clips"]) != int(rec["n_dev_clips"]):
            raise ProbeError(f"calib_dev clip count mismatch for {rec['candidate_id']} {lambda_id}")
        if pool.get("oasr_wer", {}).get("scorer") != eval_contract.OASR_SCORER_NAME:
            raise ProbeError("lambda selection requires the official OASR scorer")
    def key(cand):
        pool = pooled_by_lambda[cand["lambda_id"]]
        return (float(pool["oasr_wer_percent"]),
                float(cand["teacher_forced"]["adapted"]["combined_kl"]), float(cand["lambda_rel"]))
    chosen = min(rec["lambda_candidates"], key=key)
    out = copy.deepcopy(rec)
    out.update({
        "selected_lambda_id": chosen["lambda_id"], "selected_lambda_rel": chosen["lambda_rel"],
        "selected_lambda_abs": chosen["lambda_abs"], "selected_solve_wall_s": chosen["solve_wall_s"],
        "model_path": chosen["model_path"], "model_sha256": chosen["model_sha256"],
        "U_sha256": chosen["U_sha256"], "V_sha256": chosen["V_sha256"],
        "calib_dev": chosen["teacher_forced"],
        "calib_dev_oasr_wer": pooled_by_lambda[chosen["lambda_id"]]["oasr_wer"],
        "calib_dev_oasr_by_lambda": {k: v["oasr_wer"] for k, v in pooled_by_lambda.items()},
        "lambda_selection": "minimum free-running pooled oasr_wer on calib_dev ONLY; KL is diagnostic/tie-break only",
    })
    atomic_json(out["record_path"], out)
    return out


# ---------------------------------------------------------------------------
# Tiny fp32 temporal joiner ONNX and its NumPy reference
# ---------------------------------------------------------------------------
def modified_joiner_numpy(weights: JoinerWeights, current_hidden: np.ndarray, window_hidden: np.ndarray,
                          predictor_hidden: np.ndarray, edges: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    x = np.asarray(current_hidden, dtype=np.float32).reshape(1, -1)
    win = np.asarray(window_hidden, dtype=np.float32)
    pred = np.asarray(predictor_hidden, dtype=np.float32).reshape(1, -1)
    edge = np.asarray(edges, dtype=np.float32).reshape(1, EDGE_DIM)
    if x.shape[1] != weights.enc_dim or win.ndim != 2 or win.shape[1] != weights.enc_dim:
        raise ValueError("bad current/window hidden shapes")
    expected_p = win.shape[0] * U.shape[1] + EDGE_DIM
    if U.ndim != 2 or U.shape[0] != weights.enc_dim or V.shape != (expected_p, weights.joint_dim):
        raise ValueError(f"bad U/V shapes {U.shape}/{V.shape}; expected V={(expected_p, weights.joint_dim)}")
    phi = np.concatenate([(win @ U).reshape(1, -1), edge], axis=1)
    correction = phi @ V
    logits, _z = joiner_logits_pairs(weights, x, pred, correction=correction)
    return logits.reshape(1, 1, 1, weights.logit_dim)


def build_modified_joiner_model(weights: JoinerWeights, U: np.ndarray, V: np.ndarray, *, core_q: int,
                                lookahead: int, pointwise: bool):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    U = np.ascontiguousarray(U, dtype=np.float32)
    V = np.ascontiguousarray(V, dtype=np.float32)
    left, right, k = temporal_tau(lookahead, pointwise)
    p = k * U.shape[1] + EDGE_DIM
    if U.ndim != 2 or U.shape[0] != weights.enc_dim or V.shape != (p, weights.joint_dim):
        raise ValueError(f"U/V shape mismatch: {U.shape}/{V.shape}, expected V={(p, weights.joint_dim)}")
    nodes = []
    inits = []

    def init(name, array):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def node(op, inputs, output, name, **attrs):
        nodes.append(helper.make_node(op, list(inputs), [output], name=name, **attrs))
        return output

    for prefix, source in (("enc", "encoder_outputs"), ("pred", "decoder_outputs")):
        node("Transpose", [source], prefix + "_b1c", "jmt/" + prefix + "/transpose", perm=[0, 2, 1])
        axes = init("jmt/" + prefix + "/squeeze_axes", np.asarray([1], dtype=np.int64))
        node("Squeeze", [prefix + "_b1c", axes], prefix + "_vec", "jmt/" + prefix + "/squeeze")
    node("MatMul", ["enc_vec", init("jmt/W_enc", weights.W_enc)], "enc_proj", "jmt/enc/matmul")
    node("Add", ["enc_proj", init("jmt/b_enc", weights.b_enc)], "enc_z", "jmt/enc/bias")
    node("MatMul", ["pred_vec", init("jmt/W_pred", weights.W_pred)], "pred_proj", "jmt/pred/matmul")
    node("Add", ["pred_proj", init("jmt/b_pred", weights.b_pred)], "pred_z", "jmt/pred/bias")

    node("Transpose", ["jmt_encoder_window"], "window_bkc", "jmt/window/transpose", perm=[0, 2, 1])
    node("MatMul", ["window_bkc", init("jmt/U", U)], "window_bkr", "jmt/window/bottleneck")
    flat_shape = init("jmt/window/flat_shape", np.asarray([0, k * U.shape[1]], dtype=np.int64))
    node("Reshape", ["window_bkr", flat_shape], "window_flat", "jmt/window/flatten")
    node("Concat", ["window_flat", "jmt_edge_features"], "phi", "jmt/phi/concat", axis=1)
    node("MatMul", ["phi", init("jmt/V", V)], "correction", "jmt/adapter/matmul")
    node("Add", ["enc_z", "correction"], "enc_adapted", "jmt/adapter/residual")
    node("Add", ["enc_adapted", "pred_z"], "joint_pre_relu", "jmt/joint/add")
    node("Relu", ["joint_pre_relu"], "joint_relu", "jmt/joint/relu")
    node("MatMul", ["joint_relu", init("jmt/W_J", weights.W_J)], "logits_flat", "jmt/out/matmul")
    node("Add", ["logits_flat", init("jmt/b_J", weights.b_J)], "logits_biased", "jmt/out/bias")
    out_shape = init("jmt/out/shape", np.asarray([0, 1, 1, weights.logit_dim], dtype=np.int64))
    node("Reshape", ["logits_biased", out_shape], "outputs", "jmt/out/reshape")

    inputs = [
        helper.make_tensor_value_info("encoder_outputs", TensorProto.FLOAT, ["batch", weights.enc_dim, 1]),
        helper.make_tensor_value_info("decoder_outputs", TensorProto.FLOAT, ["batch", weights.joint_dim, 1]),
        helper.make_tensor_value_info("jmt_encoder_window", TensorProto.FLOAT, ["batch", weights.enc_dim, k]),
        helper.make_tensor_value_info("jmt_edge_features", TensorProto.FLOAT, ["batch", EDGE_DIM]),
    ]
    outputs = [helper.make_tensor_value_info("outputs", TensorProto.FLOAT, ["batch", 1, 1, weights.logit_dim])]
    graph = helper.make_graph(nodes, "jmt_fir_fp32_temporal_joiner", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name=EXPERIMENT_ID)
    model.ir_version = 8
    meta = model.metadata_props.add()
    meta.key = "frost.jmt_fir"
    meta.value = canonical_json({"rank": int(U.shape[1]), "K": k, "tau_left": left, "tau_right": right,
                                 "delta": DELTA, "m": SHARED_MASK_COUNT, "pointwise": bool(pointwise),
                                 "Q": int(core_q), "A": int(lookahead)})
    onnx.checker.check_model(model)
    return model


def save_tiny_joiner(model, path: str | Path) -> dict:
    import onnx
    path = Path(path)
    # Hard guard: no encoder can accidentally be passed to this serializer.
    size = len(model.SerializeToString())
    if size > 32 * 1024 ** 2:
        raise ProbeError(f"refusing to serialize non-tiny joiner ({size} bytes)")
    onnx.save_model(model, str(path))
    return {"path": str(path), "bytes": int(path.stat().st_size), "sha256": sha256_file(path)}


# ---------------------------------------------------------------------------
# Free-running greedy TDT with explicit runtime context
# ---------------------------------------------------------------------------
class TemporalJoinerORT:
    """ORT joiner callback; raw int8 calls are timed shadows, never consumed."""

    def __init__(self, session, raw_tdt, weights: JoinerWeights, *, core_q: int, lookahead: int,
                 pointwise: bool):
        self.session = session
        self.raw_tdt = raw_tdt
        self.weights = weights
        self.core_q, self.lookahead, self.pointwise = int(core_q), int(lookahead), bool(pointwise)
        self.left, self.right, self.k = temporal_tau(lookahead, pointwise)
        self.modified_s = 0.0
        self.raw_shadow_s = 0.0
        self.modified_by_chunk = {}
        self.raw_by_chunk = {}

    def __call__(self, enc_frame: np.ndarray, dec_out: np.ndarray, chunk_frames: np.ndarray,
                 chunk_index: int, local_j: int) -> np.ndarray:
        x = np.asarray(chunk_frames, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.weights.enc_dim or not 0 <= int(local_j) < len(x):
            raise AlignmentError(f"bad runtime chunk/local index {x.shape}/{local_j}")
        current = np.asarray(enc_frame, dtype=np.float32).reshape(-1)
        if not np.array_equal(current, x[int(local_j)]):
            raise AlignmentError(f"runtime center frame mismatch at chunk={chunk_index}, j={local_j}")
        idx = clamped_window_indices(local_j, len(x), self.left, self.right)
        window = np.ascontiguousarray(x[idx].T[None], dtype=np.float32)
        edges = edge_features(local_j, self.core_q, chunk_index).reshape(1, EDGE_DIM)
        feeds = {"encoder_outputs": np.ascontiguousarray(enc_frame, dtype=np.float32),
                 "decoder_outputs": np.ascontiguousarray(dec_out, dtype=np.float32),
                 "jmt_encoder_window": window, "jmt_edge_features": edges}
        t0 = time.perf_counter()
        logits = self.session.run(["outputs"], feeds)[0]
        mod_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.raw_tdt.join(enc_frame, dec_out)  # shadow timing ONLY; logits discarded
        raw_s = time.perf_counter() - t0
        self.modified_s += mod_s
        self.raw_shadow_s += raw_s
        self.modified_by_chunk[int(chunk_index)] = self.modified_by_chunk.get(int(chunk_index), 0.0) + mod_s
        self.raw_by_chunk[int(chunk_index)] = self.raw_by_chunk.get(int(chunk_index), 0.0) + raw_s
        return np.asarray(logits, dtype=np.float32).reshape(-1)


class GreedyTDTState:
    """Incremental TDT identical to production, with explicit chunk context."""

    def __init__(self, decoder, token_dim: int = TOKEN_DIM, run_started: Optional[float] = None):
        self.decoder = decoder
        self.token_dim = int(token_dim)
        self.blank = self.token_dim - 1
        self.run_started = time.perf_counter() if run_started is None else float(run_started)
        d = int(np.asarray(decoder.dec_out_dim).item()) if hasattr(decoder, "dec_out_dim") else JOINT_DIM
        self.states = [np.zeros((2, 1, d), dtype=np.float32), np.zeros((2, 1, d), dtype=np.float32)]
        t0 = time.perf_counter()
        self.dec_out, self.states = decoder.run_dec(self.blank, self.states)
        self.decoder_s = time.perf_counter() - t0
        self.compute_wall_s = self.decoder_s
        self.next_frame = 0
        self.n_frames = 0
        self.tf = 0
        self.pieces = []
        self.trace = []
        self.n_joins = 0
        self.n_blank = 0
        self.duration_hist = np.zeros(DURATION_DIM, dtype=np.int64)

    @property
    def text(self) -> str:
        return se.TDTDecoder.pieces_to_text(self.pieces)

    def feed(self, frames: np.ndarray, chunk_index: int, join_fn) -> None:
        x = np.ascontiguousarray(frames, dtype=np.float32)
        if x.ndim != 2 or not len(x):
            raise AlignmentError("empty or bad runtime encoder chunk")
        feed_t0 = time.perf_counter()
        start = self.n_frames
        self.n_frames += len(x)
        if self.next_frame < start:
            raise AlignmentError("TDT next_frame moved backwards")
        while self.next_frame < self.n_frames:
            t = self.next_frame
            local = t - start
            if not 0 <= local < len(x):
                raise AlignmentError(f"duration skip/frame mapping invalid: t={t}, chunk start={start}, len={len(x)}")
            enc_f = np.ascontiguousarray(x[local].reshape(1, x.shape[1], 1), dtype=np.float32)
            logits = np.asarray(join_fn(enc_f, self.dec_out, x, int(chunk_index), local)).reshape(-1)
            if logits.shape != (self.token_dim + DURATION_DIM,):
                raise AlignmentError(f"joiner returned {logits.shape}")
            y = int(np.argmax(logits[:self.token_dim]))
            skip = int(np.argmax(logits[self.token_dim:]))
            self.duration_hist[skip] += 1
            self.n_joins += 1
            self.n_blank += int(y == self.blank)
            if y != self.blank:
                rec = {"index": len(self.pieces), "frame": t, "token": y,
                       "piece": str(self.decoder.tokens[y]), "t_s": (t + 1) * se.FRAME_S,
                       "chunk": int(chunk_index), "local_j": local,
                       "emission_wall_s": time.perf_counter() - self.run_started}
                rec["wall_lag_s"] = rec["emission_wall_s"] - rec["t_s"]
                self.pieces.append(rec["piece"])
                self.trace.append(rec)
                t0 = time.perf_counter()
                self.dec_out, self.states = self.decoder.run_dec(y, self.states)
                self.decoder_s += time.perf_counter() - t0
                self.tf += 1
            if skip > 0:
                self.tf = 0
            if self.tf >= MAX_TOKENS_PER_FRAME:
                self.tf = 0
                skip = 1
            if y == self.blank and skip == 0:
                self.tf = 0
                skip = 1
            self.next_frame = t + skip
        self.compute_wall_s += time.perf_counter() - feed_t0


def loop_4gram(text: str) -> bool:
    words = (text or "").split()
    if len(words) < 16:
        return False
    for i in range(len(words) - 15):
        gram = tuple(words[i:i + 4])
        reps, j = 1, i + 4
        while j + 4 <= len(words) and tuple(words[j:j + 4]) == gram:
            reps += 1
            j += 4
        if reps >= 4:
            return True
    return False


def emitting_frame_recall(trace: Sequence[dict], teacher_frames: np.ndarray,
                          teacher_tokens: Optional[np.ndarray] = None) -> dict:
    teacher = np.asarray(teacher_frames, dtype=np.int64).reshape(-1)
    hyp_frames = np.asarray([int(r["frame"]) for r in trace], dtype=np.int64)
    hyp_tokens = np.asarray([int(r["token"]) for r in trace], dtype=np.int64)
    teacher_set = set(int(x) for x in teacher)
    hyp_set = set(int(x) for x in hyp_frames)
    matches = len(teacher_set & hyp_set)
    token_matches = 0
    teacher_pair_count = len(teacher_set)
    if teacher_tokens is not None:
        if len(np.asarray(teacher_tokens).reshape(-1)) != len(teacher):
            raise AlignmentError("teacher token/frame arrays are not aligned")
        teacher_pairs = set(zip((int(f) for f in teacher), (int(y) for y in np.asarray(teacher_tokens).reshape(-1))))
        hyp_pairs = set(zip((int(f) for f in hyp_frames), (int(y) for y in hyp_tokens)))
        token_matches = len(teacher_pairs & hyp_pairs)
        teacher_pair_count = len(teacher_pairs)
    return {"teacher_emitting_frames": len(teacher_set), "hyp_emitting_frames": len(hyp_set),
            "teacher_emitting_frame_tokens": teacher_pair_count,
            "matched_frames": matches, "matched_frame_tokens": token_matches,
            "recall": matches / len(teacher_set) if len(teacher_set) else None,
            "token_recall": token_matches / teacher_pair_count if teacher_pair_count else None}


def mel_audio_ready_s(end_mel: int) -> float:
    from frost.frontend.sherpa_mel import N_FFT
    return ((int(end_mel) - 1) * se.MEL_HOP + N_FFT // 2) / float(se.SAMPLE_RATE)


def run_free_running_item(item: dict, cache: dict, session, raw_tdt, joiner_session, weights: JoinerWeights,
                          *, core_q: int, lookahead: int, pointwise: bool, wn=None,
                          paced: bool = False, include_raw_hf: bool = True) -> dict:
    prepare_normalized_item(item, core_q, lookahead)
    mel = item["norm_mel"]
    cached_stream = "stream_hidden" in cache
    if cached_stream and paced:
        raise ProbeError("paced wall-lag evaluation requires live encoder arrivals, not cached hidden states")
    run_started = time.perf_counter()
    enc = None if cached_stream else make_stream_encoder(session, core_q, lookahead)
    joiner = TemporalJoinerORT(joiner_session, raw_tdt, weights, core_q=core_q,
                               lookahead=lookahead, pointwise=pointwise)
    dec = GreedyTDTState(raw_tdt, TOKEN_DIM, run_started=run_started)
    enc_s = 0.0
    fed = 0
    chunks_seen = 0

    def consume(chunks):
        nonlocal enc_s, chunks_seen
        for ch in chunks:
            dec.feed(ch.frames, int(ch.chunk), joiner)
            enc_s += float(ch.enc_s)
            chunks_seen += 1

    if cached_stream:
        hidden = np.asarray(cache["stream_hidden"], dtype=np.float32)
        ptr = np.asarray(cache["chunk_ptr"], dtype=np.int64)
        for ci in range(len(ptr) - 1):
            dec.feed(hidden[int(ptr[ci]):int(ptr[ci + 1])], ci, joiner)
            chunks_seen += 1
        enc_s = float(np.asarray(cache["chunk_enc_s"], dtype=np.float64).sum())
    elif not paced:
        consume(enc.feed_mel(mel))
        fed = mel.shape[1]
        consume(enc.finish())
    else:
        # Feed only audio that has actually arrived on the wall clock.  Sleeps
        # are excluded from compute RTF but included in token wall-lag records.
        while enc.cache_len < enc.T_expected:
            if enc.cache_len + core_q + lookahead <= enc.T_expected:
                end = min(mel.shape[1], se.SUBSAMPLE * (enc.cache_len + core_q + lookahead))
                delay = run_started + mel_audio_ready_s(end) - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                if end > fed:
                    consume(enc.feed_mel(mel[:, fed:end]))
                    fed = end
                else:
                    break
            else:
                break
        delay = run_started + float(item["dur_s"]) - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        if fed < mel.shape[1]:
            consume(enc.feed_mel(mel[:, fed:]))
            fed = mel.shape[1]
        consume(enc.finish())
    if chunks_seen != len(cache["chunk_enc_s"]):
        raise AlignmentError(f"free-running chunk count {chunks_seen} != feature cache {len(cache['chunk_enc_s'])}")
    teacher_join_frames = np.asarray(cache["teacher_frames"], dtype=np.int64)
    teacher_join_tokens = np.asarray(cache["teacher_token_at_join"], dtype=np.int64)
    emit = teacher_join_tokens != (TOKEN_DIM - 1)
    recall = emitting_frame_recall(dec.trace, teacher_join_frames[emit], teacher_join_tokens[emit])
    ref_raw = str(item.get("ref", ""))
    hyp_raw = dec.text
    oasr = eval_contract.oasr_wer([ref_raw], [hyp_raw])
    raw_hf = eval_contract.hf_wer([ref_raw], [hyp_raw]) if include_raw_hf else None
    legacy = e1a.wer_counts(ref_raw, hyp_raw, wn)
    empty = bool(ref_raw.strip()) and not hyp_raw.strip()
    loop = loop_4gram(dec.text)
    compute_decode_s = max(0.0, dec.compute_wall_s - joiner.raw_shadow_s)
    frontend_s = float(item.get("frontend_s", 0.0))
    normalizer_s = float(item.get("normalizer_s", 0.0))
    compute_s = frontend_s + normalizer_s + enc_s + compute_decode_s
    audio_s = float(item["dur_s"])
    n_chunks = max(1, chunks_seen)
    added_ms = 1000.0 * (joiner.modified_s - joiner.raw_shadow_s) / n_chunks
    return {
        "key": item["key"], "dataset": item.get("dataset", item.get("role")),
        "ref_raw": ref_raw, "hyp_raw": hyp_raw, "ref": ref_raw, "text": hyp_raw,
        "oasr_wer": oasr, "raw_hf_wer_diagnostic": raw_hf,
        "legacy_whisper_proxy_wer": legacy,
        "duration_s": audio_s, "n_chunks": chunks_seen,
        "n_joins": dec.n_joins, "n_blank_joins": dec.n_blank,
        "blank_rate": dec.n_blank / dec.n_joins if dec.n_joins else None,
        "duration_hist": dec.duration_hist.tolist(),
        "duration_hist_normalized": (dec.duration_hist / max(1, dec.n_joins)).tolist(),
        "empty": empty, "loop_4gram": loop, "collapsed": bool(empty or loop),
        "emitting_frame": recall, "tokens": dec.trace,
        "joiner_modified_s": joiner.modified_s, "joiner_raw_shadow_s": joiner.raw_shadow_s,
        "joiner_modified_ms_per_chunk": 1000.0 * joiner.modified_s / n_chunks,
        "joiner_raw_int8_ms_per_chunk": 1000.0 * joiner.raw_shadow_s / n_chunks,
        "added_joiner_ort_ms_per_chunk": added_ms,
        "joiner_modified_chunk_stats_ms": stats([1000.0 * v for v in joiner.modified_by_chunk.values()]),
        "joiner_raw_chunk_stats_ms": stats([1000.0 * v for v in joiner.raw_by_chunk.values()]),
        "decoder_s": dec.decoder_s, "encoder_s": enc_s, "decode_compute_s": compute_decode_s,
        "encoder_time_source": "cached_measured_feature_extraction" if cached_stream else "measured_this_decode",
        "frontend_s": frontend_s, "normalizer_s": normalizer_s, "compute_s": compute_s,
        "compute_rtf": compute_s / audio_s if audio_s > 0 else None,
        "alignment_clock": "model_clock",
        "paced": bool(paced),
        "gate_eligible": bool(paced and item.get("dataset") == "u24_paced22"),
        "wall_lag_s_stats": stats([r["wall_lag_s"] for r in dec.trace]) if paced else None,
        "wall_lag_definition": "emission wall time - model-clock token frame end; pacing included" if paced else None,
    }


class FreeEvalCheckpoint:
    def __init__(self, root: str | Path, signature: dict):
        self.root = Path(root)
        self.signature = signature
        self.root.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.root / "signature.json"
        if self.sig_path.exists():
            if json.loads(self.sig_path.read_text(encoding="utf-8")) != signature:
                raise ProbeError(f"free-eval checkpoint signature mismatch: {self.root}; use fresh work dir")
        else:
            atomic_json(self.sig_path, signature)
        self.rows_path = self.root / "rows.jsonl"
        self.rows = {}
        if self.rows_path.exists():
            for line in self.rows_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row.get("ref_raw"), str) or not isinstance(row.get("hyp_raw"), str):
                        raise ProbeError(f"free-eval checkpoint row lacks raw ref/hyp: {self.rows_path}")
                    self.rows[(row["candidate_id"], row["key"])] = row

    def get(self, candidate_id: str, key: str) -> Optional[dict]:
        return self.rows.get((candidate_id, key))

    def append(self, candidate_id: str, row: dict) -> None:
        clean = {k: v for k, v in row.items() if not k.startswith("_")}
        if not isinstance(clean.get("ref_raw"), str) or not isinstance(clean.get("hyp_raw"), str):
            raise ProbeError("refusing free-eval checkpoint without raw ref_raw/hyp_raw")
        clean["candidate_id"] = candidate_id
        with self.rows_path.open("a", encoding="utf-8") as f:
            f.write(canonical_json(clean) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[(candidate_id, row["key"])] = clean


def pool_free_rows(rows: Sequence[dict]) -> dict:
    if not rows:
        raise ValueError("no free-running rows")
    # Official primary: EnglishTextNormalizer + kaldialign merge_compounds=True.
    refs = [str(r["ref_raw"]) for r in rows]
    hyps = [str(r["hyp_raw"]) for r in rows]
    oasr = eval_contract.oasr_wer(refs, hyps)
    # Optional diagnostics are explicitly non-primary and never enter a gate.
    raw_hf = (eval_contract.hf_wer(refs, hyps)
              if all(isinstance(r.get("raw_hf_wer_diagnostic"), dict) for r in rows) else None)
    legacy_edits = sum(int(r["legacy_whisper_proxy_wer"]["edits"]) for r in rows)
    legacy_penalty = sum(int(r["legacy_whisper_proxy_wer"].get("penalty", 0)) for r in rows)
    legacy_words = sum(int(r["legacy_whisper_proxy_wer"]["words"]) for r in rows)
    joins = sum(int(r["n_joins"]) for r in rows)
    blanks = sum(int(r["n_blank_joins"]) for r in rows)
    durations = np.sum([np.asarray(r["duration_hist"], dtype=np.int64) for r in rows], axis=0)
    audio = sum(float(r["duration_s"]) for r in rows)
    compute = sum(float(r["compute_s"]) for r in rows)
    mod = sum(float(r["joiner_modified_s"]) for r in rows)
    raw = sum(float(r["joiner_raw_shadow_s"]) for r in rows)
    n_chunks = sum(int(r["n_chunks"]) for r in rows)
    teacher_n = sum(int(r["emitting_frame"]["teacher_emitting_frames"]) for r in rows)
    teacher_token_n = sum(int(r["emitting_frame"].get("teacher_emitting_frame_tokens",
                                                        r["emitting_frame"]["teacher_emitting_frames"])) for r in rows)
    matched = sum(int(r["emitting_frame"]["matched_frames"]) for r in rows)
    token_matched = sum(int(r["emitting_frame"]["matched_frame_tokens"]) for r in rows)
    paced = all(bool(r.get("paced")) for r in rows)
    clocks = {str(r.get("alignment_clock")) for r in rows}
    lag_values = [float(t["wall_lag_s"]) for r in rows for t in r.get("tokens", []) if "wall_lag_s" in t]
    return {
        "n_clips": len(rows), "oasr_wer_percent": oasr["pooled_wer_percent"], "oasr_wer": oasr,
        "raw_hf_wer_diagnostic": raw_hf,
        "raw_hf_wer_diagnostic_percent": raw_hf["pooled_wer_percent"] if raw_hf is not None else None,
        "legacy_whisper_proxy_wer_percent": (100.0 * (legacy_edits + legacy_penalty) / legacy_words
                                             if legacy_words else None),
        "blank_rate": blanks / joins if joins else None, "n_joins": joins, "n_blank_joins": blanks,
        "duration_hist": durations.tolist(), "duration_hist_normalized": (durations / max(1, joins)).tolist(),
        "empty_count": sum(bool(r["empty"]) for r in rows), "loop_4gram_count": sum(bool(r["loop_4gram"]) for r in rows),
        "emitting_frame_recall": matched / teacher_n if teacher_n else None,
        "emitting_frame_token_recall": token_matched / teacher_token_n if teacher_token_n else None,
        "joiner_modified_ms_per_chunk": 1000.0 * mod / max(1, n_chunks),
        "joiner_raw_int8_ms_per_chunk": 1000.0 * raw / max(1, n_chunks),
        "added_joiner_ort_ms_per_chunk": 1000.0 * (mod - raw) / max(1, n_chunks),
        "joiner_modified_chunk_stats_ms": stats([1000.0 * float(r["joiner_modified_s"]) / max(1, int(r["n_chunks"])) for r in rows]),
        "joiner_raw_chunk_stats_ms": stats([1000.0 * float(r["joiner_raw_shadow_s"]) / max(1, int(r["n_chunks"])) for r in rows]),
        "compute_s": compute, "audio_s": audio, "compute_rtf": compute / audio if audio else None,
        "alignment_clock": clocks.pop() if len(clocks) == 1 else "mixed",
        "paced": paced, "gate_eligible": paced and all(bool(r.get("gate_eligible")) for r in rows),
        "wall_lag_s_stats": stats(lag_values) if lag_values else None,
    }


# ---------------------------------------------------------------------------
# dev_screen-only selection and hard gates
# ---------------------------------------------------------------------------
def blank_rate_safe(candidate_blank: Optional[float], raw_blank: float) -> bool:
    return (candidate_blank is not None and math.isfinite(float(candidate_blank))
            and float(candidate_blank) <= min(MAX_BLANK_RATE, float(raw_blank) + MAX_BLANK_RATE_INCREASE) + 1e-12)


def candidate_safe(record: dict, raw_blank: float) -> bool:
    return (int(record["empty_count"]) == 0 and int(record["loop_4gram_count"]) == 0
            and blank_rate_safe(record["blank_rate"], raw_blank))


def select_and_gate(fit_records: Sequence[dict], pooled: dict[str, dict], *, raw_oasr_wer_percent: float,
                    raw_blank_rate: float) -> dict:
    fits = {r["candidate_id"]: r for r in fit_records}
    fir = [cid for cid in pooled if not fits[cid]["pointwise"]]
    controls = [cid for cid in pooled if fits[cid]["pointwise"]]
    if set(fir) != {f"fir_r{r}" for r in RANKS} or set(controls) != {f"pointwise_r{r}" for r in RANKS}:
        raise ProbeError("incomplete dev_screen candidate matrix")
    if any(pooled[cid].get("oasr_wer", {}).get("scorer") != eval_contract.OASR_SCORER_NAME for cid in fir + controls):
        raise ProbeError("dev_screen selection/gate requires pooled oasr_wer for every candidate")
    safe_fir = [cid for cid in fir if candidate_safe(pooled[cid], raw_blank_rate)]
    selected = min(safe_fir or fir, key=lambda cid: (pooled[cid]["oasr_wer_percent"], fits[cid]["rank"], cid))
    safe_controls = [cid for cid in controls if candidate_safe(pooled[cid], raw_blank_rate)]
    control = min(safe_controls or controls, key=lambda cid: (pooled[cid]["oasr_wer_percent"], fits[cid]["rank"], cid))
    chosen = pooled[selected]
    point = pooled[control]
    improvement = float(raw_oasr_wer_percent) - float(chosen["oasr_wer_percent"])
    beats_pointwise = float(chosen["oasr_wer_percent"]) < float(point["oasr_wer_percent"])
    fit = fits[selected]
    base_kl = fit["calib_dev"]["baseline"]["combined_kl"]
    adapted_kl = fit["calib_dev"]["adapted"]["combined_kl"]
    kl_gain = adapted_kl < base_kl
    checks = {
        "free_running_oasr_improvement_ge_2pp": improvement >= MIN_DEV_IMPROVEMENT_PP - 1e-12,
        "beats_unweighted_pointwise": beats_pointwise,
        "zero_empty_outputs": chosen["empty_count"] == 0,
        "zero_loops": chosen["loop_4gram_count"] == 0,
        "no_blank_rate_explosion": blank_rate_safe(chosen["blank_rate"], raw_blank_rate),
        "complete_dev_screen_30": chosen["n_clips"] == 30,
    }
    verdict = "PASS" if all(checks.values()) else "KILL"
    reasons = [k for k, ok in checks.items() if not ok]
    if kl_gain and improvement <= 0:
        reasons.append("teacher_forced_KL_gain_without_free_running_OASR_WER_gain=KILL")
    return {
        "verdict": verdict, "selected_candidate": selected, "selected_rank": fit["rank"],
        "selected_lambda_rel": fit["selected_lambda_rel"], "selected_pointwise_control": control,
        "selection_split": "dev_screen ONLY", "lambda_split": "calib_dev ONLY",
        "raw_step3_oasr_wer_percent": float(raw_oasr_wer_percent), "candidate_oasr_wer_percent": chosen["oasr_wer_percent"],
        "pointwise_oasr_wer_percent": point["oasr_wer_percent"], "oasr_improvement_pp": improvement,
        "oasr_improvement_over_pointwise_pp": float(point["oasr_wer_percent"] - chosen["oasr_wer_percent"]),
        "teacher_forced_combined_kl_baseline": base_kl, "teacher_forced_combined_kl_adapted": adapted_kl,
        "teacher_forced_kl_gain": kl_gain, "checks": checks, "kill_reasons": reasons,
        "rank_selection_rule": "lowest free-running dev_screen pooled OASR WER among safe FIR candidates; ties prefer smaller r",
        "pointwise_selection_rule": "lowest free-running dev_screen pooled OASR WER among safe unweighted pointwise controls",
    }


# ---------------------------------------------------------------------------
# Frozen / locked-eval guard (no implicit locked execution)
# ---------------------------------------------------------------------------
def freeze_passing_probe(probe: dict) -> dict:
    if probe.get("gate", {}).get("verdict") != "PASS":
        raise LockedEvalRefused("cannot freeze: dev_screen probe is not PASS")
    cal = probe.get("calibration", {})
    if int(cal.get("n_train", 0)) != 180 or int(cal.get("n_dev", 0)) != 40:
        raise LockedEvalRefused("locked freeze requires the post-PASS 180/40 calibration probe")
    gate = probe["gate"]
    if not gate.get("checks") or not all(bool(v) for v in gate["checks"].values()):
        raise LockedEvalRefused("cannot freeze with any failed/incomplete dev_screen gate check")
    if (cal.get("lambda_selected_on") != "calib_dev" or cal.get("rank_selected_on") != "dev_screen"
            or cal.get("libri90_or_canaries_used") is not False):
        raise LockedEvalRefused("calibration/selection split provenance is not frozen and leak-free")
    method = probe.get("fixed_method", {})
    if method.get("delta") != 0 or method.get("m_shared_gram") != 1 or method.get("active_channel_masks") is not False:
        raise LockedEvalRefused("probe method is not the frozen m=1, delta=0 shared-Gram probe")
    if not isinstance(probe.get("models", {}).get("encoder_cache"), dict):
        raise LockedEvalRefused("exact patched-encoder cache evidence is missing")
    selected = next((r for r in probe["fit_candidates"] if r["candidate_id"] == gate["selected_candidate"]), None)
    if selected is None or not Path(selected["model_path"]).exists():
        raise LockedEvalRefused("selected fit artifact is missing")
    if (selected.get("selected_lambda_rel") is None
            or selected.get("calib_dev_oasr_wer", {}).get("scorer") != eval_contract.OASR_SCORER_NAME
            or "free-running pooled oasr_wer" not in selected.get("lambda_selection", "")):
        raise LockedEvalRefused("selected lambda lacks free-running calib_dev OASR selection evidence")
    if sha256_file(selected["model_path"]) != selected["model_sha256"]:
        raise LockedEvalRefused("selected fit artifact hash changed")
    frozen = {
        "experiment": EXPERIMENT_ID, "geometry": probe["geometry"], "candidate_id": selected["candidate_id"],
        "primary_wer_scorer": eval_contract.OASR_SCORER_NAME,
        "oasr_normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "oasr_protocol": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "rank": selected["rank"], "lambda_rel": selected["selected_lambda_rel"],
        "pointwise": selected["pointwise"], "tau_left": selected["tau_left"], "tau_right": selected["tau_right"],
        "delta": DELTA, "m": SHARED_MASK_COUNT, "model_path": selected["model_path"],
        "model_sha256": selected["model_sha256"], "joiner_path": probe["models"]["joiner_path"],
        "joiner_sha256": probe["models"]["joiner_sha256"], "step3_sha256": probe["models"]["step3_sha256"],
        "splits": probe["splits"], "gate_sha256": config_hash(gate),
        "free_running_dev_screen_sha256": config_hash(probe["free_running_dev_screen"]),
        "fit_candidates_sha256": config_hash(probe["fit_candidates"]),
        "encoder_cache": probe["models"]["encoder_cache"],
        "selection_frozen": True, "libri90_or_canaries_used_for_selection": False,
    }
    report = copy.deepcopy(probe)
    report["frozen_config"] = frozen
    report["freeze_sha256"] = config_hash(frozen)
    report["locked_eval_allowed"] = True
    return report


def assert_locked_eval_allowed(report: dict, expected_freeze_sha256: str, *, once_marker_exists: bool = False) -> dict:
    if once_marker_exists:
        raise LockedEvalRefused("locked evaluation has already been started; one-shot marker exists")
    frozen = report.get("frozen_config")
    if not isinstance(frozen, dict) or not frozen.get("selection_frozen"):
        raise LockedEvalRefused("all configuration must be frozen before locked evaluation")
    if report.get("gate", {}).get("verdict") != "PASS" or not report.get("locked_eval_allowed"):
        raise LockedEvalRefused("locked evaluation requires dev_screen PASS")
    got = config_hash(frozen)
    if got != report.get("freeze_sha256") or got != str(expected_freeze_sha256):
        raise LockedEvalRefused("freeze hash mismatch; configuration is not immutable")
    if frozen.get("delta") != 0 or frozen.get("m") != 1 or frozen.get("libri90_or_canaries_used_for_selection"):
        raise LockedEvalRefused("frozen JMT-FIR constraints violated")
    if (frozen.get("primary_wer_scorer") != eval_contract.OASR_SCORER_NAME
            or frozen.get("oasr_normalizer_revision") != eval_contract.OASR_NORMALIZER_REVISION
            or frozen.get("oasr_protocol") != "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)"):
        raise LockedEvalRefused("locked evaluation requires frozen official OASR primary metrics")
    if frozen["candidate_id"] != report["gate"]["selected_candidate"]:
        raise LockedEvalRefused("selected candidate changed after dev_screen")
    if config_hash(report["gate"]) != frozen["gate_sha256"]:
        raise LockedEvalRefused("dev_screen gate changed after freeze")
    if config_hash(report.get("free_running_dev_screen")) != frozen.get("free_running_dev_screen_sha256"):
        raise LockedEvalRefused("dev_screen evidence changed after freeze")
    if config_hash(report.get("fit_candidates")) != frozen.get("fit_candidates_sha256"):
        raise LockedEvalRefused("fit evidence changed after freeze")
    if frozen.get("pointwise") is not False:
        raise LockedEvalRefused("locked candidate must be the selected FIR arm, not the pointwise control")
    if frozen.get("lambda_rel") is None or not math.isfinite(float(frozen["lambda_rel"])):
        raise LockedEvalRefused("frozen lambda is missing or non-finite")
    cal = report.get("calibration", {})
    if int(cal.get("n_train", 0)) != 180 or int(cal.get("n_dev", 0)) != 40:
        raise LockedEvalRefused("locked configuration no longer has the required 180/40 calibration")
    if not Path(frozen["model_path"]).exists() or sha256_file(frozen["model_path"]) != frozen["model_sha256"]:
        raise LockedEvalRefused("frozen fit artifact missing or changed")
    return frozen


# ---------------------------------------------------------------------------
# Probe orchestration
# ---------------------------------------------------------------------------
def _joiner_and_basis(model_dir: Path) -> tuple[JoinerWeights, np.ndarray, np.ndarray, str]:
    joiner_path = model_dir / "joiner.int8.onnx"
    weights = dequantize_joiner(joiner_path)
    U64, singular = right_singular_bottleneck(weights.W_enc, MAX_RANK)
    return weights, U64, singular, sha256_file(joiner_path)


@contextlib.contextmanager
def tiny_ort_joiner(ort, weights: JoinerWeights, arrays: dict, *, core_q: int, lookahead: int,
                    pointwise: bool, work_dir: Path):
    """Create only a tiny fp32 joiner; caller MUST hold HeavyLock."""
    with tempfile.TemporaryDirectory(prefix="exp32_tiny_joiner_", dir=str(work_dir)) as td:
        model = build_modified_joiner_model(weights, **arrays, core_q=core_q, lookahead=lookahead,
                                            pointwise=pointwise)
        info = save_tiny_joiner(model, Path(td) / "joiner.fp32.onnx")
        del model
        so = ort.SessionOptions()
        so.intra_op_num_threads = REQUIRED_THREADS
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        session = ort.InferenceSession(info["path"], sess_options=so, providers=["CPUExecutionProvider"])
        try:
            yield session, info
        finally:
            del session
            gc.collect()


def run_cached_eval_jobs(jobs: Sequence[tuple], ckpt: FreeEvalCheckpoint, raw_tdt, weights: JoinerWeights,
                         *, core_q: int, lookahead: int, work_dir: Path, wn, ort) -> None:
    """Run missing cached-encoder off-policy jobs; caller MUST hold HeavyLock."""
    grouped = {}
    for eval_id, rec, arrays, item, feature_sig in jobs:
        grouped.setdefault(eval_id, {"rec": rec, "arrays": arrays, "items": []})["items"].append((item, feature_sig))
    for eval_id, job in grouped.items():
        rec = job["rec"]
        with tiny_ort_joiner(ort, weights, job["arrays"], core_q=core_q, lookahead=lookahead,
                             pointwise=rec["pointwise"], work_dir=work_dir) as (joiner_session, info):
            for item, feature_sig in job["items"]:
                cache = FeatureStore(work_dir / "features").load(feature_sig)
                row = run_free_running_item(item, cache, None, raw_tdt, joiner_session, weights,
                                            core_q=core_q, lookahead=lookahead, pointwise=rec["pointwise"], wn=wn)
                row["joiner_onnx_bytes"] = info["bytes"]
                row["joiner_onnx_sha256"] = info["sha256"]
                ckpt.append(eval_id, row)
                print(f"[exp32-free] {eval_id} {item['key']} OASR={row['oasr_wer']['pooled_wer_percent']:.5f}% "
                      f"added={row['added_joiner_ort_ms_per_chunk']:.3f}ms/chunk", flush=True)


def run_probe(args) -> dict:
    step3_path = Path(args.step3_json)
    step3_bytes = step3_path.read_bytes()
    step3_doc = json.loads(step3_bytes)
    held = corp.held_out_libri_keys(TMP)
    contract = extract_step3_contract(step3_doc, n_train=args.calib_train_clips,
                                      n_dev=args.calib_dev_clips, held_out=held)
    q, a = contract["core_q"], contract["lookahead"]
    if (q, a) not in ((5, 3), (6, 3), (5, 4), (6, 4), (6, 6), (8, 6)):
        raise ProbeError(f"Step-3 geometry Q{q}/A{a} is outside the frozen Wave-17 candidates")
    model_dir = Path(args.model_dir)
    weights, U64, singular, joiner_sha = _joiner_and_basis(model_dir)
    items_by_role = load_pair_items(contract["splits"])
    for items in items_by_role.values():
        for item in items:
            prepare_normalized_item(item, q, a)
    disk = [disk_space_preflight(args.work_dir), disk_space_preflight(args.out_json)]
    work = Path(args.work_dir)
    feature_store = FeatureStore(work / "features")
    signatures = {role: [feature_signature(item, role, q, a, joiner_sha, U64) for item in items]
                  for role, items in items_by_role.items()}
    cache_dir = args.encoder_cache_dir or contract.get("encoder_cache_dir")
    if not cache_dir and not contract.get("encoder_memory_only"):
        raise ProbeError("pass --encoder-cache-dir or use a Step-3 memory-only encoder contract")

    runtime = {"ort_version": None, "threads": REQUIRED_THREADS, "inter_op_threads": 1,
               "ep": "CPUExecutionProvider", "cpu": platform.processor() or platform.machine(),
               "encoder_sessions_simultaneous": 1, "heavy_lock": str(HEAVY_LOCK), "disk_preflight": disk}
    if args.dry_run:
        return {"status": "DRY_RUN_NO_ORT_NO_LOCK", "contract": contract, "runtime": runtime,
                "counts": {k: len(v) for k, v in items_by_role.items()}}

    # Feature extraction/resume: one encoder session, using either an existing
    # graph cache or Step 3's explicit in-memory rebuild contract.
    # Evidence is collected even for a fully cached resume so a later freeze is
    # bound to the exact patched encoder used by this probe.
    encoder_evidence = require_encoder_cache_hit(
        model_dir / "encoder.int8.onnx", cache_dir, q, encoder_graph_opts(),
        allow_memory_only=bool(contract.get("encoder_memory_only")))
    missing = [(role, item, sig) for role, items in items_by_role.items()
               for item, sig in zip(items, signatures[role]) if feature_store.load(sig) is None]
    lock_wait_s = 0.0
    if missing:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s += lock.wait_s
            import onnxruntime as ort
            runtime["ort_version"] = require_ort_122(ort.__version__)
            session = se.build_encoder_session(
                model_dir / "encoder.int8.onnx", lookahead_q=q, threads=REQUIRED_THREADS,
                cache_dir=(Path(cache_dir) if cache_dir else None),
                verbose=True, check=True, graph_opts=encoder_graph_opts())
            decoder = se.TDTDecoder(model_dir, threads=REQUIRED_THREADS)
            try:
                for role, item, sig in missing:
                    arrays, public = extract_feature_record(item, role, session, decoder, weights, U64, q, a)
                    feature_store.save(sig, arrays, public)
                    print(f"[exp32-features] {role} {item['key']} N={len(arrays['teacher_frames'])}", flush=True)
            finally:
                del decoder, session
                gc.collect()

    train = [feature_store.load(sig) for sig in signatures["calib_train"]]
    dev = [feature_store.load(sig) for sig in signatures["calib_dev"]]
    screen = [feature_store.load(sig) for sig in signatures["dev_screen"]]
    if any(x is None for x in train + dev + screen):
        raise ProbeError("feature cache incomplete after extraction")
    # Fit all lambda artifacts first.  No lambda is selected by teacher KL.
    fit_records, fit_grids = [], {}
    fit_root = work / "fits" / f"q{q}a{a}_{args.calib_train_clips}_{args.calib_dev_clips}"
    for pointwise in (False, True):
        for rank in RANKS:
            rec, arrays_by_lambda = fit_candidate(train, dev, weights, U64, rank=rank, pointwise=pointwise,
                                                  core_q=q, lookahead=a, joiner_sha=joiner_sha, store_dir=fit_root)
            fit_records.append(rec)
            fit_grids[rec["candidate_id"]] = arrays_by_lambda

    # Lambda selection: free-running pooled OASR WER on calib_dev ONLY.  Encoder
    # outputs and their measured times are resumed from compressed features.
    calib_ckpts = {}
    calib_jobs = []
    for rec in fit_records:
        cid = rec["candidate_id"]
        sig = {"schema": SCHEMA_VERSION, "experiment": EXPERIMENT_ID, "split": "calib_dev",
               "fit_signature": rec["signature"],
               "lambda_model_hashes": {c["lambda_id"]: c["model_sha256"] for c in rec["lambda_candidates"]}}
        ckpt = FreeEvalCheckpoint(work / "calib_free" / f"q{q}a{a}_{args.calib_train_clips}_{args.calib_dev_clips}" / cid, sig)
        calib_ckpts[cid] = ckpt
        for cand in rec["lambda_candidates"]:
            eval_id = f"{cid}__{cand['lambda_id']}"
            for item, feature_sig in zip(items_by_role["calib_dev"], signatures["calib_dev"]):
                if ckpt.get(eval_id, item["key"]) is None:
                    calib_jobs.append((eval_id, rec, fit_grids[cid][cand["lambda_id"]], item, feature_sig))
    wn = e1a.get_whisper_normalizer()
    if calib_jobs:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s += lock.wait_s
            import onnxruntime as ort
            runtime["ort_version"] = require_ort_122(ort.__version__)
            raw_tdt = se.TDTDecoder(model_dir, threads=REQUIRED_THREADS)
            try:
                # Jobs span candidate-specific checkpoints; run each group with
                # its own signature-guarded JSONL.
                for rec in fit_records:
                    cid = rec["candidate_id"]
                    jobs = [job for job in calib_jobs if job[1]["candidate_id"] == cid]
                    if jobs:
                        run_cached_eval_jobs(jobs, calib_ckpts[cid], raw_tdt, weights,
                                             core_q=q, lookahead=a, work_dir=work, wn=wn, ort=ort)
            finally:
                del raw_tdt
                gc.collect()
    selected_records, fit_arrays = [], {}
    for rec in fit_records:
        cid = rec["candidate_id"]
        pools = {}
        for cand in rec["lambda_candidates"]:
            eval_id = f"{cid}__{cand['lambda_id']}"
            rows = [calib_ckpts[cid].get(eval_id, item["key"]) for item in items_by_role["calib_dev"]]
            if any(row is None for row in rows):
                raise ProbeError(f"calib_dev rows incomplete for {eval_id}")
            pools[cand["lambda_id"]] = pool_free_rows(rows)
        selected = select_lambda_oasr(rec, pools)
        selected_records.append(selected)
        fit_arrays[cid] = fit_grids[cid][selected["selected_lambda_id"]]
        print(f"[exp32-select-lambda] {cid} lambda={selected['selected_lambda_rel']:.3g} "
              f"calibOASR={selected['calib_dev_oasr_wer']['pooled_wer_percent']:.5f}% "
              f"solve={selected['selected_solve_wall_s']:.6f}s", flush=True)
    fit_records = selected_records

    # Rank and pointwise comparison: selected-lambda models on dev_screen ONLY.
    free_sig = {"schema": SCHEMA_VERSION, "experiment": EXPERIMENT_ID,
                "fit_hashes": {r["candidate_id"]: r["model_sha256"] for r in fit_records},
                "screen_keys": [x["key"] for x in items_by_role["dev_screen"]], "geometry": {"Q": q, "A": a},
                "step3_sha256": sha256_bytes(step3_bytes)}
    free_ckpt = FreeEvalCheckpoint(work / "free_eval" / f"q{q}a{a}_{args.calib_train_clips}_{args.calib_dev_clips}", free_sig)
    dev_jobs = []
    for rec in fit_records:
        cid = rec["candidate_id"]
        for item, feature_sig in zip(items_by_role["dev_screen"], signatures["dev_screen"]):
            if free_ckpt.get(cid, item["key"]) is None:
                dev_jobs.append((cid, rec, fit_arrays[cid], item, feature_sig))
    if dev_jobs:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s += lock.wait_s
            import onnxruntime as ort
            runtime["ort_version"] = require_ort_122(ort.__version__)
            raw_tdt = se.TDTDecoder(model_dir, threads=REQUIRED_THREADS)
            try:
                run_cached_eval_jobs(dev_jobs, free_ckpt, raw_tdt, weights,
                                     core_q=q, lookahead=a, work_dir=work, wn=wn, ort=ort)
            finally:
                del raw_tdt
                gc.collect()

    pooled = {}
    for rec in fit_records:
        cid = rec["candidate_id"]
        rows = [free_ckpt.get(cid, item["key"]) for item in items_by_role["dev_screen"]]
        if any(r is None for r in rows):
            raise ProbeError(f"dev_screen rows incomplete for {cid}")
        pooled[cid] = pool_free_rows(rows)
    gate = select_and_gate(fit_records, pooled, raw_oasr_wer_percent=contract["raw_dev_screen_oasr_wer_percent"],
                           raw_blank_rate=contract["raw_blank_rate"])
    result = {
        "status": gate["verdict"], "schema": SCHEMA_VERSION, "experiment_id": EXPERIMENT_ID,
        "geometry": {"core_q": q, "lookahead": a, "E": q + a, "conv_halo": "mean",
                     "normalizer": "aligned RunningNormalizer", "rescue": "off", "final_pass": "off"},
        "calibration": {"n_train": len(train), "n_dev": len(dev), "n_dev_screen": len(screen),
                        "lambda_selected_on": "calib_dev", "rank_selected_on": "dev_screen",
                        "libri90_or_canaries_used": False},
        "splits": contract["splits"], "step3_contract": {k: v for k, v in contract.items() if k != "splits"},
        "models": {"joiner_path": str(model_dir / "joiner.int8.onnx"), "joiner_sha256": joiner_sha,
                   "step3_path": str(step3_path), "step3_sha256": sha256_bytes(step3_bytes),
                   "W_enc_shape": list(weights.W_enc.shape), "W_pred_shape": list(weights.W_pred.shape),
                   "W_J_shape": list(weights.W_J.shape), "singular_values_top": singular[:MAX_RANK].tolist(),
                   "encoder_cache": encoder_evidence, "large_encoder_serialized": False},
        "fixed_method": {"ranks": list(RANKS), "tau_left": TAU_LEFT, "tau_right": min(2, a), "delta": DELTA,
                         "m_shared_gram": SHARED_MASK_COUNT, "edge_features": 4,
                         "lambda_rel_grid": list(LAM_REL_GRID), "active_channel_masks": False, "delta_sweep": False,
                         "pointwise_control": "tau_left=tau_right=0, unit weights, same four edge features"},
        "fit_candidates": fit_records, "free_running_dev_screen": pooled, "gate": gate,
        "runtime": {**runtime, "lock_wait_s": lock_wait_s},
        "frozen_config": None, "locked_eval_allowed": False,
        "notes": ["Primary WER is pooled oasr_wer (EnglishTextNormalizer + kaldialign merge_compounds=True).",
                  "Raw HF jiwer4/wer_default and Whisper-proxy are optional separately labeled diagnostics, never gate inputs.",
                  "Lambda uses free-running calib_dev OASR WER; rank and the 2pp gate use dev_screen OASR WER only.",
                  "Teacher-forced KL gain without free-running OASR WER gain is KILL.",
                  "Solve and ORT timings are measured; no <0.1 s solve claim is made.",
                  "Modified joiner is fp32; raw joiner timing is an int8 shadow on identical off-policy states."],
    }
    atomic_json(args.out_json, result)
    return result


# ---------------------------------------------------------------------------
# One-shot locked evaluation (explicit subcommand only)
# ---------------------------------------------------------------------------
def load_locked_items() -> list[dict]:
    items = []
    for dataset in ("libri90", "long27", "tv", "canaries"):
        for it in e1a.load_dataset_items(ROOT, TMP, dataset):
            items.append({**it, "key": f"{dataset}:{it['key']}", "dataset": dataset})
    # The exact 22-utterance paced protocol is separate evidence even though
    # its clips overlap the accuracy sets.  No item here participates in fit.
    from experiments import exp41_sibling_stream_bench as exp41
    for it in exp41.load_u24_paced_items():
        audio = np.asarray(it["audio"], dtype=np.float32)
        t0 = time.perf_counter()
        raw = e1a._raw_logmel(audio)
        items.append({**it, "key": f"u24_paced22:{it['key']}", "dataset": "u24_paced22",
                      "raw_mel": raw, "frontend_s": time.perf_counter() - t0, "paced": True})
    return items


def run_locked_eval(args) -> dict:
    probe = json.loads(Path(args.frozen_json).read_text(encoding="utf-8"))
    marker = Path(args.once_marker)
    frozen = assert_locked_eval_allowed(probe, args.freeze_sha256, once_marker_exists=marker.exists())
    disk_space_preflight(args.out_json)
    disk_space_preflight(args.work_dir)
    q, a = int(frozen["geometry"]["core_q"]), int(frozen["geometry"]["lookahead"])
    model_dir = Path(args.model_dir)
    if sha256_file(model_dir / "joiner.int8.onnx") != frozen["joiner_sha256"]:
        raise LockedEvalRefused("stock joiner changed after freeze")
    weights = dequantize_joiner(model_dir / "joiner.int8.onnx")
    with np.load(frozen["model_path"], allow_pickle=False) as z:
        arrays = {"U": np.asarray(z["U"]), "V": np.asarray(z["V"])}
    items = load_locked_items()
    for item in items:
        prepare_normalized_item(item, q, a)
    cache_dir = args.encoder_cache_dir or probe["step3_contract"].get("encoder_cache_dir")
    memory_only = bool(probe["step3_contract"].get("encoder_memory_only"))
    if not cache_dir and not memory_only:
        raise LockedEvalRefused("existing Step-3 cache dir or memory-only contract required")
    encoder_evidence = require_encoder_cache_hit(
        model_dir / "encoder.int8.onnx", cache_dir, q, encoder_graph_opts(),
        allow_memory_only=memory_only)
    if encoder_evidence != frozen.get("encoder_cache"):
        raise LockedEvalRefused("patched-encoder cache/path/hash differs from the frozen probe")
    # Create the one-shot marker only after every pure preflight passes, but
    # before any ORT session or locked inference.  A crash cannot silently
    # turn the locked set into a tuning/retry set.
    atomic_json(marker, {"freeze_sha256": args.freeze_sha256, "started_unix_s": time.time()})
    rows = []
    wn = e1a.get_whisper_normalizer()
    with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
        import onnxruntime as ort
        require_ort_122(ort.__version__)
        session = se.build_encoder_session(
            model_dir / "encoder.int8.onnx", lookahead_q=q, threads=REQUIRED_THREADS,
            cache_dir=(Path(cache_dir) if cache_dir else None), verbose=True,
            check=True, graph_opts=encoder_graph_opts())
        raw_tdt = se.TDTDecoder(model_dir, threads=REQUIRED_THREADS)
        try:
            with tempfile.TemporaryDirectory(prefix="exp32_locked_tiny_joiner_", dir=str(args.work_dir)) as td:
                model = build_modified_joiner_model(weights, **arrays, core_q=q, lookahead=a,
                                                    pointwise=frozen["pointwise"])
                info = save_tiny_joiner(model, Path(td) / "joiner.fp32.onnx")
                so = ort.SessionOptions()
                so.intra_op_num_threads = REQUIRED_THREADS
                so.inter_op_num_threads = 1
                joiner_session = ort.InferenceSession(info["path"], sess_options=so, providers=["CPUExecutionProvider"])
                try:
                    # Locked clips have no calibration cache.  Compute their
                    # offline teacher recall reference once on the SAME one
                    # encoder session, then free-run without feeding results back.
                    for item in items:
                        off = se.single_shot_encode(session, se.normalize_utterance_raw(item["raw_mel"]))
                        teacher = teacher_forced_trace(off, raw_tdt, weights)
                        stream = run_stream_hidden(session, item["norm_mel"], q, a)
                        hidden = np.concatenate(stream["hidden_chunks"], axis=0)
                        if hidden.shape != off.shape:
                            raise AlignmentError(f"locked offline/stream frame mismatch for {item['key']}")
                        cache = {"teacher_frames": teacher["frames"],
                                 "teacher_token_at_join": teacher["token_at_join"],
                                 "chunk_enc_s": stream["chunk_enc_s"]}
                        # No locked residual/target is ever computed or fit.
                        del hidden, off
                        row = run_free_running_item(item, cache, session, raw_tdt, joiner_session, weights,
                                                    core_q=q, lookahead=a, pointwise=frozen["pointwise"], wn=wn,
                                                    paced=item["dataset"] == "u24_paced22")
                        rows.append(row)
                        print(f"[exp32-locked] {item['dataset']} {item['key']} OASR={row['oasr_wer']['pooled_wer_percent']:.5f}%", flush=True)
                finally:
                    del joiner_session
        finally:
            del raw_tdt, session
            gc.collect()
    by_dataset = {ds: pool_free_rows([r for r in rows if r["dataset"] == ds])
                  for ds in ("libri90", "long27", "tv", "canaries", "u24_paced22")}
    result = {"status": "MEASURED_FROZEN_ONE_SHOT", "experiment_id": EXPERIMENT_ID,
              "freeze_sha256": args.freeze_sha256, "frozen_config": frozen,
              "datasets": by_dataset, "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
              "runtime": {"ort_version": REQUIRED_ORT_VERSION, "threads": REQUIRED_THREADS,
                          "lock_wait_s": lock.wait_s, "encoder_cache": encoder_evidence},
              "selection_performed": False, "notes": ["No locked row was used to fit, select, or change configuration."]}
    atomic_json(args.out_json, result)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="fit/select on exact calib/dev_screen only; never locked sets")
    probe.add_argument("--step3-json", default=str(DEFAULT_STEP3))
    probe.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    probe.add_argument("--encoder-cache-dir", default=None, help="EXISTING Step-3 patched cache; misses refused")
    probe.add_argument("--work-dir", default=str(DEFAULT_WORK))
    probe.add_argument("--out-json", default=str(DEFAULT_OUT))
    probe.add_argument("--calib-train-clips", type=int, choices=(20, 60, 180), default=20)
    probe.add_argument("--calib-dev-clips", type=int, choices=(10, 20, 40), default=10)
    probe.add_argument("--lock-max-wait", type=float, default=None)
    probe.add_argument("--dry-run", action="store_true", help="contract/data/cache math only; no ORT or HeavyLock")

    freeze = sub.add_parser("freeze", help="freeze a complete 180/40 dev_screen PASS; no ORT")
    freeze.add_argument("--probe-json", default=str(DEFAULT_OUT))
    freeze.add_argument("--out-json", default=str(DEFAULT_FROZEN_OUT))

    locked = sub.add_parser("locked-eval", help="ONE-SHOT locked evaluation; explicit freeze hash required")
    locked.add_argument("--frozen-json", default=str(DEFAULT_FROZEN_OUT))
    locked.add_argument("--freeze-sha256", required=True)
    locked.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    locked.add_argument("--encoder-cache-dir", default=None)
    locked.add_argument("--work-dir", default=str(DEFAULT_WORK / "locked"))
    locked.add_argument("--out-json", default=str(DEFAULT_LOCKED_OUT))
    locked.add_argument("--once-marker", default=str(DEFAULT_WORK / "LOCKED_EVAL_STARTED.json"))
    locked.add_argument("--lock-max-wait", type=float, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "probe":
            result = run_probe(args)
            print(f"[exp32] {result.get('status')} -> {args.out_json}", flush=True)
            if result.get("gate", {}).get("verdict") == "KILL":
                print("[exp32] KILL reasons: " + ", ".join(result["gate"]["kill_reasons"]), flush=True)
            return 0
        if args.command == "freeze":
            probe = json.loads(Path(args.probe_json).read_text(encoding="utf-8"))
            frozen = freeze_passing_probe(probe)
            atomic_json(args.out_json, frozen)
            print(f"[exp32] frozen sha256={frozen['freeze_sha256']} -> {args.out_json}", flush=True)
            return 0
        if args.command == "locked-eval":
            result = run_locked_eval(args)
            print(f"[exp32] {result['status']} -> {args.out_json}", flush=True)
            return 0
        raise AssertionError(args.command)
    except (ProbeError, ValueError, KeyError, FileNotFoundError, TimeoutError) as exc:
        print(f"[exp32] refused/error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, LockedEvalRefused) else 1
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
