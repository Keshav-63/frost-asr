#!/usr/bin/env python3
"""Exp 3.1 (M3) — Zero-backprop closed-form sequential Causal-CORP folding.

Phase 3 of docs/FROST_REALTIME_LIVE_ASR_MASTER_PLAN.md: fold closed-form
ridge / Orthogonal-Procrustes maps sequentially L0 -> L23 into the frozen
parakeet-tdt-0.6b-v2 encoder with ZERO gradients, ZERO extra runtime FLOPs
and ZERO extra parameters.  Target lookahead R in {2,4,6,7} frames (160-560 ms).

This module contains:
  * float64 streaming Gram accumulators (clip-wise, no all-activation storage);
  * per-channel 9x9 causal DWConv ridge accumulator/solver with min-phase vs
    orig-trunc initialisation comparison;
  * damped ridge-toward-Identity M=(Gxx+lam*I)^-1 (Gxy+lam*I) and Orthogonal
    Procrustes Q=U V^T via SVD;
  * fold rules for W_o (post-matmul, W_o' = W_o @ M) and FFN2.linear2
    (W' = W2 @ M, b' = b @ M + mu_y - mu_x @ M);
  * exact per-layer graph tap specification (new graph outputs are REQUIRED:
    the stock patched graph exposes only outputs/encoded_lengths/cache states);
  * a sequential exposure-matched L0->L23 calibration driver and held-out
    lambda sweep with per-layer cosine(H_caus, H_off) recording;
  * strict dataset split discipline: calibration uses LibriSpeech test-clean /
    test-other indices NOT in Libri90/long27/TV/canaries; evaluation is only
    on those held-out sets;
  * results/wave16_causal_corp.json schema with the mandatory ablation table
    and PASS/KILL gates;
  * HeavyLock-guarded ORT execution for later (lazy ORT import), layer
    checkpoint/resume and eval-row checkpoint/resume.

DATASET DISCIPLINE (enforced in code):
  held-out Libri pairs = every (set, idx) in meta_libri90.json,
  meta_long27.json and the resolved CANARY_12 keys (including
  test-clean:1630 and test-other:2702).  Calibration train/dev clips are drawn
  only from other LibriSpeech test-clean/test-other parquet rows.  TV
  (testing_video_english_16k.wav) is never a calibration source.  The lambda
  sweep and FFN2 cosine gate use ONLY the held-out-from-held-out dev clips.

STRUCTURAL NOTE ABOUT TAPS:
  The stock patched graph (77 inputs / 74 outputs) exposes NO per-layer
  activation.  ORT cannot fetch intermediate tensors unless they are graph
  outputs, so calibration builds the same graph plus appended graph outputs
  for the layer taps listed in TAP_TENSOR_NAMES (no compute change, no weight
  change).  See add_taps_to_model() / exp31_harness.md for the exact names.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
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
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp12_minphase_dwconv as exp12  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402

HeavyLock = e1a.HeavyLock

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
N_LAYERS = 24
N_CHANNELS = 1024
FFN_DIM = 4096
KERNEL_SIZE = 9
CAUSAL_STATE = 8
N_HEADS = 8
HEAD_DIM = 128
CORE_Q = 16
LEFT_CACHE = 128
CACHE_WINDOW = 128
SUBSAMPLE = 8
FRAME_S = 0.08  # 80 ms encoder frame

DEFAULT_SOURCE = ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx"
DEFAULT_MODEL_DIR = ROOT / "models-native" / "parakeet06b-v2"
DEFAULT_OUT = ROOT / "results" / "wave16_causal_corp.json"
DEFAULT_CKPT = WAVE16 / "exp31_causal_corp_ckpt"
DEFAULT_MODELS_DIR = WAVE16 / "models"

GRAPH_OPTS = exp12.GRAPH_OPTS  # ("dw_exact", "pre_nomask")
BASE_OUTPUT_NAMES_HINT = ("outputs", "encoded_lengths")

LOOKAHEADS = (2, 4, 6, 7)          # frames; 160..560 ms
ABLATION_LOOKAHEADS = (4, 6)       # mandatory raw causal / ablation points
LAM_REL_GRID = (1e-2, 1e-1, 1.0, 10.0)
DWCONV_LAM_REL_GRID = (1e-6, 1e-4, 1e-2, 1e-1)
FFN2_LAM_REL_GRID = (1.0, 10.0, 100.0)
DWCONV_INIT_ARMS = ("orig_trunc", "minphase")
FFN2_COS_REL_IMPROVEMENT = 0.10

ABLATION_ARMS = (
    "raw_causal",
    "minphase_dwconv",
    "causal_dwconv_ridge",
    "plus_wo_ridge",
    "plus_wo_procrustes",
    "plus_ffn2_ridge",
    "phase2_g1_g3_plus_causal_corp",
)
REQUIRED_ABLATION_ARMS = ABLATION_ARMS[:-1]
OPTIONAL_PHASE2_ARM = ABLATION_ARMS[-1]
FINAL_CANDIDATE_ARM = "plus_ffn2_ridge"
REQUIRED_OFFLINE_ARMS = (FINAL_CANDIDATE_ARM,)
ATTENTION_MODES = ("causal", "offline")
EVAL_DATASETS = ("libri90", "long27", "tv", "canaries")
CALIBRATION_SOURCE = "librispeech_test_clean_other_parquet_unused_indices"
DEFAULT_CALIB_TRAIN_CLIPS = 260
DEFAULT_CALIB_DEV_CLIPS = 24
DEFAULT_CALIB_SEED = 20261223

# PASS / KILL gates (Phase 3 plan)
PASS_MAX_R_FRAMES = 7
PASS_MIN_LAG_REDUCTION_S = 1.8
PASS_LIBRI90_WER_MAX = 4.0
PASS_LIBRI90_WER_STRETCH = 3.0
PASS_MAX_NEW_CANARY_COLLAPSES = 0
PASS_MAX_E2E_RTF = 0.20
KILL_MSE_MIN_REL_IMPROVEMENT = 0.15
KILL_LIBRI90_R6_WER_MAX = 6.5

# canonical per-layer taps
TAP_KEYS = ("dwconv_in", "dwconv_out", "attn_post_wo", "ffn2_post", "layer_out")
TAP_LAYOUTS = {
    "dwconv_in": "bct",     # [1,1024,T] pre-DWConv current-frame input (GLU+mask, before conv-state concat)
    "dwconv_out": "bct",    # [1,1024,T] post-bias DWConv output
    "attn_post_wo": "btc",  # [1,T,1024] post-linear_out attention output (input to Add_1)
    "ffn2_post": "btc",     # [1,T,1024] linear2 output before residual scale 0.5 Mul_1
    "layer_out": "btc",     # [1,T,1024] norm_out output fed to the next layer
}
LAYER_ZERO_INPUT = "convsub/pre_encode_out"  # patched layer-0 residual input (raw /pre_encode/out/Add_output_0 is rewired)
FFN2_RESIDUAL_SCALE = 0.5


# ---------------------------------------------------------------------------
# small JSON / hashing helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def to_jsonable(obj):
    """Recursively convert numpy scalars / arrays to JSON-safe Python values."""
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


# ---------------------------------------------------------------------------
# dataset split discipline
# ---------------------------------------------------------------------------
def resolve_held_out_libri_keys(libri_meta: Sequence[dict], long_meta: Sequence[dict],
                                canary_keys: Sequence[str] = e1a.CANARY_12) -> set:
    """Return every held-out ``(split, idx)`` Libri pair from Libri90+long27+canaries."""
    pairs: set = set()
    for m in list(libri_meta) + list(long_meta):
        pairs.add((str(m["set"]), int(m["idx"])))
    long_by_key = {str(m.get("key")): m for m in long_meta if m.get("key")}
    for key in canary_keys:
        k = str(key)
        if k in long_by_key:
            m = long_by_key[k]
            pairs.add((str(m["set"]), int(m["idx"])))
            continue
        if ":" not in k:
            raise KeyError(f"cannot resolve canary key {k!r}")
        prefix, tail = k.rsplit(":", 1)
        if not tail.isdigit():
            raise KeyError(f"cannot resolve canary key {k!r}")
        idx = int(tail)
        if prefix in ("test-clean", "test-other"):
            pairs.add((prefix, idx))
            continue
        if prefix.startswith("known"):
            matches = [m for m in long_meta if int(m["idx"]) == idx]
            if not matches:
                matches = [m for m in libri_meta if int(m["idx"]) == idx]
            if not matches:
                raise KeyError(f"cannot resolve canary key {k!r}")
            # Add every matching (split, idx): safe superset when clean/other indices collide.
            for m in matches:
                pairs.add((str(m["set"]), int(m["idx"])))
            continue
        split = prefix.split("_")[0]
        if split in ("test-clean", "test-other"):
            pairs.add((split, idx))
            continue
        raise KeyError(f"cannot resolve canary key {k!r}")
    return pairs


def _read_wavefront_meta(tmp: Path = TMP) -> tuple[list, list]:
    wf = Path(tmp) / "wave9_wavefront"
    libri = json.loads((wf / "meta_libri90.json").read_text(encoding="utf-8"))
    long = json.loads((wf / "meta_long27.json").read_text(encoding="utf-8"))
    return libri, long


def held_out_libri_keys(tmp: Path = TMP) -> set:
    libri, long = _read_wavefront_meta(tmp)
    return resolve_held_out_libri_keys(libri, long, e1a.CANARY_12)


def parquet_index_lists(tmp: Path = TMP) -> tuple[list, list]:
    """All test-clean and test-other parquet row indices (read-only metadata only)."""
    import pyarrow.parquet as pq
    base = Path(tmp) / "librispeech"
    out = []
    for fname in ("test.clean.parquet", "test.other.parquet"):
        pf = pq.ParquetFile(base / fname)
        out.append(list(range(int(pf.metadata.num_rows))))
    return out[0], out[1]


def _draw_stratified(clean_pool: list, other_pool: list, n: int, rng: np.random.Generator) -> tuple[list, list, list]:
    if n < 0:
        raise ValueError("n must be >= 0")
    if n > len(clean_pool) + len(other_pool):
        raise ValueError(f"requested {n} clips but only {len(clean_pool) + len(other_pool)} candidates remain")
    need_clean = min(len(clean_pool), (n + 1) // 2)
    need_other = n - need_clean
    if need_other > len(other_pool):
        extra = need_other - len(other_pool)
        need_other = len(other_pool)
        need_clean = min(len(clean_pool), need_clean + extra)
    if need_clean + need_other != n:
        raise ValueError("could not satisfy stratified draw")
    chosen_clean = clean_pool[:need_clean]
    chosen_other = other_pool[:need_other]
    return chosen_clean, chosen_other, [clean_pool[need_clean:], other_pool[need_other:]]


def split_calibration_indices(clean_idxs: Sequence[int], other_idxs: Sequence[int],
                              held_out: set, n_train: int, n_dev: int,
                              seed: int = DEFAULT_CALIB_SEED) -> dict:
    """Deterministic train/dev split of non-held-out test-clean/test-other rows.

    Returns ``{"train": [(split, idx), ...], "dev": [...], "seed": seed}``.
    """
    n_train, n_dev = int(n_train), int(n_dev)
    if n_train < 2 or n_dev < 1:
        raise ValueError("need n_train >= 2 and n_dev >= 1")
    clean = sorted({("test-clean", int(i)) for i in clean_idxs if ("test-clean", int(i)) not in held_out})
    other = sorted({("test-other", int(i)) for i in other_idxs if ("test-other", int(i)) not in held_out})
    rng = np.random.default_rng(int(seed))
    clean_order = [clean[i] for i in rng.permutation(len(clean))]
    other_order = [other[i] for i in rng.permutation(len(other))]
    dev_c, dev_o, rest = _draw_stratified(clean_order, other_order, n_dev, rng)
    rem_clean, rem_other = rest
    train_c, train_o, _ = _draw_stratified(rem_clean, rem_other, n_train, rng)
    dev = list(dev_c) + list(dev_o)
    train = list(train_c) + list(train_o)
    assert_split_disjoint(train, dev, held_out)
    return {"train": train, "dev": dev, "seed": int(seed)}


def assert_split_disjoint(train: Sequence[tuple], dev: Sequence[tuple], held_out: set) -> None:
    tr, dv = set(train), set(dev)
    if len(tr) != len(train) or len(dv) != len(dev):
        raise ValueError("duplicate keys inside calibration split")
    if tr & dv:
        raise ValueError(f"train/dev overlap: {sorted(tr & dv)[:5]}")
    held = {(str(s), int(i)) for s, i in held_out}
    if tr & held or dv & held:
        raise ValueError(f"calibration split intersects held-out eval set: {sorted((tr | dv) & held)[:5]}")


def make_calibration_split(tmp: Path = TMP, *, n_train: int = DEFAULT_CALIB_TRAIN_CLIPS,
                           n_dev: int = DEFAULT_CALIB_DEV_CLIPS, seed: int = DEFAULT_CALIB_SEED,
                           clean_idxs: Optional[Sequence[int]] = None,
                           other_idxs: Optional[Sequence[int]] = None) -> dict:
    if clean_idxs is None or other_idxs is None:
        c, o = parquet_index_lists(tmp)
        clean_idxs = c if clean_idxs is None else clean_idxs
        other_idxs = o if other_idxs is None else other_idxs
    held = held_out_libri_keys(tmp)
    split = split_calibration_indices(clean_idxs, other_idxs, held, n_train, n_dev, seed)
    split["source"] = CALIBRATION_SOURCE
    split["held_out_libri_key_count"] = len(held)
    split["calibration_disjoint_from_eval"] = True
    split["libri90_used_for_lambda_selection"] = False
    return split


def load_calibration_mels(tmp: Path, pairs: Sequence[tuple], *,
                          row_loader=None, mel_transform=None) -> list[dict]:
    """Load unlabeled calibration clips (parquet audio -> raw log-mel) for pairs."""
    if row_loader is None:
        row_loader = e1a._parquet_rows
    if mel_transform is None:
        mel_transform = e1a._raw_logmel
    by_split: dict[str, list[int]] = {}
    for split, idx in pairs:
        by_split.setdefault(str(split), []).append(int(idx))
    rows_by_split = {split: row_loader(split, sorted(set(idxs))) for split, idxs in by_split.items()}
    out = []
    for split, idx in pairs:
        row = rows_by_split[str(split)][int(idx)]
        raw = np.ascontiguousarray(mel_transform(np.asarray(row["audio"], dtype=np.float32)), dtype=np.float32)
        out.append({
            "key": f"cal:{split}:{int(idx)}", "split": str(split), "idx": int(idx),
            "dur_s": round(float(len(row["audio"])) / 16000.0, 3), "raw_mel": raw,
            "unlabeled": True,
        })
    return out


def load_calibration_split(tmp: Path, split: dict, *, row_loader=None, mel_transform=None) -> tuple[list, list]:
    assert_split_disjoint(split["train"], split["dev"], held_out_libri_keys(tmp))
    train = load_calibration_mels(tmp, split["train"], row_loader=row_loader, mel_transform=mel_transform)
    dev = load_calibration_mels(tmp, split["dev"], row_loader=row_loader, mel_transform=mel_transform)
    return train, dev


def assert_eval_dataset_allowed(name: str) -> str:
    nm = str(name).strip().lower().replace("-", "")
    if nm not in EVAL_DATASETS:
        raise ValueError(f"evaluation dataset {name!r} not in held-out sets {EVAL_DATASETS}")
    return nm


# ---------------------------------------------------------------------------
# per-layer tap specification (new graph outputs are required)
# ---------------------------------------------------------------------------
def layer_input_tensor_name(layer: int) -> str:
    l = int(layer)
    if not 0 <= l < N_LAYERS:
        raise ValueError(f"bad layer {layer}")
    if l == 0:
        return LAYER_ZERO_INPUT
    return f"/layers.{l - 1}/norm_out/LayerNormalization_output_0"


def tap_tensor_name(layer: int, key: str) -> str:
    l = int(layer)
    if not 0 <= l < N_LAYERS:
        raise ValueError(f"bad layer {layer}")
    if key == "dwconv_in":
        return f"/layers.{l}/conv/Where_output_0"
    if key == "dwconv_out":
        return f"/layers.{l}/conv/depthwise_conv/Conv_output_0"
    if key == "attn_post_wo":
        return f"/layers.{l}/self_attn/linear_out/MatMul_output_0"
    if key == "ffn2_post":
        return f"/layers.{l}/feed_forward2/linear2/MatMul_output_0"
    if key == "layer_out":
        return f"/layers.{l}/norm_out/LayerNormalization_output_0"
    raise KeyError(f"unknown tap key {key!r}")


def layer_tap_specs(layers: Optional[Sequence[int]] = None,
                    keys: Sequence[str] = TAP_KEYS) -> list[dict]:
    use_layers = list(range(N_LAYERS)) if layers is None else [int(x) for x in layers]
    specs = []
    for l in use_layers:
        for key in keys:
            if key not in TAP_LAYOUTS:
                raise KeyError(f"unknown tap key {key!r}")
            specs.append({
                "layer": l, "key": key, "tensor_name": tap_tensor_name(l, key),
                "layout": TAP_LAYOUTS[key],
            })
    return specs


def all_tap_names(layers: Optional[Sequence[int]] = None,
                  keys: Sequence[str] = TAP_KEYS) -> list[str]:
    return [s["tensor_name"] for s in layer_tap_specs(layers, keys)]


def add_taps_to_model(model, layers: Optional[Sequence[int]] = None,
                      keys: Sequence[str] = TAP_KEYS) -> dict:
    """Append per-layer activation tensors as graph outputs (no node/weight change).

    Idempotent: existing outputs are skipped.  Returns ``{"added": [...],
    "n_outputs_before": ..., "n_outputs_after": ...}``.  Existing base outputs
    (first 74) stay first; newly appended outputs are the tap outputs.
    """
    from onnx import TensorProto, helper
    g = model.graph
    existing = [o.name for o in g.output]
    existing_set = set(existing)
    vi = {v.name: v for v in g.value_info}
    n_before = len(g.output)
    added = []
    for spec in layer_tap_specs(layers, keys):
        name = spec["tensor_name"]
        if name in existing_set:
            continue
        if name in vi:
            v = copy.deepcopy(vi[name])
            v.name = name
            g.output.append(v)
        else:
            shape = [1, N_CHANNELS, "T_tap"] if spec["layout"] == "bct" else [1, "T_tap", N_CHANNELS]
            g.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        existing_set.add(name)
        added.append(name)
    return {"added": added, "n_outputs_before": n_before, "n_outputs_after": len(g.output)}


# ---------------------------------------------------------------------------
# streaming float64 Gram accumulator (clip-wise, never stores activations)
# ---------------------------------------------------------------------------
class StreamingGramAccumulator:
    """Streaming float64 Gram accumulator for a linear map X @ M ~ Y.

    Holds G_xx [dx,dx], G_xy [dx,dy], optional G_yy [dy,dy], and sufficient
    statistics for means (sum_x, sum_y).  ``update`` processes one clip at a
    time and retains nothing from that clip.
    """

    def __init__(self, in_dim: int = N_CHANNELS, out_dim: int = N_CHANNELS, *,
                 track_yy: bool = True):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.track_yy = bool(track_yy)
        self.g_xx = np.zeros((self.in_dim, self.in_dim), dtype=np.float64)
        self.g_xy = np.zeros((self.in_dim, self.out_dim), dtype=np.float64)
        self.g_yy = np.zeros((self.out_dim, self.out_dim), dtype=np.float64) if self.track_yy else None
        self.sum_x = np.zeros(self.in_dim, dtype=np.float64)
        self.sum_y = np.zeros(self.out_dim, dtype=np.float64)
        self.n_frames = 0
        self.n_clips = 0

    def reset(self) -> None:
        self.g_xx.fill(0.0)
        self.g_xy.fill(0.0)
        if self.g_yy is not None:
            self.g_yy.fill(0.0)
        self.sum_x.fill(0.0)
        self.sum_y.fill(0.0)
        self.n_frames = 0
        self.n_clips = 0

    def update(self, x, y) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError(f"expected 2-D [T,D] clips, got x{x.shape} y{y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"frame mismatch: x has {x.shape[0]}, y has {y.shape[0]}")
        if x.shape[0] == 0:
            raise ValueError("empty clip")
        if x.shape[1] != self.in_dim or y.shape[1] != self.out_dim:
            raise ValueError(f"dim mismatch: x{x.shape} y{y.shape} vs ({self.in_dim},{self.out_dim})")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("non-finite activation in accumulator update")
        self.g_xx += x.T @ x
        self.g_xy += x.T @ y
        if self.g_yy is not None:
            self.g_yy += y.T @ y
        self.sum_x += x.sum(axis=0)
        self.sum_y += y.sum(axis=0)
        self.n_frames += int(x.shape[0])
        self.n_clips += 1

    @property
    def mu_x(self) -> np.ndarray:
        if self.n_frames == 0:
            return np.zeros(self.in_dim, dtype=np.float64)
        return self.sum_x / float(self.n_frames)

    @property
    def mu_y(self) -> np.ndarray:
        if self.n_frames == 0:
            return np.zeros(self.out_dim, dtype=np.float64)
        return self.sum_y / float(self.n_frames)

    def merge(self, other: "StreamingGramAccumulator") -> "StreamingGramAccumulator":
        if (self.in_dim, self.out_dim, self.track_yy) != (other.in_dim, other.out_dim, other.track_yy):
            raise ValueError("accumulator shape/config mismatch")
        self.g_xx += other.g_xx
        self.g_xy += other.g_xy
        if self.g_yy is not None:
            self.g_yy += other.g_yy
        self.sum_x += other.sum_x
        self.sum_y += other.sum_y
        self.n_frames += other.n_frames
        self.n_clips += other.n_clips
        return self

    def memory_bytes(self) -> int:
        arrays = [self.g_xx, self.g_xy, self.sum_x, self.sum_y]
        if self.g_yy is not None:
            arrays.append(self.g_yy)
        return int(sum(a.nbytes for a in arrays))

    def to_state(self) -> dict:
        state = {
            "in_dim": self.in_dim, "out_dim": self.out_dim, "track_yy": self.track_yy,
            "g_xx": self.g_xx.copy(), "g_xy": self.g_xy.copy(),
            "g_yy": None if self.g_yy is None else self.g_yy.copy(),
            "sum_x": self.sum_x.copy(), "sum_y": self.sum_y.copy(),
            "n_frames": self.n_frames, "n_clips": self.n_clips,
        }
        return state

    @classmethod
    def from_state(cls, state: dict) -> "StreamingGramAccumulator":
        acc = cls(int(state["in_dim"]), int(state["out_dim"]), track_yy=bool(state["track_yy"]))
        acc.g_xx[...] = state["g_xx"]
        acc.g_xy[...] = state["g_xy"]
        if acc.g_yy is not None:
            acc.g_yy[...] = state["g_yy"]
        acc.sum_x[...] = state["sum_x"]
        acc.sum_y[...] = state["sum_y"]
        acc.n_frames = int(state["n_frames"])
        acc.n_clips = int(state["n_clips"])
        return acc

    def copy(self) -> "StreamingGramAccumulator":
        return StreamingGramAccumulator.from_state(self.to_state())


class StreamingPairedStats:
    """Streaming per-layer cosine / MSE statistics between causal and offline H."""

    def __init__(self, dim: Optional[int] = None):
        self.dim = None if dim is None else int(dim)
        self.sum_dot = 0.0
        self.sum_sq_a = 0.0
        self.sum_sq_b = 0.0
        self.sum_sq_diff = 0.0
        self.n_frames = 0
        self.n_clips = 0

    def update(self, a, b) -> None:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
            raise ValueError(f"paired stats need matching [T,D], got {a.shape} vs {b.shape}")
        if a.shape[0] == 0:
            raise ValueError("empty paired update")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("non-finite activation in paired stats update")
        if self.dim is None:
            self.dim = int(a.shape[1])
        elif a.shape[1] != self.dim:
            raise ValueError(f"dim mismatch {a.shape[1]} vs {self.dim}")
        self.sum_dot += float(np.sum(a * b))
        self.sum_sq_a += float(np.sum(a * a))
        self.sum_sq_b += float(np.sum(b * b))
        self.sum_sq_diff += float(np.sum((a - b) ** 2))
        self.n_frames += int(a.shape[0])
        self.n_clips += 1

    def cosine(self) -> Optional[float]:
        if self.n_frames == 0:
            return None
        denom = math.sqrt(self.sum_sq_a * self.sum_sq_b)
        if denom <= 0.0:
            return 0.0
        return float(self.sum_dot / denom)

    def cosine_distance(self) -> Optional[float]:
        c = self.cosine()
        return None if c is None else float(1.0 - c)

    def mse(self) -> Optional[float]:
        if self.n_frames == 0 or self.dim is None:
            return None
        return float(self.sum_sq_diff / (self.n_frames * self.dim))

    def relative_mse(self) -> Optional[float]:
        if self.n_frames == 0:
            return None
        if self.sum_sq_b <= 0.0:
            return None
        return float(self.sum_sq_diff / self.sum_sq_b)

    def summary(self) -> dict:
        return {
            "cos": self.cosine(), "cos_dist": self.cosine_distance(),
            "mse": self.mse(), "relative_mse": self.relative_mse(),
            "n_frames": self.n_frames, "n_clips": self.n_clips,
            "sum_dot": self.sum_dot, "sum_sq_a": self.sum_sq_a, "sum_sq_b": self.sum_sq_b,
            "sum_sq_diff": self.sum_sq_diff, "dim": self.dim,
        }


class LayerCosineRecorder:
    """Per-layer streaming cosine(H_caus, H_off) recorder."""

    def __init__(self, n_layers: int = N_LAYERS):
        self.n_layers = int(n_layers)
        self.stats = {l: StreamingPairedStats() for l in range(self.n_layers)}

    def update(self, layer: int, h_caus, h_off) -> None:
        l = int(layer)
        if l not in self.stats:
            raise KeyError(f"bad layer {layer}")
        self.stats[l].update(h_caus, h_off)

    def cosine(self, layer: int) -> Optional[float]:
        return self.stats[int(layer)].cosine()

    def cosine_distance(self, layer: int) -> Optional[float]:
        return self.stats[int(layer)].cosine_distance()

    def snapshot(self) -> list[dict]:
        out = []
        for l in range(self.n_layers):
            s = self.stats[l].summary()
            out.append({"layer": l, "cos": s["cos"], "cos_dist": s["cos_dist"],
                        "mse": s["mse"], "relative_mse": s["relative_mse"], "n_frames": s["n_frames"]})
        return out


# ---------------------------------------------------------------------------
# per-channel 9x9 causal DWConv ridge accumulator
# ---------------------------------------------------------------------------
def causal_windows(x_tc: np.ndarray, k: int = KERNEL_SIZE) -> np.ndarray:
    """Return [T,C,k] causal windows over chronological offsets -(k-1)..0 (zero history)."""
    x = np.asarray(x_tc)
    if x.ndim != 2:
        raise ValueError(f"expected [T,C], got {x.shape}")
    if x.shape[0] == 0:
        raise ValueError("empty sequence")
    k = int(k)
    if k < 1:
        raise ValueError("k must be >= 1")
    pad = np.zeros((k - 1, x.shape[1]), dtype=x.dtype)
    padded = np.concatenate([pad, x], axis=0)
    # sliding_window_view yields view [T,C,k]; block copies happen inside update.
    return np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)


class PerChannelRidgeAccumulator:
    """Streaming per-channel 9x9 Gram accumulator for causal DWConv ridge.

    Features for channel c at frame t are the 9 causal taps
    [x[t-8,c], ..., x[t,c]] (zero history at each clip start); target is the
    offline teacher DWConv output y_off[t,c].  Kernel vectors are stored in
    chronological order which equals ONNX weight index order (offset j-8).
    """

    def __init__(self, n_channels: int = N_CHANNELS, k: int = KERNEL_SIZE,
                 channel_block: int = 128):
        self.n_channels = int(n_channels)
        self.k = int(k)
        self.channel_block = int(channel_block)
        self.g = np.zeros((self.n_channels, self.k, self.k), dtype=np.float64)
        self.b = np.zeros((self.n_channels, self.k), dtype=np.float64)
        self.g_yy = np.zeros(self.n_channels, dtype=np.float64)
        self.n_frames = 0
        self.n_clips = 0

    def update(self, x, y) -> None:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
            raise ValueError(f"expected matching [T,C], got x{x.shape} y{y.shape}")
        if x.shape[0] == 0 or x.shape[0] < self.k:
            raise ValueError(f"need at least k={self.k} frames per clip, got {x.shape[0]}")
        if x.shape[1] != self.n_channels:
            raise ValueError(f"channel mismatch {x.shape[1]} vs {self.n_channels}")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("non-finite DWConv activation")
        win = causal_windows(x, self.k)  # [T,C,k] view (float64)
        for c0 in range(0, self.n_channels, self.channel_block):
            c1 = min(self.n_channels, c0 + self.channel_block)
            w = np.array(win[:, c0:c1, :], dtype=np.float64, copy=True)
            yb = y[:, c0:c1]
            self.g[c0:c1] += np.einsum("tck,tcl->ckl", w, w, optimize=True)
            self.b[c0:c1] += np.einsum("tck,tc->ck", w, yb, optimize=True)
            self.g_yy[c0:c1] += np.sum(yb * yb, axis=0)
        self.n_frames += int(x.shape[0])
        self.n_clips += 1

    def solve(self, lam_rel: float = 1e-6, prior=None) -> np.ndarray:
        """Solve per-channel (G_c + lam_c I) w_c = b_c [+ lam_c prior_c].

        lam_c = lam_rel * trace(G_c) / k (per-channel relative ridge).  With
        prior=None this is the plan's unconstrained per-channel normal equation;
        prior (if given) is an optional causal initialisation damping target.
        """
        lam_rel = float(lam_rel)
        if lam_rel < 0.0 or not math.isfinite(lam_rel):
            raise ValueError("lam_rel must be finite >= 0")
        trace = np.einsum("ckk->c", self.g) / float(self.k)
        lam = lam_rel * trace
        eye = np.eye(self.k, dtype=np.float64)
        A = self.g + lam[:, None, None] * eye[None, :, :]
        rhs = self.b.copy()
        if prior is not None:
            p = np.asarray(prior, dtype=np.float64)
            if p.shape != (self.n_channels, self.k):
                raise ValueError(f"prior shape {p.shape} != {(self.n_channels, self.k)}")
            rhs = rhs + lam[:, None] * p
        try:
            w = np.linalg.solve(A, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            w = np.empty_like(rhs)
            for c in range(self.n_channels):
                try:
                    w[c] = np.linalg.solve(A[c], rhs[c])
                except np.linalg.LinAlgError:
                    w[c] = np.linalg.lstsq(A[c], rhs[c], rcond=None)[0]
        return w

    def mse(self, kernels) -> float:
        """Mean squared error over all frames/channels for [C,k] kernels on this data."""
        if self.n_frames == 0:
            raise ValueError("empty accumulator")
        W = np.asarray(kernels, dtype=np.float64)
        if W.shape != (self.n_channels, self.k):
            raise ValueError(f"kernel shape {W.shape} != {(self.n_channels, self.k)}")
        quad = np.einsum("ck,ckl,cl->c", W, self.g, W, optimize=True)
        lin = np.einsum("ck,ck->c", W, self.b, optimize=True)
        total = float(np.sum(quad - 2.0 * lin + self.g_yy))
        return max(total, 0.0) / float(self.n_frames * self.n_channels)

    def to_state(self) -> dict:
        return {"n_channels": self.n_channels, "k": self.k, "channel_block": self.channel_block,
                "g": self.g.copy(), "b": self.b.copy(), "g_yy": self.g_yy.copy(),
                "n_frames": self.n_frames, "n_clips": self.n_clips}

    @classmethod
    def from_state(cls, state: dict) -> "PerChannelRidgeAccumulator":
        acc = cls(int(state["n_channels"]), int(state["k"]), int(state.get("channel_block", 128)))
        acc.g[...] = state["g"]
        acc.b[...] = state["b"]
        acc.g_yy[...] = state["g_yy"]
        acc.n_frames = int(state["n_frames"])
        acc.n_clips = int(state["n_clips"])
        return acc


# ---------------------------------------------------------------------------
# closed-form solvers
# ---------------------------------------------------------------------------
def _as_square_gram(g, name: str, dim: Optional[int] = None) -> np.ndarray:
    a = np.asarray(g, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"{name} must be square 2-D, got {a.shape}")
    if dim is not None and a.shape[0] != int(dim):
        raise ValueError(f"{name} dim {a.shape[0]} != {dim}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def relative_lambda(g_xx, lam_rel: float) -> float:
    """lam = lam_rel * trace(G_xx) / d."""
    g = _as_square_gram(g_xx, "G_xx")
    lam_rel = float(lam_rel)
    if lam_rel < 0.0 or not math.isfinite(lam_rel):
        raise ValueError("lam_rel must be finite >= 0")
    return float(lam_rel * float(np.trace(g)) / float(g.shape[0]))


def damped_ridge_identity(g_xx, g_xy, lam: float) -> np.ndarray:
    """M = (G_xx + lam I)^-1 (G_xy + lam I); damped ridge toward Identity."""
    gxx = _as_square_gram(g_xx, "G_xx")
    gxy = np.asarray(g_xy, dtype=np.float64)
    if gxy.ndim != 2 or gxy.shape[0] != gxx.shape[0]:
        raise ValueError(f"G_xy shape {gxy.shape} incompatible with G_xx {gxx.shape}")
    if not np.all(np.isfinite(gxy)):
        raise ValueError("G_xy contains non-finite values")
    lam = float(lam)
    if lam < 0.0 or not math.isfinite(lam):
        raise ValueError("lam must be finite >= 0")
    d = gxx.shape[0]
    eye = np.eye(d, dtype=np.float64)
    lhs = gxx + lam * eye
    rhs = gxy + lam * eye[:, :gxy.shape[1]] if gxy.shape[1] != d else gxy + lam * eye
    return np.linalg.solve(lhs, rhs)


def orthogonal_procrustes(g_xy) -> np.ndarray:
    """Q = U V^T from svd(G_xy = U S V^T), minimising ||X Q - Y||_F."""
    g = np.asarray(g_xy, dtype=np.float64)
    if g.ndim != 2 or not np.all(np.isfinite(g)):
        raise ValueError("G_xy must be finite 2-D")
    u, _s, vt = np.linalg.svd(g, full_matrices=True)
    q = u @ vt
    return q


def gram_mse(g_xx, g_xy, g_yy, n_frames: int, M, *, mu_x=None, mu_y=None,
             centered: bool = False) -> float:
    """Mean squared error per output element from Gram statistics only.

    Uncentered: ||X M - Y||_F^2 / (N * out_dim).
    Centered:   ||X M + (mu_y - mu_x M) - Y||_F^2 / (N * out_dim).
    """
    gxx = _as_square_gram(g_xx, "G_xx")
    gxy = np.asarray(g_xy, dtype=np.float64)
    gyy = _as_square_gram(g_yy, "G_yy")
    m = np.asarray(M, dtype=np.float64)
    n = int(n_frames)
    if n <= 0:
        raise ValueError("n_frames must be positive")
    if gxy.ndim != 2 or gxy.shape != (gxx.shape[0], gyy.shape[0]):
        raise ValueError(f"G_xy shape {gxy.shape} incompatible with G_xx {gxx.shape} G_yy {gyy.shape}")
    if m.shape != (gxy.shape[0], gxy.shape[1]):
        raise ValueError(f"M shape {m.shape} != {gxy.shape}")
    term = (float(np.trace(m.T @ gxx @ m)) - 2.0 * float(np.trace(m.T @ gxy))
            + float(np.trace(gyy)))
    if centered:
        if mu_x is None or mu_y is None:
            raise ValueError("centered MSE needs mu_x and mu_y")
        mx = np.asarray(mu_x, dtype=np.float64)
        my = np.asarray(mu_y, dtype=np.float64)
        mxm = mx @ m
        term = term - n * float(np.dot(mxm - my, mxm - my))
    val = term / float(n * gyy.shape[0])
    if val < 0.0 and val > -1e-8:
        val = 0.0
    return float(val)


def _candidate_public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("M",)}


def sweep_fold_candidates(train_acc: StreamingGramAccumulator,
                          dev_acc: StreamingGramAccumulator, *,
                          lam_rel_grid: Sequence[float] = LAM_REL_GRID,
                          include_procrustes: bool = True,
                          include_identity: bool = True,
                          centered: bool = False) -> dict:
    """Sweep ridge-toward-I lambdas + Orthogonal Procrustes; select on dev Gram MSE."""
    if train_acc.n_frames == 0 or dev_acc.n_frames == 0:
        raise ValueError("empty train/dev accumulator")
    if train_acc.in_dim != dev_acc.in_dim or train_acc.out_dim != dev_acc.out_dim:
        raise ValueError("train/dev accumulator dims differ")
    if dev_acc.g_yy is None:
        raise ValueError("dev accumulator must track G_yy")
    d = dev_acc.out_dim
    mu_x, mu_y = (dev_acc.mu_x, dev_acc.mu_y) if centered else (None, None)

    candidates: list[dict] = []
    matrices: dict = {}

    def _eval(name: str, method: str, M: np.ndarray, lam_rel=None, lam=None) -> dict:
        dev_mse = gram_mse(dev_acc.g_xx, dev_acc.g_xy, dev_acc.g_yy, dev_acc.n_frames, M,
                           mu_x=mu_x, mu_y=mu_y, centered=centered)
        rec = {"name": name, "method": method, "lam_rel": lam_rel, "lam": lam,
               "dev_mse": dev_mse, "M": M}
        candidates.append(rec)
        return rec

    if include_identity:
        _eval("identity", "identity", np.eye(d, dtype=np.float64), lam_rel=0.0, lam=None)

    ridge_best = None
    for lam_rel in lam_rel_grid:
        lam = relative_lambda(train_acc.g_xx, lam_rel)
        M = damped_ridge_identity(train_acc.g_xx, train_acc.g_xy, lam)
        rec = _eval(f"ridge_rel_{float(lam_rel):g}", "ridge", M, lam_rel=float(lam_rel), lam=lam)
        if ridge_best is None or rec["dev_mse"] < ridge_best["dev_mse"]:
            ridge_best = rec

    procrustes = None
    if include_procrustes:
        Q = orthogonal_procrustes(train_acc.g_xy)
        procrustes = _eval("procrustes", "procrustes", Q, lam_rel=None, lam=0.0)

    # deterministic tie-break: identity first, then ridge in grid order, then procrustes
    priority = {"identity": 0, "ridge": 1, "procrustes": 2}
    ranked = sorted(enumerate(candidates),
                    key=lambda pair: (pair[1]["dev_mse"], priority[pair[1]["method"]], pair[0]))
    selected = ranked[0][1]
    matrices["selected"] = selected["M"]
    if ridge_best is not None:
        matrices["ridge_best"] = ridge_best["M"]
    if procrustes is not None:
        matrices["procrustes"] = procrustes["M"]
    if include_identity:
        matrices["identity"] = np.eye(d, dtype=np.float64)

    return {
        "selected_name": selected["name"],
        "selected_method": selected["method"],
        "selected_lam_rel": selected["lam_rel"],
        "selected_lam": selected["lam"],
        "selected_dev_mse": selected["dev_mse"],
        "ridge_best_name": None if ridge_best is None else ridge_best["name"],
        "ridge_best_lam_rel": None if ridge_best is None else ridge_best["lam_rel"],
        "ridge_best_lam": None if ridge_best is None else ridge_best["lam"],
        "ridge_best_dev_mse": None if ridge_best is None else ridge_best["dev_mse"],
        "procrustes_dev_mse": None if procrustes is None else procrustes["dev_mse"],
        "identity_dev_mse": next((c["dev_mse"] for c in candidates if c["method"] == "identity"), None),
        "candidates": [_candidate_public(c) for c in candidates],
        "matrices": matrices,
        "centered": bool(centered),
    }


# ---------------------------------------------------------------------------
# DWConv causal initialisation and per-channel ridge fit
# ---------------------------------------------------------------------------
def dwconv_source_channels(source_w) -> np.ndarray:
    """Source [C,1,9] or [C,9] DWConv weights -> [C,9] float64 (offsets -4..+4)."""
    w = np.asarray(source_w)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    if w.ndim != 2 or w.shape[1] != KERNEL_SIZE:
        raise ValueError(f"expected [C,1,9] or [C,9], got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite source DWConv weights")
    return w.astype(np.float64, copy=True)


def minphase_causal_kernel(source_channels) -> np.ndarray:
    """Chronological causal [C,9] kernel (index j == offset j-8) from minimum-phase FIR."""
    w = dwconv_source_channels(source_channels)
    mp = np.stack([exp12.to_min_phase_fir(row, n_fft=512) for row in w], axis=0)
    # h_mp is current-to-past; chronological order (oldest -> current) is reversed.
    return mp[:, ::-1].astype(np.float64)


def orig_trunc_causal_kernel(source_channels) -> np.ndarray:
    """Original centered [C,9] truncated to causal offsets -4..0 (ONNX stores at 4..8)."""
    w = dwconv_source_channels(source_channels)
    out = np.zeros_like(w, dtype=np.float64)
    out[:, 4:9] = w[:, 0:5]
    return out


def dwconv_init_kernel(source_w, arm: str) -> np.ndarray:
    """Causal [C,9] initialisation for arm in {'orig_trunc','minphase'}."""
    if arm == "orig_trunc":
        return orig_trunc_causal_kernel(source_w)
    if arm == "minphase":
        return minphase_causal_kernel(source_w)
    raise ValueError(f"unknown DWConv init arm {arm!r}")


def dwconv_ridge_fit(source_w, train_acc: PerChannelRidgeAccumulator,
                     dev_acc: PerChannelRidgeAccumulator, *,
                     lam_rel_grid: Sequence[float] = DWCONV_LAM_REL_GRID,
                     prior_mode: str = "none") -> dict:
    """Compare orig_trunc vs minphase init on dev, then fit per-channel causal ridge on train."""
    if prior_mode not in ("none", "selected_init"):
        raise ValueError("prior_mode must be 'none' or 'selected_init'")
    if train_acc.n_frames == 0 or dev_acc.n_frames == 0:
        raise ValueError("empty train/dev DWConv accumulator")
    inits = {arm: dwconv_init_kernel(source_w, arm) for arm in DWCONV_INIT_ARMS}
    init_dev_mse = {arm: float(dev_acc.mse(inits[arm])) for arm in DWCONV_INIT_ARMS}
    selected_init = min(DWCONV_INIT_ARMS, key=lambda a: (init_dev_mse[a], DWCONV_INIT_ARMS.index(a)))
    prior = inits[selected_init] if prior_mode == "selected_init" else None
    candidates = []
    best = None
    for lam_rel in lam_rel_grid:
        k = train_acc.solve(lam_rel=float(lam_rel), prior=prior)
        dev_mse = float(dev_acc.mse(k))
        train_mse = float(train_acc.mse(k))
        rec = {"lam_rel": float(lam_rel), "dev_mse": dev_mse, "train_mse": train_mse, "kernel": k}
        candidates.append(rec)
        if best is None or dev_mse < best["dev_mse"]:
            best = rec
    if best is None:
        raise ValueError("empty lam_rel_grid")
    # dev/init comparison also records the ridge kernel's dev error vs each init arm
    return {
        "selected_init_arm": selected_init,
        "init_dev_mse": init_dev_mse,
        "init_ridge_dev_mse_improvement": {
            arm: (init_dev_mse[arm] - best["dev_mse"]) if init_dev_mse[arm] > 0 else None
            for arm in DWCONV_INIT_ARMS
        },
        "prior_mode": prior_mode,
        "selected_lam_rel": float(best["lam_rel"]),
        "dev_mse": float(best["dev_mse"]),
        "train_mse": float(best["train_mse"]),
        "kernel": best["kernel"],
        "candidates": [{k: v for k, v in c.items() if k != "kernel"} for c in candidates],
    }


# ---------------------------------------------------------------------------
# fold rules and weight quantisation helpers
# ---------------------------------------------------------------------------
def fold_linear_map(W, M, b=None, *, mu_x=None, mu_y=None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Fold post-output map M into a bias-optional linear Y = X @ W + b.

    W' = W @ M;  b' = b @ M + (mu_y - mu_x @ M) when means are supplied.
    Returns (W', b') where b' is None iff b is None and no means were given.
    """
    W = np.asarray(W, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    if W.ndim != 2 or M.ndim != 2 or M.shape[0] != M.shape[1] or W.shape[1] != M.shape[0]:
        raise ValueError(f"fold_linear_map shapes W{W.shape} M{M.shape}")
    W_fold = W @ M
    out_dim = W.shape[1]
    if b is None and mu_x is None and mu_y is None:
        return W_fold, None
    bias_terms = np.zeros(out_dim, dtype=np.float64)
    if b is not None:
        bb = np.asarray(b, dtype=np.float64)
        if bb.shape != (out_dim,):
            raise ValueError(f"bias shape {bb.shape} != {(out_dim,)}")
        bias_terms += bb @ M
    if (mu_x is None) != (mu_y is None):
        raise ValueError("mu_x and mu_y must be supplied together")
    if mu_x is not None:
        mx = np.asarray(mu_x, dtype=np.float64)
        my = np.asarray(mu_y, dtype=np.float64)
        # mu_x/mu_y are means of the pre-fold linear OUTPUT z = x @ W + b and target, both out_dim.
        if mx.shape != (out_dim,) or my.shape != (out_dim,):
            raise ValueError(f"mean shapes {mx.shape}/{my.shape} incompatible with output dim {out_dim}")
        bias_terms += my - mx @ M
    return W_fold, bias_terms


def fold_wo(W_o, M, *, mu_x=None, mu_y=None) -> dict:
    """W_o' = W_o @ M (post-matmul fold; 0 extra FLOPs).

    The stock linear_out is bias-free.  If means are supplied, returns the
    explicit additive bias needed after the matmul; otherwise bias is None.
    """
    W_o = np.asarray(W_o, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    if W_o.ndim != 2 or W_o.shape != (N_CHANNELS, N_CHANNELS):
        raise ValueError(f"W_o must be [1024,1024], got {W_o.shape}")
    if M.shape != (N_CHANNELS, N_CHANNELS):
        raise ValueError(f"M must be [1024,1024], got {M.shape}")
    W_fold, bias = fold_linear_map(W_o, M, None, mu_x=mu_x, mu_y=mu_y)
    return {"W_folded": W_fold, "bias": bias, "bias_formula": "mu_y - mu_x @ M" if bias is not None else None}


def fold_ffn2_linear2(W2, b2, M, mu_x, mu_y) -> tuple[np.ndarray, np.ndarray]:
    """Fold M into FFN2.linear2: W' = W2 @ M, b' = b2 @ M + (mu_y - mu_x @ M).

    W2 is [4096,1024], M [1024,1024].  Returns (W_folded, b_folded [1024]).
    Target y is the pre-residual-scale linear2 output; the graph then applies
    the unchanged 0.5 Mul_1 before Add_3.
    """
    W2 = np.asarray(W2, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    if W2.shape != (FFN_DIM, N_CHANNELS):
        raise ValueError(f"W2 must be [4096,1024], got {W2.shape}")
    if M.shape != (N_CHANNELS, N_CHANNELS):
        raise ValueError(f"M must be [1024,1024], got {M.shape}")
    mx = np.asarray(mu_x, dtype=np.float64)
    my = np.asarray(mu_y, dtype=np.float64)
    if mx.shape != (N_CHANNELS,) or my.shape != (N_CHANNELS,):
        raise ValueError(f"mean shapes {mx.shape}/{my.shape} must be (1024,)")
    b = None if b2 is None else np.asarray(b2, dtype=np.float64)
    if b is not None and b.shape != (N_CHANNELS,):
        raise ValueError(f"b2 shape {b.shape} != (1024,)")
    W_fold, b_fold = fold_linear_map(W2, M, b, mu_x=mx, mu_y=my)
    return W_fold, b_fold


def quantize_per_tensor_uint8(W, *, dtype=np.uint8) -> tuple[np.ndarray, np.float32, np.uint8]:
    """Exact affine per-tensor quantisation matching the encoder's uint8 MatMulInteger style."""
    W = np.asarray(W, dtype=np.float64)
    if W.size == 0 or not np.all(np.isfinite(W)):
        raise ValueError("W must be finite non-empty")
    wmin, wmax = float(W.min()), float(W.max())
    if wmax - wmin <= 0.0:
        scale = np.float32(1.0)
        zp = np.uint8(0 if wmin >= 0 else 128)
        q = np.zeros(W.shape, dtype=dtype)
        return q, scale, zp
    if dtype == np.uint8:
        qmin, qmax = 0, 255
    elif dtype == np.int8:
        qmin, qmax = -128, 127
    else:
        raise ValueError("dtype must be uint8 or int8")
    scale64 = (wmax - wmin) / float(qmax - qmin)
    scale = np.float32(scale64)
    scale64 = float(scale)
    zp_val = qmin - wmin / scale64
    zp = int(max(qmin, min(qmax, round(zp_val))))
    q = np.rint(W / scale64 + zp).clip(qmin, qmax).astype(dtype)
    return q, scale, (np.uint8(zp) if dtype == np.uint8 else np.int8(zp))


def dequantize_per_tensor(q, scale, zp) -> np.ndarray:
    q = np.asarray(q)
    return (q.astype(np.float64) - float(np.asarray(zp).reshape(-1)[0])) * float(np.asarray(scale).reshape(-1)[0])


def quantization_relative_error(W, W_hat) -> float:
    W = np.asarray(W, dtype=np.float64)
    W_hat = np.asarray(W_hat, dtype=np.float64)
    denom = float(np.linalg.norm(W))
    if denom <= 0.0:
        return 0.0
    return float(np.linalg.norm(W - W_hat) / denom)


def dwconv_to_w_adj(kernel_causal, weight_scale) -> np.ndarray:
    """Physical causal kernel [C,9] -> dw_exact w_adj [C,1,9] float32 (kernel/scale)."""
    k = np.asarray(kernel_causal, dtype=np.float64)
    if k.ndim != 2 or k.shape[1] != KERNEL_SIZE:
        raise ValueError(f"kernel must be [C,9], got {k.shape}")
    scale = float(np.asarray(weight_scale).reshape(-1)[0])
    if scale == 0.0 or not math.isfinite(scale):
        raise ValueError("bad weight scale")
    out = (k / scale).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite w_adj")
    return out[:, None, :]


# ---------------------------------------------------------------------------
# ONNX graph patching (pure onnx/numpy; no ORT import)
# ---------------------------------------------------------------------------
def _find_node_index(g, name: str) -> int:
    for i, n in enumerate(g.node):
        if n.name == name:
            return i
    raise KeyError(f"node {name!r} not found")


def _find_initializer(g, name: str):
    for t in g.initializer:
        if t.name == name:
            return t
    raise KeyError(f"initializer {name!r} not found")


def replace_initializer(model, name: str, array: np.ndarray) -> None:
    from onnx import numpy_helper
    init = _find_initializer(model.graph, name)
    init.CopyFrom(numpy_helper.from_array(np.asarray(array), name))


def linear_quant_spec(model, layer: int, kind: str) -> dict:
    """Resolve weight/scale/zp initializers for W_o ('wo') or FFN2.linear2 ('ffn2')."""
    sub = {"wo": "self_attn/linear_out", "ffn2": "feed_forward2/linear2"}[kind]
    l = int(layer)
    node_name = f"/layers.{l}/{sub}/MatMul_quant"
    g = model.graph
    inits = {t.name for t in g.initializer}
    node = g.node[_find_node_index(g, node_name)]
    if node.op_type != "MatMulInteger":
        raise ValueError(f"expected MatMulInteger at {node_name}, got {node.op_type}")
    weight_name = node.input[1]
    zp_name = node.input[3]
    scales_node_name = node_name + "_scales_mul"
    s_idx = _find_node_index(g, scales_node_name)
    scale_candidates = [x for x in g.node[s_idx].input if x in inits and x not in (weight_name, zp_name)]
    if len(scale_candidates) != 1:
        raise ValueError(f"ambiguous weight scale for {node_name}: {scale_candidates}")
    prefix = node_name[: -len("MatMul_quant")]
    return {
        "layer": l, "kind": kind, "node_name": node_name,
        "weight_name": weight_name, "zero_point_name": zp_name, "scale_name": scale_candidates[0],
        "float_output_name": prefix + "MatMul_output_0",
    }


def _insert_bias_after_producer(model, target_tensor: str, bias_1_1_d: np.ndarray,
                                node_name: str, bias_init_name: str) -> dict:
    from onnx import helper, numpy_helper
    g = model.graph
    prebias = f"{node_name}_prebias"
    producer_idx = None
    out_idx = None
    for i, n in enumerate(g.node):
        for j, o in enumerate(n.output):
            if o == target_tensor:
                producer_idx, out_idx = i, j
                break
        if producer_idx is not None:
            break
    if producer_idx is None:
        raise KeyError(f"no producer for {target_tensor!r}")
    producer = g.node[producer_idx]
    producer.output[out_idx] = prebias
    bias = np.asarray(bias_1_1_d, dtype=np.float32)
    g.initializer.append(numpy_helper.from_array(bias, bias_init_name))
    add = helper.make_node("Add", [prebias, bias_init_name], [target_tensor], name=node_name)
    g.node.insert(producer_idx + 1, add)
    return {"node_name": node_name, "bias_init_name": bias_init_name, "prebias": prebias}


def _remove_bias_node(model, target_tensor: str, node_name: str, bias_init_name: str) -> None:
    from onnx import numpy_helper  # noqa: F401
    g = model.graph
    idx = _find_node_index(g, node_name)
    add = g.node[idx]
    if list(add.output) != [target_tensor]:
        raise ValueError(f"unexpected bias Add outputs {list(add.output)}")
    prebias = add.input[0]
    found = False
    for n in g.node:
        for j, o in enumerate(n.output):
            if o == prebias:
                n.output[j] = target_tensor
                found = True
                break
        if found:
            break
    if not found:
        raise KeyError(f"producer of {prebias!r} not found")
    del g.node[idx]
    keep = [t for t in g.initializer if t.name != bias_init_name]
    del g.initializer[:]
    g.initializer.extend(keep)


def set_dwconv_kernel_in_model(model, layer: int, kernel_causal, weight_scale) -> dict:
    """Write causal kernel [C,9] into dw_exact gopt/dw/<layer>/w_adj = kernel/scale."""
    l = int(layer)
    w_adj = dwconv_to_w_adj(kernel_causal, weight_scale)
    if w_adj.shape != (N_CHANNELS, 1, KERNEL_SIZE):
        raise ValueError(f"bad w_adj shape {w_adj.shape}")
    replace_initializer(model, f"gopt/dw/{l}/w_adj", w_adj)
    return {"layer": l, "w_adj_name": f"gopt/dw/{l}/w_adj", "shape": list(w_adj.shape)}


def fold_wo_in_model(model, layer: int, M, *, bias=None,
                     quantize: bool = True) -> dict:
    """Fold W_o' = W_o @ M into the matmul weight; optional explicit post-bias Add."""
    spec = linear_quant_spec(model, layer, "wo")
    q = _init_array(model.graph, spec["weight_name"])
    scale = _init_array(model.graph, spec["scale_name"])
    zp = _init_array(model.graph, spec["zero_point_name"])
    W = dequantize_per_tensor(q, scale, zp)
    res = fold_wo(W, M, mu_x=None, mu_y=None)
    W_fold = res["W_folded"]
    q_new, scale_new, zp_new = quantize_per_tensor_uint8(W_fold, dtype=np.uint8)
    W_hat = dequantize_per_tensor(q_new, scale_new, zp_new)
    replace_initializer(model, spec["weight_name"], q_new)
    replace_initializer(model, spec["scale_name"], np.asarray(scale_new, dtype=np.float32))
    replace_initializer(model, spec["zero_point_name"], np.asarray(zp_new, dtype=np.uint8))
    bias_added = False
    bias_node = None
    bias_vals = None
    if bias is not None:
        bv = np.asarray(bias, dtype=np.float64).reshape(-1)
        if bv.shape != (N_CHANNELS,):
            raise ValueError(f"W_o bias must be (1024,), got {bv.shape}")
        if np.any(np.abs(bv) > 0.0):
            bias_vals = bv.astype(np.float32)
            node_name = f"corp/wo_bias/{int(layer)}"
            _insert_bias_after_producer(model, spec["float_output_name"], bias_vals.reshape(1, 1, N_CHANNELS),
                                        node_name, f"corp/wo_bias_init/{int(layer)}")
            bias_added = True
            bias_node = node_name
    return {
        "layer": int(layer), "spec": spec, "weight_shape": list(q.shape),
        "quantization": "uint8_per_tensor_recomputed",
        "scale_new": float(scale_new), "zero_point_new": int(zp_new),
        "quantization_relative_error": quantization_relative_error(W_fold, W_hat),
        "bias_added": bias_added, "bias_node": bias_node,
    }


def _init_array(g, name: str) -> np.ndarray:
    from onnx import numpy_helper
    return np.array(numpy_helper.to_array(_find_initializer(g, name)), copy=True)


def fold_ffn2_in_model(model, layer: int, M, mu_x, mu_y, *,
                       b2=None, quantize: bool = True) -> dict:
    """Fold FFN2.linear2: W2' = W2 @ M, b' = b2 @ M + (mu_y - mu_x @ M)."""
    l = int(layer)
    spec = linear_quant_spec(model, l, "ffn2")
    q = _init_array(model.graph, spec["weight_name"])
    scale = _init_array(model.graph, spec["scale_name"])
    zp = _init_array(model.graph, spec["zero_point_name"])
    W2 = dequantize_per_tensor(q, scale, zp)
    W_fold, b_fold = fold_ffn2_linear2(W2, b2, M, mu_x, mu_y)
    q_new, scale_new, zp_new = quantize_per_tensor_uint8(W_fold, dtype=np.uint8)
    W_hat = dequantize_per_tensor(q_new, scale_new, zp_new)
    replace_initializer(model, spec["weight_name"], q_new)
    replace_initializer(model, spec["scale_name"], np.asarray(scale_new, dtype=np.float32))
    replace_initializer(model, spec["zero_point_name"], np.asarray(zp_new, dtype=np.uint8))
    bias_node = None
    bias_added = False
    if np.any(np.abs(b_fold) > 0.0):
        node_name = f"corp/ffn2_bias/{l}"
        bias_init_name = f"corp/ffn2_bias_init/{l}"
        _insert_bias_after_producer(model, spec["float_output_name"],
                                    b_fold.reshape(1, 1, N_CHANNELS).astype(np.float32),
                                    node_name, bias_init_name)
        bias_node = node_name
        bias_added = True
    return {
        "layer": l, "spec": spec, "weight_shape": list(q.shape),
        "quantization": "uint8_per_tensor_recomputed",
        "scale_new": float(scale_new), "zero_point_new": int(zp_new),
        "quantization_relative_error": quantization_relative_error(W_fold, W_hat),
        "bias_added": bias_added, "bias_node": bias_node,
        "bias_norm": float(np.linalg.norm(b_fold)), "bias_finite": bool(np.all(np.isfinite(b_fold))),
        "residual_scale_unchanged": FFN2_RESIDUAL_SCALE,
        "bias_insertion": "Add after linear2 float output (before 0.5 residual Mul_1) on tensor "
                          + spec["float_output_name"],
    }


def snapshot_ffn2_state(model, layer: int) -> dict:
    g = model.graph
    spec = linear_quant_spec(model, layer, "ffn2")
    snap = {
        "spec": spec,
        "weight": _init_array(g, spec["weight_name"]),
        "scale": _init_array(g, spec["scale_name"]),
        "zero_point": _init_array(g, spec["zero_point_name"]),
        "bias_added": any(n.name == f"corp/ffn2_bias/{int(layer)}" for n in g.node),
    }
    if snap["bias_added"]:
        snap["bias"] = _init_array(g, f"corp/ffn2_bias_init/{int(layer)}")
    return snap


def restore_ffn2_state(model, layer: int, snap: dict) -> None:
    g = model.graph
    spec = snap["spec"]
    replace_initializer(model, spec["weight_name"], snap["weight"])
    replace_initializer(model, spec["scale_name"], snap["scale"])
    replace_initializer(model, spec["zero_point_name"], snap["zero_point"])
    node_name = f"corp/ffn2_bias/{int(layer)}"
    bias_init_name = f"corp/ffn2_bias_init/{int(layer)}"
    has_now = any(n.name == node_name for n in g.node)
    if snap["bias_added"]:
        if not has_now:
            raise ValueError("expected existing FFN2 bias node during restore")
        replace_initializer(model, bias_init_name, snap["bias"])
    elif has_now:
        _remove_bias_node(model, spec["float_output_name"], node_name, bias_init_name)


def build_causal_corp_model(*, encoder_path: str | Path = DEFAULT_SOURCE,
                            init_arm: str = "minphase",
                            kernels: Optional[dict] = None,
                            layer0_kernels: Optional[dict] = None,
                            add_taps: bool = True,
                            add_all_taps: bool = False,
                            tap_layers: Optional[Sequence[int]] = None,
                            tap_keys: Sequence[str] = TAP_KEYS,
                            core_q: int = CORE_Q, check: bool = False):
    """Build the causal-geometry combined model (dw_exact + pre_nomask) with optional folds.

    ``layer0_kernels`` maps layer -> causal [1024,9] kernel applied immediately
    (e.g. saved ridge folds on resume); other layers use ``init_arm``.
    """
    import onnx
    if init_arm not in ("minphase", "orig_trunc"):
        raise ValueError(init_arm)
    model, extras = se._build_patched_model_ex(
        str(encoder_path), lookahead_q=int(core_q), verbose=False, check=False, graph_opts=GRAPH_OPTS)
    specs = exp12.read_dwconv_specs(encoder_path)  # source ConvInteger graph (dw_exact patched model has float Conv)
    arm = "arm_c" if init_arm == "minphase" else "arm_a"
    exp12.apply_arm_to_combined_model(model, specs, arm, core_q=int(core_q))
    if layer0_kernels:
        for l, k in layer0_kernels.items():
            set_dwconv_kernel_in_model(model, int(l), k, specs[int(l)]["scale"])
    if kernels:
        for l, k in kernels.items():
            if k is not None:
                set_dwconv_kernel_in_model(model, int(l), k, specs[int(l)]["scale"])
    if add_taps:
        if add_all_taps:
            add_taps_to_model(model, layers=None, keys=tap_keys)
        else:
            add_taps_to_model(model, layers=tap_layers, keys=tap_keys)
    if check:
        onnx.checker.check_model(model)
    return model, specs


def build_teacher_model(*, encoder_path: str | Path = DEFAULT_SOURCE, add_taps: bool = True,
                        add_all_taps: bool = True, tap_layers: Optional[Sequence[int]] = None,
                        tap_keys: Sequence[str] = TAP_KEYS, core_q: int = CORE_Q,
                        check: bool = False):
    """Build the stock centered-DWConv patched teacher graph with optional taps."""
    import onnx
    model, extras = se._build_patched_model_ex(
        str(encoder_path), lookahead_q=int(core_q), verbose=False, check=False, graph_opts=GRAPH_OPTS)
    if add_taps:
        if add_all_taps:
            add_taps_to_model(model, layers=None, keys=tap_keys)
        else:
            add_taps_to_model(model, layers=tap_layers, keys=tap_keys)
    if check:
        onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------
# ORT session view and tap runners (ORT imported by caller inside HeavyLock)
# ---------------------------------------------------------------------------
class TapSessionView:
    """Hide extra tap outputs from exp12.Exp12StatefulEncoder while fetching them.

    ``get_outputs`` returns the original 74 base outputs; ``run(None, feeds)``
    requests base outputs + selected tap outputs and returns only the base
    outputs while stashing tap arrays in ``last_extra``.
    """

    def __init__(self, session, base_output_names: Sequence[str], tap_names: Sequence[str] = ()):
        self.session = session
        self.base_output_names = tuple(str(x) for x in base_output_names)
        all_out = {o.name: o for o in session.get_outputs()}
        missing = [n for n in self.base_output_names if n not in all_out]
        if missing:
            raise KeyError(f"base outputs missing from session: {missing[:5]}")
        self._base_outputs = [all_out[n] for n in self.base_output_names]
        self.tap_names = tuple(str(x) for x in tap_names)
        missing_taps = [n for n in self.tap_names if n not in all_out]
        if missing_taps:
            raise KeyError(f"tap outputs missing from session: {missing_taps[:5]}")
        self.last_extra: dict = {}
        self.last_requested: Optional[list] = None

    def get_inputs(self):
        return self.session.get_inputs()

    def get_outputs(self):
        return list(self._base_outputs)

    def run(self, output_names, feeds):
        if output_names is None:
            req = list(self.base_output_names) + list(self.tap_names)
            vals = self.session.run(req, feeds)
            nb = len(self.base_output_names)
            self.last_requested = req
            self.last_extra = {n: vals[nb + i] for i, n in enumerate(self.tap_names)}
            return list(vals[:nb])
        self.last_extra = {}
        self.last_requested = list(output_names)
        return self.session.run(list(output_names), feeds)


def base_and_tap_output_names(session) -> tuple[list, list]:
    """Split session outputs into original first-74 base outputs and appended taps."""
    names = [o.name for o in session.get_outputs()]
    if names[:2] != list(BASE_OUTPUT_NAMES_HINT):
        raise ValueError(f"unexpected output prefix {names[:2]}")
    if len(names) < 74:
        raise ValueError(f"expected >=74 outputs, got {len(names)}")
    return names[:74], names[74:]


def _offline_feeds(session, mel_norm: np.ndarray) -> tuple[dict, int]:
    in_names = [i.name for i in session.get_inputs()]
    if len(in_names) not in (77,) or "linear_pos_0" in in_names or "halo_scale" in in_names:
        raise ValueError(f"expected 77-input patched graph without linpos/halo, got {len(in_names)} inputs")
    mel = np.ascontiguousarray(np.asarray(mel_norm, dtype=np.float32))
    if mel.ndim != 2 or mel.shape[0] != se.N_MELS:
        raise ValueError(f"mel_norm must be [128,T], got {mel.shape}")
    t_mel = int(mel.shape[1])
    t_new = (t_mel + SUBSAMPLE - 1) // SUBSAMPLE
    feeds = {
        "audio_signal": np.ascontiguousarray(mel[None]), "length": np.array([t_mel], dtype=np.int64),
        "sub_start": np.array([0], dtype=np.int64),
        "attn_mask": np.zeros((1, 1, t_new, t_new), dtype=np.bool_),
        "cache_len": np.array(0, dtype=np.int64),
    }
    infos = {i.name: i for i in session.get_inputs()}
    for k in range(N_LAYERS):
        w = int(infos[f"conv_state_{k}"].shape[-1])
        feeds[f"conv_state_{k}"] = np.zeros((1, se.ENC_DIM, w), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    return feeds, t_new


def tap_array_to_frames(arr, layout: str, core: Optional[int] = None) -> np.ndarray:
    """Convert [1,C,E] (bct) or [1,E,C] (btc) tap output to [frames,1024] float32."""
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[0] != 1:
        raise ValueError(f"expected [1,*,*] tap output, got {a.shape}")
    n = a.shape[1] if layout == "bct" else a.shape[2]
    take = n if core is None else int(core)
    if layout == "bct":
        if a.shape[1] != N_CHANNELS:
            raise ValueError(f"bct tap channel dim {a.shape[1]} != {N_CHANNELS}")
        out = np.ascontiguousarray(a[0, :, :take].T)
    else:
        if a.shape[2] != N_CHANNELS:
            raise ValueError(f"btc tap channel dim {a.shape[2]} != {N_CHANNELS}")
        out = np.ascontiguousarray(a[0, :take, :])
    return out.astype(np.float32, copy=False)


def run_offline_clip_taps(session, base_output_names: Sequence[str], layer: int,
                          mel_norm: np.ndarray, keys: Sequence[str] = TAP_KEYS,
                          tap_names: Optional[Sequence[str]] = None) -> tuple[np.ndarray, dict]:
    """Single-shot offline teacher run; returns frames [T,1024] and {key: [T,1024]}."""
    feeds, t_new = _offline_feeds(session, mel_norm)
    keys = list(keys)
    if tap_names is None:
        tap_names = [tap_tensor_name(layer, k) for k in keys]
    req = list(base_output_names) + list(tap_names)
    vals = session.run(req, feeds)
    d = dict(zip(req, vals))
    out = d["outputs"]
    if out.shape != (1, se.ENC_DIM, t_new) or int(d["encoded_lengths"][0]) != t_new:
        raise RuntimeError(f"offline output geometry {out.shape}/{d['encoded_lengths']} vs T={t_new}")
    frames = np.ascontiguousarray(out[0].T)
    taps = {}
    for k, tn in zip(keys, tap_names):
        taps[k] = tap_array_to_frames(d[tn], TAP_LAYOUTS[k], core=None)
        if taps[k].shape[0] != t_new:
            raise RuntimeError(f"offline tap {tn} frames {taps[k].shape[0]} != {t_new}")
    return frames, taps


def run_causal_clip_taps(session, base_output_names: Sequence[str], layer: int,
                         mel_norm: np.ndarray, lookahead: int, *,
                         keys: Sequence[str] = TAP_KEYS) -> tuple[np.ndarray, dict]:
    """Chunked causal student pass at lookahead R; returns emitted frames + core-sliced taps."""
    keys = list(keys)
    tap_names = [tap_tensor_name(layer, k) for k in keys]
    view = TapSessionView(session, base_output_names, tap_names)
    enc = exp12.Exp12StatefulEncoder(view, core_q=CORE_Q, lookahead=int(lookahead),
                                     left_cache=LEFT_CACHE, cache_window=CACHE_WINDOW)
    norm = np.ascontiguousarray(np.asarray(mel_norm, dtype=np.float32))
    enc.reset()
    enc.set_chunk_halo_policy(None)
    enc._mel = norm
    enc._mel_start = 0
    enc.n_mel = int(norm.shape[1])
    t_expected = (int(norm.shape[1]) + SUBSAMPLE - 1) // SUBSAMPLE
    frame_chunks = []
    tap_chunks = {k: [] for k in keys}
    while int(enc.cache_len) < t_expected:
        ch = enc._run_chunk(e2e.chunk_call_argument(enc, t_expected))
        core = int(ch.core)
        frame_chunks.append(np.asarray(ch.frames)[:core])
        extra = view.last_extra
        for k in keys:
            arr = extra[tap_tensor_name(layer, k)]
            tap_chunks[k].append(tap_array_to_frames(arr, TAP_LAYOUTS[k], core=core))
    frames = np.concatenate(frame_chunks, axis=0)
    taps = {k: np.ascontiguousarray(np.concatenate(v, axis=0)) for k, v in tap_chunks.items()}
    if frames.shape[0] != t_expected:
        raise RuntimeError(f"causal frames {frames.shape[0]} != T_expected {t_expected}")
    for k, v in taps.items():
        if v.shape[0] != frames.shape[0]:
            raise RuntimeError(f"causal tap {k} frames {v.shape[0]} != {frames.shape[0]}")
    return frames, taps


# ---------------------------------------------------------------------------
# sequential exposure bookkeeping, FFN2 gate, checkpoints
# ---------------------------------------------------------------------------
def decide_ffn2(cos_dist_baseline: float, cos_dist_after_dwconv_wo: float,
                cos_dist_after_ffn2: Optional[float] = None, *,
                min_rel_improvement: float = FFN2_COS_REL_IMPROVEMENT) -> dict:
    """Apply the plan's FFN2 gating rule.

    prerequisite: DWConv+W_o lowers per-layer cosine distance vs offline by
    >= 10% relative to the layer baseline.  FFN2 is accepted only if the
    prerequisite holds, the full step improves cosine distance >= 10%, and
    FFN2 does not worsen the cosine distance relative to DWConv+W_o alone.
    """
    base = float(cos_dist_baseline)
    wo = float(cos_dist_after_dwconv_wo)
    th = float(min_rel_improvement)
    if base > 0.0:
        pre_gain = (base - wo) / base
    else:
        pre_gain = 0.0
    eligible = bool(base > 0.0 and pre_gain >= th - 1e-12 and wo <= base + 1e-12)
    out = {
        "cos_dist_baseline": base, "cos_dist_after_dwconv_wo": wo,
        "pre_gain_relative": float(pre_gain), "min_rel_improvement": th,
        "eligible_to_fit": eligible,
    }
    if cos_dist_after_ffn2 is None:
        out.update({"cos_dist_after_ffn2": None, "full_gain_relative": None,
                    "accepted": False, "reason": "not_evaluated"})
        return out
    ff = float(cos_dist_after_ffn2)
    full_gain = (base - ff) / base if base > 0.0 else 0.0
    accepted = bool(eligible and ff <= wo + 1e-12 and full_gain >= th - 1e-12)
    out.update({
        "cos_dist_after_ffn2": ff, "full_gain_relative": float(full_gain),
        "accepted": accepted,
        "reason": "accepted" if accepted else (
            "prerequisite_not_met" if not eligible else
            "ffn2_worsened" if ff > wo + 1e-12 else "full_gain_below_threshold"),
    })
    return out


class SequentialFoldBook:
    """Strict L0->L23 sequential exposure bookkeeping (layers must be recorded in order)."""

    def __init__(self, n_layers: int = N_LAYERS, layers: Optional[Sequence[dict]] = None):
        self.n_layers = int(n_layers)
        self.layers: list[dict] = []
        if layers:
            for rec in layers:
                self.record(copy.deepcopy(rec))

    @property
    def next_layer(self) -> int:
        return len(self.layers)

    @property
    def completed_layers(self) -> list[int]:
        return [int(r["layer"]) for r in self.layers]

    @property
    def complete(self) -> bool:
        return len(self.layers) == self.n_layers

    def can_record(self, layer: int) -> bool:
        return int(layer) == self.next_layer and 0 <= int(layer) < self.n_layers

    def record(self, record: dict) -> dict:
        rec = copy.deepcopy(record)
        layer = int(rec.get("layer", self.next_layer))
        if layer != self.next_layer:
            raise ValueError(f"sequential exposure order violated: expected layer {self.next_layer}, got {layer}")
        if not 0 <= layer < self.n_layers:
            raise ValueError(f"layer {layer} out of range")
        rec["layer"] = layer
        self.layers.append(rec)
        return rec

    def get(self, layer: int) -> dict:
        l = int(layer)
        if not 0 <= l < len(self.layers):
            raise KeyError(f"layer {layer} not recorded yet")
        return self.layers[l]

    def to_dict(self) -> dict:
        return {"n_layers": self.n_layers, "layers": copy.deepcopy(self.layers)}

    @classmethod
    def from_dict(cls, data: dict) -> "SequentialFoldBook":
        return cls(int(data["n_layers"]), data.get("layers") or [])

    def layer_cos_curve(self) -> list[dict]:
        curve = []
        for rec in self.layers:
            cos = rec.get("cosine") or {}
            base = cos.get("baseline") or {}
            after_wo = cos.get("after_dwconv_wo") or {}
            final = cos.get("final") or {}
            curve.append({
                "layer": int(rec["layer"]),
                "cos_baseline": base.get("cos"), "cos_after_dwconv_wo": after_wo.get("cos"),
                "cos_final": final.get("cos"),
                "cos_dist_baseline": base.get("cos_dist"), "cos_dist_after_dwconv_wo": after_wo.get("cos_dist"),
                "cos_dist_final": final.get("cos_dist"),
                "mse_baseline": base.get("mse"), "mse_after_dwconv_wo": after_wo.get("mse"),
                "mse_final": final.get("mse"),
            })
        return curve


def exposure_matched_mse_summary(layers: Sequence[dict]) -> dict:
    """Aggregate per-layer exposure-matched output MSE baseline -> final."""
    base_vals, final_vals = [], []
    for rec in layers:
        cos = rec.get("cosine") or {}
        b = (cos.get("baseline") or {}).get("mse")
        f = (cos.get("final") or {}).get("mse")
        if b is None or f is None:
            continue
        base_vals.append(float(b))
        final_vals.append(float(f))
    if not base_vals:
        return {"n_layers": 0, "baseline_mean": None, "final_mean": None,
                "relative_improvement": None, "improved_ge_15pct": None}
    bmean = float(np.mean(base_vals))
    fmean = float(np.mean(final_vals))
    rel = (bmean - fmean) / bmean if bmean > 0.0 else None
    return {
        "n_layers": len(base_vals), "baseline_mean": bmean, "final_mean": fmean,
        "relative_improvement": rel,
        "improved_ge_15pct": None if rel is None else bool(rel >= KILL_MSE_MIN_REL_IMPROVEMENT),
    }


class CorpCheckpoint:
    """Sequential fold checkpoint: run signature + append-only layers.jsonl + per-layer npz."""

    def __init__(self, ckpt_dir: Path, signature: dict):
        self.dir = Path(ckpt_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.dir / "run_signature.json"
        self.layers_path = self.dir / "layers.jsonl"
        self.folds_dir = self.dir / "folds"
        self.folds_dir.mkdir(parents=True, exist_ok=True)
        sig = to_jsonable(signature)
        if self.sig_path.exists():
            old = json.loads(self.sig_path.read_text(encoding="utf-8"))
            if old != sig:
                raise RuntimeError(f"checkpoint dir {self.dir} belongs to a different run signature; use fresh --ckpt-dir")
        else:
            if self.layers_path.exists() and self.layers_path.stat().st_size > 0:
                raise RuntimeError(f"{self.layers_path} exists without run_signature.json; use fresh --ckpt-dir")
            self.sig_path.write_text(json.dumps(sig, indent=1, sort_keys=True), encoding="utf-8")
        self.book = SequentialFoldBook()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.layers_path.exists():
            return
        for line in self.layers_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001 tolerate interrupted final append
                continue
            self.book.record(rec)

    def fold_path(self, layer: int) -> Path:
        return self.folds_dir / f"layer_{int(layer):02d}.npz"

    def record_layer(self, record: dict, arrays: dict) -> dict:
        layer = int(record["layer"])
        if layer != self.book.next_layer:
            raise ValueError(f"checkpoint expects layer {self.book.next_layer}, got {layer}")
        rec = to_jsonable({**record, "layer": layer})
        arrs = {str(k): np.asarray(v) for k, v in arrays.items()}
        tmp = self.folds_dir / f"layer_{layer:02d}_tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, self.fold_path(layer))
        with self.layers_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.book.record(rec)
        return rec

    def load_arrays(self, layer: int) -> dict:
        with np.load(self.fold_path(layer), allow_pickle=False) as z:
            return {k: np.array(z[k]) for k in z.files}

    def completed_layers(self) -> list[int]:
        return self.book.completed_layers


class CorpRowsCheckpoint(e1a.Checkpoint):
    """Eval-row checkpoint keyed by row_id (append-only JSONL, signature guarded)."""

    def load_rows(self) -> dict:
        rows = {}
        if not self.rows_path.exists():
            return rows
        for line in self.rows_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            rid = row.get("row_id") or row.get("key")
            if rid is not None:
                rows[str(rid)] = row
        return rows


# ---------------------------------------------------------------------------
# calibration driver helpers (ORT imported only inside run_calibrate)
# ---------------------------------------------------------------------------
def parse_float_grid(text, default: Sequence[float]) -> list[float]:
    if text is None or str(text).strip() == "":
        return [float(x) for x in default]
    vals = [float(x) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("empty grid")
    if any((not math.isfinite(v)) or v < 0 for v in vals):
        raise ValueError("grid values must be finite >= 0")
    return vals


def parse_ints(text, default: Sequence[int]) -> list[int]:
    if text is None or str(text).strip() == "":
        return [int(x) for x in default]
    vals = [int(x) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("empty int list")
    return vals


def _make_session(model_proto, threads: int):
    return se.create_ort_session(model_proto.SerializeToString(), threads=int(threads))


def _layer_source_dwconv(spec: dict) -> np.ndarray:
    return exp12.dequantize(spec["q"], spec["scale"], spec["zero_point"])


def _run_paired_clip(teacher_session, teacher_base: Sequence[str], student_session,
                     student_base: Sequence[str], layer: int, raw_mel: np.ndarray,
                     lookahead: int, keys: Sequence[str] = TAP_KEYS) -> tuple[dict, dict]:
    """Same norm_R mel -> offline teacher taps and causal student taps for one clip."""
    norm = e2e.normalized_running_mel(np.asarray(raw_mel, dtype=np.float32), CORE_Q, int(lookahead))
    _, off = run_offline_clip_taps(teacher_session, teacher_base, layer, norm, keys=keys)
    _, caus = run_causal_clip_taps(student_session, student_base, layer, norm, int(lookahead), keys=keys)
    for k in keys:
        if caus[k].shape[0] != off[k].shape[0]:
            raise RuntimeError(f"layer {layer} tap {k} frame mismatch caus={caus[k].shape} off={off[k].shape}")
    return caus, off


def accumulate_layer_pass(student_session, student_base: Sequence[str],
                          teacher_session, teacher_base: Sequence[str],
                          layer: int, raw_mels: Sequence[np.ndarray], lookahead: int,
                          *, want_dwconv: bool = False, want_wo: bool = False,
                          want_ffn2: bool = False, want_paired: bool = False,
                          keys: Sequence[str] = TAP_KEYS) -> dict:
    """Clip-wise accumulation for one split at one layer (no activations retained)."""
    dw = PerChannelRidgeAccumulator() if want_dwconv else None
    wo = StreamingGramAccumulator() if want_wo else None
    ffn2 = StreamingGramAccumulator() if want_ffn2 else None
    paired = StreamingPairedStats() if want_paired else None
    for raw in raw_mels:
        caus, off = _run_paired_clip(teacher_session, teacher_base, student_session,
                                     student_base, layer, raw, lookahead, keys=keys)
        if dw is not None:
            dw.update(caus["dwconv_in"], off["dwconv_out"])
        if wo is not None:
            wo.update(caus["attn_post_wo"], off["attn_post_wo"])
        if ffn2 is not None:
            ffn2.update(caus["ffn2_post"], off["ffn2_post"])
        if paired is not None:
            paired.update(caus["layer_out"], off["layer_out"])
    return {"dwconv": dw, "wo": wo, "ffn2": ffn2, "paired": paired}


def _selected_wo_matrix(arrays: dict, method: str) -> Optional[np.ndarray]:
    if method == "identity":
        return None
    if method == "ridge":
        return np.asarray(arrays["wo_ridge_M"], dtype=np.float64)
    if method == "procrustes":
        return np.asarray(arrays["wo_procrustes_Q"], dtype=np.float64)
    raise ValueError(f"unknown selected W_o method {method!r}")


def _apply_saved_layer_to_model(model, layer: int, arrays: dict, record: dict, specs: list) -> None:
    """Replay one saved layer's folds (used for checkpoint resume)."""
    l = int(layer)
    kernel = np.asarray(arrays["dwconv_kernel"], dtype=np.float64)
    set_dwconv_kernel_in_model(model, l, kernel, specs[l]["scale"])
    method = (record.get("wo") or {}).get("selected_method", "identity")
    M = _selected_wo_matrix(arrays, method)
    if M is not None:
        fold_wo_in_model(model, l, M)
    if bool(np.asarray(arrays.get("ffn2_applied", False)).reshape(-1)[0]):
        Mf = np.asarray(arrays["ffn2_M"], dtype=np.float64)
        bf = np.asarray(arrays["ffn2_bias"], dtype=np.float64)
        fold_ffn2_in_model(model, l, Mf, np.zeros(N_CHANNELS, dtype=np.float64), bf,
                           b2=None)


def _apply_layer_folds_for_arm(model, layer: int, arrays: dict, record: dict, specs: list, arm: str) -> None:
    """Apply folds according to an ablation arm name."""
    l = int(layer)
    if arm in ("raw_causal", "minphase_dwconv"):
        return
    set_dwconv_kernel_in_model(model, l, np.asarray(arrays["dwconv_kernel"]), specs[l]["scale"])
    if arm == "causal_dwconv_ridge":
        return
    if arm == "plus_wo_ridge":
        fold_wo_in_model(model, l, np.asarray(arrays["wo_ridge_M"]))
        return
    if arm == "plus_wo_procrustes":
        fold_wo_in_model(model, l, np.asarray(arrays["wo_procrustes_Q"]))
        return
    if arm in (FINAL_CANDIDATE_ARM, OPTIONAL_PHASE2_ARM):
        method = (record.get("wo") or {}).get("selected_method", "identity")
        M = _selected_wo_matrix(arrays, method)
        if M is not None:
            fold_wo_in_model(model, l, M)
        if bool(np.asarray(arrays.get("ffn2_applied", False)).reshape(-1)[0]):
            fold_ffn2_in_model(model, l, np.asarray(arrays["ffn2_M"], dtype=np.float64),
                               np.zeros(N_CHANNELS, dtype=np.float64),
                               np.asarray(arrays["ffn2_bias"], dtype=np.float64),
                               b2=None)
        return
    raise KeyError(f"unknown ablation arm {arm!r}")


def _read_calibration_book(calib_dir: Path, lookahead: int) -> SequentialFoldBook:
    run_dir = Path(calib_dir) / f"R{int(lookahead)}"
    path = run_dir / "layers.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"calibration layers not found for R={lookahead}: {path}")
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return SequentialFoldBook(N_LAYERS, recs)


def _load_fold_arrays(calib_dir: Path, lookahead: int, layer: int) -> dict:
    path = Path(calib_dir) / f"R{int(lookahead)}" / "folds" / f"layer_{int(layer):02d}.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def run_calibrate(args) -> int:
    """Later ORT runner: sequential exposure-matched L0->L23 calibration + held-out lam sweep."""
    lookaheads = parse_ints(args.lookahead, (6,))
    if any(r < 0 or r > 24 for r in lookaheads):
        raise ValueError("lookahead must be in 0..24 frames")
    split = make_calibration_split(TMP, n_train=int(args.calib_train_clips),
                                   n_dev=int(args.calib_dev_clips), seed=int(args.calib_seed))
    train_items, dev_items = load_calibration_split(TMP, split, row_loader=e1a._parquet_rows,
                                                    mel_transform=e1a._raw_logmel)
    train_raws = [it["raw_mel"] for it in train_items]
    dev_raws = [it["raw_mel"] for it in dev_items]
    train_keys = [it["key"] for it in train_items]
    dev_keys = [it["key"] for it in dev_items]
    lam_grid = parse_float_grid(args.lam_grid, LAM_REL_GRID)
    print(f"[exp31-cal] R={lookaheads} train={len(train_raws)} dev={len(dev_raws)} "
          f"held_out_excluded={split['held_out_libri_key_count']}", flush=True)
    if args.dry_run:
        print("[exp31-cal] dry-run: split valid, no ORT/lock touched", flush=True)
        return 0
    runtime = {"threads": int(args.threads), "ort_version": None, "cold_start_s": None,
               "contention_flag": False}
    error = None
    try:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            runtime["contention_flag"] = bool(lock.wait_s > 1.0)
            import onnxruntime as ort
            runtime["ort_version"] = str(ort.__version__)
            t0 = time.perf_counter()
            for lookahead in lookaheads:
                ckpt_dir = Path(args.ckpt_dir) / f"R{int(lookahead)}"
                sig = {
                    "schema": 1, "experiment_id": "exp31_causal_corp_calibrate",
                    "lookahead": int(lookahead), "core_q": CORE_Q, "left_cache": LEFT_CACHE,
                    "cache_window": CACHE_WINDOW, "encoder_sha256": sha256_file(args.encoder),
                    "calib_source": CALIBRATION_SOURCE, "calib_seed": int(args.calib_seed),
                    "train_keys_sha256": sha256_bytes("\n".join(train_keys).encode("utf-8")),
                    "dev_keys_sha256": sha256_bytes("\n".join(dev_keys).encode("utf-8")),
                    "train_keys_count": len(train_keys), "dev_keys_count": len(dev_keys),
                    "held_out_libri_key_count": split["held_out_libri_key_count"],
                    "lam_rel_grid": lam_grid, "dwconv_lam_rel_grid": list(DWCONV_LAM_REL_GRID),
                    "ffn2_lam_rel_grid": list(FFN2_LAM_REL_GRID),
                    "dwconv_init_arm": str(args.dwconv_init_arm),
                    "dwconv_prior_mode": str(args.dwconv_prior_mode),
                    "threads": int(args.threads),
                }
                ckpt = CorpCheckpoint(ckpt_dir, sig)
                teacher_model = build_teacher_model(encoder_path=args.encoder, add_taps=True,
                                                    add_all_taps=True)
                teacher_session = _make_session(teacher_model, int(args.threads))
                teacher_base, _ = base_and_tap_output_names(teacher_session)
                del teacher_model
                student_model, specs = build_causal_corp_model(
                    encoder_path=args.encoder, init_arm=str(args.dwconv_init_arm),
                    add_taps=True, add_all_taps=True)
                if ckpt.book.layers:
                    for rec in ckpt.book.layers:
                        _apply_saved_layer_to_model(student_model, int(rec["layer"]),
                                                    ckpt.load_arrays(int(rec["layer"])), rec, specs)
                for l in range(ckpt.book.next_layer, N_LAYERS):
                    session = _make_session(student_model, int(args.threads))
                    base_names, _ = base_and_tap_output_names(session)
                    # Pass A: exposure-matched input from layers 0..l-1 already folded; layer l pre-fold init.
                    train_a = accumulate_layer_pass(session, base_names, teacher_session, teacher_base,
                                                    l, train_raws, int(lookahead),
                                                    want_dwconv=True, want_wo=True, want_paired=True)
                    dev_a = accumulate_layer_pass(session, base_names, teacher_session, teacher_base,
                                                  l, dev_raws, int(lookahead),
                                                  want_dwconv=True, want_wo=True, want_paired=True)
                    del session
                    gc.collect()
                    source_w = _layer_source_dwconv(specs[l])
                    dw = dwconv_ridge_fit(source_w, train_a["dwconv"], dev_a["dwconv"],
                                          lam_rel_grid=DWCONV_LAM_REL_GRID,
                                          prior_mode=str(args.dwconv_prior_mode))
                    wo = sweep_fold_candidates(train_a["wo"], dev_a["wo"], lam_rel_grid=lam_grid,
                                               include_procrustes=True, include_identity=True)
                    baseline_stats = dev_a["paired"].summary()
                    # Apply DWConv ridge + selected W_o fold.
                    set_dwconv_kernel_in_model(student_model, l, dw["kernel"], specs[l]["scale"])
                    if wo["selected_method"] == "identity":
                        wo_apply = {"layer": l, "quantization_relative_error": 0.0,
                                    "bias_added": False, "skipped": "identity"}
                    else:
                        wo_apply = fold_wo_in_model(student_model, l, wo["matrices"]["selected"])
                    session = _make_session(student_model, int(args.threads))
                    base_names, _ = base_and_tap_output_names(session)
                    # Pass B: FFN2 Gram + layer output after DWConv+W_o.
                    train_b = accumulate_layer_pass(session, base_names, teacher_session, teacher_base,
                                                    l, train_raws, int(lookahead),
                                                    want_ffn2=True, want_paired=False)
                    dev_b = accumulate_layer_pass(session, base_names, teacher_session, teacher_base,
                                                  l, dev_raws, int(lookahead),
                                                  want_ffn2=True, want_paired=True)
                    after_wo_stats = dev_b["paired"].summary()
                    gate = decide_ffn2(baseline_stats["cos_dist"], after_wo_stats["cos_dist"])
                    ffn2_rec = {"eligible": False, "applied": False, "acceptance": gate,
                                "existing_b2": None, "note": "linear2 has no graph bias"}
                    ffn2_M = np.eye(N_CHANNELS, dtype=np.float64)
                    ffn2_bias = np.zeros(N_CHANNELS, dtype=np.float64)
                    after_ffn2_stats = None
                    final_stats = after_wo_stats
                    if gate["eligible_to_fit"]:
                        ffn2_sel = sweep_fold_candidates(train_b["ffn2"], dev_b["ffn2"],
                                                         lam_rel_grid=FFN2_LAM_REL_GRID,
                                                         include_procrustes=False, include_identity=True)
                        ffn2_rec.update({
                            "eligible": True,
                            "selected_name": ffn2_sel["selected_name"],
                            "selected_method": ffn2_sel["selected_method"],
                            "selected_lam_rel": ffn2_sel["selected_lam_rel"],
                            "selected_lam": ffn2_sel["selected_lam"],
                            "selected_dev_mse": ffn2_sel["selected_dev_mse"],
                            "identity_dev_mse": ffn2_sel["identity_dev_mse"],
                            "candidates": ffn2_sel["candidates"],
                        })
                        if ffn2_sel["selected_method"] != "identity":
                            M_cand = ffn2_sel["matrices"]["selected"]
                            mu_x = train_b["ffn2"].mu_x
                            mu_y = train_b["ffn2"].mu_y
                            # Bias from train means; weight fold uses original W2 inside model.
                            b_cand = mu_y - mu_x @ M_cand
                            snap = snapshot_ffn2_state(student_model, l)
                            ffn2_apply = fold_ffn2_in_model(student_model, l, M_cand, mu_x, mu_y, b2=None)
                            del session
                            session = _make_session(student_model, int(args.threads))
                            base_names, _ = base_and_tap_output_names(session)
                            dev_c = accumulate_layer_pass(session, base_names, teacher_session, teacher_base,
                                                          l, dev_raws, int(lookahead),
                                                          want_paired=True)
                            cand_stats = dev_c["paired"].summary()
                            dec = decide_ffn2(baseline_stats["cos_dist"], after_wo_stats["cos_dist"],
                                              cand_stats["cos_dist"])
                            gate = dec
                            ffn2_rec["acceptance"] = dec
                            ffn2_rec["quantization_relative_error"] = ffn2_apply["quantization_relative_error"]
                            ffn2_rec["bias_added"] = ffn2_apply["bias_added"]
                            ffn2_rec["bias_node"] = ffn2_apply["bias_node"]
                            ffn2_rec["bias_norm"] = ffn2_apply["bias_norm"]
                            ffn2_rec["bias_insertion"] = ffn2_apply["bias_insertion"]
                            if dec["accepted"]:
                                ffn2_rec["applied"] = True
                                ffn2_M = np.asarray(M_cand, dtype=np.float64)
                                ffn2_bias = np.asarray(b_cand, dtype=np.float64)
                                after_ffn2_stats = cand_stats
                                final_stats = cand_stats
                            else:
                                restore_ffn2_state(student_model, l, snap)
                                after_ffn2_stats = cand_stats
                                final_stats = after_wo_stats
                    del session
                    gc.collect()
                    # Layer arrays (float32 matrices keep the checkpoint small; float64 for the DWConv kernel).
                    mats = wo["matrices"]
                    wo_ridge_M = mats.get("ridge_best", np.eye(N_CHANNELS, dtype=np.float64))
                    wo_proc_Q = mats.get("procrustes")
                    if wo_proc_Q is None:
                        wo_proc_Q = np.eye(N_CHANNELS, dtype=np.float64)
                    ffn2_applied = bool(ffn2_rec["applied"])
                    arrays = {
                        "dwconv_kernel": np.asarray(dw["kernel"], dtype=np.float64),
                        "wo_ridge_M": np.asarray(wo_ridge_M, dtype=np.float32),
                        "wo_procrustes_Q": np.asarray(wo_proc_Q, dtype=np.float32),
                        "ffn2_applied": np.array(ffn2_applied),
                    }
                    if ffn2_applied:
                        arrays["ffn2_M"] = np.asarray(ffn2_M, dtype=np.float32)
                        arrays["ffn2_bias"] = np.asarray(ffn2_bias, dtype=np.float32)
                    record = {
                        "layer": l,
                        "exposure_matched": True,
                        "lookahead": int(lookahead),
                        "dwconv": {
                            "selected_init_arm": dw["selected_init_arm"],
                            "init_dev_mse": dw["init_dev_mse"],
                            "init_ridge_dev_mse_improvement": dw["init_ridge_dev_mse_improvement"],
                            "prior_mode": dw["prior_mode"],
                            "selected_lam_rel": dw["selected_lam_rel"],
                            "dev_mse": dw["dev_mse"], "train_mse": dw["train_mse"],
                            "candidates": dw["candidates"],
                            "kernel_sha256": sha256_array(np.asarray(dw["kernel"], dtype=np.float64)),
                        },
                        "wo": {
                            "selected_name": wo["selected_name"],
                            "selected_method": wo["selected_method"],
                            "selected_lam_rel": wo["selected_lam_rel"],
                            "selected_lam": wo["selected_lam"],
                            "selected_dev_mse": wo["selected_dev_mse"],
                            "identity_dev_mse": wo["identity_dev_mse"],
                            "ridge_best_name": wo["ridge_best_name"],
                            "ridge_best_lam_rel": wo["ridge_best_lam_rel"],
                            "ridge_best_dev_mse": wo["ridge_best_dev_mse"],
                            "procrustes_dev_mse": wo["procrustes_dev_mse"],
                            "candidates": wo["candidates"],
                            "apply": wo_apply,
                        },
                        "ffn2": ffn2_rec,
                        "cosine": {
                            "baseline": baseline_stats,
                            "after_dwconv_wo": after_wo_stats,
                            "after_ffn2": after_ffn2_stats,
                            "final": final_stats,
                        },
                    }
                    ckpt.record_layer(record, arrays)
                    print(f"[exp31-cal] R={lookahead} layer {l + 1}/{N_LAYERS} "
                          f"init={dw['selected_init_arm']} wo={wo['selected_method']} "
                          f"cos {baseline_stats['cos']:.4f}->{final_stats['cos']:.4f} "
                          f"ffn2={ffn2_rec['applied']}", flush=True)
                runtime["cold_start_s"] = round(time.perf_counter() - t0, 3)
                # Re-export one folded causal model per calibrated R under the temp models dir.
                models_dir = Path(getattr(args, "models_dir", DEFAULT_MODELS_DIR))
                models_dir.mkdir(parents=True, exist_ok=True)
                model_path = models_dir / f"parakeet06b-v2-causal-corp.R{int(lookahead)}.int8.onnx"
                model_path.write_bytes(student_model.SerializeToString())
                folded_model_meta = {
                    "path": str(model_path), "size_bytes": model_path.stat().st_size,
                    "sha256": sha256_file(model_path), "complete_folds": bool(ckpt.book.complete),
                    "graph_outputs": len(student_model.graph.output),
                }
                layers = ckpt.book.layers
                summary = {
                    "schema_version": 1, "experiment_id": "exp31_causal_corp_calibration",
                    "lookahead": int(lookahead), "measurement_label": "MEASURED",
                    "complete": bool(ckpt.book.complete), "n_layers": len(layers),
                    "calibration_split": {k: split[k] for k in (
                        "train", "dev", "seed", "source", "held_out_libri_key_count",
                        "calibration_disjoint_from_eval", "libri90_used_for_lambda_selection")},
                    "train_keys": train_keys, "dev_keys": dev_keys,
                    "layers": layers,
                    "layer_cos_curve": ckpt.book.layer_cos_curve(),
                    "exposure_matched_mse": exposure_matched_mse_summary(layers),
                    "folded_model_path": str(model_path),
                    "folded_model": folded_model_meta,
                    "runtime": runtime, "ckpt_dir": str(ckpt_dir),
                }
                out_path = Path(args.calib_out_dir) / f"exp31_calibration_R{int(lookahead)}.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(to_jsonable(summary), indent=1, allow_nan=False) + "\n",
                                    encoding="utf-8")
                print(f"[exp31-cal] wrote {out_path} complete={summary['complete']}", flush=True)
                del teacher_session
                gc.collect()
    except Exception as exc:  # materialize diagnostics for resume
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    if error:
        print(f"[exp31-cal] ERROR {error}", flush=True)
        return 1
    return 0


# ---------------------------------------------------------------------------
# result schema and PASS / KILL aggregation
# ---------------------------------------------------------------------------
def _row_R(row: dict):
    v = row.get("R", row.get("A"))
    return None if v is None else int(v)


def _rows_for(rows: Sequence[dict], arm: str, R: int, attention: str,
              dataset: Optional[str] = None) -> list[dict]:
    out = []
    for r in rows:
        if r.get("arm") != arm or r.get("attention") != attention:
            continue
        if _row_R(r) != int(R):
            continue
        if dataset is not None and r.get("dataset") != dataset:
            continue
        out.append(r)
    return out


def _pooled_wer(rows: Sequence[dict]) -> Optional[float]:
    edits = sum(int((r.get("wer") or {}).get("edits", 0)) for r in rows)
    words = sum(int((r.get("wer") or {}).get("words", 0)) for r in rows)
    penalty = sum(int((r.get("wer") or {}).get("penalty", 0)) for r in rows)
    return round(100.0 * (edits + penalty) / words, 5) if words else None


def _rows_rtf(rows: Sequence[dict]) -> tuple[Optional[float], float, float]:
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    if audio_s <= 0.0:
        return None, audio_s, wall_s
    return round(wall_s / audio_s, 6), audio_s, wall_s


def _lookup_lag_evidence(lag_evidence: Optional[dict], R: int) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not lag_evidence:
        return None, None, None
    base = lag_evidence.get("baseline_lag_s")
    cand = None
    for key in (str(int(R)), int(R), f"R{int(R)}", f"A{int(R)}"):
        if isinstance(lag_evidence.get("candidate_lag_s"), dict) and key in lag_evidence["candidate_lag_s"]:
            cand = lag_evidence["candidate_lag_s"][key]
            break
        if isinstance(lag_evidence.get("by_lookahead"), dict) and key in lag_evidence["by_lookahead"]:
            ent = lag_evidence["by_lookahead"][key]
            if isinstance(ent, dict):
                cand = ent.get("candidate_lag_s", cand)
                if base is None:
                    base = ent.get("baseline_lag_s", base)
            else:
                cand = ent
            break
    if base is None or cand is None:
        return None, None, None
    return float(base), float(cand), round(float(base) - float(cand), 6)


def build_ablation_table(rows: Sequence[dict], *, arms: Sequence[str] = REQUIRED_ABLATION_ARMS,
                         ablation_lookaheads: Sequence[int] = ABLATION_LOOKAHEADS,
                         final_lookaheads: Sequence[int] = LOOKAHEADS,
                         datasets: Sequence[str] = EVAL_DATASETS,
                         expected_dataset_counts: Optional[dict] = None) -> list[dict]:
    expected_dataset_counts = dict(expected_dataset_counts or {})
    table = []
    for arm in arms:
        rs = list(ablation_lookaheads)
        if arm == FINAL_CANDIDATE_ARM:
            rs = sorted(set(rs) | set(final_lookaheads))
        attns = ["causal"] + (["offline"] if arm in REQUIRED_OFFLINE_ARMS else [])
        for R in rs:
            for attention in attns:
                cond_rows = _rows_for(rows, arm, int(R), attention)
                ds_stats = {}
                for ds in datasets:
                    drows = [r for r in cond_rows if r.get("dataset") == ds]
                    ds_stats[ds] = {
                        "n_rows": len(drows),
                        "wer_percent": _pooled_wer(drows),
                        "canary_collapse_count": sum(bool(r.get("collapsed")) for r in drows) if ds == "canaries" else None,
                    }
                rtf, audio_s, wall_s = _rows_rtf(cond_rows)
                can_rows = [r for r in cond_rows if r.get("dataset") == "canaries"]
                raw_can = _rows_for(rows, "raw_causal", int(R), attention, "canaries")
                new_collapses = None
                if can_rows and raw_can:
                    ref = {str(r.get("key")) for r in raw_can if r.get("collapsed")}
                    new_collapses = sorted(str(r.get("key")) for r in can_rows
                                           if r.get("collapsed") and str(r.get("key")) not in ref)
                expected_rows = sum(int(v) for v in expected_dataset_counts.values())
                if not cond_rows:
                    status = "NOT_RUN"
                elif expected_rows and len(cond_rows) == expected_rows:
                    status = "MEASURED"
                else:
                    status = "PARTIAL"
                table.append({
                    "arm": arm, "R": int(R), "A": int(R), "attention": attention,
                    "status": status, "n_rows": len(cond_rows),
                    "datasets": ds_stats,
                    "libri90_wer_percent": ds_stats.get("libri90", {}).get("wer_percent"),
                    "long27_wer_percent": ds_stats.get("long27", {}).get("wer_percent"),
                    "tv_wer_percent": ds_stats.get("tv", {}).get("wer_percent"),
                    "canaries_wer_percent": ds_stats.get("canaries", {}).get("wer_percent"),
                    "canary_collapse_count": sum(bool(r.get("collapsed")) for r in can_rows),
                    "new_canary_collapses": new_collapses,
                    "e2e_rtf": rtf, "audio_s": round(audio_s, 3), "wall_s": round(wall_s, 3),
                })
    return table


def aggregate_causal_corp(rows: Sequence[dict], *, calibration_summary: Optional[dict] = None,
                          calibration_by_R: Optional[dict] = None,
                          ablation_arms: Sequence[str] = REQUIRED_ABLATION_ARMS,
                          ablation_lookaheads: Sequence[int] = ABLATION_LOOKAHEADS,
                          final_lookaheads: Sequence[int] = LOOKAHEADS,
                          attention_modes: Sequence[str] = ATTENTION_MODES,
                          expected_dataset_counts: Optional[dict] = None,
                          runtime: Optional[dict] = None, error: Optional[str] = None,
                          lag_evidence: Optional[dict] = None,
                          calibration_split: Optional[dict] = None) -> dict:
    rows = list(rows)
    expected = {str(k): int(v) for k, v in dict(expected_dataset_counts or {}).items()}
    datasets = list(EVAL_DATASETS)
    expected_total = sum(expected.values())
    ablation_lookaheads = [int(x) for x in ablation_lookaheads]
    final_lookaheads = [int(x) for x in final_lookaheads]

    # ---- calibration summaries by R ----
    calib_by_R: dict = {}
    if calibration_summary:
        r = int(calibration_summary.get("lookahead", 6))
        calib_by_R[r] = calibration_summary
    if calibration_by_R:
        for k, v in calibration_by_R.items():
            if v is not None:
                calib_by_R[int(k)] = v
    calib_mses = {}
    for r, c in calib_by_R.items():
        mse = c.get("exposure_matched_mse") or exposure_matched_mse_summary(c.get("layers") or [])
        calib_mses[str(r)] = mse
    calib_complete_any = any(bool(c.get("complete")) for c in calib_by_R.values())

    table = build_ablation_table(rows, arms=ablation_arms, ablation_lookaheads=ablation_lookaheads,
                                 final_lookaheads=final_lookaheads, datasets=datasets,
                                 expected_dataset_counts=expected)

    def condition_complete(arm, R, attention):
        if expected_total <= 0:
            return False
        return all(expected.get(ds, 0) > 0 and
                   len(_rows_for(rows, arm, int(R), attention, ds)) == expected.get(ds, 0)
                   for ds in datasets)

    required = []
    for arm in REQUIRED_ABLATION_ARMS:
        if arm not in ablation_arms:
            continue
        for R in ablation_lookaheads:
            required.append((arm, int(R), "causal"))
    for arm in REQUIRED_OFFLINE_ARMS:
        if arm not in ablation_arms:
            continue
        for R in ablation_lookaheads:
            required.append((arm, int(R), "offline"))
    missing_arms = [a for a in REQUIRED_ABLATION_ARMS if a not in ablation_arms]
    missing_conditions = [f"{a}:R{r}:{att}" for (a, r, att) in required if not condition_complete(a, r, att)]
    missing_conditions = [f"{a}:arm_missing" for a in missing_arms] + missing_conditions
    full_protocol = bool(required and not missing_conditions)

    # ---- PASS comparisons (held-out Libri90 / canaries, R <= 7) ----
    comparisons = []
    eval_Rs = sorted(set(ablation_lookaheads) | set(final_lookaheads))
    for R in eval_Rs:
        if int(R) > PASS_MAX_R_FRAMES:
            continue
        cand_rows = _rows_for(rows, FINAL_CANDIDATE_ARM, int(R), "causal")
        libri = [r for r in cand_rows if r.get("dataset") == "libri90"]
        can = [r for r in cand_rows if r.get("dataset") == "canaries"]
        raw_libri = _rows_for(rows, "raw_causal", int(R), "causal", "libri90")
        raw_can = _rows_for(rows, "raw_causal", int(R), "causal", "canaries")
        offline_libri = _rows_for(rows, FINAL_CANDIDATE_ARM, int(R), "offline", "libri90")
        wer = _pooled_wer(libri) if libri else None
        rtf, audio_s, wall_s = _rows_rtf(cand_rows)
        offline_wer = _pooled_wer(offline_libri) if offline_libri else None
        new_collapses = None
        if can and raw_can:
            ref = {str(r.get("key")) for r in raw_can if r.get("collapsed")}
            new_collapses = sorted(str(r.get("key")) for r in can
                                   if r.get("collapsed") and str(r.get("key")) not in ref)
        base_lag, cand_lag, lag_red = _lookup_lag_evidence(lag_evidence, int(R))
        complete = bool(
            expected_total > 0 and len(libri) == expected.get("libri90", 0)
            and len(can) == expected.get("canaries", 0)
            and len(raw_libri) == expected.get("libri90", 0)
            and len(raw_can) == expected.get("canaries", 0)
            and len(offline_libri) == expected.get("libri90", 0))
        insufficient = []
        if wer is None:
            insufficient.append("libri90_wer")
        if new_collapses is None:
            insufficient.append("canary_collapses")
        if rtf is None:
            insufficient.append("e2e_rtf")
        if lag_red is None:
            insufficient.append("lag_evidence")
        if offline_wer is None:
            insufficient.append("offline_libri90_wer")
        accuracy_ok = bool(wer is not None and wer <= PASS_LIBRI90_WER_MAX)
        stretch_ok = bool(wer is not None and wer <= PASS_LIBRI90_WER_STRETCH)
        canary_ok = bool(new_collapses is not None and len(new_collapses) == 0)
        rtf_ok = bool(rtf is not None and rtf <= PASS_MAX_E2E_RTF)
        lag_ok = bool(lag_red is not None and lag_red >= PASS_MIN_LAG_REDUCTION_S)
        offline_ok = bool(offline_wer is not None)
        pass_point = bool(complete and accuracy_ok and canary_ok and rtf_ok and lag_ok and offline_ok)
        comparisons.append({
            "candidate": FINAL_CANDIDATE_ARM, "R": int(R), "A": int(R),
            "libri90_wer_percent": wer, "raw_causal_libri90_wer_percent": _pooled_wer(raw_libri) if raw_libri else None,
            "offline_libri90_wer_percent": offline_wer,
            "new_canary_collapses": new_collapses,
            "e2e_rtf": rtf, "audio_s": round(audio_s, 3),
            "baseline_lag_s": base_lag, "candidate_lag_s": cand_lag, "lag_reduction_s": lag_red,
            "accuracy_ok": accuracy_ok, "stretch_ok": stretch_ok, "canary_ok": canary_ok,
            "rtf_ok": rtf_ok, "lag_ok": lag_ok, "offline_check_present": offline_ok,
            "complete_for_gate": complete, "missing_evidence": insufficient,
            "pass_this_point": pass_point,
        })

    # ---- KILL gate ----
    kill_events = []
    for r_str, mse in calib_mses.items():
        if mse.get("relative_improvement") is not None and mse["relative_improvement"] < KILL_MSE_MIN_REL_IMPROVEMENT:
            kill_events.append({
                "type": "exposure_matched_mse_improvement_lt_15pct", "lookahead": int(r_str),
                "relative_improvement": mse["relative_improvement"],
                "baseline_mean": mse.get("baseline_mean"), "final_mean": mse.get("final_mean"),
            })
    for arm in (FINAL_CANDIDATE_ARM, OPTIONAL_PHASE2_ARM):
        r6 = _rows_for(rows, arm, 6, "causal", "libri90")
        if r6 and expected_total > 0 and len(r6) == expected.get("libri90", 0):
            w = _pooled_wer(r6)
            if w is not None and w > KILL_LIBRI90_R6_WER_MAX:
                kill_events.append({"type": "libri90_R6_wer_gt_6_5pct", "arm": arm,
                                    "R": 6, "libri90_wer_percent": w})
    kill = bool(kill_events)

    passed = bool(full_protocol and any(c["pass_this_point"] for c in comparisons) and not kill)
    if error:
        verdict = "KILL" if kill else "ERROR"
    elif kill:
        verdict = "KILL"
    elif not rows and not calib_complete_any:
        verdict = "NOT_MEASURED"
    elif passed:
        verdict = "PASS"
    elif not full_protocol:
        verdict = "INCOMPLETE"
    else:
        verdict = "FAIL"
    any_measured = bool(rows) or calib_complete_any

    primary = None
    if calib_by_R:
        pr = max(calib_by_R.keys())
        primary = {k: v for k, v in calib_by_R[pr].items() if k not in ("layers",)}
        primary["layers"] = calib_by_R[pr].get("layers")
    return {
        "schema_version": 1, "experiment_id": "exp31_causal_corp", "track": "M3",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "measurement_label": "MEASURED" if any_measured else "NOT_MEASURED",
        "constraints": {
            "single_model_only": True, "zero_backprop": True, "zero_gradients": True,
            "zero_extra_flops": True, "zero_extra_params": True,
            "calibration_unlabeled": True, "held_out_eval_sets": list(EVAL_DATASETS),
        },
        "dataset_discipline": {
            "held_out_eval_sets": list(EVAL_DATASETS),
            "calibration_source": CALIBRATION_SOURCE,
            "calibration_keys": {
                "train": (calibration_split or {}).get("train"),
                "dev": (calibration_split or {}).get("dev"),
            } if calibration_split else None,
            "calibration_split_summary": (
                {k: calibration_split.get(k) for k in (
                    "seed", "source", "held_out_libri_key_count",
                    "calibration_disjoint_from_eval", "libri90_used_for_lambda_selection")}
                if calibration_split else None),
            "libri90_used_for_lambda_selection": False,
            "lambda_and_ffn2_gate_use_dev_clips_only": True,
        },
        "config": {
            "lookahead_frames": list(LOOKAHEADS), "ablation_lookaheads": ablation_lookaheads,
            "final_lookaheads": final_lookaheads, "core_q": CORE_Q,
            "left_cache": LEFT_CACHE, "cache_window": CACHE_WINDOW,
            "lam_rel_grid": list(LAM_REL_GRID), "dwconv_lam_rel_grid": list(DWCONV_LAM_REL_GRID),
            "ffn2_lam_rel_grid": list(FFN2_LAM_REL_GRID),
            "dwconv_init_arms": list(DWCONV_INIT_ARMS),
            "ffn2_min_cosine_relative_improvement": FFN2_COS_REL_IMPROVEMENT,
            "ffn2_bias_formula": "b' = b @ M + (mu_y - mu_x @ M)",
            "wo_fold": "W_o' = W_o @ M (post-matmul)",
            "ffn2_residual_scale_unchanged": FFN2_RESIDUAL_SCALE,
            "graph_opts": list(GRAPH_OPTS),
            "taps": {k: TAP_LAYOUTS[k] for k in TAP_KEYS},
            "layer_zero_input": LAYER_ZERO_INPUT,
            "interval_scorer": "whisper_proxy",
        },
        "calibration": {
            "complete_any": calib_complete_any,
            "by_lookahead": {str(r): {k: v for k, v in c.items() if k != "layers"} for r, c in sorted(calib_by_R.items())},
            "layers": primary["layers"] if primary else None,
            "exposure_matched_mse_by_lookahead": calib_mses,
            "layer_cos_curve": (primary or {}).get("layer_cos_curve"),
            "folded_model_path": (primary or {}).get("folded_model_path"),
        },
        "ablation_table": table,
        "pass_gate": {
            "max_lookahead_frames": PASS_MAX_R_FRAMES,
            "min_lag_reduction_s": PASS_MIN_LAG_REDUCTION_S,
            "libri90_wer_max_percent": PASS_LIBRI90_WER_MAX,
            "libri90_wer_stretch_percent": PASS_LIBRI90_WER_STRETCH,
            "max_new_canary_collapses": PASS_MAX_NEW_CANARY_COLLAPSES,
            "max_e2e_rtf": PASS_MAX_E2E_RTF,
            "offline_full_context_wer_check_required": True,
            "comparisons": comparisons,
            "qualifying_points": [c for c in comparisons if c["pass_this_point"]],
        },
        "kill_gate": {
            "exposure_matched_mse_improvement_lt": KILL_MSE_MIN_REL_IMPROVEMENT,
            "libri90_R6_wer_gt_percent": KILL_LIBRI90_R6_WER_MAX,
            "events": kill_events, "triggered": kill,
        },
        "protocol": {
            "required_conditions": [f"{a}:R{r}:{att}" for a, r, att in required],
            "missing_conditions": missing_conditions,
            "expected_dataset_counts": expected,
        },
        "full_protocol_complete": full_protocol,
        "gate_verdict": verdict,
        "error": error,
        "runtime": runtime or {},
        "notes": (
            "WER values are percent (Whisper proxy). Calibration uses only non-held-out LibriSpeech "
            "test-clean/test-other parquet indices; lambda sweep and FFN2 10% cosine gate use dev "
            "calibration clips only. Orphan tab: ablation_table always lists mandatory arms; missing "
            "rows stay null with status NOT_RUN. Lag evidence must be supplied explicitly from a "
            "paced run; it is never fabricated."
        ),
    }


# ---------------------------------------------------------------------------
# later ORT evaluation driver
# ---------------------------------------------------------------------------
def eval_row_id(dataset: str, key: str, arm: str, R: int, attention: str) -> str:
    return f"{dataset}:{key}:{arm}:R{int(R)}:{attention}"


def _load_eval_work(args) -> tuple[list[str], list[tuple[str, dict]]]:
    datasets = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    if not datasets:
        raise ValueError("no datasets selected")
    for ds in datasets:
        assert_eval_dataset_allowed(ds)
    keys = [x.strip() for x in str(args.keys).split(",") if x.strip()] or None
    work = []
    for ds in datasets:
        for item in e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(args.limit or None)):
            if item.get("is_normalized"):
                raise ValueError(f"eval requires raw log-mel, got normalized for {ds}:{item.get('key')}")
            work.append((ds, item))
    if not work:
        raise ValueError("no utterances selected")
    return datasets, work


def _build_ablation_model(arm: str, lookahead: int, *, calib_dir: Path,
                          encoder_path: Path, phase2_encoder: Optional[str] = None,
                          add_taps: bool = False):
    """Rebuild the ONNX model for one ablation arm at one lookahead from saved folds."""
    if arm == "raw_causal":
        return build_causal_corp_model(encoder_path=encoder_path, init_arm="orig_trunc", add_taps=add_taps)
    if arm == "minphase_dwconv":
        return build_causal_corp_model(encoder_path=encoder_path, init_arm="minphase", add_taps=add_taps)
    if arm not in ABLATION_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    enc = Path(phase2_encoder) if (arm == OPTIONAL_PHASE2_ARM and phase2_encoder) else Path(encoder_path)
    if arm == OPTIONAL_PHASE2_ARM and not phase2_encoder:
        raise FileNotFoundError("phase2_g1_g3_plus_causal_corp requires --phase2-encoder")
    book = _read_calibration_book(calib_dir, int(lookahead))
    model, specs = build_causal_corp_model(encoder_path=enc, init_arm="minphase", add_taps=False)
    for rec in book.layers:
        l = int(rec["layer"])
        arrays = _load_fold_arrays(calib_dir, int(lookahead), l)
        _apply_layer_folds_for_arm(model, l, arrays, rec, specs, arm)
    if add_taps:
        add_taps_to_model(model)
    return model, specs


def offline_single_shot_frames(session, base_output_names: Sequence[str], mel_norm: np.ndarray) -> np.ndarray:
    feeds, t_new = _offline_feeds(session, mel_norm)
    vals = session.run(list(base_output_names), feeds)
    d = dict(zip(base_output_names, vals))
    out = d["outputs"]
    if out.shape != (1, se.ENC_DIM, t_new) or int(d["encoded_lengths"][0]) != t_new:
        raise RuntimeError(f"offline output geometry {out.shape}/{d['encoded_lengths']} vs T={t_new}")
    return np.ascontiguousarray(out[0].T)


def run_causal_eval_row(session, base_names: Sequence[str], decoder, raw_mel: np.ndarray, *,
                        arm: str, R: int, dataset: str, item: dict, wn=None) -> dict:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    dur = float(item.get("dur_s") or raw.shape[1] / 100.0)
    view = TapSessionView(session, base_names, ())
    runner = exp12.Exp12StatefulEncoder(view, core_q=CORE_Q, lookahead=int(R),
                                        left_cache=LEFT_CACHE, cache_window=CACHE_WINDOW)
    spec = e2e.ArmSpec(f"{arm}_R{int(R)}", "tiny", CORE_Q, int(R), "none")
    row = e2e.run_direct(runner, decoder, raw, spec, key=str(item["key"]),
                         ref=str(item.get("ref") or ""), dur_s=dur, wn=wn)
    rid = eval_row_id(dataset, str(item["key"]), arm, int(R), "causal")
    row.update({"row_id": rid, "dataset": dataset, "arm": arm, "R": int(R), "A": int(R),
                "attention": "causal", "Q": CORE_Q, "dur_s": dur,
                "normalizer": f"running_aligned_Q{CORE_Q}_A{int(R)}"})
    return row


def run_offline_eval_row(session, base_names: Sequence[str], decoder, raw_mel: np.ndarray, *,
                         arm: str, R: int, dataset: str, item: dict, wn=None) -> dict:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    dur = float(item.get("dur_s") or raw.shape[1] / 100.0)
    ref = str(item.get("ref") or "")
    key = str(item["key"])
    norm = e2e.normalized_running_mel(raw, CORE_Q, int(R))
    t0 = time.perf_counter()
    frames = offline_single_shot_frames(session, base_names, norm)
    t1 = time.perf_counter()
    text, n_joins, trace = se.batch_tdt(decoder, frames, return_trace=True)
    t2 = time.perf_counter()
    empty = not bool((text or "").strip())
    loop = e2e._loop_4gram(text)
    reasons = (["empty"] if empty else []) + (["loop_4gram"] if loop else [])
    wer = e1a.wer_counts(ref, text, wn)
    rid = eval_row_id(dataset, key, arm, int(R), "offline")
    return {
        "row_id": rid, "dataset": dataset, "key": key, "arm": arm, "R": int(R), "A": int(R),
        "attention": "offline", "ref": ref, "dur_s": dur, "evaluation_text": text,
        "committed_text": text, "committed_ids": [int(x["token"]) for x in trace],
        "wer": wer, "committed_wer": wer, "collapsed": bool(reasons),
        "collapse_reasons": reasons, "empty": empty, "loop_4gram": loop,
        "collapse_flagged": False, "enc_s": t1 - t0, "dec_s": t2 - t1, "wall_s": t2 - t0,
        "n_joins": int(n_joins), "chunks": [], "chunk_ms_list": [],
        "normalizer": f"running_aligned_Q{CORE_Q}_A{int(R)}", "rescue": "off", "final_pass": "off",
        "Q": CORE_Q,
    }


def _load_calibration_summaries(calib_out_dir: Path, lookaheads: Sequence[int]) -> dict:
    out = {}
    for R in lookaheads:
        p = Path(calib_out_dir) / f"exp31_calibration_R{int(R)}.json"
        if p.exists():
            out[int(R)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def run_eval(args) -> int:
    arms = [x.strip() for x in str(args.arms).split(",") if x.strip()]
    if not arms or any(a not in ABLATION_ARMS for a in arms):
        raise ValueError("invalid --arms")
    ablation_Rs = parse_ints(args.lookahead, ABLATION_LOOKAHEADS)
    final_Rs = parse_ints(args.final_lookahead, LOOKAHEADS)
    attn_modes = [x.strip() for x in str(args.attention).split(",") if x.strip()]
    if any(a not in ATTENTION_MODES for a in attn_modes):
        raise ValueError("invalid --attention")
    if OPTIONAL_PHASE2_ARM in arms and not str(args.phase2_encoder).strip():
        raise ValueError("--phase2-encoder is required when including phase2_g1_g3_plus_causal_corp")
    datasets, work = _load_eval_work(args)
    conditions: list[tuple[str, int, str]] = []
    for arm in arms:
        rs = list(ablation_Rs)
        if arm == FINAL_CANDIDATE_ARM:
            rs = sorted(set(rs) | set(final_Rs))
        for R in rs:
            attns = list(attn_modes)
            if arm == FINAL_CANDIDATE_ARM and R in ablation_Rs and "offline" not in attns:
                attns.append("offline")
            for att in attns:
                conditions.append((arm, int(R), att))
    # dedup preserving order
    seen = set()
    conditions = [c for c in conditions if not (c in seen or seen.add(c))]
    print(f"[exp31-eval] clips={len(work)} datasets={datasets} conditions={len(conditions)}", flush=True)
    if args.dry_run:
        return 0
    counts = {ds: sum(1 for d, _ in work if d == ds) for ds in datasets}
    expected_ids = {eval_row_id(ds, str(it["key"]), arm, R, att)
                    for arm, R, att in conditions for ds, it in work}
    signature = {
        "schema": 1, "experiment_id": "exp31_causal_corp_eval", "datasets": datasets,
        "keys": [f"{ds}:{it['key']}" for ds, it in work], "conditions": conditions,
        "threads": int(args.threads), "Q": CORE_Q, "L": LEFT_CACHE, "W": CACHE_WINDOW,
        "encoder_sha256": sha256_file(args.encoder),
        "phase2_encoder": str(args.phase2_encoder or ""),
        "calib_dir": str(args.calib_dir),
        "calibration_signatures": {
            str(R): sha256_file(Path(args.calib_dir) / f"R{int(R)}" / "run_signature.json")
            if (Path(args.calib_dir) / f"R{int(R)}" / "run_signature.json").exists() else None
            for arm, R, _att in conditions if arm not in ("raw_causal", "minphase_dwconv")
        },
    }
    ckpt = CorpRowsCheckpoint(Path(args.ckpt_dir), signature)
    done = ckpt.load_rows()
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
                t0 = time.perf_counter()
                decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
                wn = e1a.get_whisper_normalizer()
                sessions: dict = {}
                for arm, R, attention in conditions:
                    pending = [rid for rid in expected_ids if rid.endswith(f":{arm}:R{R}:{attention}") and rid not in done]
                    if not pending:
                        continue
                    key_model = (arm, R) if arm not in ("raw_causal", "minphase_dwconv") else (arm, 0)
                    if key_model not in sessions:
                        built = _build_ablation_model(
                            arm, R, calib_dir=Path(args.calib_dir), encoder_path=Path(args.encoder),
                            phase2_encoder=(str(args.phase2_encoder) if args.phase2_encoder else None),
                            add_taps=False)
                        model = built[0] if isinstance(built, tuple) else built
                        sess = _make_session(model, int(args.threads))
                        base_names, _ = base_and_tap_output_names(sess)
                        sessions[key_model] = (sess, base_names)
                        del model
                        gc.collect()
                    sess, base_names = sessions[key_model]
                    for ds, item in work:
                        rid = eval_row_id(ds, str(item["key"]), arm, R, attention)
                        if rid not in expected_ids or rid in done:
                            continue
                        raw = np.ascontiguousarray(item["raw_mel"], dtype=np.float32)
                        if attention == "causal":
                            row = run_causal_eval_row(sess, base_names, decoder, raw, arm=arm, R=R,
                                                      dataset=ds, item=item, wn=wn)
                        else:
                            row = run_offline_eval_row(sess, base_names, decoder, raw, arm=arm, R=R,
                                                       dataset=ds, item=item, wn=wn)
                        row["row_id"] = rid
                        ckpt.append(row)
                        done[rid] = row
                        print(f"[exp31-eval] {len(done)}/{len(expected_ids)} {rid} "
                              f"WER={row['wer']['wer']} collapsed={row['collapsed']}", flush=True)
                runtime["cold_start_s"] = round(time.perf_counter() - t0, 3)
                for sess, _ in sessions.values():
                    del sess
                sessions.clear()
                del decoder
                gc.collect()
    except Exception as exc:  # materialize partial results for resume/diagnosis
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    calib_by_R = _load_calibration_summaries(Path(args.calib_out_dir), sorted(set(ablation_Rs) | set(final_Rs)))
    calib_split = None
    if calib_by_R:
        first = calib_by_R[next(iter(calib_by_R))]
        calib_split = first.get("calibration_split")
    lag_evidence = None
    if str(args.lag_evidence_json).strip():
        p = Path(args.lag_evidence_json)
        if p.exists():
            lag_evidence = json.loads(p.read_text(encoding="utf-8"))
    result = aggregate_causal_corp(
        done.values(), calibration_by_R=calib_by_R, ablation_arms=arms,
        ablation_lookaheads=ablation_Rs, final_lookaheads=final_Rs,
        attention_modes=attn_modes, expected_dataset_counts=counts, runtime=runtime,
        error=error, lag_evidence=lag_evidence, calibration_split=calib_split)
    result["ckpt_dir"] = str(args.ckpt_dir)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_jsonable(result), indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    print(f"[exp31-eval] wrote {out} verdict={result['gate_verdict']} rows={len(done)}", flush=True)
    return 1 if error else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate", help="later HeavyLock-guarded sequential L0->L23 CORP calibration")
    cal.add_argument("--encoder", type=Path, default=DEFAULT_SOURCE)
    cal.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT)
    cal.add_argument("--calib-out-dir", type=Path, default=WAVE16)
    cal.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    cal.add_argument("--lookahead", default="6", help="comma list of R frames (e.g. 4,6)")
    cal.add_argument("--calib-train-clips", type=int, default=DEFAULT_CALIB_TRAIN_CLIPS)
    cal.add_argument("--calib-dev-clips", type=int, default=DEFAULT_CALIB_DEV_CLIPS)
    cal.add_argument("--calib-seed", type=int, default=DEFAULT_CALIB_SEED)
    cal.add_argument("--lam-grid", default="", help="relative lambda grid; default 1e-2,1e-1,1,10")
    cal.add_argument("--dwconv-init-arm", default="minphase", choices=("minphase", "orig_trunc"),
                     help="pre-fold causal DWConv geometry/initialisation (both arms are compared on dev)")
    cal.add_argument("--dwconv-prior-mode", default="none", choices=("none", "selected_init"))
    cal.add_argument("--threads", type=int, default=2)
    cal.add_argument("--lock-max-wait", type=float, default=None)
    cal.add_argument("--dry-run", action="store_true", help="build split + load clips only; no ORT/lock")

    ev = sub.add_parser("eval", help="later HeavyLock-guarded held-out eval of CORP ablation arms")
    ev.add_argument("--datasets", default=",".join(EVAL_DATASETS))
    ev.add_argument("--keys", default="")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--arms", default=",".join(REQUIRED_ABLATION_ARMS))
    ev.add_argument("--lookahead", default=",".join(str(x) for x in ABLATION_LOOKAHEADS),
                    help="ablation R frames (mandatory 4,6)")
    ev.add_argument("--final-lookahead", default=",".join(str(x) for x in LOOKAHEADS),
                    help="extra R frames for plus_ffn2_ridge (final candidate)")
    ev.add_argument("--attention", default="causal",
                    help="requested attention modes for all arms; offline is auto-added for plus_ffn2_ridge "
                         "at ablation lookaheads for the Phase 3 offline check")
    ev.add_argument("--threads", type=int, default=2)
    ev.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                    help="stock decoder/joiner/tokens directory")
    ev.add_argument("--encoder", type=Path, default=DEFAULT_SOURCE)
    ev.add_argument("--phase2-encoder", default="", help="optional Phase 2 G1/G3 encoder.onnx for stacked arm")
    ev.add_argument("--calib-dir", type=Path, default=DEFAULT_CKPT)
    ev.add_argument("--calib-out-dir", type=Path, default=WAVE16)
    ev.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ev.add_argument("--ckpt-dir", type=Path, default=WAVE16 / "exp31_causal_corp_eval_ckpt")
    ev.add_argument("--lag-evidence-json", default="",
                    help="optional JSON with baseline_lag_s and candidate_lag_s per R from a paced run")
    ev.add_argument("--lock-max-wait", type=float, default=None)
    ev.add_argument("--dry-run", action="store_true", help="load dataset/work + conditions only; no ORT/lock")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "calibrate":
        return run_calibrate(args)
    if args.command == "eval":
        return run_eval(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
