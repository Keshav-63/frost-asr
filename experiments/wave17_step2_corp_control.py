#!/usr/bin/env python3
"""Wave-17 Step 2 — unconfounded exp31 offline control.

Restore the STOCK centered-DWConv offline encoder graph while keeping ONLY the
saved exp31 R=4 W_o and accepted FFN2.linear2 folds (including the folded FFN2
bias) from the tiny calibration checkpoint.  Evaluate full/offline attention on
test-clean:0 and test-clean:43 and write results/wave17_step2_corp_control.json.

Why this exists:
  exp31's ``_build_ablation_model`` always built the causal-DWConv student
  (``exp12.apply_arm_to_combined_model`` + saved causal dwconv_kernel) and then
  ran the "offline" row through that graph.  Its offline WER therefore
  conflated causal-DWConv damage with W_o/FFN2 fold damage.  This module does
  NOT call the causal builder for the controlled model: it starts from the
  stock patched encoder (``build_teacher_model``: dw_exact + pre_nomask, stock
  centered 9-tap kernels, Pad [0,0,0,0,0,4], conv_state width 4) and applies
  only saved W_o / accepted FFN2 folds.  It also evaluates an unmodified stock
  control and records the old confounded exp31 offline result as metadata.

Safety / metric contract:
  * primary WER is the official HF Open ASR Leaderboard component scorer
    via experiments/wave17_eval_contract.py:oasr_wer / oasr_wer_per_utterance
    (EnglishTextNormalizer + kaldialign merge_compounds) on raw
    refs/transcripts; raw HF evaluate/jiwer wer_default is retained only as a
    separately labeled secondary diagnostic, and legacy exp31 Whisper-proxy
    values only under explicitly labeled legacy_whisper_proxy fields (old
    stored 83-108% are legacy proxy, NEVER OASR or raw HF WER);
  * pure model building / fold integrity checks are ONNX+NumPy only;
  * onnxruntime is imported lazily inside HeavyLock and ALL ORT work happens
    while holding it; threads=2; ORT major.minor must be 1.22;
  * disk preflight requires >= 2 GiB free before any ORT work;
  * one encoder session at a time, created from in-memory serialized bytes and
    deleted before the next one; no encoder bytes are written to disk.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE16 = TMP / "wave16"
WAVE17 = TMP / "wave17"

from experiments import exp31_causal_corp as corp  # noqa: E402
from experiments import exp12_minphase_dwconv as exp12  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

DEFAULT_ENCODER = ROOT / "models-native" / "parakeet06b-v2" / "encoder.int8.onnx"
DEFAULT_MODEL_DIR = ROOT / "models-native" / "parakeet06b-v2"
DEFAULT_CALIB_ROOT = WAVE16 / "exp31_causal_corp_ckpt_tiny"
DEFAULT_LOOKAHEAD = 4
DEFAULT_DATASET = "libri90"
DEFAULT_KEYS = ("test-clean:0", "test-clean:43")
DEFAULT_OUT = ROOT / "results" / "wave17_step2_corp_control.json"
DEFAULT_OLD_SMOKE_JSON = ROOT / "results" / "wave16_causal_corp_tiny_smoke.json"
DEFAULT_OLD_SMOKE_ROWS = ROOT / "results" / "wave16_causal_corp_tiny_smoke_rows.jsonl"
REQUIRED_ORT_VERSION = "1.22"
DEFAULT_THREADS = 2
DEFAULT_MIN_FREE_GB = 2.0
OLD_CONFOUNDED_ARM = "plus_ffn2_ridge"
STOCK_CONTROL_ARM = "stock_control"
EXPERIMENT_ID = "wave17_step2_corp_offline_control"
SCHEMA_VERSION = 1
STOCK_DWCONV_DIGEST_PREFIX = b"wave17.stock_centered_dwconv.v1"


def controlled_arm_name(lookahead: int = DEFAULT_LOOKAHEAD) -> str:
    return f"controlled_stock_centered_plus_r{int(lookahead)}_wo_ffn2"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def parse_keys(text) -> list[str]:
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("at least one eval key is required")
    seen = set()
    out = []
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def validate_ort_version(version: str, required: str = REQUIRED_ORT_VERSION) -> str:
    """Require ORT major.minor == 1.22 (patch versions 1.22.x are accepted)."""
    s = str(version or "").strip()
    parts = s.split(".")
    if len(parts) < 2:
        raise RuntimeError(f"unsupported onnxruntime version {version!r}; required {required}.x")
    got = f"{parts[0]}.{parts[1]}"
    if got != str(required):
        raise RuntimeError(f"onnxruntime {s} does not match required {required}.x")
    return s


def disk_preflight(path: str | Path, min_free_gb: float = DEFAULT_MIN_FREE_GB) -> dict:
    """Fail fast unless the volume holding ``path`` has >= min_free_gb GiB free."""
    min_gb = float(min_free_gb)
    if min_gb < 0:
        raise ValueError("min_free_gb must be >= 0")
    p = Path(path)
    probe = p
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    required_bytes = int(round(min_gb * (1024 ** 3)))
    out = {
        "path": str(p),
        "probed_path": str(probe),
        "free_bytes": int(usage.free),
        "total_bytes": int(usage.total),
        "free_gb": round(usage.free / float(1024 ** 3), 4),
        "min_free_gb": min_gb,
        "required_bytes": required_bytes,
        "passed": bool(usage.free >= required_bytes),
    }
    if not out["passed"]:
        raise RuntimeError(
            f"disk preflight failed at {probe}: free={out['free_gb']:.2f} GiB "
            f"< required {min_gb:.2f} GiB")
    return out


def _read_layer_records(layers_path: Path) -> list[dict]:
    recs = []
    for line_no, line in enumerate(Path(layers_path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid JSON at {layers_path}:{line_no}: {exc}") from exc
    return recs


def _has_node(model, name: str) -> bool:
    return any(n.name == name for n in model.graph.node)


def _has_init(model, name: str) -> bool:
    return any(t.name == name for t in model.graph.initializer)


def _get_node(model, name: str):
    for n in model.graph.node:
        if n.name == name:
            return n
    raise KeyError(f"node {name!r} not found")


def _attr(node, name: str, default=None):
    from onnx import helper as onnx_helper
    for a in node.attribute:
        if a.name == name:
            return onnx_helper.get_attribute_value(a)
    return default


def _value_info_dims(vis) -> list:
    out = []
    for d in vis.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            out.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            out.append(str(d.dim_param))
        else:
            out.append(None)
    return out


def _last_dim(vis) -> Optional[int]:
    dims = _value_info_dims(vis)
    if not dims:
        return None
    v = dims[-1]
    return int(v) if isinstance(v, int) else None


# ---------------------------------------------------------------------------
# saved exp31 fold plan (metadata only; matrices stay on disk until applied)
# ---------------------------------------------------------------------------
def build_fold_plan(calib_root: str | Path, lookahead: int = DEFAULT_LOOKAHEAD, *,
                    encoder_sha256: Optional[str] = None,
                    n_layers: Optional[int] = None,
                    require_complete: bool = True) -> dict:
    """Validate and describe the saved exp31 checkpoint (no arrays retained).

    Verifies:
      * layers.jsonl is strictly sequential L0..L(n-1) and complete if requested;
      * every saved dwconv_kernel hash matches the layer record hash;
      * saved W_o / FFN2 fold arrays have the expected shapes/dtypes and hashes;
      * run_signature matches lookahead and encoder hash (when supplied).
    The returned dict is JSON-safe and contains hashes only, never 1024x1024
    matrices.
    """
    calib_root = Path(calib_root)
    R = int(lookahead)
    run_dir = calib_root / f"R{R}"
    layers_path = run_dir / "layers.jsonl"
    sig_path = run_dir / "run_signature.json"
    if not layers_path.exists():
        raise FileNotFoundError(f"calibration layers not found for R={R}: {layers_path}")
    recs = _read_layer_records(layers_path)
    book = corp.SequentialFoldBook(int(n_layers if n_layers is not None else corp.N_LAYERS), recs)
    if require_complete and not book.complete:
        raise ValueError(f"fold checkpoint incomplete: {len(book.layers)}/{book.n_layers} layers at {run_dir}")
    signature = None
    sig_sha = None
    if sig_path.exists():
        sig_sha = corp.sha256_file(sig_path)
        signature = json.loads(sig_path.read_text(encoding="utf-8"))
        if "lookahead" in signature and int(signature["lookahead"]) != R:
            raise ValueError(f"run_signature lookahead {signature['lookahead']} != R={R}")
        if encoder_sha256 is not None and signature.get("encoder_sha256") not in (None, str(encoder_sha256)):
            raise ValueError(
                f"run_signature encoder_sha256 {signature.get('encoder_sha256')} != encoder {encoder_sha256}")
    elif encoder_sha256 is not None:
        raise FileNotFoundError(f"missing run_signature.json for R={R}: {sig_path}")

    layer_entries = []
    wo_methods = {}
    n_wo = n_ffn2 = 0
    for rec in book.layers:
        l = int(rec["layer"])
        fold_path = run_dir / "folds" / f"layer_{l:02d}.npz"
        if not fold_path.exists():
            raise FileNotFoundError(f"missing fold file {fold_path}")
        fold_file_sha = corp.sha256_file(fold_path)
        arrs = corp._load_fold_arrays(calib_root, R, l)
        try:
            if "dwconv_kernel" not in arrs:
                raise ValueError(f"missing dwconv_kernel in {fold_path}")
            kernel = np.asarray(arrs["dwconv_kernel"], dtype=np.float64)
            if kernel.shape != (corp.N_CHANNELS, corp.KERNEL_SIZE) or not np.all(np.isfinite(kernel)):
                raise ValueError(f"bad saved dwconv_kernel {kernel.shape} in {fold_path}")
            kernel_sha = corp.sha256_array(kernel)
            rec_kernel_sha = (rec.get("dwconv") or {}).get("kernel_sha256")
            if rec_kernel_sha != kernel_sha:
                raise ValueError(
                    f"layer {l} saved dwconv_kernel sha256 {kernel_sha} != record {rec_kernel_sha}")

            wo_rec = rec.get("wo") or {}
            method = str(wo_rec.get("selected_method", "identity"))
            if method not in ("identity", "ridge", "procrustes"):
                raise ValueError(f"layer {l} unsupported W_o selected_method {method!r}")
            wo_methods[method] = wo_methods.get(method, 0) + 1
            wo_apply = wo_rec.get("apply") or {}
            if bool(wo_apply.get("bias_added", False)):
                raise ValueError(f"layer {l} W_o record says bias_added=True; W_o bias was never saved/applied")
            if method == "identity":
                wo_matrix_key = None
                wo_matrix_sha = None
                wo_matrix_dtype = None
                wo_applied = False
            else:
                wo_matrix_key = "wo_ridge_M" if method == "ridge" else "wo_procrustes_Q"
                if wo_matrix_key not in arrs:
                    raise ValueError(f"layer {l} missing saved {wo_matrix_key} in {fold_path}")
                M_arr = np.asarray(arrs[wo_matrix_key])
                if M_arr.shape != (corp.N_CHANNELS, corp.N_CHANNELS) or not np.all(np.isfinite(M_arr)):
                    raise ValueError(f"layer {l} bad {wo_matrix_key} shape/dtype {M_arr.shape}/{M_arr.dtype}")
                wo_matrix_sha = corp.sha256_array(M_arr)
                wo_matrix_dtype = str(M_arr.dtype)
                wo_applied = True
                n_wo += 1

            ffn2_rec = rec.get("ffn2") or {}
            arr_flag = bool(np.asarray(arrs.get("ffn2_applied", False)).reshape(-1)[0])
            rec_flag = bool(ffn2_rec.get("applied", False))
            if arr_flag != rec_flag:
                raise ValueError(f"layer {l} ffn2_applied mismatch npz={arr_flag} record={rec_flag}")
            if arr_flag:
                if "ffn2_M" not in arrs or "ffn2_bias" not in arrs:
                    raise ValueError(f"layer {l} ffn2_applied=True but ffn2_M/ffn2_bias missing in {fold_path}")
                Mf_arr = np.asarray(arrs["ffn2_M"])
                bf_arr = np.asarray(arrs["ffn2_bias"])
                if Mf_arr.shape != (corp.N_CHANNELS, corp.N_CHANNELS) or not np.all(np.isfinite(Mf_arr)):
                    raise ValueError(f"layer {l} bad ffn2_M shape {Mf_arr.shape}")
                if bf_arr.shape != (corp.N_CHANNELS,) or not np.all(np.isfinite(bf_arr)):
                    raise ValueError(f"layer {l} bad ffn2_bias shape {bf_arr.shape}")
                ffn2_M_sha = corp.sha256_array(Mf_arr)
                ffn2_bias_sha = corp.sha256_array(bf_arr)
                ffn2_bias_norm = float(np.linalg.norm(np.asarray(bf_arr, dtype=np.float64)))
                ffn2_M_dtype = str(Mf_arr.dtype)
                ffn2_bias_dtype = str(bf_arr.dtype)
                n_ffn2 += 1
            else:
                ffn2_M_sha = None
                ffn2_bias_sha = None
                ffn2_bias_norm = None
                ffn2_M_dtype = None
                ffn2_bias_dtype = None
        finally:
            del arrs

        layer_entries.append({
            "layer": l,
            "fold_file": f"R{R}/folds/layer_{l:02d}.npz",
            "fold_file_sha256": fold_file_sha,
            "dwconv_saved": {
                "kernel_sha256": kernel_sha,
                "record_kernel_sha256": rec_kernel_sha,
                "hash_match": True,
                "shape": [int(x) for x in kernel.shape],
                "dtype": str(np.asarray(kernel).dtype),
                "applied": False,
                "note": "saved causal DWConv kernel is intentionally NOT applied in Wave-17 Step 2",
            },
            "wo": {
                "selected_method": method,
                "selected_name": wo_rec.get("selected_name"),
                "applied": wo_applied,
                "matrix_key": wo_matrix_key,
                "matrix_sha256": wo_matrix_sha,
                "matrix_dtype": wo_matrix_dtype,
                "record_scale_new": wo_apply.get("scale_new"),
                "record_zero_point_new": wo_apply.get("zero_point_new"),
                "record_quantization_relative_error": wo_apply.get("quantization_relative_error"),
                "record_bias_added": bool(wo_apply.get("bias_added", False)),
            },
            "ffn2": {
                "applied": arr_flag,
                "matrix_sha256": ffn2_M_sha,
                "matrix_dtype": ffn2_M_dtype,
                "bias_sha256": ffn2_bias_sha,
                "bias_dtype": ffn2_bias_dtype,
                "bias_norm": ffn2_bias_norm,
                "record_quantization_relative_error": ffn2_rec.get("quantization_relative_error"),
                "record_bias_norm": ffn2_rec.get("bias_norm"),
                "record_bias_added": ffn2_rec.get("bias_added"),
                "record_bias_node": ffn2_rec.get("bias_node"),
            },
        })

    plan = {
        "schema_version": 1,
        "lookahead": R,
        "calib_root": str(calib_root),
        "run_dir": str(run_dir),
        "n_layers": len(layer_entries),
        "complete": bool(book.complete),
        "run_signature": {
            "path": str(sig_path),
            "sha256": sig_sha,
            "content": signature,
        },
        "counts": {
            "n_wo_folds": n_wo,
            "n_ffn2_folds": n_ffn2,
            "n_identity_wo": wo_methods.get("identity", 0),
            "wo_methods": wo_methods,
            "ffn2_applied_layers": [e["layer"] for e in layer_entries if e["ffn2"]["applied"]],
            "wo_applied_layers": [e["layer"] for e in layer_entries if e["wo"]["applied"]],
        },
        "layers": layer_entries,
    }
    return plan


# ---------------------------------------------------------------------------
# stock centered DWConv audit + linear digests
# ---------------------------------------------------------------------------
def _digest_header() -> hashlib._Hash:
    return hashlib.sha256(STOCK_DWCONV_DIGEST_PREFIX)


def stock_centered_dwconv_audit(model, specs: Sequence[dict], *, layers=None,
                               expected_channels: Optional[int] = None,
                               check_io_counts: bool = True) -> dict:
    """Audit that every audited layer's graph is the stock centered-DWConv graph.

    Checks (offline stock patched graph built by build_teacher_model):
      * ``gopt/dw/<l>/w_adj`` == uint8 source kernel minus source zero point
        (the exact tensor produced by stateful_encoder._apply_dw_exact for the
        original ConvInteger kernel; no min-phase/orig_trunc transformation);
      * stock Pad: Pad(convsub/conv_in_l, convsub/rightpad) with rightpad
        [0,0,0,0,0,4] (left history 4 from conv_state, right pad 4);
      * stock state cache: Slice over convsub/conv_in_l using shared
        convsub/state_starts=[16] and convsub/state_ends=[20] (width 4, not
        exp12's per-layer state_end=[24] / width 8);
      * conv_state_l input and conv_state_next_l output last dims are 4;
      * no exp12/* causal initializers exist anywhere in the graph;
      * graph I/O are the 77-input / 74-output untapped offline stock graph.
    """
    import onnx  # pure graph inspection; no ORT

    g = model.graph
    layer_ids = list(range(len(specs))) if layers is None else [int(x) for x in layers]
    if not layer_ids:
        raise ValueError("no layers to audit")
    h_act = _digest_header()
    h_exp = _digest_header()
    init_names = {t.name for t in g.initializer}
    outputs_by_name = {o.name: o for o in g.output}
    inputs_by_name = {i.name: i for i in g.input}
    exp12_inits = sorted(n for n in init_names if n.startswith("exp12/"))
    exp12_free = len(exp12_inits) == 0

    layers_out = []
    parsed_specs = []
    errors = []
    channels_seen = None
    for l in layer_ids:
        item = {"layer": int(l)}
        try:
            if l < 0 or l >= len(specs):
                raise IndexError(f"layer {l} outside specs 0..{len(specs) - 1}")
            spec = specs[l]
            q = np.asarray(spec["q"])
            zp = float(np.asarray(spec["zero_point"]).reshape(-1)[0])
            if q.ndim != 3 or q.shape[1:] != (1, corp.KERNEL_SIZE):
                raise ValueError(f"source DWConv q shape {q.shape} != (C,1,9)")
            channels = int(q.shape[0])
            if expected_channels is not None and channels != int(expected_channels):
                raise ValueError(f"source channel count {channels} != expected {expected_channels}")
            if channels_seen is None:
                channels_seen = channels
            expected_w = (q.astype(np.float32) - np.float32(zp)).astype(np.float32)

            w_adj_name = f"gopt/dw/{l}/w_adj"
            if w_adj_name not in init_names:
                raise KeyError(f"missing initializer {w_adj_name}")
            w_adj = corp._init_array(g, w_adj_name)
            w_adj_ok = bool(w_adj.shape == expected_w.shape and w_adj.dtype == np.float32
                            and np.array_equal(w_adj, expected_w))

            conv_node = _get_node(model, f"gopt/dw/{l}/conv_exact")
            conv_ok = bool(
                conv_node.op_type == "Conv"
                and list(conv_node.input) == [f"gopt/dw/{l}/x_adj", w_adj_name]
                and _attr(conv_node, "group") == channels
                and list(_attr(conv_node, "kernel_shape") or []) == [corp.KERNEL_SIZE]
                and list(_attr(conv_node, "pads") or []) == [0, 0]
                and list(_attr(conv_node, "strides") or []) == [1]
                and list(_attr(conv_node, "dilations") or []) == [1]
            )

            pad_node = _get_node(model, f"/layers.{l}/conv/depthwise_conv/Pad")
            if "convsub/rightpad" not in init_names:
                raise KeyError("missing convsub/rightpad initializer")
            rightpad = [int(x) for x in np.asarray(corp._init_array(g, "convsub/rightpad")).reshape(-1)]
            mode = _attr(pad_node, "mode", b"constant")
            if isinstance(mode, bytes):
                mode = mode.decode("utf-8")
            pad_in = list(pad_node.input)
            pad_ok = bool(
                pad_node.op_type == "Pad"
                and len(pad_in) >= 2
                and pad_in[0] == f"convsub/conv_in_{l}"
                and pad_in[1] == "convsub/rightpad"
                and str(mode) == "constant"
                and rightpad == [0, 0, 0, 0, 0, 4]
            )

            concat_node = _get_node(model, f"convsub/concat_cache_{l}")
            concat_ok = bool(
                concat_node.op_type == "Concat"
                and list(concat_node.input) == [f"conv_state_{l}", f"/layers.{l}/conv/Where_output_0"]
                and _attr(concat_node, "axis") == 2
            )

            slice_node = _get_node(model, f"convsub/state_slice_{l}")
            if "convsub/state_starts" not in init_names or "convsub/state_ends" not in init_names:
                raise KeyError("missing convsub/state_starts or convsub/state_ends")
            starts = [int(x) for x in np.asarray(corp._init_array(g, "convsub/state_starts")).reshape(-1)]
            ends = [int(x) for x in np.asarray(corp._init_array(g, "convsub/state_ends")).reshape(-1)]
            slice_in = list(slice_node.input)
            state_ok = bool(
                slice_node.op_type == "Slice"
                and len(slice_in) >= 3
                and slice_in[1] == "convsub/state_starts"
                and slice_in[2] == "convsub/state_ends"
                and starts == [16]
                and ends == [20]
            )

            state_in = inputs_by_name.get(f"conv_state_{l}")
            state_out = outputs_by_name.get(f"conv_state_next_{l}")
            in_width = _last_dim(state_in) if state_in is not None else None
            out_width = _last_dim(state_out) if state_out is not None else None
            widths_ok = bool(in_width == 4 and out_width == 4)

            item.update({
                "w_adj_shape": [int(x) for x in w_adj.shape],
                "w_adj_sha256": corp.sha256_array(w_adj),
                "stock_expected_w_adj_sha256": corp.sha256_array(expected_w),
                "w_adj_matches_stock_source": w_adj_ok,
                "conv_exact_ok": conv_ok,
                "pad_input": pad_in[1] if len(pad_in) > 1 else None,
                "rightpad": rightpad,
                "pad_ok": pad_ok,
                "concat_ok": concat_ok,
                "state_starts": starts,
                "state_ends": ends,
                "state_ok": state_ok,
                "conv_state_input_width": in_width,
                "conv_state_next_output_width": out_width,
                "state_widths_ok": widths_ok,
                "stock_centered": bool(w_adj_ok and conv_ok and pad_ok and concat_ok and state_ok and widths_ok),
            })
            # Digests cover kernels + the exact stock geometry markers.
            h_act.update(struct.pack("<I", int(l)))
            h_act.update(np.ascontiguousarray(w_adj).tobytes())
            h_act.update(b"pad=convsub/rightpad:[0,0,0,0,0,4];state=convsub/state_starts:[16],convsub/state_ends:[20];inout=4")
            h_exp.update(struct.pack("<I", int(l)))
            h_exp.update(np.ascontiguousarray(expected_w).tobytes())
            h_exp.update(b"pad=convsub/rightpad:[0,0,0,0,0,4];state=convsub/state_starts:[16],convsub/state_ends:[20];inout=4")
        except Exception as exc:  # noqa: BLE001
            item["stock_centered"] = False
            item["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({"layer": int(l), "error": item["error"]})
        layers_out.append(item)

    io_info = {"inputs": len(g.input), "outputs": len(g.output)}
    io_ok = True
    if check_io_counts:
        io_ok = bool(len(g.input) == 77 and len(g.output) == 74)
        io_info["expected_inputs"] = 77
        io_info["expected_outputs"] = 74
        io_info["passed"] = io_ok
    else:
        io_info["passed"] = None

    actual_digest = h_act.hexdigest()
    expected_digest = h_exp.hexdigest()
    passed = bool(
        not errors
        and all(bool(x.get("stock_centered")) for x in layers_out)
        and actual_digest == expected_digest
        and exp12_free
        and io_ok
    )
    return {
        "passed": passed,
        "audit": "stock_centered_dwconv",
        "n_layers": len(layer_ids),
        "channels": channels_seen,
        "layers": layers_out,
        "digest": actual_digest,
        "expected_digest": expected_digest,
        "digest_matches_stock_source": actual_digest == expected_digest,
        "no_exp12_causal_initializers": exp12_free,
        "exp12_initializers_found": exp12_inits[:10],
        "io_counts": io_info,
        "errors": errors,
        "note": "stock w_adj = source uint8 kernel - source zero_point (stateful_encoder._apply_dw_exact); "
                "stock Pad rightpad [0,0,0,0,0,4]; shared state_starts [16], state_ends [20]; conv_state width 4",
    }


def assert_stock_centered_dwconv(model, specs: Sequence[dict], *,
                                 layers=None, expected_channels: Optional[int] = corp.N_CHANNELS,
                                 check_io_counts: bool = True) -> dict:
    audit = stock_centered_dwconv_audit(
        model, specs, layers=layers, expected_channels=expected_channels,
        check_io_counts=check_io_counts)
    if not audit["passed"]:
        bad = [x for x in audit["layers"] if not x.get("stock_centered")]
        raise AssertionError(f"stock centered DWConv audit failed: {bad[:2]} errors={audit['errors'][:2]}")
    return audit


def linear_stock_digest(model, *, layers=None) -> str:
    """Canonical SHA-256 over all 24 layers' (or ``layers``) W_o + FFN2.linear2 quant tensors."""
    g = model.graph
    layer_ids = range(corp.N_LAYERS) if layers is None else [int(x) for x in layers]
    h = hashlib.sha256(b"wave17.stock_linear_weights.v1")
    for l in layer_ids:
        for kind in ("wo", "ffn2"):
            spec = corp.linear_quant_spec(model, l, kind)
            for key in ("weight_name", "scale_name", "zero_point_name"):
                arr = np.ascontiguousarray(corp._init_array(g, spec[key]))
                h.update(kind.encode("utf-8"))
                h.update(struct.pack("<I", l))
                h.update(key.encode("utf-8"))
                h.update(str(arr.dtype).encode("utf-8"))
                h.update(struct.pack("<I", int(arr.size)))
                h.update(arr.tobytes())
    return h.hexdigest()


def assert_no_fold_nodes(model) -> dict:
    g = model.graph
    corp_nodes = sorted(n.name for n in g.node if str(n.name).startswith("corp/"))
    corp_inits = sorted(t.name for t in g.initializer if str(t.name).startswith("corp/"))
    exp12_inits = sorted(t.name for t in g.initializer if str(t.name).startswith("exp12/"))
    return {
        "passed": bool(not corp_nodes and not corp_inits and not exp12_inits),
        "corp_nodes": corp_nodes,
        "corp_initializers": corp_inits,
        "exp12_initializers": exp12_inits[:10],
    }


# ---------------------------------------------------------------------------
# apply ONLY saved W_o / accepted FFN2 folds to a stock centered-DWConv model
# ---------------------------------------------------------------------------
def apply_and_verify_stock_folds(model, plan: dict, specs: Sequence[dict], *,
                                 calib_root: Optional[str | Path] = None) -> dict:
    """Apply saved W_o + accepted FFN2 folds to ``model`` and verify hashes.

    NEVER touches ``gopt/dw/<l>/w_adj``, DWConv nodes, Pad, or conv_state
    geometry.  Fold matrices are reloaded from disk per layer and their hashes
    are checked against the plan before applying.  The expected folded weight
    is recomputed directly from the pre-fold stock quantised weight and the
    saved fold matrix; its quantized uint8 tensor hash must equal the tensor
    actually written into the model (and the saved bias add must match).
    """
    g = model.graph
    calib_root = Path(calib_root) if calib_root is not None else Path(plan["calib_root"])
    R = int(plan["lookahead"])
    zeros = np.zeros(corp.N_CHANNELS, dtype=np.float64)
    layers_out = []
    n_wo_applied = 0
    n_ffn2_applied = 0
    for entry in plan["layers"]:
        l = int(entry["layer"])
        item = {"layer": l}
        fold_path = calib_root / f"R{R}" / "folds" / f"layer_{l:02d}.npz"
        file_sha_now = corp.sha256_file(fold_path)
        if file_sha_now != entry["fold_file_sha256"]:
            raise ValueError(f"layer {l} fold file sha256 changed: {file_sha_now} != {entry['fold_file_sha256']}")
        arrs = corp._load_fold_arrays(calib_root, R, l)
        try:
            kernel_saved = np.asarray(arrs["dwconv_kernel"], dtype=np.float64)
            kernel_sha_now = corp.sha256_array(kernel_saved)
            if kernel_sha_now != entry["dwconv_saved"]["kernel_sha256"]:
                raise ValueError(f"layer {l} saved dwconv_kernel hash mismatch during apply")

            # Snapshot the stock conv kernel: folds below must not change it.
            w_adj_name = f"gopt/dw/{l}/w_adj"
            w_adj_before = corp._init_array(g, w_adj_name).copy()

            # ---------------- W_o fold (no bias was ever saved for W_o) -------
            wo_spec = corp.linear_quant_spec(model, l, "wo")
            orig_wo_q = corp._init_array(g, wo_spec["weight_name"])
            orig_wo_scale = corp._init_array(g, wo_spec["scale_name"])
            orig_wo_zp = corp._init_array(g, wo_spec["zero_point_name"])
            orig_wo_sha = corp.sha256_array(orig_wo_q)
            method = entry["wo"]["selected_method"]
            if entry["wo"]["applied"]:
                if method == "identity":
                    raise ValueError(f"layer {l} plan says W_o applied but method identity")
                matrix_key = entry["wo"]["matrix_key"]
                if matrix_key not in arrs:
                    raise ValueError(f"layer {l} missing {matrix_key} in saved npz")
                M_saved = np.asarray(arrs[matrix_key])
                M_sha_now = corp.sha256_array(M_saved)
                if M_sha_now != entry["wo"]["matrix_sha256"]:
                    raise ValueError(f"layer {l} saved {matrix_key} hash mismatch during apply")
                M = np.asarray(M_saved, dtype=np.float64)
                W_orig = corp.dequantize_per_tensor(orig_wo_q, orig_wo_scale, orig_wo_zp)
                W_fold_expected = corp.fold_wo(W_orig, M)["W_folded"]
                q_exp, s_exp, z_exp = corp.quantize_per_tensor_uint8(W_fold_expected, dtype=np.uint8)
                rep = corp.fold_wo_in_model(model, l, M, bias=None)
                act_q = corp._init_array(g, wo_spec["weight_name"])
                act_scale = corp._init_array(g, wo_spec["scale_name"])
                act_zp = corp._init_array(g, wo_spec["zero_point_name"])
                exp_sha = corp.sha256_array(q_exp)
                act_sha = corp.sha256_array(act_q)
                hash_match = bool(
                    exp_sha == act_sha
                    and np.array_equal(act_q, q_exp)
                    and float(np.asarray(act_scale).reshape(-1)[0]) == float(s_exp)
                    and int(np.asarray(act_zp).reshape(-1)[0]) == int(z_exp)
                )
                rec_scale = entry["wo"].get("record_scale_new")
                rec_zp = entry["wo"].get("record_zero_point_new")
                rec_rel = entry["wo"].get("record_quantization_relative_error")
                record_match = None
                if rec_scale is not None and rec_zp is not None and rec_rel is not None:
                    record_match = bool(
                        abs(float(rep["scale_new"]) - float(rec_scale)) <= 1e-7
                        and int(rep["zero_point_new"]) == int(rec_zp)
                        and abs(float(rep["quantization_relative_error"]) - float(rec_rel)) <= 1e-6
                    )
                no_bias = bool(not rep.get("bias_added")
                               and not _has_node(model, f"corp/wo_bias/{l}")
                               and not _has_init(model, f"corp/wo_bias_init/{l}"))
                wo_item = {
                    "applied": True,
                    "selected_method": method,
                    "matrix_key": matrix_key,
                    "saved_matrix_sha256": entry["wo"]["matrix_sha256"],
                    "reloaded_matrix_sha256": M_sha_now,
                    "orig_weight_sha256": orig_wo_sha,
                    "expected_folded_weight_sha256": exp_sha,
                    "applied_folded_weight_sha256": act_sha,
                    "weight_hash_match": hash_match,
                    "scale_new": float(rep["scale_new"]),
                    "zero_point_new": int(rep["zero_point_new"]),
                    "quantization_relative_error": float(rep["quantization_relative_error"]),
                    "record_metadata_match": record_match,
                    "bias_added": bool(rep.get("bias_added")),
                    "no_wo_bias_node": no_bias,
                }
                wo_ok = bool(hash_match and no_bias and (record_match is not False))
                n_wo_applied += 1
            else:
                act_q = corp._init_array(g, wo_spec["weight_name"])
                act_scale = corp._init_array(g, wo_spec["scale_name"])
                act_zp = corp._init_array(g, wo_spec["zero_point_name"])
                act_sha = corp.sha256_array(act_q)
                hash_match = bool(np.array_equal(act_q, orig_wo_q)
                                  and np.array_equal(act_scale, orig_wo_scale)
                                  and np.array_equal(act_zp, orig_wo_zp)
                                  and act_sha == orig_wo_sha)
                no_bias = bool(not _has_node(model, f"corp/wo_bias/{l}")
                               and not _has_init(model, f"corp/wo_bias_init/{l}"))
                wo_item = {
                    "applied": False,
                    "selected_method": method,
                    "matrix_key": None,
                    "saved_matrix_sha256": None,
                    "reloaded_matrix_sha256": None,
                    "orig_weight_sha256": orig_wo_sha,
                    "expected_folded_weight_sha256": orig_wo_sha,
                    "applied_folded_weight_sha256": act_sha,
                    "weight_hash_match": hash_match,
                    "bias_added": False,
                    "no_wo_bias_node": no_bias,
                }
                wo_ok = bool(hash_match and no_bias)
            item["wo"] = wo_item

            # ---------------- FFN2.linear2 fold (+ saved folded bias) --------
            f_spec = corp.linear_quant_spec(model, l, "ffn2")
            orig_f_q = corp._init_array(g, f_spec["weight_name"])
            orig_f_scale = corp._init_array(g, f_spec["scale_name"])
            orig_f_zp = corp._init_array(g, f_spec["zero_point_name"])
            orig_f_sha = corp.sha256_array(orig_f_q)
            if entry["ffn2"]["applied"]:
                if "ffn2_M" not in arrs or "ffn2_bias" not in arrs:
                    raise ValueError(f"layer {l} ffn2_applied but ffn2_M/ffn2_bias missing in saved npz")
                Mf_saved = np.asarray(arrs["ffn2_M"])
                bf_saved = np.asarray(arrs["ffn2_bias"])
                Mf_sha_now = corp.sha256_array(Mf_saved)
                bf_sha_now = corp.sha256_array(bf_saved)
                if Mf_sha_now != entry["ffn2"]["matrix_sha256"]:
                    raise ValueError(f"layer {l} saved ffn2_M hash mismatch during apply")
                if bf_sha_now != entry["ffn2"]["bias_sha256"]:
                    raise ValueError(f"layer {l} saved ffn2_bias hash mismatch during apply")
                Mf = np.asarray(Mf_saved, dtype=np.float64)
                bf = np.asarray(bf_saved, dtype=np.float64)
                W2_orig = corp.dequantize_per_tensor(orig_f_q, orig_f_scale, orig_f_zp)
                W2_exp, b_exp = corp.fold_ffn2_linear2(W2_orig, None, Mf, zeros, bf)
                q_exp, s_exp, z_exp = corp.quantize_per_tensor_uint8(W2_exp, dtype=np.uint8)
                rep = corp.fold_ffn2_in_model(model, l, Mf, zeros, bf, b2=None)
                act_q = corp._init_array(g, f_spec["weight_name"])
                act_scale = corp._init_array(g, f_spec["scale_name"])
                act_zp = corp._init_array(g, f_spec["zero_point_name"])
                exp_sha = corp.sha256_array(q_exp)
                act_sha = corp.sha256_array(act_q)
                weight_hash_match = bool(
                    exp_sha == act_sha
                    and np.array_equal(act_q, q_exp)
                    and float(np.asarray(act_scale).reshape(-1)[0]) == float(s_exp)
                    and int(np.asarray(act_zp).reshape(-1)[0]) == int(z_exp)
                )
                bias_needed = bool(np.any(np.abs(b_exp) > 0.0))
                node_name = f"corp/ffn2_bias/{l}"
                init_name = f"corp/ffn2_bias_init/{l}"
                expected_bias = np.asarray(bf_saved, dtype=np.float32).reshape(1, 1, corp.N_CHANNELS)
                expected_bias_sha = corp.sha256_array(expected_bias)
                node_exists = _has_node(model, node_name)
                init_exists = _has_init(model, init_name)
                bias_hash_match = False
                applied_bias_sha = None
                bias_insertion_ok = False
                if bias_needed:
                    if init_exists:
                        act_bias = corp._init_array(g, init_name)
                        applied_bias_sha = corp.sha256_array(act_bias)
                        bias_hash_match = bool(
                            act_bias.shape == expected_bias.shape
                            and np.array_equal(act_bias, expected_bias)
                            and applied_bias_sha == expected_bias_sha
                        )
                    if node_exists:
                        add_node = _get_node(model, node_name)
                        prebias = f"{node_name}_prebias"
                        pred_ok = False
                        for n in g.node:
                            if prebias in n.output:
                                pred_ok = True
                                break
                        bias_insertion_ok = bool(
                            add_node.op_type == "Add"
                            and list(add_node.input) == [prebias, init_name]
                            and list(add_node.output) == [f_spec["float_output_name"]]
                            and pred_ok
                        )
                else:
                    bias_hash_match = bool(not node_exists and not init_exists)
                    bias_insertion_ok = bool(not node_exists and not init_exists)
                record_rel = entry["ffn2"].get("record_quantization_relative_error")
                record_bnorm = entry["ffn2"].get("record_bias_norm")
                record_match = None
                if record_rel is not None and record_bnorm is not None:
                    record_match = bool(
                        abs(float(rep["quantization_relative_error"]) - float(record_rel)) <= 1e-5
                        and abs(float(rep["bias_norm"]) - float(record_bnorm)) <= 1e-5
                    )
                bias_added_ok = bool(bool(rep.get("bias_added")) == bias_needed
                                     and (rep.get("bias_node") == (node_name if bias_needed else None)))
                ffn2_item = {
                    "applied": True,
                    "saved_matrix_sha256": entry["ffn2"]["matrix_sha256"],
                    "reloaded_matrix_sha256": Mf_sha_now,
                    "saved_bias_sha256": entry["ffn2"]["bias_sha256"],
                    "reloaded_bias_sha256": bf_sha_now,
                    "orig_weight_sha256": orig_f_sha,
                    "expected_folded_weight_sha256": exp_sha,
                    "applied_folded_weight_sha256": act_sha,
                    "weight_hash_match": weight_hash_match,
                    "bias_added": bias_needed,
                    "bias_node": rep.get("bias_node"),
                    "expected_bias_1_1_d_sha256": expected_bias_sha,
                    "applied_bias_1_1_d_sha256": applied_bias_sha,
                    "bias_hash_match": bias_hash_match,
                    "bias_insertion_ok": bias_insertion_ok,
                    "bias_added_ok": bias_added_ok,
                    "bias_norm": float(rep["bias_norm"]),
                    "quantization_relative_error": float(rep["quantization_relative_error"]),
                    "record_metadata_match": record_match,
                }
                ffn2_ok = bool(weight_hash_match and bias_hash_match and bias_insertion_ok
                               and bias_added_ok and (record_match is not False))
                n_ffn2_applied += 1
            else:
                act_q = corp._init_array(g, f_spec["weight_name"])
                act_scale = corp._init_array(g, f_spec["scale_name"])
                act_zp = corp._init_array(g, f_spec["zero_point_name"])
                act_sha = corp.sha256_array(act_q)
                node_name = f"corp/ffn2_bias/{l}"
                init_name = f"corp/ffn2_bias_init/{l}"
                no_bias = bool(not _has_node(model, node_name) and not _has_init(model, init_name))
                weight_hash_match = bool(np.array_equal(act_q, orig_f_q)
                                         and np.array_equal(act_scale, orig_f_scale)
                                         and np.array_equal(act_zp, orig_f_zp)
                                         and act_sha == orig_f_sha)
                ffn2_item = {
                    "applied": False,
                    "saved_matrix_sha256": None,
                    "reloaded_matrix_sha256": None,
                    "saved_bias_sha256": None,
                    "reloaded_bias_sha256": None,
                    "orig_weight_sha256": orig_f_sha,
                    "expected_folded_weight_sha256": orig_f_sha,
                    "applied_folded_weight_sha256": act_sha,
                    "weight_hash_match": weight_hash_match,
                    "bias_added": False,
                    "bias_node": None,
                    "bias_hash_match": no_bias,
                    "bias_insertion_ok": no_bias,
                    "bias_added_ok": no_bias,
                }
                ffn2_ok = bool(weight_hash_match and no_bias)
            item["ffn2"] = ffn2_item

            # ---------------- conv kernel untouched by folds -----------------
            w_adj_after = corp._init_array(g, w_adj_name)
            conv_unchanged = bool(np.array_equal(w_adj_before, w_adj_after))
            saved_causal_w = corp.dwconv_to_w_adj(kernel_saved, specs[l]["scale"])
            matches_saved_causal = bool(np.array_equal(w_adj_after, saved_causal_w))
            item["dwconv"] = {
                "kernel_sha256_saved": kernel_sha_now,
                "w_adj_sha256_before_folds": corp.sha256_array(w_adj_before),
                "w_adj_sha256_after_folds": corp.sha256_array(w_adj_after),
                "conv_unchanged_by_folds": conv_unchanged,
                "w_adj_matches_saved_causal_kernel": matches_saved_causal,
                "saved_causal_kernel_applied": False,
                "saved_kernel_sha256_note": "hash verified against record but kernel NOT written to graph",
            }
            item["passed"] = bool(wo_ok and ffn2_ok and conv_unchanged)
            layers_out.append(item)
        finally:
            del arrs

    passed = bool(
        layers_out
        and all(x["passed"] for x in layers_out)
        and n_wo_applied == int(plan["counts"]["n_wo_folds"])
        and n_ffn2_applied == int(plan["counts"]["n_ffn2_folds"])
    )
    return {
        "passed": passed,
        "audit": "saved_wo_ffn2_fold_hashes",
        "lookahead": R,
        "n_layers": len(layers_out),
        "n_wo_folds_applied": n_wo_applied,
        "n_ffn2_folds_applied": n_ffn2_applied,
        "n_wo_folds_expected": int(plan["counts"]["n_wo_folds"]),
        "n_ffn2_folds_expected": int(plan["counts"]["n_ffn2_folds"]),
        "layers": layers_out,
        "note": "only W_o (W_o @ M) and accepted FFN2.linear2 (W2 @ M + saved folded bias) were applied; "
                "DWConv kernels/geometry were never touched",
    }


# ---------------------------------------------------------------------------
# controlled / stock-control model builders
# ---------------------------------------------------------------------------
def build_controlled_stock_centered_model(encoder_path: str | Path, specs: Sequence[dict],
                                          plan: dict) -> tuple:
    """Build stock offline encoder graph + saved W_o/FFN2 folds (NO causal build)."""
    # Deliberately NOT corp.build_causal_corp_model / exp12.apply_arm_to_combined_model.
    model = corp.build_teacher_model(
        encoder_path=Path(encoder_path), add_taps=False, add_all_taps=False)
    pre_conv = stock_centered_dwconv_audit(
        model, specs, layers=range(corp.N_LAYERS), expected_channels=corp.N_CHANNELS,
        check_io_counts=True)
    pre_linear_digest = linear_stock_digest(model)
    fold_audit = apply_and_verify_stock_folds(model, plan, specs)
    post_conv = stock_centered_dwconv_audit(
        model, specs, layers=range(corp.N_LAYERS), expected_channels=corp.N_CHANNELS,
        check_io_counts=True)
    post_linear_digest = linear_stock_digest(model)
    conv_unchanged = bool(
        pre_conv.get("digest") == post_conv.get("digest") and post_conv.get("passed"))
    passed = bool(pre_conv.get("passed") and post_conv.get("passed")
                  and conv_unchanged and fold_audit.get("passed"))
    audit = {
        "passed": passed,
        "built_via": "exp31_causal_corp.build_teacher_model (stock offline encoder graph, "
                     "graph_opts=('dw_exact','pre_nomask'); exp12.apply_arm_to_combined_model NOT called)",
        "causal_builder_called_for_final_model": False,
        "only_wo_and_accepted_ffn2_folds_applied": True,
        "dwconv_kernels_modified_by_folds": False,
        "pre_fold_stock_centered_dwconv": pre_conv,
        "post_fold_stock_centered_dwconv": post_conv,
        "dwconv_digest_unchanged_by_folds": conv_unchanged,
        "fold_hashes": fold_audit,
        "pre_fold_stock_linear_digest": pre_linear_digest,
        "post_fold_linear_digest": post_linear_digest,
        "stock_linear_weights_changed_by_folds": bool(pre_linear_digest != post_linear_digest),
    }
    return model, audit


def build_stock_control_model(encoder_path: str | Path, specs: Sequence[dict], *,
                              expected_conv_digest: str,
                              expected_stock_linear_digest: str) -> tuple:
    """Build an unmodified stock centered-DWConv offline encoder control."""
    model = corp.build_teacher_model(
        encoder_path=Path(encoder_path), add_taps=False, add_all_taps=False)
    conv = stock_centered_dwconv_audit(
        model, specs, layers=range(corp.N_LAYERS), expected_channels=corp.N_CHANNELS,
        check_io_counts=True)
    no_folds = assert_no_fold_nodes(model)
    lin_digest = linear_stock_digest(model)
    conv_matches = bool(conv.get("digest") == str(expected_conv_digest))
    lin_matches = bool(lin_digest == str(expected_stock_linear_digest))
    passed = bool(conv.get("passed") and no_folds.get("passed")
                  and conv_matches and lin_matches)
    audit = {
        "passed": passed,
        "unmodified_stock_control": passed,
        "built_via": "exp31_causal_corp.build_teacher_model (stock offline encoder graph, "
                     "graph_opts=('dw_exact','pre_nomask'); no folds applied)",
        "stock_centered_dwconv": conv,
        "conv_digest_matches_controlled_stock_conv": conv_matches,
        "expected_conv_digest": str(expected_conv_digest),
        "stock_linear_digest": lin_digest,
        "expected_stock_linear_digest": str(expected_stock_linear_digest),
        "linear_digest_matches_pre_fold_stock": lin_matches,
        "no_fold_nodes": no_folds,
    }
    return model, audit


# ---------------------------------------------------------------------------
# evaluation helpers (ORT session passed in; created/deleted by caller)
# ---------------------------------------------------------------------------
def load_eval_items(dataset: str, keys: Sequence[str]) -> list[dict]:
    corp.assert_eval_dataset_allowed(dataset)
    keys = [str(k) for k in keys]
    raw_items = e1a.load_dataset_items(ROOT, TMP, dataset, keys=keys)
    by_key = {str(it["key"]): it for it in raw_items}
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise KeyError(f"dataset {dataset!r} did not return requested keys: {missing}")
    out = []
    for k in keys:
        it = by_key[k]
        if it.get("is_normalized"):
            raise ValueError(f"eval requires raw log-mel, got normalized for {dataset}:{k}")
        out.append(it)
    return out


def jiwer_version() -> str:
    from importlib.metadata import version as pkg_version
    return str(pkg_version("jiwer"))


def _oasr_per_utterance_row(ref: str, hyp: str) -> dict:
    per = eval_contract.oasr_wer_per_utterance(str(ref), str(hyp))
    out = dict(per)
    out.update({
        "scorer": eval_contract.OASR_SCORER_NAME,
        "implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "wer_percent": (100.0 * float(per["wer"]) if per.get("wer") is not None else None),
    })
    return out


def _raw_hf_per_utterance_row(ref: str, hyp: str) -> dict:
    per = eval_contract.hf_wer_per_utterance(str(ref), str(hyp))
    out = dict(per)
    out.update({
        "scorer": eval_contract.SCORER_NAME,
        "implementation": "jiwer.process_words",
        "jiwer_version": jiwer_version(),
        "transform": eval_contract.TRANSFORM_NAME,
        "wer_percent": (100.0 * float(per["wer"]) if per.get("wer") is not None else None),
    })
    return out


def _legacy_normalizer_name(wn) -> str:
    return "EnglishTextNormalizer" if wn is not None else "whisper_proxy_lowercase_fallback"


def _legacy_wer_from_row(row: dict) -> dict:
    legacy = row.get("legacy_whisper_proxy")
    if isinstance(legacy, dict) and isinstance(legacy.get("wer"), dict):
        return legacy["wer"]
    wer = row.get("wer")
    return wer if isinstance(wer, dict) else {}


def enrich_offline_row(row: dict, item: dict, wn, *, arm: str, dataset: str,
                       key: str, R: int) -> dict:
    """Keep raw ref/hypothesis; add primary OASR, secondary raw HF, legacy proxy."""
    out = dict(row)
    ref = str(item.get("ref") or out.get("ref") or "")
    text = str(out.get("evaluation_text") or "")
    legacy_wer = out.pop("wer", None)
    legacy_committed = out.pop("committed_wer", None)
    out["ref"] = ref
    out["hypothesis"] = text
    out["transcript"] = text
    out["evaluation_text"] = text
    out["committed_text"] = str(out.get("committed_text") or text)
    out["oasr_wer"] = _oasr_per_utterance_row(ref, text)
    out["oasr_wer_percent"] = out["oasr_wer"]["wer_percent"]
    out["raw_hf_wer"] = _raw_hf_per_utterance_row(ref, text)
    out["raw_hf_wer_percent"] = out["raw_hf_wer"]["wer_percent"]
    legacy_pct = (round(100.0 * float(legacy_wer["wer"]), 6)
                  if isinstance(legacy_wer, dict) and legacy_wer.get("wer") is not None else None)
    out["legacy_whisper_proxy"] = {
        "scorer": "whisper_proxy",
        "normalizer": _legacy_normalizer_name(wn),
        "wer": legacy_wer,
        "committed_wer": legacy_committed,
        "wer_percent": legacy_pct,
        "ref_normalized": e1a._norm_text(wn, ref) if wn is not None else " ".join(ref.lower().split()),
        "hypothesis_normalized": (e1a._norm_text(wn, text) if wn is not None
                                  else " ".join(text.lower().split())),
        "note": "legacy exp31 Whisper-proxy diagnostic, NOT OASR and NOT raw HF WER",
    }
    out["dataset"] = str(dataset)
    out["key"] = str(key)
    out["arm"] = str(arm)
    out["attention"] = "offline"
    out["R"] = int(R)
    out["A"] = int(R)
    out["dur_s"] = float(item.get("dur_s") or out.get("dur_s") or 0.0)
    return out


def evaluate_offline_items(session, base_names: Sequence[str], decoder, items: Sequence[dict],
                           *, arm: str, R: int, dataset: str, wn) -> list[dict]:
    rows = []
    for item in items:
        raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
        row = corp.run_offline_eval_row(
            session, base_names, decoder, raw, arm=arm, R=int(R), dataset=dataset,
            item=item, wn=wn)
        row = enrich_offline_row(row, item, wn, arm=arm, dataset=dataset,
                                 key=str(item["key"]), R=int(R))
        rows.append(row)
    return rows


def pooled_wer_summary(rows: Sequence[dict]) -> dict:
    """Pool LEGACY Whisper-proxy counts (kept separately labeled; never primary)."""
    edits = sum(int(_legacy_wer_from_row(r).get("edits", 0)) for r in rows)
    words = sum(int(_legacy_wer_from_row(r).get("words", 0)) for r in rows)
    penalty = sum(int(_legacy_wer_from_row(r).get("penalty", 0)) for r in rows)
    wer = (float(edits + penalty) / float(words)) if words else None
    return {
        "n_rows": len(rows),
        "edits": int(edits),
        "words": int(words),
        "penalty": int(penalty),
        "wer": round(wer, 6) if wer is not None else None,
        "wer_percent": round(100.0 * wer, 5) if wer is not None else None,
    }


def summarize_arm(arm: str, rows: Sequence[dict], *, description: str = "") -> dict:
    rows = list(rows)
    refs = [str(r.get("ref") or "") for r in rows]
    hyps = [str(r.get("hypothesis") if r.get("hypothesis") is not None
                else r.get("evaluation_text") or "") for r in rows]
    oasr = eval_contract.oasr_wer(refs, hyps) if rows else None
    raw_hf = eval_contract.hf_wer(refs, hyps) if rows else None
    legacy = pooled_wer_summary(rows)
    first = rows[0] if rows else {}
    legacy_norm = None
    if rows:
        legacy_norm = (rows[0].get("legacy_whisper_proxy") or {}).get("normalizer")
    return {
        "arm": arm,
        "description": description,
        "status": "MEASURED" if rows else "NOT_RUN",
        "attention": "offline",
        "lookahead_R": int(first.get("R", DEFAULT_LOOKAHEAD)) if rows else None,
        "normalizer": first.get("normalizer") if rows else None,
        "n_rows": len(rows),
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "scorer": eval_contract.OASR_SCORER_NAME,
        "scorer_implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "oasr_wer": oasr,
        "oasr_wer_fraction": oasr["pooled_wer"] if oasr else None,
        "oasr_wer_percent": oasr["pooled_wer_percent"] if oasr else None,
        "libri90_wer_percent": oasr["pooled_wer_percent"] if oasr else None,
        "libri90_oasr_wer_percent": oasr["pooled_wer_percent"] if oasr else None,
        "raw_hf_wer": raw_hf,
        "raw_hf_wer_fraction": raw_hf["pooled_wer"] if raw_hf else None,
        "raw_hf_wer_percent": raw_hf["pooled_wer_percent"] if raw_hf else None,
        "libri90_raw_hf_wer_percent": raw_hf["pooled_wer_percent"] if raw_hf else None,
        "raw_hf_wer_note": "raw HF evaluate/jiwer wer_default on raw texts; secondary diagnostic only, "
                           "NOT primary OASR",
        "legacy_whisper_proxy": {
            "scorer": "whisper_proxy",
            "normalizer": legacy_norm,
            "pooled_wer": legacy,
            "wer_fraction": legacy["wer"],
            "wer_percent": legacy["wer_percent"],
            "note": "legacy exp31 Whisper-proxy diagnostic, NOT OASR and NOT raw HF WER",
        },
        "libri90_legacy_whisper_proxy_wer_percent": legacy["wer_percent"],
        "refs": refs,
        "hypotheses": hyps,
        "rows": rows,
    }


@contextmanager
def _one_encoder_session(model, threads: int):
    """Create one in-memory ORT session and guarantee it is destroyed on exit."""
    import onnxruntime as ort  # noqa: F401  (lazy; caller already validated inside HeavyLock)

    session = None
    try:
        session = corp._make_session(model, int(threads))
        base_names, tap_names = corp.base_and_tap_output_names(session)
        yield session, base_names, tap_names
    finally:
        if session is not None:
            del session
        gc.collect()


# ---------------------------------------------------------------------------
# old confounded exp31 result metadata
# ---------------------------------------------------------------------------
def _find_smoke_rows_path(old_json: Path, old_rows: Path) -> Path:
    if old_rows.exists():
        return old_rows
    alt = old_json.with_name(old_json.stem + "_rows.jsonl")
    if alt.exists():
        return alt
    raise FileNotFoundError(f"old exp31 smoke rows not found: {old_rows} (or {alt})")


def _convert_old_legacy_row(r: dict) -> dict:
    """Preserve old raw ref/transcripts; compute OASR primary, raw HF secondary, legacy proxy separately."""
    out = dict(r)
    ref = str(out.get("ref") or "")
    hyp = str(out.get("evaluation_text") or "")
    stored_wer = out.pop("wer", None)
    stored_committed = out.pop("committed_wer", None)
    out["ref"] = ref
    out["hypothesis"] = hyp
    out["transcript"] = hyp
    out["evaluation_text"] = hyp
    out["committed_text"] = str(out.get("committed_text") or hyp)
    out["oasr_wer"] = _oasr_per_utterance_row(ref, hyp)
    out["oasr_wer_percent"] = out["oasr_wer"]["wer_percent"]
    out["raw_hf_wer"] = _raw_hf_per_utterance_row(ref, hyp)
    out["raw_hf_wer_percent"] = out["raw_hf_wer"]["wer_percent"]
    legacy_pct = (round(100.0 * float(stored_wer["wer"]), 6)
                  if isinstance(stored_wer, dict) and stored_wer.get("wer") is not None else None)
    out["legacy_whisper_proxy"] = {
        "scorer": "whisper_proxy",
        "normalizer": "EnglishTextNormalizer",
        "wer": stored_wer,
        "committed_wer": stored_committed,
        "wer_percent": legacy_pct,
        "stored": True,
        "note": "old exp31 stored Whisper-proxy diagnostic; NOT OASR and NOT raw HF WER",
    }
    return out


def load_old_confounded_result(keys: Sequence[str], *,
                               old_json: str | Path = DEFAULT_OLD_SMOKE_JSON,
                               old_rows_jsonl: str | Path = DEFAULT_OLD_SMOKE_ROWS,
                               lookahead: int = DEFAULT_LOOKAHEAD,
                               old_arm: str = OLD_CONFOUNDED_ARM) -> dict:
    old_json = Path(old_json)
    old_rows_path = _find_smoke_rows_path(old_json, Path(old_rows_jsonl))
    keys = [str(k) for k in keys]
    all_rows = [json.loads(line) for line in
                old_rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _match(r, attention):
        rr = r.get("R", r.get("A"))
        return (r.get("arm") == old_arm and rr is not None and int(rr) == int(lookahead)
                and r.get("attention") == attention and r.get("dataset") == "libri90")

    offline_by_key = {str(r.get("key")): r for r in all_rows if _match(r, "offline")}
    missing = [k for k in keys if k not in offline_by_key]
    if missing:
        raise ValueError(f"old confounded {old_arm} R={lookahead} offline rows missing keys: {missing}")
    offline_rows = [_convert_old_legacy_row(offline_by_key[k]) for k in keys]
    causal_by_key = {str(r.get("key")): r for r in all_rows if _match(r, "causal")}
    causal_rows = [_convert_old_legacy_row(causal_by_key[k]) for k in keys if k in causal_by_key]

    old_meta = None
    old_ablation_row = None
    if old_json.exists():
        doc = json.loads(old_json.read_text(encoding="utf-8"))
        for entry in doc.get("ablation_table") or []:
            rr = entry.get("R", entry.get("A"))
            if (entry.get("arm") == old_arm and rr is not None and int(rr) == int(lookahead)
                    and entry.get("attention") == "offline"):
                old_ablation_row = entry
                break
        old_meta = {
            "experiment_id": doc.get("experiment_id"),
            "measurement_label": doc.get("measurement_label"),
            "timestamp_iso": doc.get("timestamp_iso"),
            "gate_verdict": doc.get("gate_verdict"),
            "full_protocol_complete": doc.get("full_protocol_complete"),
            "runtime": doc.get("runtime"),
            "notes": doc.get("notes"),
        }

    refs = [r["ref"] for r in offline_rows]
    hyps = [r["hypothesis"] for r in offline_rows]
    oasr = eval_contract.oasr_wer(refs, hyps)
    raw_hf = eval_contract.hf_wer(refs, hyps)
    legacy = pooled_wer_summary(offline_rows)
    return {
        "description": "Old exp31 tiny R=4 plus_ffn2_ridge offline result reproduced as metadata only; "
                       "it is confounded because the old model still had causal DWConv geometry/kernels. "
                       "Scores below are recomputed from the stored raw refs/transcripts under each "
                       "named scorer; stored old values remain legacy Whisper-proxy only.",
        "source_artifacts": {
            "smoke_json": {
                "path": str(old_json),
                "sha256": corp.sha256_file(old_json) if old_json.exists() else None,
            },
            "smoke_rows_jsonl": {
                "path": str(old_rows_path),
                "sha256": corp.sha256_file(old_rows_path),
            },
        },
        "old_experiment_id": "exp31_causal_corp",
        "old_arm": old_arm,
        "old_ablation_row": old_ablation_row,
        "old_ablation_row_note": "values inside the source smoke ablation_table are legacy Whisper-proxy "
                                 "diagnostics; NOT OASR and NOT raw HF",
        "lookahead_R": int(lookahead),
        "attention": "offline",
        "confounding": (
            "exp31 eval always built the causal-DWConv student via "
            "build_causal_corp_model(init_arm='minphase') / exp12.apply_arm_to_combined_model, "
            "and _apply_layer_folds_for_arm(..., 'plus_ffn2_ridge') wrote the saved causal "
            "dwconv_kernel into gopt/dw/<layer>/w_adj and changed Pad to zero right-pad and "
            "conv_state/state_end geometry to 8-left-history/width-8. Then run_offline_eval_row "
            "ran full offline attention through that causal-conv graph. Therefore the old "
            "offline WER mixed causal-DWConv damage with W_o/FFN2 fold damage."),
        "old_eval_builder": "experiments/exp31_causal_corp.py::_build_ablation_model + "
                            "_apply_layer_folds_for_arm",
        "old_smoke_metadata": old_meta,
        "status": "MEASURED" if offline_rows else "NOT_RUN",
        "n_rows": len(offline_rows),
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "scorer": eval_contract.OASR_SCORER_NAME,
        "scorer_implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "oasr_wer": oasr,
        "oasr_wer_fraction": oasr["pooled_wer"],
        "oasr_wer_percent": oasr["pooled_wer_percent"],
        "libri90_wer_percent": oasr["pooled_wer_percent"],
        "libri90_oasr_wer_percent": oasr["pooled_wer_percent"],
        "raw_hf_wer": raw_hf,
        "raw_hf_wer_fraction": raw_hf["pooled_wer"],
        "raw_hf_wer_percent": raw_hf["pooled_wer_percent"],
        "libri90_raw_hf_wer_percent": raw_hf["pooled_wer_percent"],
        "raw_hf_wer_note": "raw HF evaluate/jiwer wer_default on old raw refs/transcripts; secondary "
                           "diagnostic only, NOT primary OASR",
        "legacy_whisper_proxy_stored": {
            "scorer": "whisper_proxy",
            "normalizer": "EnglishTextNormalizer",
            "pooled_wer": legacy,
            "wer_fraction": legacy["wer"],
            "wer_percent": legacy["wer_percent"],
            "libri90_wer_percent": legacy["wer_percent"],
            "note": "old stored 83.33% (and 100-108.33% family) are legacy Whisper-proxy diagnostics, "
                    "NOT OASR and NOT raw HF WER; do not relabel them",
        },
        "legacy_whisper_proxy_wer_percent": legacy["wer_percent"],
        "refs": refs,
        "hypotheses": hyps,
        "rows": offline_rows,
        "old_causal_R4_rows": causal_rows,
    }


# ---------------------------------------------------------------------------
# result assembly
# ---------------------------------------------------------------------------
def assemble_result(*, config: dict, controlled_arm: str, controlled_rows: Sequence[dict],
                    stock_control_rows: Sequence[dict], old_confounded: dict,
                    graph_assertions: dict, runtime: dict, error: Optional[str],
                    whisper_normalizer_available: Optional[bool],
                    planned_keys: Sequence[str], measurement_label: str) -> dict:
    controlled_rows = list(controlled_rows)
    stock_control_rows = list(stock_control_rows)
    controlled_summary = summarize_arm(
        controlled_arm, controlled_rows,
        description="stock centered-DWConv offline encoder + saved exp31 R=4 W_o and accepted "
                    "FFN2 folds (incl. folded bias), offline attention; OASR primary")
    stock_summary = summarize_arm(
        STOCK_CONTROL_ARM, stock_control_rows,
        description="unmodified stock centered-DWConv offline encoder (no folds), offline attention; "
                    "OASR primary")
    complete = bool(len(controlled_rows) == len(planned_keys)
                    and len(stock_control_rows) == len(planned_keys)
                    and error is None and graph_assertions.get("passed"))
    legacy_norm = ("EnglishTextNormalizer" if whisper_normalizer_available
                   else "whisper_proxy_lowercase_fallback")
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "wave": 17,
        "step": 2,
        "timestamp_iso": datetime.now().astimezone().isoformat(timespec="seconds"),
        "measurement_label": measurement_label,
        "description": "Unconfounded exp31 offline control: stock centered DWConv restored; only saved "
                       "R=4 W_o and accepted FFN2 folds applied; offline attention on Libri90 "
                       "test-clean:0 and test-clean:43. Primary WER is OASR official Open ASR "
                       "Leaderboard components on raw refs/transcripts; raw HF and legacy "
                       "Whisper-proxy are reported separately under their own names.",
        "scorer": eval_contract.OASR_SCORER_NAME,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "config": dict(config),
        "evaluation": {
            "dataset": config.get("dataset"),
            "keys": list(planned_keys),
            "attention": "offline",
            "normalizer": "running_aligned_Q16_A4",
            "primary_scorer": eval_contract.OASR_SCORER_NAME,
            "primary_implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
            "primary_normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
            "primary_metric_note": "OASR (official HF Open ASR Leaderboard components): "
                                   "EnglishTextNormalizer + kaldialign merge_compounds on RAW "
                                   "refs/transcripts, pooled micro aggregation; pooled_wer is a "
                                   "fraction, pooled_wer_percent is percent",
            "secondary_raw_hf": {
                "scorer": eval_contract.SCORER_NAME,
                "implementation": "jiwer.process_words",
                "transform": eval_contract.TRANSFORM_NAME,
                "jiwer_version": jiwer_version(),
                "note": "raw HF evaluate/jiwer wer_default on raw refs/transcripts; secondary "
                        "diagnostic only, NOT primary OASR",
            },
            "secondary_raw_hf_jiwer_version": jiwer_version(),
            "legacy_scorer": "whisper_proxy",
            "legacy_normalizer": legacy_norm,
            "legacy_note": "exp31 Whisper-proxy WER retained only under explicitly labeled legacy "
                           "fields; it is NOT OASR and NOT raw HF WER",
            "whisper_normalizer_available": whisper_normalizer_available,
            "lookahead_R": int(config.get("lookahead", DEFAULT_LOOKAHEAD)),
            "Q": corp.CORE_Q,
        },
        "controlled": controlled_summary,
        "stock_control": stock_summary,
        "old_confounded_result": old_confounded,
        "graph_assertions": graph_assertions,
        "summary": {
            "primary_scorer": eval_contract.OASR_SCORER_NAME,
            "controlled_oasr_wer_percent": controlled_summary["oasr_wer_percent"],
            "stock_control_oasr_wer_percent": stock_summary["oasr_wer_percent"],
            "old_confounded_oasr_wer_percent": (old_confounded or {}).get("oasr_wer_percent"),
            "controlled_wer_percent": controlled_summary["oasr_wer_percent"],
            "stock_control_wer_percent": stock_summary["oasr_wer_percent"],
            "old_confounded_offline_wer_percent": (old_confounded or {}).get("oasr_wer_percent"),
            "controlled_raw_hf_wer_percent": controlled_summary["raw_hf_wer_percent"],
            "stock_control_raw_hf_wer_percent": stock_summary["raw_hf_wer_percent"],
            "old_confounded_raw_hf_wer_percent": (old_confounded or {}).get("raw_hf_wer_percent"),
            "controlled_legacy_whisper_proxy_wer_percent":
                controlled_summary["legacy_whisper_proxy"]["wer_percent"],
            "stock_control_legacy_whisper_proxy_wer_percent":
                stock_summary["legacy_whisper_proxy"]["wer_percent"],
            "old_confounded_legacy_whisper_proxy_wer_percent":
                (old_confounded or {}).get("legacy_whisper_proxy_wer_percent"),
            "n_planned_rows_per_arm": len(planned_keys),
            "n_controlled_rows": len(controlled_rows),
            "n_stock_control_rows": len(stock_control_rows),
            "graph_assertions_passed": bool(graph_assertions.get("passed")),
            "complete": complete,
        },
        "runtime": runtime,
        "error": error,
        "notes": (
            "Primary WER is OASR via experiments/wave17_eval_contract.py:oasr_wer / "
            "oasr_wer_per_utterance (official HF Open ASR Leaderboard components: "
            "EnglishTextNormalizer + kaldialign merge_compounds; raw refs/transcripts preserved; "
            "pooled fraction + percent). Raw HF evaluate/jiwer wer_default on raw texts is kept "
            "only as a separately labeled secondary diagnostic (raw_hf_wer). Legacy Whisper-proxy "
            "values from exp31 are reported ONLY under explicitly labeled legacy_whisper_proxy "
            "fields; old stored 83-108% values are legacy Whisper-proxy diagnostics, NOT OASR and "
            "NOT raw HF WER. Both new arms use offline/full attention (all-zero attn_mask, "
            "single-shot encoder) with the same running_aligned_Q16_A4 normalizer used by the old "
            "R=4 offline row. Controlled weights differ from stock_control only by saved W_o folds "
            "and accepted FFN2 folds/biases; DWConv kernels and geometry are asserted stock "
            "centered. Diagnostic only; does not justify rerunning tiny CORP."),
    }


# ---------------------------------------------------------------------------
# main runner
# ---------------------------------------------------------------------------
def run(args) -> int:
    t_start = time.perf_counter()
    out_path = Path(args.out)
    lookahead = int(args.lookahead)
    keys = parse_keys(args.keys)
    dataset = str(args.dataset)
    threads = int(args.threads)
    min_free_gb = float(args.min_free_gb)
    controlled_arm = controlled_arm_name(lookahead)
    config = {
        "encoder": str(args.encoder),
        "model_dir": str(args.model_dir),
        "calib_root": str(args.calib_root),
        "lookahead": lookahead,
        "dataset": dataset,
        "keys": keys,
        "threads": threads,
        "min_free_gb": min_free_gb,
        "ort_version_required": REQUIRED_ORT_VERSION,
        "Q": corp.CORE_Q,
        "graph_opts": list(corp.GRAPH_OPTS),
        "normalizer": "running_aligned_Q16_A4",
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "primary_normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "secondary_raw_hf_scorer": eval_contract.SCORER_NAME,
        "secondary_raw_hf_transform": eval_contract.TRANSFORM_NAME,
        "secondary_raw_hf_jiwer_version": jiwer_version(),
        "legacy_scorer": "whisper_proxy",
        "arm_controlled": controlled_arm,
        "arm_stock_control": STOCK_CONTROL_ARM,
        "old_confounded_arm": OLD_CONFOUNDED_ARM,
        "old_confounded_lookahead": lookahead,
        "calib_root_default_note": "saved R4 folds under %LOCALAPPDATA%\\Temp\\opencode\\wave16\\"
                                   "exp31_causal_corp_ckpt_tiny\\R4",
    }
    runtime = {
        "threads": threads,
        "ort_version": None,
        "ort_version_required": REQUIRED_ORT_VERSION,
        "heavy_lock": True,
        "heavy_lock_path": str(e1a.HEAVY_LOCK),
        "heavy_lock_wait_s": None,
        "contention_flag": None,
        "one_encoder_session_at_a_time": True,
        "max_concurrent_encoder_sessions": 1,
        "in_memory_session": True,
        "serialized_encoder_written": False,
        "encoder_sessions_created": 0,
        "encoder_session_order": [],
        "cold_start_s": None,
        "wall_s": None,
        "disk_preflight": None,
    }
    graph_assertions: dict = {"passed": False}
    controlled_rows: list[dict] = []
    stock_rows: list[dict] = []
    old_confounded: dict = {}
    whisper_available = None
    error = None
    measurement_label = "NOT_MEASURED"
    try:
        if threads != DEFAULT_THREADS:
            raise ValueError(f"threads must be {DEFAULT_THREADS} (got {threads})")
        if min_free_gb < DEFAULT_MIN_FREE_GB:
            raise ValueError(f"min_free_gb must be >= {DEFAULT_MIN_FREE_GB} (got {min_free_gb})")
        if lookahead < 0 or lookahead > 24:
            raise ValueError(f"lookahead out of range: {lookahead}")
        encoder_sha = corp.sha256_file(args.encoder)
        config["encoder_sha256"] = encoder_sha
        plan = build_fold_plan(
            args.calib_root, lookahead, encoder_sha256=encoder_sha, require_complete=True)
        old_confounded = load_old_confounded_result(
            keys, old_json=args.old_smoke_json, old_rows_jsonl=args.old_smoke_rows,
            lookahead=lookahead)
        disk = disk_preflight(Path(args.encoder).parent, min_free_gb=min_free_gb)
        runtime["disk_preflight"] = disk
        items = load_eval_items(dataset, keys)
        if args.dry_run:
            print(f"[wave17-step2] dry-run OK: R={lookahead} folds={plan['counts']} "
                  f"keys={keys} old_confounded_oasr_wer={old_confounded.get('oasr_wer_percent')} "
                  f"old_raw_hf_wer={old_confounded.get('raw_hf_wer_percent')} "
                  f"old_legacy_proxy_wer={old_confounded.get('legacy_whisper_proxy_wer_percent')} "
                  f"free_gb={disk['free_gb']} (no ORT/lock touched)", flush=True)
            return 0

        with corp.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            runtime["heavy_lock_wait_s"] = round(float(lock.wait_s), 3)
            runtime["contention_flag"] = bool(lock.wait_s > 1.0)
            import onnxruntime as ort
            runtime["ort_version"] = str(ort.__version__)
            validate_ort_version(runtime["ort_version"])
            t_ort_start = time.perf_counter()
            decoder = se.TDTDecoder(args.model_dir, threads=threads)
            try:
                wn = e1a.get_whisper_normalizer()
                whisper_available = wn is not None
                specs = exp12.read_dwconv_specs(args.encoder)

                # ---- controlled model: stock centered DWConv + saved W_o/FFN2 ----
                model, controlled_audit = build_controlled_stock_centered_model(
                    args.encoder, specs, plan)
                graph_assertions = {
                    "passed": False,
                    "controlled": controlled_audit,
                    "stock_control": None,
                    "saved_fold_plan": plan,
                }
                if not controlled_audit.get("passed"):
                    raise RuntimeError("controlled graph assertions failed before any ORT session")
                runtime["encoder_sessions_created"] += 1
                runtime["encoder_session_order"].append("controlled")
                with _one_encoder_session(model, threads) as (sess, base_names, tap_names):
                    del model
                    gc.collect()
                    if tap_names:
                        raise RuntimeError(f"unexpected tap outputs on controlled session: {tap_names[:3]}")
                    controlled_rows = evaluate_offline_items(
                        sess, base_names, decoder, items, arm=controlled_arm, R=lookahead,
                        dataset=dataset, wn=wn)
                del model
                gc.collect()
                for row in controlled_rows:
                    print(f"[wave17-step2] controlled {row['key']} "
                          f"OASR_WER={row['oasr_wer_percent']} raw_HF_WER={row['raw_hf_wer_percent']} "
                          f"legacy_proxy_WER={row['legacy_whisper_proxy']['wer_percent']} "
                          f"hyp={row['hypothesis']!r}", flush=True)

                # ---- stock control model: unmodified stock centered DWConv ----
                stock_model, stock_audit = build_stock_control_model(
                    args.encoder, specs,
                    expected_conv_digest=controlled_audit["pre_fold_stock_centered_dwconv"]["digest"],
                    expected_stock_linear_digest=controlled_audit["pre_fold_stock_linear_digest"])
                graph_assertions["stock_control"] = stock_audit
                graph_assertions["passed"] = bool(controlled_audit.get("passed")
                                                  and stock_audit.get("passed"))
                if not stock_audit.get("passed"):
                    raise RuntimeError("stock control graph assertions failed")
                runtime["encoder_sessions_created"] += 1
                runtime["encoder_session_order"].append("stock_control")
                with _one_encoder_session(stock_model, threads) as (sess2, base_names2, tap_names2):
                    del stock_model
                    gc.collect()
                    if tap_names2:
                        raise RuntimeError(f"unexpected tap outputs on stock control session: {tap_names2[:3]}")
                    stock_rows = evaluate_offline_items(
                        sess2, base_names2, decoder, items, arm=STOCK_CONTROL_ARM, R=lookahead,
                        dataset=dataset, wn=wn)
                del stock_model
                gc.collect()
                for row in stock_rows:
                    print(f"[wave17-step2] stock_control {row['key']} "
                          f"OASR_WER={row['oasr_wer_percent']} raw_HF_WER={row['raw_hf_wer_percent']} "
                          f"legacy_proxy_WER={row['legacy_whisper_proxy']['wer_percent']} "
                          f"hyp={row['hypothesis']!r}", flush=True)
            finally:
                del decoder
                gc.collect()
            runtime["cold_start_s"] = round(time.perf_counter() - t_ort_start, 3)
        runtime["wall_s"] = round(time.perf_counter() - t_start, 3)
        measurement_label = "MEASURED"
    except Exception as exc:  # materialize diagnostics in output JSON
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        measurement_label = "ERROR"
        runtime["wall_s"] = round(time.perf_counter() - t_start, 3)
        if bool(getattr(args, "dry_run", False)):
            print(f"[wave17-step2] dry-run ERROR {error} (no output written)", flush=True)
            return 1

    result = assemble_result(
        config=config, controlled_arm=controlled_arm, controlled_rows=controlled_rows,
        stock_control_rows=stock_rows, old_confounded=old_confounded,
        graph_assertions=graph_assertions, runtime=runtime, error=error,
        whisper_normalizer_available=whisper_available, planned_keys=keys,
        measurement_label=measurement_label)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(corp.to_jsonable(result), indent=1, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    print(f"[wave17-step2] wrote {out_path} measurement={measurement_label} "
          f"primary_scorer={eval_contract.OASR_SCORER_NAME} "
          f"controlled_oasr_wer={result['summary']['controlled_oasr_wer_percent']} "
          f"stock_oasr_wer={result['summary']['stock_control_oasr_wer_percent']} "
          f"old_confounded_oasr_wer={result['summary']['old_confounded_oasr_wer_percent']} "
          f"controlled_raw_hf_wer={result['summary']['controlled_raw_hf_wer_percent']} "
          f"old_confounded_raw_hf_wer={result['summary']['old_confounded_raw_hf_wer_percent']} "
          f"old_legacy_proxy_wer={result['summary']['old_confounded_legacy_whisper_proxy_wer_percent']} "
          f"error={error}", flush=True)
    return 1 if error else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--calib-root", type=Path, default=DEFAULT_CALIB_ROOT,
                   help="exp31 calibration root containing R4/{layers.jsonl,run_signature.json,folds}")
    p.add_argument("--lookahead", type=int, default=DEFAULT_LOOKAHEAD)
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--keys", default=",".join(DEFAULT_KEYS))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--old-smoke-json", type=Path, default=DEFAULT_OLD_SMOKE_JSON)
    p.add_argument("--old-smoke-rows", type=Path, default=DEFAULT_OLD_SMOKE_ROWS)
    p.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    p.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    p.add_argument("--lock-max-wait", type=float, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="validate fold plan, old metadata, dataset keys, disk; touch no ORT/lock")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
