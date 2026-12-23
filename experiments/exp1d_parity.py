#!/usr/bin/env python3
"""Exp 1D.1 ORT parity/speed gate: direct LinPos vs one-max RelPos slices.

Two independent encoder sessions are built with identical graph options (including
``conv_halo``) and thread counts.  Independence is intentional: sharing a session
would also share ``LinPosCache`` and let the default arm warm the optimized arm's
P_max, corrupting prefix-miss measurements.  Each arm runs the same MT-KV probe/
commit/EOS sequence and the same U24 full-window/tail sequence on cached raw mels.
Every graph call's core frames and every committed token stream are compared with
zero tolerance.

The harness is read-only with respect to the experiment implementations: it reuses
``mtkv_proto.HeavyLock``, ``MTKVEncoder``/``MTKVEngine``, ``new_result_schema`` and
``exp1a_lookahead.load_dataset_items``.  ORT work is confined to ``main``'s locked
runtime path.  Importing this module and using its comparison/aggregation helpers
does not create an ORT session or acquire the heavy lock.

Default data: all 12 canaries plus three Libri90 clips.  Default output:
``results/exp1d_relpos_parity.json``.  A PASS requires non-empty comparisons,
identical geometry/core frames/token streams in both routes, genuine single-max
protocol behavior, and direct LinPos projection for every exercised T_total < 8
(in particular T=6/7).  Shapes above T_max must also direct-compute.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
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
WAVE15 = TMP / "wave15"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402

# Explicit aliases document the shared implementations used by the locked path.
HeavyLock = mtkv.HeavyLock
MTKVEncoder = mtkv.MTKVEncoder

EXPERIMENT_ID = "exp1d_relpos_single_max_parity"
SIGNATURE_SCHEMA = "frost.exp1d.relpos_parity.signature.v1"
DEFAULT_OUT_JSON = "results/exp1d_relpos_parity.json"
DEFAULT_DATASETS = ("canaries", "libri90")
DEFAULT_LIBRI_LIMIT = 3
CORE_Q = 16
LOOKAHEAD = 24
SNAP_WINDOW = 128
T_MAX = SNAP_WINDOW + CORE_Q + LOOKAHEAD  # 168
GRAPH_OPTS = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
ARMS = ("default", "single_max")
ROUTES = ("mtkv", "u24")
IO_COUNTERS = ("builds", "evictions", "calls", "plain_calls", "fallback")
SLICE_COUNTERS = (
    "hits", "misses", "direct_compute", "lru_hits", "lru_misses", "materializations",
    "evictions", "uncacheable", "bytes_saved_estimate",
)


# ---------------------------------------------------------------------------
# Pure argument / geometry helpers (no ORT)
# ---------------------------------------------------------------------------
def _csv(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 1D.1 bit-exact ORT parity + LinPos prefix speed gate")
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                    help="comma list: canaries,libri90,long27,tv,monsoon6 (default: canaries,libri90)")
    ap.add_argument("--libri-limit", type=int, default=DEFAULT_LIBRI_LIMIT,
                    help="Libri90 clips when --limit=0 (default: 3; 0 means all)")
    ap.add_argument("--limit", type=int, default=0,
                    help="per-dataset utterance cap, overriding --libri-limit (0 = dataset default/all)")
    ap.add_argument("--keys", default="",
                    help="comma-separated keys; requires one --datasets value so key ownership is unambiguous")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--preview-mode", choices=("auto", "frozen", "blend"), default="auto")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None,
                    help="patched graph cache (default: wave12/rewind_onnx_cache; conv_halo included)")
    ap.add_argument("--ckpt-dir", default=None, help="per-utterance JSONL checkpoint/resume directory")
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--lock-max-wait", type=float, default=None,
                    help="seconds to wait for heavy_eval.lock (default: wait indefinitely)")
    ap.add_argument("--dry-run", action="store_true",
                    help="load/print selected cached raw mels only; no ORT and no heavy lock")
    return ap.parse_args(argv)


def validate_args(args) -> tuple[list[str], list[str]]:
    datasets = _csv(args.datasets)
    keys = _csv(args.keys)
    if not datasets:
        raise ValueError("at least one dataset is required")
    allowed = {"canaries", "libri90", "long27", "tv", "monsoon6"}
    bad = [d for d in datasets if d not in allowed]
    if bad:
        raise ValueError(f"unknown/raw-mel-incompatible datasets {bad}; choose {sorted(allowed)}")
    if len(set(datasets)) != len(datasets):
        raise ValueError("duplicate dataset names are not allowed")
    if keys and len(datasets) != 1:
        raise ValueError("--keys requires exactly one --datasets value (for example --datasets canaries)")
    if int(args.limit) < 0 or int(args.libri_limit) < 0:
        raise ValueError("--limit and --libri-limit must be >= 0")
    if int(args.threads) < 1:
        raise ValueError("--threads must be >= 1")
    if args.lock_max_wait is not None and float(args.lock_max_wait) < 0:
        raise ValueError("--lock-max-wait must be >= 0")
    return datasets, keys


def dataset_limit(args, dataset: str) -> Optional[int]:
    """Return the loader limit; explicit --limit wins over the three-Libri default."""
    if int(args.limit):
        return int(args.limit)
    if str(dataset) == "libri90" and int(args.libri_limit):
        return int(args.libri_limit)
    return None


def _load_exp1a():
    try:
        from experiments import exp1a_lookahead as e1a
    except Exception:  # noqa: BLE001
        import exp1a_lookahead as e1a
    return e1a


def load_work_items(args, datasets: Sequence[str], keys: Sequence[str]) -> list[tuple[str, dict]]:
    """Load raw (not pre-normalized) mels through Exp 1A's cache-aware loader."""
    e1a = _load_exp1a()
    work: list[tuple[str, dict]] = []
    for ds in datasets:
        items = e1a.load_dataset_items(
            ROOT, TMP, ds, keys=(list(keys) if keys else None), limit=dataset_limit(args, ds),
        )
        for item in items:
            raw = item.get("raw_mel")
            if item.get("is_normalized") or raw is None:
                raise ValueError(f"{ds}:{item.get('key')} is not a cached raw-mel item")
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] != se.N_MELS or arr.shape[1] < 1:
                raise ValueError(f"{ds}:{item.get('key')} invalid raw_mel shape {arr.shape}")
            work.append((str(ds), item))
    if not work:
        raise ValueError("no dataset items selected")
    return work


def row_id(dataset: str, item_key: str) -> str:
    """Checkpoint identity is dataset-qualified because canary/Libri keys can overlap."""
    return f"{dataset}:{item_key}"


def _token_sha(ids: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Runtime observation (constructed only by the locked path)
# ---------------------------------------------------------------------------
class ObservedLinPosCache:
    """Delegate wrapper recording every direct/prefix request and its measured time."""

    def __init__(self, cache):
        self._cache = cache
        self.calls: list[dict] = []

    def __getattr__(self, name):
        return getattr(self._cache, name)

    def get_with_timing(self, T_total: int):
        before = self._cache.stats()
        t0 = time.perf_counter()
        arrays, compute_s = self._cache.get_with_timing(int(T_total))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        after = self._cache.stats()
        hit = int(after.get("hits", 0)) > int(before.get("hits", 0))
        miss = int(after.get("misses", 0)) > int(before.get("misses", 0))
        if hit == miss:
            raise RuntimeError(f"LinPosCache request T={T_total} did not produce exactly one hit/miss: {before} -> {after}")
        self.calls.append({
            "T_total": int(T_total), "hit": bool(hit), "miss": bool(miss),
            "compute_ms": round(float(compute_s) * 1000.0, 6),
            "get_wall_ms": round(float(wall_ms), 6),
            "entries_after": int(after.get("entries", 0)),
        })
        return arrays, compute_s


class ObservedMTKVEncoder(MTKVEncoder):
    """Read-only instrumentation around the unmodified ``_run_chunk`` implementation."""

    def __init__(self, *args, observed_cache: ObservedLinPosCache, **kwargs):
        self._observed_cache = observed_cache
        self.observations: list[dict] = []
        self._sequence = "unlabelled"
        super().__init__(*args, **kwargs)

    def begin_sequence(self, name: str) -> None:
        if str(name) not in ROUTES:
            raise ValueError(f"unknown sequence {name!r}")
        self._sequence = str(name)
        self.observations = []

    def _run_chunk(self, T_expected: Optional[int]):
        call_index = len(self.observations)
        request_start = len(self._observed_cache.calls)
        prefix_before = float(self.linpos_prefix_s)
        io_before = self.iobinding_stats
        wall0 = time.perf_counter()
        ch = super()._run_chunk(T_expected)
        wall_ms = (time.perf_counter() - wall0) * 1000.0
        io_after = self.iobinding_stats
        requests = copy.deepcopy(self._observed_cache.calls[request_start:])
        prefix_ms = (float(self.linpos_prefix_s) - prefix_before) * 1000.0
        request_compute_ms = math.fsum(float(r["compute_ms"]) for r in requests)
        if not math.isclose(prefix_ms, request_compute_ms, rel_tol=0.0, abs_tol=1e-4):
            raise RuntimeError(
                f"per-chunk LinPos accounting mismatch: prefix={prefix_ms} ms requests={request_compute_ms} ms"
            )
        obs = {
            "call": int(call_index), "sequence": self._sequence, "chunk": int(ch.chunk),
            "kind": ("probe" if float(ch.conv_halo_scale) >= 0.5 else "zero_halo"),
            "core": int(ch.core), "E": int(ch.T_new), "T_total": int(ch.T_total),
            "past_len": int(ch.cache_len_before), "past_len_after": int(ch.cache_len_after),
            "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "sub_start": int(ch.sub_start), "halo_scale": float(ch.conv_halo_scale),
            "shape": list(np.asarray(ch.frames).shape),
            "enc_ms": round(float(ch.enc_s) * 1000.0, 6),
            "runner_wall_ms": round(float(wall_ms), 6),
            "linpos_prefix_ms": round(float(prefix_ms), 6),
            "linpos_get_wall_ms": round(math.fsum(float(r["get_wall_ms"]) for r in requests), 6),
            "linpos_requests": requests,
            "io_delta": {k: int(io_after.get(k, 0)) - int(io_before.get(k, 0)) for k in IO_COUNTERS},
            # ch.frames is already a fresh core-frame copy; copy again to make the
            # observation independent of any future runner changes/IOBinding reuse.
            "frames": np.array(ch.frames, dtype=np.float32, copy=True, order="C"),
        }
        self.observations.append(obs)
        return ch


@dataclass
class Arm:
    name: str
    session: object
    cache: ObservedLinPosCache
    encoder: ObservedMTKVEncoder
    tdt_decoder: object
    build_s: float


def build_arm(name: str, args, *, relpos_single_max: bool) -> Arm:
    """Build one cold encoder + prefix cache; called once for each arm under HeavyLock."""
    if name not in ARMS:
        raise ValueError(name)
    enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
    t0 = time.perf_counter()
    session = se.build_encoder_session(
        enc_path, lookahead_q=CORE_Q, threads=int(args.threads), cache_dir=cache_dir,
        verbose=True, check=True, graph_opts=GRAPH_OPTS,
    )
    if tuple(getattr(session, "_frost_graph_opts", ())) != GRAPH_OPTS:
        raise RuntimeError(f"graph options differ from requested: {getattr(session, '_frost_graph_opts', None)}")
    raw_cache = getattr(session, "_frost_linpos_cache", None)
    if raw_cache is None:
        raise RuntimeError("Exp 1D.1 gate requires linpos_cache+linpos_pt")
    observed_cache = ObservedLinPosCache(raw_cache)
    # Instance-local substitution only; no tracked module or experiment file is changed.
    session._frost_linpos_cache = observed_cache
    enc = ObservedMTKVEncoder(
        session, observed_cache=observed_cache, core_q=CORE_Q, lookahead=LOOKAHEAD,
        left_cache=SNAP_WINDOW, cache_window=SNAP_WINDOW, mask_mode="chunk_full",
        hide_lookahead_keys=False, use_iobinding=True, conv_halo="none",
        relpos_single_max=bool(relpos_single_max),
    )
    if not enc.linpos_pretransposed or not getattr(enc, "_has_halo_graph", False):
        raise RuntimeError("gate requires pretransposed linear_pos inputs and conv_halo graph input")
    if bool(enc._relpos_single_max) != bool(relpos_single_max):
        raise RuntimeError("relpos_single_max arm construction mismatch")
    tdt_decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
    build_s = time.perf_counter() - t0
    print(f"[exp1d] {name}: cold independent encoder ready in {build_s:.2f}s; "
          f"single_max={relpos_single_max} graph_opts={enc.graph_opts}", flush=True)
    return Arm(name, session, observed_cache, enc, tdt_decoder, build_s)


def _linpos_snapshot(cache) -> dict:
    out = dict(cache.stats())
    out["compute_count"] = {str(k): int(v) for k, v in getattr(cache, "compute_count", {}).items()}
    out["compute_ms"] = {str(k): float(v) for k, v in getattr(cache, "compute_ms", {}).items()}
    out["cache_bytes"] = int(cache.cache_bytes())
    return out


def _runtime_snapshot(arm: Arm) -> dict:
    return {
        "linpos": _linpos_snapshot(arm.cache),
        "relpos_slice": dict(arm.encoder.relpos_slice_stats),
        "relpos_trim": dict(arm.encoder.relpos_trim_stats),
        "iobinding": dict(arm.encoder.iobinding_stats),
        "rss_mb": mtkv._rss_mb(),
        "peak_rss_mb": mtkv._peak_rss_mb(),
    }


def _counter_delta(after: dict, before: dict, keys: Sequence[str]) -> dict:
    return {k: int(after.get(k, 0) or 0) - int(before.get(k, 0) or 0) for k in keys}


def _runtime_delta(after: dict, before: dict) -> dict:
    return {
        "iobinding": _counter_delta(after["iobinding"], before["iobinding"], IO_COUNTERS),
        "relpos_slice": _counter_delta(after["relpos_slice"], before["relpos_slice"], SLICE_COUNTERS),
        "rss_mb_before": before.get("rss_mb"), "rss_mb_after": after.get("rss_mb"),
        "peak_rss_mb": after.get("peak_rss_mb"),
    }


# ---------------------------------------------------------------------------
# Pure timing summaries / parity / gate aggregation
# ---------------------------------------------------------------------------
def summarize_requests(requests: Sequence[dict]) -> dict:
    reqs = list(requests)
    by_t: dict[str, dict] = {}
    for req in reqs:
        t = str(int(req["T_total"]))
        ent = by_t.setdefault(t, {"requests": 0, "hits": 0, "misses": 0, "compute_ms": 0.0})
        ent["requests"] += 1
        ent["hits"] += int(bool(req.get("hit")))
        ent["misses"] += int(bool(req.get("miss")))
        ent["compute_ms"] += float(req.get("compute_ms", 0.0))
    for ent in by_t.values():
        ent["compute_ms"] = round(ent["compute_ms"], 6)
    return {
        "requests": len(reqs),
        "hits": sum(1 for r in reqs if r.get("hit")),
        "misses": sum(1 for r in reqs if r.get("miss")),
        "compute_ms": round(math.fsum(float(r.get("compute_ms", 0.0)) for r in reqs), 6),
        "get_wall_ms": round(math.fsum(float(r.get("get_wall_ms", 0.0)) for r in reqs), 6),
        "by_T_total": dict(sorted(by_t.items(), key=lambda kv: int(kv[0]))),
    }


def sum_request_summaries(summaries: Sequence[dict]) -> dict:
    summaries = list(summaries)
    # Reconstructing individual requests is unnecessary; merge the public aggregates directly.
    out = {
        "requests": sum(int(s.get("requests", 0)) for s in summaries),
        "hits": sum(int(s.get("hits", 0)) for s in summaries),
        "misses": sum(int(s.get("misses", 0)) for s in summaries),
        "compute_ms": round(math.fsum(float(s.get("compute_ms", 0.0)) for s in summaries), 6),
        "get_wall_ms": round(math.fsum(float(s.get("get_wall_ms", 0.0)) for s in summaries), 6),
        "by_T_total": {},
    }
    for summary in summaries:
        for t, ent in (summary.get("by_T_total") or {}).items():
            dst = out["by_T_total"].setdefault(
                str(t), {"requests": 0, "hits": 0, "misses": 0, "compute_ms": 0.0},
            )
            for key in ("requests", "hits", "misses"):
                dst[key] += int(ent.get(key, 0))
            dst["compute_ms"] += float(ent.get("compute_ms", 0.0))
    out["by_T_total"] = dict(sorted(out["by_T_total"].items(), key=lambda kv: int(kv[0])))
    for ent in out["by_T_total"].values():
        ent["compute_ms"] = round(ent["compute_ms"], 6)
    return out


def summarize_calls(calls: Sequence[dict]) -> dict:
    calls = list(calls)
    requests = [r for c in calls for r in c.get("linpos_requests", [])]
    return {
        "n_chunks": len(calls),
        "linpos": summarize_requests(requests),
        "linpos_prefix_ms_per_chunk": mtkv._stats_ms([float(c["linpos_prefix_ms"]) for c in calls]),
        "linpos_get_wall_ms_per_chunk": mtkv._stats_ms([float(c.get("linpos_get_wall_ms", 0.0)) for c in calls]),
        "enc_ms_per_chunk": mtkv._stats_ms([float(c["enc_ms"]) for c in calls]),
        "runner_wall_ms_per_chunk": mtkv._stats_ms([float(c["runner_wall_ms"]) for c in calls]),
        "iobinding": {
            k: sum(int((c.get("io_delta") or {}).get(k, 0)) for c in calls) for k in IO_COUNTERS
        },
    }


def _public_call(call: dict) -> dict:
    return {k: copy.deepcopy(v) for k, v in call.items() if k != "frames"}


def _frame_maxabs(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.shape != b.shape:
        return None
    if a.size == 0:
        return 0.0
    value = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return value if math.isfinite(value) else None


def compare_sequences(default: dict, single_max: dict) -> dict:
    """Zero-tolerance comparison of every graph call plus committed token IDs."""
    a_calls = list(default["calls"])
    b_calls = list(single_max["calls"])
    ids_a = [int(x) for x in default["committed_ids"]]
    ids_b = [int(x) for x in single_max["committed_ids"]]
    token_equal = ids_a == ids_b
    token_diffs = abs(len(ids_a) - len(ids_b)) + sum(x != y for x, y in zip(ids_a, ids_b))
    chunks: list[dict] = []
    compared = 0
    maxabs_values: list[float] = []
    for i in range(max(len(a_calls), len(b_calls))):
        if i >= len(a_calls) or i >= len(b_calls):
            chunks.append({"call": i, "core_frame_bit_exact": False, "geometry_equal": False,
                           "reason": "chunk_count_mismatch"})
            continue
        a, b = a_calls[i], b_calls[i]
        geom_keys = (
            "core", "E", "T_total", "past_len", "past_len_after", "emitted_before",
            "emitted_after", "sub_start", "halo_scale", "shape",
        )
        geometry_equal = all(a.get(k) == b.get(k) for k in geom_keys)
        fa, fb = np.asarray(a["frames"]), np.asarray(b["frames"])
        maxabs = _frame_maxabs(fa, fb)
        frame_equal = bool(
            fa.shape == fb.shape and maxabs == 0.0 and np.array_equal(fa, fb)
        )
        if fa.shape == fb.shape:
            compared += 1
        if maxabs is not None:
            maxabs_values.append(float(maxabs))
        saved = float(a["linpos_prefix_ms"]) - float(b["linpos_prefix_ms"])
        chunks.append({
            "call": i,
            "core_frame_bit_exact": frame_equal,
            "geometry_equal": bool(geometry_equal),
            "core_frame_maxabs": maxabs,
            "linpos_prefix_ms_saved": round(saved, 6),
            "default": _public_call(a), "single_max": _public_call(b),
        })
    all_chunks = bool(chunks) and all(
        c.get("core_frame_bit_exact") and c.get("geometry_equal") for c in chunks
    )
    saved_values = [float(c["linpos_prefix_ms_saved"]) for c in chunks if "linpos_prefix_ms_saved" in c]
    return {
        "label": "MEASURED",
        "route": str(default.get("name", "")),
        "exact": bool(all_chunks and token_equal and len(a_calls) == len(b_calls)),
        "core_frames_bit_exact": bool(all_chunks),
        "committed_token_equal": bool(token_equal),
        "committed_pieces_equal": list(default.get("committed_pieces", [])) == list(single_max.get("committed_pieces", [])),
        "n_token_diffs": int(token_diffs),
        "default_token_sha256": _token_sha(ids_a), "single_max_token_sha256": _token_sha(ids_b),
        "default_n_tokens": len(ids_a), "single_max_n_tokens": len(ids_b),
        "default_n_chunks": len(a_calls), "single_max_n_chunks": len(b_calls),
        "n_chunks_compared": int(compared),
        "maxabs_core_frames": max(maxabs_values, default=0.0),
        "linpos_prefix_ms_saved_per_chunk": mtkv._stats_ms(saved_values),
        "chunks": chunks,
    }


def direct_fallback_report(single_max_calls: Sequence[dict], *, t_max: int = T_MAX) -> dict:
    """Prove direct projection from actual LinPos requests, not RelPosSliceCache counters.

    The integrated runner bypasses RelPosSliceCache entirely for T<8/T>T_max, so its
    ``direct_compute`` counter intentionally need not increment on those calls.
    """
    calls = list(single_max_calls)
    violations: list[dict] = []
    small = [c for c in calls if int(c["T_total"]) < 8]
    small_67 = [c for c in small if int(c["T_total"]) in (6, 7)]
    beyond = [c for c in calls if int(c["T_total"]) > int(t_max)]
    for c in small + beyond:
        t = int(c["T_total"])
        reqs = list(c.get("linpos_requests", []))
        direct = len(reqs) == 1 and int(reqs[0]["T_total"]) == t
        if not direct:
            violations.append({"sequence": c.get("sequence"), "call": c.get("call"), "T_total": t,
                               "reason": "required_direct_compute", "requests": reqs})
    # A valid in-range single-max chunk may acquire P_max once, but must never
    # direct-compute its own smaller P_T.  This catches an accidentally disabled arm.
    for c in calls:
        t = int(c["T_total"])
        if not (8 <= t <= int(t_max)):
            continue
        reqs = list(c.get("linpos_requests", []))
        if any(int(r["T_total"]) != int(t_max) for r in reqs) or len(reqs) > 1:
            violations.append({"sequence": c.get("sequence"), "call": c.get("call"), "T_total": t,
                               "reason": "in_range_chunk_bypassed_single_max", "requests": reqs})
    return {
        "ok": not violations,
        "T_total_exercised": sorted({int(c["T_total"]) for c in calls}),
        "T_6_7_exercised": bool(small_67),
        "T_6_7_direct_compute": (all(
            len(c.get("linpos_requests", [])) == 1
            and int(c["linpos_requests"][0]["T_total"]) == int(c["T_total"])
            for c in small_67
        ) if small_67 else None),
        "small_T_exercised": sorted({int(c["T_total"]) for c in small}),
        "beyond_T_max_exercised": sorted({int(c["T_total"]) for c in beyond}),
        "violations": violations,
    }


def geometry_coverage(calls: Sequence[dict]) -> dict:
    calls = list(calls)
    by_route = {}
    for route in ROUTES:
        selected = [c for c in calls if c.get("sequence") == route]
        by_route[route] = {
            "n_chunks": len(selected),
            "E": sorted({int(c["E"]) for c in selected}),
            "past_len": sorted({int(c["past_len"]) for c in selected}),
            "T_total": sorted({int(c["T_total"]) for c in selected}),
        }
    mtkv_E = set(by_route["mtkv"]["E"])
    return {
        "by_route": by_route,
        "warmup_probes_covered": sorted(mtkv_E.intersection({10, 14, 18, 22, 26, 30, 34, 38})),
        "steady_probes_covered": sorted(mtkv_E.intersection({28, 32, 36})),
        "commit_E40_covered": 40 in mtkv_E,
        "past_128_covered": any(int(c["past_len"]) == 128 for c in calls),
        "u24_steady_T168_covered": any(
            c.get("sequence") == "u24" and int(c["T_total"]) == 168 for c in calls
        ),
    }


def _public_route(route: dict) -> dict:
    ids = [int(x) for x in route["committed_ids"]]
    return {
        "name": route["name"], "committed_ids": ids,
        "committed_pieces": list(route.get("committed_pieces", [])),
        "committed_text": str(route.get("committed_text", "")),
        "token_sha256": _token_sha(ids),
        "wall_s": round(float(route["wall_s"]), 6),
        "summary": summarize_calls(route["calls"]),
        "runtime_delta": _runtime_delta(route["runtime_end"], route["runtime_start"]),
        "runtime_end": route["runtime_end"],
    }


def summarize_arm(name: str, routes: Sequence[dict]) -> dict:
    public_routes = [_public_route(r) for r in routes]
    calls = [c for route in routes for c in route["calls"]]
    summary = summarize_calls(calls)
    runtime_start = routes[0]["runtime_start"]
    runtime_end = routes[-1]["runtime_end"]
    return {
        "name": name, "label": "MEASURED",
        "wall_s": round(math.fsum(float(r["wall_s"]) for r in routes), 6),
        "summary": summary,
        "routes": {r["name"]: r for r in public_routes},
        "runtime_delta": _runtime_delta(runtime_end, runtime_start),
        "runtime_end": runtime_end,
    }


def aggregate_arm(rows: Sequence[dict], arm: str) -> dict:
    selected = [r["arms"][arm] for r in rows]
    route_summaries = [a["routes"][route]["summary"] for a in selected for route in ROUTES]
    linpos = sum_request_summaries([s["linpos"] for s in route_summaries])
    return {
        "label": "MEASURED" if selected else "NOT_MEASURED",
        "n_utterances": len(selected),
        "n_chunks": sum(int(a["summary"]["n_chunks"]) for a in selected),
        "wall_s": round(math.fsum(float(a["wall_s"]) for a in selected), 6),
        "linpos": linpos,
        "iobinding": {
            k: sum(int(a["summary"]["iobinding"].get(k, 0)) for a in selected) for k in IO_COUNTERS
        },
        "rss_mb_after_mean": (
            round(float(np.mean([a["runtime_end"]["rss_mb"] for a in selected
                                 if a["runtime_end"].get("rss_mb") is not None])), 3)
            if any(a["runtime_end"].get("rss_mb") is not None for a in selected) else None
        ),
        "peak_rss_mb": max(
            (float(a["runtime_end"]["peak_rss_mb"]) for a in selected
             if a["runtime_end"].get("peak_rss_mb") is not None), default=None,
        ),
    }


def aggregate_rows(rows: Sequence[dict], args, runtime: dict, *, lock_wait_s: float = 0.0,
                   run_rows: int = 0) -> dict:
    """Mirror mtkv_proto.new_result_schema and derive the strict parity verdict."""
    rows = sorted(list(rows), key=lambda r: str(r.get("key", "")))
    comparisons = [r["comparisons"][route] for r in rows for route in ROUTES]
    core_exact = bool(comparisons) and all(bool(c["core_frames_bit_exact"]) for c in comparisons)
    token_equal = bool(comparisons) and all(bool(c["committed_token_equal"]) for c in comparisons)
    direct_ok = bool(rows) and all(bool(r["direct_fallback"]["ok"]) for r in rows)
    exact = bool(comparisons) and all(bool(c["exact"]) for c in comparisons) and direct_ok
    if not rows or not comparisons:
        verdict, why = "DIAGNOSTIC", "no completed utterance comparisons"
    elif not core_exact:
        verdict, why = "FAIL", "one or more core-frame chunks were not bit-exact / geometry-identical"
    elif not token_equal:
        verdict, why = "FAIL", "one or more committed token streams differed"
    elif not direct_ok:
        verdict, why = "FAIL", "T<8/T>T_max direct-compute or in-range single-max protocol violation"
    else:
        verdict, why = "PASS", "every chunk maxabs=0.0 and geometry/token identical; direct fallback verified"

    audio_s = math.fsum(float(r.get("dur_s", 0.0)) for r in rows)
    arms = {arm: aggregate_arm(rows, arm) for arm in ARMS}
    base_misses = int(arms["default"]["linpos"]["misses"])
    opt_misses = int(arms["single_max"]["linpos"]["misses"])
    eliminated = base_misses - opt_misses
    saved_chunks = [
        float(chunk["linpos_prefix_ms_saved"])
        for comparison in comparisons for chunk in comparison["chunks"]
        if "linpos_prefix_ms_saved" in chunk
    ]
    default_compute = float(arms["default"]["linpos"]["compute_ms"])
    opt_compute = float(arms["single_max"]["linpos"]["compute_ms"])
    coverage_calls = [
        chunk[arm]
        for r in rows for route in ROUTES
        for chunk in r["comparisons"][route]["chunks"] if "default" in chunk and "single_max" in chunk
        for arm in ("default",)
    ]
    coverage = geometry_coverage(coverage_calls)
    maxabs = max((float(c["maxabs_core_frames"]) for c in comparisons), default=0.0)
    all_enc_ms = [
        float(chunk[arm]["enc_ms"])
        for c in comparisons for chunk in c["chunks"] if "default" in chunk and "single_max" in chunk
        for arm in ARMS
    ]
    enc_stats = mtkv._stats_ms(all_enc_ms)
    wall_s = math.fsum(float(arms[arm]["wall_s"]) for arm in ARMS)
    result = mtkv.new_result_schema(
        experiment_id=EXPERIMENT_ID, track="A",
        config={
            "q_tick": 4, "q_commit": CORE_Q, "a_commit": LOOKAHEAD, "a_min": 6,
            "L": SNAP_WINDOW, "W": SNAP_WINDOW, "normalizer": "running+mtkv_two_view",
            "boundary_fix": "mean_halo_probe_zero_pad_commit", "rescue": "off", "final_pass": "off",
            "graph_opts": list(GRAPH_OPTS), "routes": list(ROUTES),
            "relpos_single_max_arms": {"default": False, "single_max": True},
            "relpos_T_max": T_MAX, "independent_cold_encoder_sessions": True,
            "preview_mode": str(args.preview_mode),
        },
        dataset={"name": str(args.datasets), "n_utts": len(rows), "audio_s": round(audio_s, 3),
                 "scorer": "parity_only"},
        runtime=runtime,
        notes=("MEASURED sequential default then single_max; per-chunk LinPos savings are prefix compute times, "
               "not whole-encoder speedup. IOBinding (E,T_total) slot rebuilds are independent. "
               "Default-off implementation; PASS is not a default-on/promotion decision. "
               f"run_rows={int(run_rows)} resumed_rows={len(rows)-int(run_rows)}"),
    )
    result["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    result["accuracy"]["commit_exact_vs_u24"] = exact
    result["compute"].update({
        "chunk_ms_mean": enc_stats["mean"], "chunk_ms_p50": enc_stats["p50"],
        "chunk_ms_p95": enc_stats["p95"], "chunk_ms_max": enc_stats["max"],
        "peak_rss_mb": max((a["peak_rss_mb"] for a in arms.values() if a["peak_rss_mb"] is not None),
                           default=None),
        "steady_rss_mb": round(float(np.mean([a["rss_mb_after_mean"] for a in arms.values()
                                              if a["rss_mb_after_mean"] is not None])), 3)
                         if any(a["rss_mb_after_mean"] is not None for a in arms.values()) else None,
        "cold_start_s": runtime.get("cold_start_s"),
    })
    result["gate_verdict"] = verdict
    result["diagnostics"] = {
        "label": "MEASURED" if rows else "NOT_MEASURED",
        "why_verdict": why, "lock_wait_s": round(float(lock_wait_s), 3),
        "n_utterances": len(rows), "n_route_comparisons": len(comparisons),
        "n_chunks_compared": sum(int(c["n_chunks_compared"]) for c in comparisons),
        "maxabs_core_frames": maxabs,
        "every_chunk_bit_exact": core_exact, "committed_token_streams_equal": token_equal,
        "direct_fallback_ok": direct_ok,
        "T_6_7_exercised": any(r["direct_fallback"]["T_6_7_exercised"] for r in rows),
        "T_6_7_direct_compute": (
            all(r["direct_fallback"]["T_6_7_direct_compute"] is not False for r in rows)
            if any(r["direct_fallback"]["T_6_7_exercised"] for r in rows) else None
        ),
        "coverage": coverage, "arms": arms,
        "prefix_miss_elimination": {
            "label": "MEASURED" if rows else "NOT_MEASURED",
            "default_misses": base_misses, "single_max_misses": opt_misses,
            "misses_eliminated": int(eliminated),
            "elimination_percent": round(100.0 * eliminated / base_misses, 6) if base_misses else None,
        },
        "linpos_prefix_ms_saved": {
            "label": "MEASURED" if rows else "NOT_MEASURED",
            "default_compute_ms": round(default_compute, 6),
            "single_max_compute_ms": round(opt_compute, 6),
            "total_ms_saved": round(default_compute - opt_compute, 6),
            "per_chunk_ms_saved": mtkv._stats_ms(saved_chunks),
            "definition": "default arm per-call LinPos prefix compute_ms minus single_max arm per-call compute_ms",
        },
        "iobinding_notes": ("IOBinding output OrtValue slots remain keyed by (E,T_total) with max_keys=2; "
                            "RelPos single-max does not eliminate those builds/evictions. Partial E<Q tails use plain session.run."),
        "wall_s_all_four_passes": round(wall_s, 6),
        "timing_order": list(ARMS),
    }
    result["rows"] = rows
    return result


# ---------------------------------------------------------------------------
# Locked ORT execution
# ---------------------------------------------------------------------------
def run_mtkv_sequence(arm: Arm, raw_mel: np.ndarray, *, key: str, preview_mode: str) -> dict:
    enc = arm.encoder
    enc.begin_sequence("mtkv")
    runtime_start = _runtime_snapshot(arm)
    engine = mtkv.MTKVEngine(
        enc, arm.tdt_decoder, q_tick=4, q_commit=CORE_Q, a_commit=LOOKAHEAD, a_min=6,
        preview_mode=preview_mode, keep_commit_frames=False,
    )
    t0 = time.perf_counter()
    row = engine.run_utterance(raw_mel, key=key)
    wall_s = time.perf_counter() - t0
    return {
        "name": "mtkv", "calls": enc.observations,
        "committed_ids": list(row["committed_ids"]),
        "committed_pieces": list(row["committed_pieces"]),
        "committed_text": str(row["committed_text"]),
        "wall_s": wall_s, "runtime_start": runtime_start, "runtime_end": _runtime_snapshot(arm),
    }


def run_u24_sequence(arm: Arm, raw_mel: np.ndarray) -> dict:
    """U24 steady/tail pass using the arm's instrumented encoder (not the baseline constructor)."""
    enc = arm.encoder
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    enc.begin_sequence("u24")
    runtime_start = _runtime_snapshot(arm)
    t0 = time.perf_counter()
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(CORE_Q, LOOKAHEAD)
    normed = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    mel = normed if not tail.shape[1] else np.ascontiguousarray(np.concatenate([normed, tail], axis=1))
    enc.reset()
    enc.conv_halo = "none"
    enc.set_chunk_halo_policy(None)
    chunks = list(enc.feed_mel(mel)) + list(enc.finish())
    tdt = se.IncrementalTDT(arm.tdt_decoder)
    tdt.reset()
    ids: list[int] = []
    pieces: list[str] = []
    for ch in chunks:
        for rec in tdt.feed(ch.frames):
            ids.append(int(rec["token"]))
            pieces.append(str(rec["piece"]))
    if len(chunks) != len(enc.observations):
        raise RuntimeError(f"U24 observation mismatch: {len(chunks)} chunks vs {len(enc.observations)} observations")
    return {
        "name": "u24", "calls": enc.observations, "committed_ids": ids, "committed_pieces": pieces,
        "committed_text": se.TDTDecoder.pieces_to_text(pieces),
        "wall_s": time.perf_counter() - t0,
        "runtime_start": runtime_start, "runtime_end": _runtime_snapshot(arm),
    }


def run_paired_item(default: Arm, single_max: Arm, dataset: str, item: dict, args) -> dict:
    key = str(item["key"])
    raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
    # Keep each route's calls before the next route resets the observation list.
    route_results: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    arm_public: dict[str, dict] = {}
    for arm in (default, single_max):
        routes = [
            run_mtkv_sequence(arm, raw, key=key, preview_mode=args.preview_mode),
            run_u24_sequence(arm, raw),
        ]
        route_results[arm.name] = {r["name"]: r for r in routes}
        arm_public[arm.name] = summarize_arm(arm.name, routes)
    comparisons = {
        route: compare_sequences(route_results["default"][route], route_results["single_max"][route])
        for route in ROUTES
    }
    optimized_calls = [c for route in ROUTES for c in route_results["single_max"][route]["calls"]]
    default_calls = [c for route in ROUTES for c in route_results["default"][route]["calls"]]
    fallback = direct_fallback_report(optimized_calls)
    exact = all(c["exact"] for c in comparisons.values()) and fallback["ok"]
    return {
        "key": row_id(dataset, key), "item_key": key, "dataset": dataset,
        "dur_s": float(item.get("dur_s") or raw.shape[1] / 100.0),
        "raw_mel_frames": int(raw.shape[1]), "label": "MEASURED", "exact": bool(exact),
        "comparisons": comparisons, "direct_fallback": fallback,
        "coverage": geometry_coverage(default_calls), "arms": arm_public,
    }


def _checkpoint_signature(args, datasets: Sequence[str], work: Sequence[tuple[str, dict]]) -> dict:
    return {
        "schema": SIGNATURE_SCHEMA, "experiment_id": EXPERIMENT_ID,
        "datasets": list(datasets), "keys": [row_id(ds, str(it["key"])) for ds, it in work],
        "threads": int(args.threads), "graph_opts": list(GRAPH_OPTS),
        "core_q": CORE_Q, "lookahead": LOOKAHEAD, "L": SNAP_WINDOW, "W": SNAP_WINDOW,
        "T_max": T_MAX, "preview_mode": str(args.preview_mode), "routes": list(ROUTES),
        "arm_order": list(ARMS), "independent_cold_encoder_sessions": True,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        datasets, keys = validate_args(args)
        work = load_work_items(args, datasets, keys)
    except Exception as e:  # noqa: BLE001
        print(f"[exp1d] argument/dataset error: {e}", file=sys.stderr)
        return 1
    audio_s = math.fsum(float(it.get("dur_s") or np.asarray(it["raw_mel"]).shape[1] / 100.0) for _ds, it in work)
    print(f"[exp1d] selected n={len(work)} datasets={datasets} audio_s={audio_s:.2f}", flush=True)
    if args.dry_run:
        for ds, item in work:
            print(f"  {row_id(ds, str(item['key']))}: raw_mel={np.asarray(item['raw_mel']).shape} "
                  f"dur_s={item.get('dur_s')}", flush=True)
        return 0

    ckpt = None
    done: dict[str, dict] = {}
    if args.ckpt_dir:
        try:
            ckpt = mtkv.Checkpoint(Path(args.ckpt_dir), _checkpoint_signature(args, datasets, work))
            done = ckpt.load_rows()
        except Exception as e:  # noqa: BLE001
            print(f"[exp1d] checkpoint error: {e}", file=sys.stderr)
            return 1
    pending = [(ds, it) for ds, it in work if row_id(ds, str(it["key"])) not in done]
    print(f"[exp1d] pending={len(pending)} resumed={len(done)} output={args.out_json}", flush=True)

    runtime = {
        "threads": int(args.threads), "ort_version": mtkv._ort_version(), "cpu": mtkv._cpu_name(),
        "cold_start_s": None,
    }
    lock_wait_s = 0.0
    rows_run = 0
    try:
        # The only lock acquisition in this module. Dataset loading/dry-run/tests never enter here.
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s = lock.wait_s
            default = build_arm("default", args, relpos_single_max=False)
            single_max = build_arm("single_max", args, relpos_single_max=True)
            runtime["cold_start_s"] = round(default.build_s + single_max.build_s, 3)
            runtime["build_s_by_arm"] = {"default": round(default.build_s, 3),
                                         "single_max": round(single_max.build_s, 3)}
            runtime["rss_mb_after_build"] = mtkv._rss_mb()
            runtime["peak_rss_mb_after_build"] = mtkv._peak_rss_mb()
            for index, (ds, item) in enumerate(pending, 1):
                rid = row_id(ds, str(item["key"]))
                t0 = time.perf_counter()
                row = run_paired_item(default, single_max, ds, item, args)
                if ckpt is not None:
                    ckpt.append(row)
                done[rid] = row
                rows_run += 1
                misses = {arm: row["arms"][arm]["summary"]["linpos"]["misses"] for arm in ARMS}
                prefix_ms = {arm: row["arms"][arm]["summary"]["linpos"]["compute_ms"] for arm in ARMS}
                print(f"[exp1d] {index}/{len(pending)} {rid}: exact={row['exact']} "
                      f"maxabs={max(c['maxabs_core_frames'] for c in row['comparisons'].values())} "
                      f"misses={misses} prefix_ms={prefix_ms} wall={time.perf_counter()-t0:.2f}s", flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

    result = aggregate_rows(list(done.values()), args, runtime, lock_wait_s=lock_wait_s, run_rows=rows_run)
    if args.ckpt_dir:
        result["ckpt_dir"] = str(args.ckpt_dir)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=mtkv._json_default), encoding="utf-8")
    print(f"[exp1d] wrote {out} verdict={result['gate_verdict']} "
          f"miss_elimination={result['diagnostics']['prefix_miss_elimination']}", flush=True)
    return 0 if result["gate_verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
