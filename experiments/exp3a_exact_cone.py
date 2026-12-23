#!/usr/bin/env python3
"""Exp 3A: exact 24-layer conv-cone streaming geometry harness.

Geometries (L=W=128, aligned RunningNormalizer, zero right-pad, rescue/final-pass off):
  * Q32/A96 (E=128, steady T_total=256): full conv-cone arm and plan RTF gate;
  * Q16/A96 (E=112, steady T_total=240): Doc 02 U5 diagnostic arm;
  * Q24/A48 (E=72, steady T_total=200): cheaper partial-cone comparator (NOT exact);
  * Q16/A24 (E=40, steady T_total=168): U24 paired control.

Only a distinct *Q* requires a distinct patched graph: ``lookahead_q`` is baked into
``conv_state_next = Slice(conv_in, [Q:Q+4])`` and the runner checks the session's Q tag.
A is dynamic.  Nevertheless this harness uses a separate cache subdirectory per named
geometry (default ``wave15/exp3a_onnx_cache/<geometry>``) to isolate artifacts and make
disk use auditable.  Every graph build is preceded by a >=1.2 GiB free-space preflight.

The default LinPos pin pattern is deliberately replaced.  Q24/A48's steady T_total=200
is not on its E+kQ pin grid (72,96,...,192), and pinning every ramp value at A96 wastes
hundreds of MB.  We disable pins, keep one tail entry, and pre-populate the existing
bit-exact single-max RelPosSliceCache at T_max=W+Q+A with one materialized slice.

No ORT/model import or inference occurs at module import, --check-env, --dry-run, or in
unit tests.  Real runs hold heavy_eval.lock for all encoder/decoder sessions.  Checkpoints
are per dataset/clip/geometry and resume by a signature-guarded JSONL.  --with-offline adds
whole-file single_shot_encode + batch_tdt on the *same aligned-running normalized mel*,
plus committed-core hidden cosine/rel-L2 and exact-token comparisons.  This intentionally
isolates geometry from the full-Libri utterance-normalized offline anchor.

Gate semantics are scoped to the selected clips.  In particular, 0 collapses on the two
known clips is not represented as the plan's full 0/47 result, and a subset is never
represented as full Libri90/Earnings22 evidence.  Missing required evidence => DIAGNOSTIC;
measured violations => KILL; all applicable evidence passing => PASS.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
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
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402

HeavyLock = mtkv.HeavyLock
CANARY_12 = mtkv.CANARY_12
MIN_FREE_BYTES = int(math.ceil(1.2 * 1024**3))
WER_DRIFT_LIMIT_PP = 0.08
OFFLINE_GAP_LIMIT_PP = 0.08
FINAL_COS_LIMIT = 0.96
KNOWN_COLLAPSE_IDENTITIES = frozenset((("test-other", 1455), ("test-clean", 1790)))
KNOWN_COLLAPSE_KEYS = frozenset(("known:1455", "known:1790", "test-clean_long:1790"))
EXPERIMENT_ID = "exp3a_exact_cone_spine"


@dataclass(frozen=True)
class GeometrySpec:
    name: str
    core_q: int
    lookahead: int
    role: str = "variant"             # variant | control
    rtf_ceiling: Optional[float] = None
    rtf_gate_source: str = ""

    @property
    def E(self) -> int:
        return int(self.core_q + self.lookahead)

    @property
    def T_max(self) -> int:
        return int(128 + self.E)

    @property
    def full_24_layer_cone(self) -> bool:
        return bool(self.lookahead >= 4 * se.NL)

    @property
    def clean_conv_layers(self) -> int:
        return int(min(se.NL, self.lookahead // 4))

    @property
    def control(self) -> bool:
        return self.role == "control"


GEOMETRIES = {
    "q32a96": GeometrySpec("q32a96", 32, 96, rtf_ceiling=0.24,
                           rtf_gate_source="PLAN_PASS: Q32/A96 enc_rtf <= 0.24 on i3"),
    "q16a96": GeometrySpec("q16a96", 16, 96, rtf_ceiling=0.36,
                           rtf_gate_source="PLAN_DERIVED_BUDGET: Q16/A96 enc RTF 0.314..0.360"),
    "q24a48": GeometrySpec("q24a48", 24, 48, rtf_ceiling=0.156,
                           rtf_gate_source="PLAN_DERIVED_BUDGET: Q24/A48 enc RTF 0.144..0.156"),
    "u24": GeometrySpec("u24", 16, 24, role="control"),
}
DEFAULT_GEOMETRIES = tuple(GEOMETRIES)


# ---------------------------------------------------------------------------
# Pure geometry / normalizer / graph-cache validation
# ---------------------------------------------------------------------------
def parse_geometries(value: str | Sequence[str]) -> list[GeometrySpec]:
    names = ([x.strip().lower() for x in value.split(",") if x.strip()] if isinstance(value, str)
             else [str(x).strip().lower() for x in value if str(x).strip()])
    if not names:
        raise ValueError("at least one geometry is required")
    unknown = [x for x in names if x not in GEOMETRIES]
    if unknown:
        raise ValueError(f"unknown geometries {unknown}; choose from {list(GEOMETRIES)}")
    if len(set(names)) != len(names):
        raise ValueError("duplicate geometries")
    return [GEOMETRIES[x] for x in names]


def normalizer_release_deltas(core_q: int, lookahead: int, *, n_chunks: int = 16) -> list[int]:
    """Return release-minus-required mel frames at each full-window threshold.

    Zero is the required alignment condition.  This uses the production strict
    ``_next_boundary(end-1)`` helper, not a reimplementation of its schedule.
    """
    q, a = int(core_q), int(lookahead)
    if int(n_chunks) < 1:
        raise ValueError("n_chunks must be >= 1")
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(q, a)
    out = []
    for c in range(int(n_chunks)):
        end = se.SUBSAMPLE * ((c + 1) * q + a)
        out.append(int(norm._next_boundary(end - 1) - end))
    return out


def linpos_full_bytes(T_total: int) -> int:
    """Bytes for all 24 float32 linpos_pt arrays at one T_total."""
    t = int(T_total)
    if t < 1:
        raise ValueError("T_total must be >= 1")
    return int(se.NL * 8 * 128 * (2 * t - 1) * np.dtype(np.float32).itemsize)


def default_pin_grid(spec: GeometrySpec) -> list[int]:
    return list(range(spec.E, spec.T_max + 1, int(spec.core_q)))


def whole_file_feasibility(T_new: int) -> dict:
    t = int(T_new)
    ok = bool(1 <= t <= se.LINPOS_MAX_T_TOTAL)
    return {"T_new": t, "ok": ok, "max_T_total": int(se.LINPOS_MAX_T_TOTAL),
            "reason": (None if ok else f"whole-file T_new={t} outside 1..{se.LINPOS_MAX_T_TOTAL}; "
                       "LinPosCache.get_with_timing refuses it")}


def validate_geometry(spec: GeometrySpec, *, n_chunks: int = 16) -> dict:
    """Fail closed on alignment/cache infeasibility; return JSON-safe evidence."""
    deltas = normalizer_release_deltas(spec.core_q, spec.lookahead, n_chunks=n_chunks)
    if any(d != 0 for d in deltas):
        raise ValueError(f"{spec.name}: normalizer release misalignment: {deltas}")
    bounds, base, block = se.RunningNormalizer.geometry_schedule(spec.core_q, spec.lookahead)
    if spec.T_max > se.LINPOS_MAX_T_TOTAL:
        raise ValueError(f"{spec.name}: streaming T_max={spec.T_max} exceeds LINPOS_MAX_T_TOTAL="
                         f"{se.LINPOS_MAX_T_TOTAL}")
    if spec.T_max < 8:
        raise ValueError(f"{spec.name}: T_max={spec.T_max} below single-max bit-exact floor 8")
    if spec.core_q < 1 or spec.lookahead < se.MIN_SAFE_LOOKAHEAD:
        raise ValueError(f"{spec.name}: Q/A fails runner safety domain")
    pins = default_pin_grid(spec)
    steady = spec.T_max
    return {
        "name": spec.name, "Q": spec.core_q, "A": spec.lookahead, "E": spec.E,
        "L": 128, "W": 128, "steady_T_total": steady, "T_max": steady,
        "max_T_total_supported": int(se.LINPOS_MAX_T_TOTAL),
        "normalizer": {
            "early_boundaries": list(bounds), "base": int(base), "block": int(block),
            "delta_norm": deltas, "delta_norm_max_abs": max(abs(x) for x in deltas),
            "first_full_window_audio_s": round(spec.E * se.FRAME_S, 3),
            "steady_cadence_s": round(spec.core_q * se.FRAME_S, 3),
        },
        "conv_cone": {
            "full_24_layer_exact": spec.full_24_layer_cone,
            "clean_layers_from_input": spec.clean_conv_layers,
            "required_A_for_24_layers": 4 * se.NL,
            "note": ("A>=96 makes every core row conv-path exact on full-lookahead windows; "
                     "attention, W=128 left truncation, running normalization and per-window int8 "
                     "re-latticing still prevent a claim of whole-model bit-exactness."),
        },
        "graph": {
            "lookahead_q": spec.core_q,
            "distinct_graph_required_for_distinct_Q": True,
            "distinct_graph_required_for_distinct_A": False,
            "graph_opts": list(se.DEFAULT_GRAPH_OPTS),
            "cache_dir": str(geometry_cache_dir(WAVE15 / "exp3a_onnx_cache", spec)),
        },
        "linpos_policy": {
            "mode": "single_max", "pin_base": None, "pin_mod": None, "tail_lru": 1, "slice_lru": 1,
            "default_pin_grid": pins, "steady_T_total_on_default_pin_grid": steady in pins,
            "single_max_bytes": linpos_full_bytes(steady),
            "single_max_mb": round(linpos_full_bytes(steady) / 1e6, 3),
            "steady_used_slice_bytes": int(
                se.NL * 8 * 128 * (steady + spec.E - 1) * np.dtype(np.float32).itemsize),
        },
    }


def geometry_cache_dir(root: str | Path, spec: GeometrySpec) -> Path:
    """One auditable cache directory per named geometry (graph itself is Q-keyed)."""
    return Path(root) / spec.name


def graph_cache_contract(source: str | Path, cache_root: str | Path) -> dict:
    """Expose the production Q-keyed filename behavior without building ONNX."""
    src = Path(source)
    a16 = se._cache_file(geometry_cache_dir(cache_root, GEOMETRIES["q16a96"]), 16, src, se.DEFAULT_GRAPH_OPTS)
    a32 = se._cache_file(geometry_cache_dir(cache_root, GEOMETRIES["q32a96"]), 32, src, se.DEFAULT_GRAPH_OPTS)
    return {
        "q16_file": str(a16), "q32_file": str(a32), "q_changes_filename": a16.name != a32.name,
        "evidence": ("_build_patched_model_ex initializes convsub/state_starts=[lookahead_q] and "
                     "state_ends=[lookahead_q+4]; StatefulParakeetEncoder rejects built_q != core_q. "
                     "A is not a cache-key argument."),
    }


# ---------------------------------------------------------------------------
# Disk preflight (pure/injectable for tests)
# ---------------------------------------------------------------------------
class DiskPreflightError(RuntimeError):
    pass


def _existing_parent(path: Path) -> Path:
    p = Path(path).expanduser().resolve()
    if p.exists() and p.is_file():
        p = p.parent
    while not p.exists():
        nxt = p.parent
        if nxt == p:
            break
        p = nxt
    return p


def disk_space_preflight(path: str | Path, *, min_free_bytes: int = MIN_FREE_BYTES,
                         usage=shutil.disk_usage) -> dict:
    """Return free-space evidence; raise DiskPreflightError below the hard floor."""
    required = int(min_free_bytes)
    if required < MIN_FREE_BYTES:
        raise ValueError(f"Exp 3A minimum cannot be lowered below {MIN_FREE_BYTES} bytes (1.2 GiB)")
    target = Path(path)
    probe = _existing_parent(target)
    free = int(usage(str(probe)).free)
    report = {"path": str(target), "probe_path": str(probe), "free_bytes": free,
              "required_free_bytes": required, "free_gib": round(free / 1024**3, 4), "ok": free >= required}
    if free < required:
        raise DiskPreflightError(
            f"disk preflight refused Exp 3A: {probe} has {free / 1024**3:.3f} GiB free; "
            f"requires >= {required / 1024**3:.3f} GiB before building {target}")
    return report


# ---------------------------------------------------------------------------
# Pure metrics / normalization / hidden comparison
# ---------------------------------------------------------------------------
def normalized_running_mel(raw_mel: np.ndarray, spec: GeometrySpec) -> np.ndarray:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw_mel must be [128,n], got {raw.shape}")
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(spec.core_q, spec.lookahead)
    body = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    out = body if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([body, tail], axis=1))
    if out.shape != raw.shape:
        raise RuntimeError(f"normalized shape {out.shape} != raw {raw.shape}")
    return np.ascontiguousarray(out)


def _raw_core_max(raw: np.ndarray, pos_core: int, core: int) -> Optional[float]:
    lo = int(pos_core)
    hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(core))
    return float(np.max(raw[:, lo:hi])) if hi > lo else None


def hidden_cosine_rel_l2(stream_frames: np.ndarray, whole_frames: np.ndarray) -> dict:
    """Aligned final-hidden cosine, relative L2 and max-abs summaries (float64 math)."""
    a = np.asarray(stream_frames, dtype=np.float32)
    b = np.asarray(whole_frames, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.shape[0] < 1:
        raise ValueError(f"hidden arrays must be aligned non-empty [T,D], got {a.shape}/{b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite hidden values")
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    an, bn = np.linalg.norm(a64, axis=1), np.linalg.norm(b64, axis=1)
    den = an * bn
    cosine = np.zeros_like(den)
    np.divide(np.sum(a64 * b64, axis=1), den, out=cosine, where=den > 0)
    cosine[(an == 0) & (bn == 0)] = 1.0
    diff = a64 - b64
    rel = np.linalg.norm(diff, axis=1) / np.maximum(bn, 1e-12)
    return {
        "n_rows": int(a.shape[0]), "cosine_mean": float(np.mean(cosine)),
        "cosine_min": float(np.min(cosine)), "rel_l2_mean": float(np.mean(rel)),
        "rel_l2_max": float(np.max(rel)), "max_abs": float(np.max(np.abs(diff))),
    }


def pool_hidden_metrics(metrics: Sequence[Optional[dict]]) -> dict:
    valid = [m for m in metrics if m and int(m.get("n_rows", 0)) > 0]
    n = sum(int(m["n_rows"]) for m in valid)
    if not n:
        return {"n_rows": 0, "cosine_mean": None, "cosine_min": None,
                "rel_l2_mean": None, "rel_l2_max": None, "max_abs": None}
    return {
        "n_rows": int(n),
        "cosine_mean": float(sum(m["cosine_mean"] * m["n_rows"] for m in valid) / n),
        "cosine_min": float(min(m["cosine_min"] for m in valid)),
        "rel_l2_mean": float(sum(m["rel_l2_mean"] * m["n_rows"] for m in valid) / n),
        "rel_l2_max": float(max(m["rel_l2_max"] for m in valid)),
        "max_abs": float(max(m["max_abs"] for m in valid)),
    }


def chunk_metrics(chunks: Sequence[dict]) -> dict:
    joins = sum(int(c.get("n_joins", 0)) for c in chunks)
    blanks = sum(int(c.get("n_blank_joins", 0)) for c in chunks)
    tokens = sum(int(c.get("n_tokens", 0)) for c in chunks)
    zero = sum(1 for c in chunks if int(c.get("n_tokens", 0)) == 0)
    speech_zero = sum(1 for c in chunks if c.get("speech_active") and int(c.get("n_tokens", 0)) == 0)
    run = max_run = 0
    for c in chunks:
        run = run + 1 if c.get("speech_active") and int(c.get("n_tokens", 0)) == 0 else 0
        max_run = max(max_run, run)
    pb_n = sum(int(c.get("n_joins", 0)) for c in chunks if c.get("p_blank_mean") is not None)
    pb_sum = sum(float(c["p_blank_mean"]) * int(c.get("n_joins", 0))
                 for c in chunks if c.get("p_blank_mean") is not None)
    return {
        "n_chunks": len(chunks), "n_tokens": int(tokens), "n_joins": int(joins),
        "n_blank_joins": int(blanks), "blank_join_fraction": round(blanks / joins, 8) if joins else None,
        "tokens_per_chunk": round(tokens / len(chunks), 6) if chunks else None,
        "zero_token_chunks": int(zero), "speech_active_zero_token_chunks": int(speech_zero),
        "max_speech_active_zero_run": int(max_run),
        "p_blank_mean_join_weighted": round(pb_sum / pb_n, 8) if pb_n else None,
    }


def collapse_fields(chunks: Sequence, text: str) -> dict:
    detector = se.CollapseDetector()
    for ch in chunks:
        detector.update(ch)
    detector.finish(chunks)
    empty = not bool((text or "").strip())
    loop = bool(mtkv._count_loop_4gram(text or ""))
    reasons = []
    if detector.alert is not None:
        reasons.append(str(detector.alert.get("reason", "detector")))
    if empty:
        reasons.append("empty")
    if loop:
        reasons.append("loop_4gram")
    return {"collapse_flagged": detector.alert is not None, "collapse_alert": copy.deepcopy(detector.alert),
            "collapse_cancelled": detector.cancelled_alert is not None,
            "cancelled_alert": copy.deepcopy(detector.cancelled_alert),
            "collapsed": bool(reasons), "empty": empty, "loop_4gram": loop,
            "collapse_reasons": reasons}


def _wer_percent(w: Optional[dict]) -> Optional[float]:
    if not w:
        return None
    words = int(w.get("words", 0))
    return 100.0 * (int(w.get("edits", 0)) + int(w.get("penalty", 0))) / words if words else None


def pooled_wer(rows: Sequence[dict], field: str = "committed_wer") -> Optional[float]:
    edits = sum(int((r.get(field) or {}).get("edits", 0)) for r in rows)
    penalty = sum(int((r.get(field) or {}).get("penalty", 0)) for r in rows)
    words = sum(int((r.get(field) or {}).get("words", 0)) for r in rows)
    return round(100.0 * (edits + penalty) / words, 6) if words else None


def _stats(vals: Sequence[float]) -> dict:
    xs = sorted(float(x) for x in vals if x is not None and math.isfinite(float(x)))
    if not xs:
        return {"mean": None, "p50": None, "p95": None, "max": None, "n": 0}
    pick = lambda q: xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]
    return {"mean": round(float(np.mean(xs)), 6), "p50": round(pick(0.5), 6),
            "p95": round(pick(0.95), 6), "max": round(max(xs), 6), "n": len(xs)}


def _identity(row: dict) -> tuple[str, int]:
    try:
        return str(row.get("set")), int(row.get("idx"))
    except (TypeError, ValueError):
        return str(row.get("key")), -1


def is_known_collapse_row(row: dict) -> bool:
    return str(row.get("key")) in KNOWN_COLLAPSE_KEYS or _identity(row) in KNOWN_COLLAPSE_IDENTITIES


# ---------------------------------------------------------------------------
# ORT-only execution (called below HeavyLock, never by unit tests)
# ---------------------------------------------------------------------------
def configure_single_max_relpos(enc, spec: GeometrySpec) -> dict:
    """Disable ramp pins and install one P_max + one materialized used slice."""
    cache = enc.linpos_cache
    if cache is None or not enc.linpos_pretransposed or not enc._relpos_single_max:
        raise RuntimeError("Exp 3A requires linpos_cache+linpos_pt and relpos_single_max=True")
    cache.set_pin_policy(None, None)
    cache.max_tail_entries = 1
    pmax, prefix_s = cache.get_with_timing(spec.T_max)
    enc._relpos_slice_cache = se.RelPosSliceCache(pmax, max_entries=1)
    return {"prefix_warm_s": float(prefix_s), "T_max": int(spec.T_max),
            "P_max_bytes": int(enc._relpos_slice_cache.max_buffer_bytes)}


def run_streaming_row(session, enc, tdt_decoder: se.TDTDecoder, raw_mel: np.ndarray,
                      spec: GeometrySpec, *, key: str, ref: str, dur_s: float,
                      with_offline: bool, wn=None) -> dict:
    """Run one committed stream; optional same-normalizer whole-file comparison."""
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    wall0 = time.perf_counter()
    norm_mel = normalized_running_mel(raw, spec)
    t_expected = (int(norm_mel.shape[1]) + se.SUBSAMPLE - 1) // se.SUBSAMPLE
    if with_offline:
        feasible = whole_file_feasibility(t_expected)
        if not feasible["ok"]:
            raise ValueError(f"{key}: {feasible['reason']}")
    enc.reset()
    enc.conv_halo = "none"
    enc.set_chunk_halo_policy(None)
    chunks = list(enc.feed_mel(norm_mel)) + list(enc.finish())
    tdt = se.IncrementalTDT(tdt_decoder, collect_join_stats=True)
    detector_chunks = []
    chunk_rows = []
    stream_frames = []
    enc_s = dec_s = 0.0
    n_full = 0
    for ch in chunks:
        dec0 = time.perf_counter()
        recs = tdt.feed(ch.frames)
        decode_s = time.perf_counter() - dec0
        ch.tokens = recs
        ch.dec_s = float(decode_s)
        ch.tokens_cumulative = len(tdt.pieces)
        ch.raw_mel_max = _raw_core_max(raw, ch.pos_core, ch.core)
        ch.joiner = dict(tdt.last_feed_stats or {})
        ch.join_stats = dict(tdt.last_join_stats) if tdt.last_join_stats is not None else None
        detector_chunks.append(ch)
        feed_stats = tdt.last_feed_stats or {}
        join_stats = tdt.last_join_stats or {}
        full = bool(ch.emitted_before + spec.E <= t_expected and ch.T_new == spec.E)
        n_full += int(full)
        toks = [{**r, "lag_s": float(ch.audio_ready_s - float(r["t_s"]))} for r in recs]
        dec_s += float(decode_s)
        chunk_rows.append({
            "chunk": int(ch.chunk), "core": int(ch.core), "E": int(ch.T_new),
            "Q": spec.core_q, "A": spec.lookahead, "emitted_before": int(ch.emitted_before),
            "emitted_after": int(ch.emitted_after), "past_len": int(ch.cache_len_before),
            "T_total": int(ch.T_total), "cache_len_after": int(ch.cache_len_after),
            "full_lookahead_window": full, "halo_scale": float(ch.conv_halo_scale),
            "audio_ready_s": float(ch.audio_ready_s), "enc_s": round(float(ch.enc_s), 6),
            "dec_s": round(float(decode_s), 6), "n_tokens": len(recs), "tokens": toks,
            "n_joins": int(feed_stats.get("n_joins", 0)),
            "n_blank_joins": int(feed_stats.get("n_blank_joins", 0)),
            "frames_advanced": int(feed_stats.get("frames_advanced", 0)),
            "p_blank_mean": join_stats.get("p_blank_mean"),
            "token_logprob_mean": join_stats.get("token_logprob_mean"),
            "token_logprob_min": join_stats.get("token_logprob_min"),
            "raw_mel_max": ch.raw_mel_max, "speech_active": bool(ch.speech_active),
        })
        enc_s += float(ch.enc_s)
        stream_frames.append(np.asarray(ch.frames, dtype=np.float32))
    text = tdt.text
    stream_wall_s = time.perf_counter() - wall0
    dec_plus_python_s = max(0.0, float(stream_wall_s - enc_s - dec_s))
    row = {
        "key": str(key), "ref": str(ref), "geometry": spec.name, "Q": spec.core_q, "A": spec.lookahead,
        "dur_s": round(float(dur_s), 4), "raw_mel_frames": int(raw.shape[1]), "T_expected": int(t_expected),
        "committed_text": text, "committed_ids": [int(t["token"]) for t in tdt.trace],
        "committed_pieces": list(tdt.pieces), "committed_wer": e1a.wer_counts(ref, text, wn),
        "chunks": chunk_rows, "chunk_metrics": chunk_metrics(chunk_rows),
        "enc_s": round(float(enc_s), 6), "dec_s": round(float(dec_s), 6),
        "dec_plus_python_s": round(float(dec_plus_python_s), 6),
        "wall_s": round(float(stream_wall_s), 6),
        "chunk_ms_list": [round(1000.0 * (float(c["enc_s"]) + float(c["dec_s"])), 3) for c in chunk_rows],
        "n_full_lookahead_chunks": int(n_full),
        "n_exact_cone_full_chunks": int(n_full if spec.full_24_layer_cone else 0),
        "normalizer": f"running_aligned_Q{spec.core_q}_A{spec.lookahead}",
        "normalizer_delta_norm_max_abs": max(abs(x) for x in normalizer_release_deltas(
            spec.core_q, spec.lookahead, n_chunks=4)),
        "rescue": "off", "final_pass": "off", "fallback_count": 0,
        "rss_mb": mtkv._rss_mb(), "peak_rss_mb": mtkv._peak_rss_mb(),
        "iobinding_stats": dict(enc.iobinding_stats), "relpos_slice_stats": dict(enc.relpos_slice_stats),
        "linpos_stats": dict(enc.linpos_cache.stats()) if enc.linpos_cache is not None else None,
        "whole": None,
    }
    row.update(collapse_fields(detector_chunks, text))
    if with_offline:
        whole0 = time.perf_counter()
        whole_frames = se.single_shot_encode(session, norm_mel)
        whole_enc_s = time.perf_counter() - whole0
        dec0 = time.perf_counter()
        whole_text, whole_joins, whole_trace = se.batch_tdt(tdt_decoder, whole_frames, return_trace=True)
        whole_dec_s = time.perf_counter() - dec0
        stitched = (np.ascontiguousarray(np.concatenate(stream_frames, axis=0)) if stream_frames
                    else np.zeros((0, se.ENC_DIM), dtype=np.float32))
        if stitched.shape != whole_frames.shape:
            raise RuntimeError(f"{key}: stitched core {stitched.shape} != whole {whole_frames.shape}")
        hidden = hidden_cosine_rel_l2(stitched, whole_frames) if len(stitched) else None
        whole_ids = [int(t["token"]) for t in whole_trace]
        whole_wer = e1a.wer_counts(ref, whole_text, wn)
        sw, ww = _wer_percent(row["committed_wer"]), _wer_percent(whole_wer)
        row["whole"] = {
            "normalizer": "same_aligned_running_mel_as_stream",
            "text": whole_text, "ids": whole_ids, "wer": whole_wer,
            "enc_s": round(float(whole_enc_s), 6), "dec_s": round(float(whole_dec_s), 6),
            "n_joins": int(whole_joins), "stream_minus_whole_wer_pp": (
                round(sw - ww, 6) if sw is not None and ww is not None else None),
            "token_exact_vs_stream": whole_ids == row["committed_ids"],
            "token_lcs_vs_stream": int(e1a.lcs_length(row["committed_ids"], whole_ids)),
            "hidden": hidden,
        }
    return row


# ---------------------------------------------------------------------------
# Paired aggregation + explicit scoped PASS/KILL gates
# ---------------------------------------------------------------------------
def _pair_key(row: dict) -> tuple[str, str]:
    return str(row.get("dataset")), str(row.get("key"))


def summarize_geometry(spec: GeometrySpec, rows: Sequence[dict], control_rows: Sequence[dict]) -> dict:
    rows = list(rows)
    controls = {_pair_key(r): r for r in control_rows}
    paired = [r for r in rows if _pair_key(r) in controls]
    paired_controls = [controls[_pair_key(r)] for r in paired]
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    enc_s = sum(float(r.get("enc_s") or 0.0) for r in rows)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    whole_enc = sum(float((r.get("whole") or {}).get("enc_s", 0.0)) for r in rows)
    whole_dec = sum(float((r.get("whole") or {}).get("dec_s", 0.0)) for r in rows)
    dec_s = sum(float(r.get("dec_s") or 0.0) for r in rows)
    wer = pooled_wer(rows)
    control_wer = pooled_wer(paired_controls)
    drift = round(wer - control_wer, 6) if wer is not None and control_wer is not None else None
    collapses = sum(1 for r in rows if r.get("collapsed"))
    control_collapses = sum(1 for r in paired_controls if r.get("collapsed"))
    known_groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        if is_known_collapse_row(r):
            known_groups.setdefault(_identity(r), []).append(r)
    known_collapses = sum(1 for group in known_groups.values() if any(r.get("collapsed") for r in group))
    whole_rows = [r for r in rows if r.get("whole")]
    # Pool the nested whole.wer counts directly.
    whole_edits = sum(int(r["whole"]["wer"].get("edits", 0)) for r in whole_rows)
    whole_penalty = sum(int(r["whole"]["wer"].get("penalty", 0)) for r in whole_rows)
    whole_words = sum(int(r["whole"]["wer"].get("words", 0)) for r in whole_rows)
    whole_wer = round(100.0 * (whole_edits + whole_penalty) / whole_words, 6) if whole_words else None
    paired_whole = [r for r in paired if r.get("whole")]
    paired_whole_wer = None
    if paired_whole:
        pe = sum(int(r["whole"]["wer"].get("edits", 0)) for r in paired_whole)
        pp = sum(int(r["whole"]["wer"].get("penalty", 0)) for r in paired_whole)
        pw = sum(int(r["whole"]["wer"].get("words", 0)) for r in paired_whole)
        se_ = sum(int(r["committed_wer"].get("edits", 0)) for r in paired_whole)
        sp = sum(int(r["committed_wer"].get("penalty", 0)) for r in paired_whole)
        sw = sum(int(r["committed_wer"].get("words", 0)) for r in paired_whole)
        if pw and sw:
            paired_whole_wer = round(100.0 * (pe + pp) / pw, 6)
            stream_whole_wer = round(100.0 * (se_ + sp) / sw, 6)
            offline_gap = round(stream_whole_wer - paired_whole_wer, 6)
        else:
            offline_gap = None
    else:
        offline_gap = None
    known_whole = [r for group in known_groups.values() for r in group if (r.get("whole") or {}).get("hidden")]
    summary = {
        "geometry": spec.name, "Q": spec.core_q, "A": spec.lookahead, "role": spec.role,
        "n_utts": len(rows), "audio_s": round(audio_s, 4), "wer_percent": wer,
        "control_wer_percent": control_wer, "wer_drift_vs_u24_pp": drift,
        "paired_control_n": len(paired), "paired_control_complete": bool(rows and len(paired) == len(rows)),
        "collapse_count": int(collapses), "control_collapse_count_paired": int(control_collapses),
        "new_collapse_count_vs_u24": int(collapses - control_collapses) if len(paired) == len(rows) else None,
        "known_collapse_clip_coverage": len(known_groups),
        "known_collapse_clip_identities": sorted([list(k) for k in known_groups]),
        "known_collapse_count": int(known_collapses),
        "known_rows": [{"dataset": r.get("dataset"), "key": r.get("key"), "collapsed": bool(r.get("collapsed")),
                        "reasons": r.get("collapse_reasons")} for group in known_groups.values() for r in group],
        "empty_count": sum(1 for r in rows if r.get("empty")),
        "loop_4gram_count": sum(1 for r in rows if r.get("loop_4gram")),
        "n_exact_cone_full_chunks": sum(int(r.get("n_exact_cone_full_chunks", 0)) for r in rows),
        "n_full_lookahead_chunks": sum(int(r.get("n_full_lookahead_chunks", 0)) for r in rows),
        "enc_rtf": round(enc_s / audio_s, 6) if audio_s > 0 else None,
        "dec_rtf": round(dec_s / audio_s, 6) if audio_s > 0 else None,
        "e2e_rtf": round(wall_s / audio_s, 6) if audio_s > 0 else None,
        "verify_rtf": round((whole_enc + whole_dec) / audio_s, 6) if audio_s > 0 and whole_rows else None,
        "enc_s": round(enc_s, 5), "dec_s": round(dec_s, 5), "wall_s": round(wall_s, 5),
        "dec_plus_python_s": round(sum(float(r.get("dec_plus_python_s") or 0.0) for r in rows), 5),
        "chunk_ms": _stats([float(x) for r in rows for x in (r.get("chunk_ms_list") or [])]),
        "whole_n": len(whole_rows), "whole_wer_percent": whole_wer,
        "stream_minus_whole_wer_pp": offline_gap,
        "offline_goal_0pp_met": bool(offline_gap is not None and len(paired_whole) == len(rows)
                                     and abs(offline_gap) < 0.000001),
        "whole_token_exact_rate": (round(sum(1 for r in whole_rows if r["whole"]["token_exact_vs_stream"]) /
                                         len(whole_rows), 6) if whole_rows else None),
        "hidden_all": pool_hidden_metrics([(r.get("whole") or {}).get("hidden") for r in rows]),
        "hidden_known_collapse_clips": pool_hidden_metrics([r["whole"]["hidden"] for r in known_whole]),
        "known_hidden_clip_coverage": len({_identity(r) for r in known_whole}),
        "rtf_ceiling": spec.rtf_ceiling, "rtf_gate_source": spec.rtf_gate_source,
        "chunk_metrics": chunk_metrics([c for r in rows for c in (r.get("chunks") or [])]),
        "peak_rss_mb": max((float(r.get("peak_rss_mb") or 0.0) for r in rows), default=None) or None,
        "steady_rss_mb": (round(float(np.mean([float(r["rss_mb"]) for r in rows if r.get("rss_mb") is not None])), 1)
                          if any(r.get("rss_mb") is not None for r in rows) else None),
    }
    return summary


def evaluate_geometry_gate(spec: GeometrySpec, summary: dict) -> dict:
    """Explicit scoped gate. Missing evidence never becomes PASS or a fake KILL."""
    if spec.control:
        return {"gate_verdict": "DIAGNOSTIC", "role": "U24_CONTROL", "pass_criteria": {},
                "kill_criteria": {}, "reason": "paired control; no independent promotion verdict"}
    n = int(summary.get("n_utts", 0))
    paired = bool(summary.get("paired_control_complete")) and n > 0
    known_n = int(summary.get("known_collapse_clip_coverage", 0))
    known_collapses = int(summary.get("known_collapse_count", 0))
    new_collapses = summary.get("new_collapse_count_vs_u24")
    drift = summary.get("wer_drift_vs_u24_pp")
    rtf = summary.get("enc_rtf")
    known_hidden_n = int(summary.get("known_hidden_clip_coverage", 0))
    final_cos = (summary.get("hidden_known_collapse_clips") or {}).get("cosine_mean")
    whole_n = int(summary.get("whole_n", 0))
    offline_gap = summary.get("stream_minus_whole_wer_pp")
    exact_chunks = int(summary.get("n_exact_cone_full_chunks", 0))
    pass_criteria = {
        "paired_u24_control_complete": paired,
        "known_collapse_clips_covered_2of2": known_n == 2,
        "known_collapse_clips_zero": known_n == 2 and known_collapses == 0,
        "no_new_collapse_vs_u24": paired and new_collapses is not None and new_collapses <= 0,
        "wer_drift_vs_u24_le_0_08pp": drift is not None and drift <= WER_DRIFT_LIMIT_PP,
        "enc_rtf_ceiling": rtf is not None and spec.rtf_ceiling is not None and rtf <= spec.rtf_ceiling,
        "full_cone_chunks_observed": (not spec.full_24_layer_cone) or exact_chunks > 0,
        "u5_final_cos_ge_0_96_on_known_clips": ((not spec.full_24_layer_cone) or
            (known_hidden_n == 2 and final_cos is not None and final_cos >= FINAL_COS_LIMIT)),
        "q32_offline_gap_le_0_08pp": (spec.name != "q32a96" or
            (whole_n == n and n > 0 and offline_gap is not None and offline_gap <= OFFLINE_GAP_LIMIT_PP)),
    }
    kill_criteria = {
        "known_collapse_clip_collapsed": known_collapses > 0,
        "new_collapse_vs_u24": new_collapses is not None and new_collapses > 0,
        "wer_drift_vs_u24_gt_0_08pp": drift is not None and drift > WER_DRIFT_LIMIT_PP,
        "enc_rtf_above_ceiling": (rtf is not None and spec.rtf_ceiling is not None and rtf > spec.rtf_ceiling),
        "u5_final_cos_below_0_96": bool(spec.full_24_layer_cone and known_hidden_n > 0 and
            final_cos is not None and final_cos < FINAL_COS_LIMIT),
        "q32_offline_gap_above_0_08pp": bool(spec.name == "q32a96" and whole_n == n and n > 0 and
            offline_gap is not None and offline_gap > OFFLINE_GAP_LIMIT_PP),
    }
    if any(kill_criteria.values()):
        verdict = "KILL"
    elif all(pass_criteria.values()):
        verdict = "PASS"
    else:
        verdict = "DIAGNOSTIC"
    return {
        "gate_verdict": verdict, "pass_criteria": pass_criteria, "kill_criteria": kill_criteria,
        "scope": ("selected-clip harness gate; not the plan's full 0/47 + Libri90 + Earnings22 claim. "
                  "WER drift <=0.08 pp vs U24 is a conservative harness budget derived from the plan's "
                  "Q32 offline-gap allowance, not a separately stated plan threshold."),
        "rtf_gate_source": spec.rtf_gate_source,
    }


def load_offline_anchor(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    combined = float(doc["combined"]["whisper_proxy"]["pooled_wer"]) * 100.0
    return {
        "path": str(path), "combined_whisper_proxy_wer_percent": combined,
        "test_clean_whisper_proxy_wer_percent": float(doc["splits"]["test-clean"]["whisper_proxy"]["pooled_wer"]) * 100.0,
        "test_other_whisper_proxy_wer_percent": float(doc["splits"]["test-other"]["whisper_proxy"]["pooled_wer"]) * 100.0,
        "normalizer": "utterance", "scope": "full 5559-utterance LibriSpeech; reference only, not a paired subset score",
    }


class RowCheckpoint(mtkv.Checkpoint):
    def load_rows(self) -> dict:
        rows = {}
        if not self.rows_path.exists():
            return rows
        with self.rows_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001 - tolerate interrupted final write
                    continue
                if "row_id" in row:
                    rows[str(row["row_id"])] = row
        return rows


def _row_id(dataset: str, key: str, geometry: str) -> str:
    return f"{dataset}:{key}:{geometry}"


def aggregate_results(rows: Sequence[dict], specs: Sequence[GeometrySpec], args, runtime: dict, *,
                      lock_wait_s: float = 0.0, error: Optional[str] = None) -> dict:
    rows = list(rows)
    by_spec = {s.name: [r for r in rows if r.get("geometry") == s.name] for s in specs}
    controls = by_spec.get("u24", [])
    summaries = {s.name: summarize_geometry(s, by_spec[s.name], controls if not s.control else by_spec[s.name])
                 for s in specs}
    gates = {s.name: evaluate_geometry_gate(s, summaries[s.name]) for s in specs}
    for name in gates:
        summaries[name]["gate"] = gates[name]
        summaries[name]["gate_verdict"] = gates[name]["gate_verdict"]
    primary = next((s for s in specs if s.name == "q32a96"), next((s for s in specs if not s.control), specs[0]))
    ps = summaries[primary.name]
    unique = {_pair_key(r): r for r in rows}
    anchor = None
    anchor_error = None
    try:
        anchor = load_offline_anchor(args.offline_anchor)
    except Exception as exc:  # noqa: BLE001
        anchor_error = f"{type(exc).__name__}: {exc}"
    config = {
        "q_tick": None, "q_commit": primary.core_q, "a_commit": primary.lookahead, "a_min": None,
        "L": 128, "W": 128, "normalizer": "running_aligned_per_geometry", "boundary_fix": "zero_pad",
        "rescue": "off", "final_pass": "off", "geometries": [s.name for s in specs],
        "geometry_specs": {s.name: {"Q": s.core_q, "A": s.lookahead, "E": s.E, "T_max": s.T_max,
                                    "rtf_ceiling": s.rtf_ceiling} for s in specs},
        "graph_opts": list(se.DEFAULT_GRAPH_OPTS), "relpos": "single_max_no_pins_tail1_slice1",
        "with_offline": bool(args.with_offline),
    }
    res = mtkv.new_result_schema(
        experiment_id=EXPERIMENT_ID, track="A", config=config,
        dataset={"name": str(args.datasets), "n_utts": len(unique),
                 "audio_s": round(sum(float(r.get("dur_s") or 0.0) for r in unique.values()), 3),
                 "scorer": "whisper_proxy"}, runtime=runtime,
        notes="Scoped selected-clip Exp 3A gate. No rescue/fallback/final pass; WER values are percent.")
    res["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    primary_rows = by_spec[primary.name]
    res["accuracy"].update({
        "offline_anchor_wer": anchor["combined_whisper_proxy_wer_percent"] if anchor else None,
        "spine_pure_wer": ps["wer_percent"], "spine_effective_wer": ps["wer_percent"],
        "mutable_wer_by_h": {"4": None, "6": None, "8": None, "12": None},
        "token_survival_by_h": {"4": None, "6": None, "8": None, "12": None},
        "fallback_count": 0, "rescue_count": 0,
        "empty_count": ps["empty_count"], "loop_4gram_count": ps["loop_4gram_count"],
        "commit_exact_vs_u24": (all(r.get("committed_ids") == next(
            (c.get("committed_ids") for c in controls if _pair_key(c) == _pair_key(r)), None)
            for r in primary_rows) if primary_rows and controls and not primary.control else None),
        "stream_minus_same_mel_offline_pp": ps["stream_minus_whole_wer_pp"],
    })
    lags = [float(t["lag_s"]) for r in primary_rows for c in r.get("chunks", [])
            for t in c.get("tokens", []) if t.get("lag_s") is not None]
    lag_stats = _stats(lags)
    res["latency_s"].update({"tick_s": None, "ttft_p50": None,
                             "spine_lag_p50": lag_stats["p50"], "spine_lag_p95": lag_stats["p95"]})
    res["compute"].update({
        "e2e_rtf": ps["e2e_rtf"], "enc_rtf": ps["enc_rtf"], "probe_rtf": None,
        "dec_rtf": ps["dec_rtf"], "verify_rtf": ps["verify_rtf"],
        "chunk_ms_mean": ps["chunk_ms"]["mean"], "chunk_ms_p50": ps["chunk_ms"]["p50"],
        "chunk_ms_p95": ps["chunk_ms"]["p95"], "chunk_ms_max": ps["chunk_ms"]["max"],
        "peak_rss_mb": ps["peak_rss_mb"], "steady_rss_mb": ps["steady_rss_mb"],
        "cold_start_s": runtime.get("cold_start_s"),
    })
    noncontrol = [s for s in specs if not s.control]
    if error:
        verdict = "BLOCKED"
    elif any(gates[s.name]["gate_verdict"] == "KILL" for s in noncontrol):
        verdict = "KILL"
    elif noncontrol and all(gates[s.name]["gate_verdict"] == "PASS" for s in noncontrol):
        verdict = "PASS"
    else:
        verdict = "DIAGNOSTIC"
    res["gate_verdict"] = verdict
    res["diagnostics"] = {
        "label": "MEASURED" if rows else "NOT_MEASURED", "primary_geometry": primary.name,
        "geometries": summaries, "error": error, "offline_anchor": anchor, "offline_anchor_error": anchor_error,
        "lock_wait_s": round(float(lock_wait_s), 3), "run_rows": int(getattr(args, "_run_rows", 0)),
        "resumed_rows": int(getattr(args, "_resumed_rows", 0)),
        "checkpoint_rows": len(rows), "ckpt_dir": str(args.ckpt_dir),
        "known_collapse_identities": sorted([list(x) for x in KNOWN_COLLAPSE_IDENTITIES]),
        "coverage_warning": ("PASS is scoped to the selected clips. Full plan promotion still needs 0/47 and "
                             "Libri90 + Earnings22 evidence; this canaries/long27/Libri90-subset harness does not claim them."),
        "timing_note": ("Unpaced raw-mel replay. enc_rtf excludes decode; dec_rtf times IncrementalTDT.feed per chunk. "
                        "dec_plus_python_s=wall_s-enc_s-dec_s captures frontend/Python overhead. Whole-file encode/decode "
                        "are timed separately. No fake paced TTFT is reported."),
        "offline_comparison_note": ("--with-offline uses the same aligned-running mel for stream and whole-file, "
                                    "isolating geometry. The full-Libri anchor uses utterance normalization and is not paired."),
        "q24_scope": "Q24/A48 has only 12 conv-clean layers from the input; it is a partial-cone comparator, not U5 exact.",
    }
    return res


def _error_result(specs: Sequence[GeometrySpec], args, message: str) -> dict:
    runtime = {"threads": int(getattr(args, "threads", 2)), "cpu": mtkv._cpu_name(), "ort_version": None}
    args.datasets = str(getattr(args, "datasets", ""))
    args.with_offline = bool(getattr(args, "with_offline", False))
    args.offline_anchor = str(getattr(args, "offline_anchor", ROOT / "results" / "libri_full_offline_int8.json"))
    args.ckpt_dir = str(getattr(args, "ckpt_dir", WAVE15 / "exp3a_exact_cone_ckpt"))
    args._run_rows = 0
    args._resumed_rows = 0
    return aggregate_results([], specs, args, runtime, error=message)


def _write_json(path: str | Path, result: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=mtkv._json_default), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI / checkpoint resume / lock-guarded runtime
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 3A exact-cone Q/A streaming harness (no inference unless executed)")
    ap.add_argument("--geometries", default=",".join(DEFAULT_GEOMETRIES),
                    help="comma list: q32a96,q16a96,q24a48,u24")
    ap.add_argument("--datasets", default="canaries,long27,libri90",
                    help="comma list supported by exp1a loader; default canaries,long27,libri90")
    ap.add_argument("--keys", default="", help="optional key filter applied to every selected dataset")
    ap.add_argument("--limit", type=int, default=0, help="clip limit per non-Libri90 dataset (0=all)")
    ap.add_argument("--libri90-limit", type=int, default=30, help="Libri90 subset size (0=all 90; default 30)")
    ap.add_argument("--with-offline", action="store_true",
                    help="same-running-mel whole-file single_shot + batch TDT + final-hidden comparison")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=str(WAVE15 / "exp3a_onnx_cache"),
                    help="cache ROOT; actual graphs go in <root>/<geometry> (default wave15/exp3a_onnx_cache)")
    ap.add_argument("--out-json", default=str(WAVE15 / "exp3a_exact_cone.json"))
    ap.add_argument("--ckpt-dir", default=str(WAVE15 / "exp3a_exact_cone_ckpt"))
    ap.add_argument("--offline-anchor", default=str(ROOT / "results" / "libri_full_offline_int8.json"))
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--check-env", action="store_true", help="pure geometry/asset/disk report; no ORT, dataset, or lock")
    ap.add_argument("--dry-run", action="store_true", help="load raw mels and print work; no ORT or heavy lock")
    return ap.parse_args(argv)


def _load_work(args):
    datasets = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    if not datasets:
        raise ValueError("no datasets selected")
    keys = [x.strip() for x in str(args.keys).split(",") if x.strip()] or None
    work = []
    for ds in datasets:
        limit = int(args.libri90_limit) if ds == "libri90" else int(args.limit)
        items = e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(limit or None))
        for item in items:
            if item.get("is_normalized"):
                raise ValueError(f"{ds}:{item.get('key')} is pre-normalized; Exp 3A needs raw log-mel")
            work.append((ds, item))
    if not work:
        raise ValueError("no clips selected")
    return datasets, work


def _signature(args, specs: Sequence[GeometrySpec], datasets: Sequence[str], work) -> dict:
    return {
        "schema": 1, "experiment_id": EXPERIMENT_ID, "datasets": list(datasets),
        "keys_by_dataset": {ds: [str(it["key"]) for d, it in work if d == ds] for ds in datasets},
        "geometries": [{"name": s.name, "Q": s.core_q, "A": s.lookahead} for s in specs],
        "threads": int(args.threads), "model_dir": str(args.model_dir or "default"),
        "normalizer": "aligned_running", "graph_opts": list(se.DEFAULT_GRAPH_OPTS),
        "relpos": "single_max_no_pins_tail1_slice1", "with_offline": bool(args.with_offline),
        "zero_pad": True, "rescue": "off", "final_pass": "off",
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        specs = parse_geometries(args.geometries)
        if args.threads < 1 or args.limit < 0 or args.libri90_limit < 0:
            raise ValueError("--threads must be >=1 and limits must be >=0")
        reports = {s.name: validate_geometry(s) for s in specs}
    except Exception as exc:  # noqa: BLE001
        print(f"[exp3a] argument/geometry error: {exc}", file=sys.stderr)
        return 2

    if args.check_env:
        paths = se.resolve_model_paths(args.model_dir)
        cache_dirs = {s.name: str(geometry_cache_dir(args.cache_dir, s)) for s in specs}
        disk = {}
        for name, path in cache_dirs.items():
            try:
                disk[name] = disk_space_preflight(path)
            except DiskPreflightError as exc:
                disk[name] = {"ok": False, "error": str(exc)}
        payload = {
            "experiment_id": EXPERIMENT_ID, "geometries": reports, "cache_dirs": cache_dirs,
            "disk_preflight": disk, "heavy_lock": str(HEAVY_LOCK), "heavy_lock_busy": HEAVY_LOCK.exists(),
            "model_files": {k: {"path": str(getattr(paths, k)), "exists": getattr(paths, k).exists()}
                            for k in ("encoder", "decoder", "joiner", "tokens")},
            "libri90_meta": (TMP / "wave9_wavefront" / "meta_libri90.json").exists(),
            "long27_meta": (TMP / "wave9_wavefront" / "meta_long27.json").exists(),
            "offline_anchor": str(args.offline_anchor), "offline_anchor_exists": Path(args.offline_anchor).exists(),
            "note": "No ORT imported, no model inference, no lock acquisition. A96 has no static engine cap; T_max is the binding streaming limit.",
        }
        print(json.dumps(payload, indent=1, default=mtkv._json_default))
        return 0 if all(x.get("ok") for x in disk.values()) else 2

    # Refuse before dataset cache construction, checkpoint creation, ORT or lock.
    try:
        preflight = {s.name: disk_space_preflight(geometry_cache_dir(args.cache_dir, s)) for s in specs}
        preflight["out_json"] = disk_space_preflight(args.out_json)
        preflight["ckpt_dir"] = disk_space_preflight(args.ckpt_dir)
    except DiskPreflightError as exc:
        message = str(exc)
        print(f"[exp3a] {message}", file=sys.stderr)
        try:
            _write_json(args.out_json, _error_result(specs, args, message))
        except Exception:  # noqa: BLE001
            pass
        return 2

    try:
        datasets, work = _load_work(args)
    except Exception as exc:  # noqa: BLE001
        message = f"dataset error: {exc}"
        print(f"[exp3a] {message}", file=sys.stderr)
        _write_json(args.out_json, _error_result(specs, args, message))
        return 1

    print(f"[exp3a] clips={len(work)} geometries={[s.name for s in specs]} rows={len(work) * len(specs)} "
          f"datasets={datasets} with_offline={args.with_offline}", flush=True)
    if args.dry_run:
        for s in specs:
            r = reports[s.name]
            print(f"  {s.name}: E={s.E} T_max={s.T_max} delta_norm=0 clean_layers={s.clean_conv_layers} "
                  f"cache={geometry_cache_dir(args.cache_dir, s)} free_gib={preflight[s.name]['free_gib']}", flush=True)
        for ds, item in work:
            raw = np.asarray(item["raw_mel"])
            print(f"  {ds:8s} {item['key']} raw_mel={raw.shape} dur_s={item.get('dur_s')} "
                  f"known_collapse={is_known_collapse_row(item)}", flush=True)
        return 0

    runtime = {"threads": int(args.threads), "cpu": mtkv._cpu_name(), "ort_version": None, "cold_start_s": None}
    args._run_rows = 0
    args._resumed_rows = 0
    lock_wait_s = 0.0
    done = {}
    try:
        signature = _signature(args, specs, datasets, work)
        ckpt = RowCheckpoint(Path(args.ckpt_dir), signature)
        expected = {_row_id(ds, str(it["key"]), s.name) for s in specs for ds, it in work}
        done = {k: v for k, v in ckpt.load_rows().items() if k in expected}
        args._resumed_rows = len(done)
        if done:
            print(f"[exp3a] resume: {len(done)}/{len(expected)} rows complete", flush=True)
        pending_by_spec = {s.name: [(ds, it) for ds, it in work
                                    if _row_id(ds, str(it["key"]), s.name) not in done] for s in specs}
        if any(pending_by_spec.values()):
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                lock_wait_s = lock.wait_s
                runtime["ort_version"] = mtkv._ort_version()
                build0 = time.perf_counter()
                tdt_decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
                wn = e1a.get_whisper_normalizer()
                enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
                for spec in specs:
                    pending = pending_by_spec[spec.name]
                    if not pending:
                        continue
                    cache_dir = geometry_cache_dir(args.cache_dir, spec)
                    disk_space_preflight(cache_dir)  # re-check after earlier geometries consumed disk
                    q0 = time.perf_counter()
                    session = se.build_encoder_session(
                        enc_path, lookahead_q=spec.core_q, threads=int(args.threads), cache_dir=cache_dir,
                        verbose=True, check=True, graph_opts=se.DEFAULT_GRAPH_OPTS)
                    enc = se.StatefulParakeetEncoder(
                        session, core_q=spec.core_q, lookahead=spec.lookahead,
                        left_cache=128, cache_window=128, mask_mode="chunk_full",
                        hide_lookahead_keys=False, use_iobinding=True, conv_halo="none",
                        relpos_single_max=True)
                    rel = configure_single_max_relpos(enc, spec)
                    print(f"[exp3a] {spec.name} graph ready in {time.perf_counter() - q0:.1f}s; "
                          f"T_max={spec.T_max} P_max={rel['P_max_bytes'] / 1e6:.1f}MB pending={len(pending)}", flush=True)
                    for ds, item in pending:
                        raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
                        key = str(item["key"])
                        row = run_streaming_row(
                            session, enc, tdt_decoder, raw, spec, key=key, ref=str(item.get("ref") or ""),
                            dur_s=float(item.get("dur_s") or raw.shape[1] / 100.0),
                            with_offline=bool(args.with_offline), wn=wn)
                        row.update({"row_id": _row_id(ds, key, spec.name), "dataset": ds,
                                    "set": item.get("set"), "idx": item.get("idx"), "group": item.get("group")})
                        ckpt.append(row)
                        done[row["row_id"]] = row
                        args._run_rows += 1
                        whole_gap = (row.get("whole") or {}).get("stream_minus_whole_wer_pp")
                        print(f"[exp3a] {args._run_rows + args._resumed_rows}/{len(expected)} {ds}:{key}:{spec.name} "
                              f"WER={row['committed_wer']['wer']} collapsed={row['collapsed']} "
                              f"chunks={len(row['chunks'])} enc_rtf={row['enc_s'] / row['dur_s']:.4f} "
                              f"offline_delta_pp={whole_gap}", flush=True)
                    del enc, session
                    gc.collect()
                runtime["cold_start_s"] = round(time.perf_counter() - build0, 3)
                del tdt_decoder
                gc.collect()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        result = aggregate_results(done.values(), specs, args, runtime, lock_wait_s=lock_wait_s, error=message)
        _write_json(args.out_json, result)
        print(f"[exp3a] wrote blocked/error JSON {args.out_json}", flush=True)
        return 2 if isinstance(exc, (DiskPreflightError, TimeoutError)) else 1

    result = aggregate_results(done.values(), specs, args, runtime, lock_wait_s=lock_wait_s)
    _write_json(args.out_json, result)
    print(f"[exp3a] wrote {args.out_json} rows={len(done)} verdict={result['gate_verdict']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
