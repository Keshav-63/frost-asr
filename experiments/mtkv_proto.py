#!/usr/bin/env python3
"""Exp 1B - MT-KV (Mutable-Tail KV Staging) prototype skeleton (FROST next-frontier plan §3).

Implements the two-zone cache cycle *without modifying any tracked file* (in particular
``frost/stream/stateful_encoder.py``):

    spine = immutable clean U24 state (encoder snapshot + IncrementalTDT snapshot +
            RunningNormalizer finalized blocks)
    cycle at spine frame ``s`` (Q_tick=4, Q_commit=16, A_commit=24, A_min=6, E=40):
      warmup (s == 0): ephemeral probes E = 10, 14, ..., 38, then COMMIT E = 40
      steady:          ephemeral probes E = 28, 32, 36, then COMMIT E = 40
      probe tick E  : halo_scale = 1.0, fresh fork of spine state, rows [0 .. E - A_min)
                      decoded provisionally from the spine TDT state, then state restored
      commit tick E : halo_scale = 0.0 (exact U24 policy), rows [0 .. 15] promoted:
                      IncrementalTDT fed permanently on core rows, new spine snapshot taken
      end of audio  : normalizer.flush() + ``encoder.finish()`` tail chunks (same as U24)

Two-view normalizer (Task 0.5):
  * spine commits only consume finalized RunningNormalizer blocks (the commit tick lands on a
    normalizer release boundary: 320, 448, 576, ...), so committed spine tokens are bit-exact
    with U24;
  * probe ticks combine finalized spine frames with ``preview_normalize(pending_raw,
    blend_tail=...)`` on the fork only.  ``preview_normalize`` is read-only (never mutates the
    normalizer); probes never advance the spine.
  * ``--preview-mode auto`` uses ``blend_tail=False`` (frozen spine stats) once the spine has
    stats (count > 0) and ``blend_tail=True`` during warmup when count == 0 (the frozen prior
    mean 0 / var 1 would otherwise feed raw log-mel scale to the encoder).  ``--preview-mode
    blend`` is the plan's ablation (b): locally updated stats including the pending tail.

If ``RunningNormalizer.preview_normalize`` is missing (pre-Task-0.5 checkout), the adapter
raises :class:`MTKVBlocked` and the CLI writes a BLOCKED JSON (never a silent fallback).

No full benchmark is run by this file; it is a standalone prototype + 12-canary gate list +
mandatory §8.3 JSON output schema + checkpoint/resume hooks.  ORT sessions are guarded by the
shared ``heavy_eval.lock`` (mkdir lock, 5 s poll, 15 min stale, 30 s heartbeat).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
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

# ---------------------------------------------------------------------------
# constants / schedule (plan §3 Exp 1B)
# ---------------------------------------------------------------------------
Q_TICK_DEFAULT = 4
Q_COMMIT_DEFAULT = 16
A_COMMIT_DEFAULT = 24
A_MIN_DEFAULT = 6
E_COMMIT_DEFAULT = Q_COMMIT_DEFAULT + A_COMMIT_DEFAULT  # 40
SNAP_WINDOW = 128

# standing 12-clip canary gate (plan §1.3)
CANARY_12 = (
    "known:1008", "known:1533", "known:1701", "known:567",
    "known:1029", "known:1455", "known:1790", "known:258",
    "test-clean_long:319", "test-other_long:354", "test-other:2702", "test-clean:1630",
)

# Exp 1D.1 RelPos identities (docs/wave13_research/02_component_layer_math_model.md §2(ii))
REL_POS_HALF = 5000  # pos buffer centre index


# ---------------------------------------------------------------------------
# pure numpy helpers (importable without ORT)
# ---------------------------------------------------------------------------
def cycle_schedule(q_tick: int = Q_TICK_DEFAULT, q_commit: int = Q_COMMIT_DEFAULT,
                   a_commit: int = A_COMMIT_DEFAULT, a_min: int = A_MIN_DEFAULT) -> dict:
    """Return the warmup / steady probe E lists and commit E for MT-KV(Q_tick, Q_commit, A_commit).

    Defaults (4, 16, 24, 6): warmup probes 10, 14, ..., 38; steady probes 28, 32, 36; commit 40.
    First probe emits ``E - a_min`` rows (default E=10 -> rows 0..3, first provisional tokens at
    0.80 s audio + encode/tick = ~0.93 s TTFT).
    """
    qs, qc, ac, am = int(q_tick), int(q_commit), int(a_commit), int(a_min)
    if qs < 1 or qc < 1 or ac < 1:
        raise ValueError("q_tick / q_commit / a_commit must be >= 1")
    if qc % qs != 0:
        raise ValueError(f"q_commit={qc} must be a multiple of q_tick={qs} (currently {qc % qs})")
    if am < 0 or am > ac:
        raise ValueError(f"a_min={am} must satisfy 0 <= a_min <= a_commit={ac}")
    e_commit = qc + ac
    first_probe = am + qs
    if first_probe >= e_commit:
        raise ValueError(f"first probe E={first_probe} >= E_commit={e_commit}")
    warmup = list(range(first_probe, e_commit, qs))
    steady = [ac + qs * i for i in range(1, max(1, qc // qs))]
    if not steady:
        raise ValueError(f"q_commit={qc} / q_tick={qs} leaves no steady probe tick")
    if any(E >= e_commit for E in steady):
        raise AssertionError((steady, e_commit))
    return {
        "q_tick": qs, "q_commit": qc, "a_commit": ac, "a_min": am, "e_commit": e_commit,
        "warmup_probes": warmup, "steady_probes": steady,
    }


def relpos_slice_bounds(T_max: int, T_total: int, *, E: Optional[int] = None) -> tuple:
    """Return ``(start, stop)`` for slicing a cached ``linpos_pt`` P_max at ``T_total``.

    P_max has shape ``[1, 8, 128, 2*T_max - 1]`` (columns index table positions
    ``5000 - T_max + m``).  Direct P_T has ``2*T_total - 1`` columns spanning table positions
    ``5000 - T_total .. 5000 + T_total - 2``; its full slice starts at ``T_max - T_total`` and
    has length ``2*T_total - 1``.  For a chunk with ``E`` rows the graph only reads the used
    prefix of length ``M = T_total + E - 1`` (see ``needed_relpos_cols``).  With
    ``T_max = past_len + E_max`` the start is ``T_max - (past_len + E) = E_max - E``.
    """
    tmax, tt = int(T_max), int(T_total)
    if tmax < 1:
        raise ValueError(f"T_max must be >= 1, got {tmax}")
    if tt < 1 or tt > tmax:
        raise ValueError(f"T_total={tt} out of range 1..T_max={tmax}")
    start = tmax - tt
    if E is None:
        stop = start + 2 * tt - 1
    else:
        e = int(E)
        if e < 1:
            raise ValueError(f"E must be >= 1, got {e}")
        cols = tt + e - 1
        if cols > 2 * tt - 1:
            raise ValueError(f"T_total+E-1={cols} exceeds full T_rel={2 * tt - 1} (T_total={tt}, E={e})")
        stop = start + cols
    return start, stop


def relpos_full_slice(P_max: np.ndarray, T_max: int, T_total: int) -> np.ndarray:
    """Exact full central slice ``P_max[..., T_max-T : T_max+T-1]`` (shape [..., 2T-1])."""
    P_max = np.asarray(P_max)
    if P_max.ndim < 1 or int(P_max.shape[-1]) != 2 * int(T_max) - 1:
        raise ValueError(f"P_max last dim {P_max.shape[-1] if P_max.ndim else None} != 2*T_max-1={2 * int(T_max) - 1}")
    start, stop = relpos_slice_bounds(T_max, T_total, E=None)
    return P_max[..., start:stop]


def relpos_used_slice(P_max: np.ndarray, T_max: int, T_total: int, E: int) -> np.ndarray:
    """Exact used-prefix slice of length ``T_total + E - 1`` (rel-shift chain columns)."""
    P_max = np.asarray(P_max)
    if P_max.ndim < 1 or int(P_max.shape[-1]) != 2 * int(T_max) - 1:
        raise ValueError(f"P_max last dim {P_max.shape[-1] if P_max.ndim else None} != 2*T_max-1={2 * int(T_max) - 1}")
    start, stop = relpos_slice_bounds(T_max, T_total, E=E)
    return P_max[..., start:stop]


def lcs_length(a: Sequence, b: Sequence) -> int:
    """Exact LCS length via bit-parallel Hyyro/Allison-Dix (Python big ints)."""
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    masks: dict = {}
    for i, x in enumerate(a):
        try:
            masks[x] = masks.get(x, 0) | (1 << i)
        except TypeError:  # unhashable
            return _lcs_dp_fallback(a, b)
    row = 0
    full_mask = (1 << len(a)) - 1
    for x in b:
        m = masks.get(x, 0)
        if not m:
            continue
        u = row | m
        row = u & ~(u - ((row << 1) | 1)) & full_mask
    return int(row).bit_count()


def _lcs_dp_fallback(a: Sequence, b: Sequence) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def survival_rate(tokens: Sequence, reference: Sequence) -> dict:
    """Token survival = LCS(tokens, reference) / len(tokens) (0.0 for empty)."""
    n = len(tokens)
    if n == 0:
        return {"matched": 0, "n": 0, "survival": None}
    matched = lcs_length(list(tokens), list(reference))
    return {"matched": int(matched), "n": int(n), "survival": round(float(matched) / float(n), 6)}


# ---------------------------------------------------------------------------
# heavy_eval.lock (mkdir lock, 5 s poll, stale 15 min, 30 s heartbeat)
# ---------------------------------------------------------------------------
class HeavyLock:
    """Acquire ``%LOCALAPPDATA%/Temp/opencode/heavy_eval.lock`` as a directory lock."""

    def __init__(self, path: Path = HEAVY_LOCK, *, poll_s: float = 5.0, stale_s: float = 900.0,
                 heartbeat_s: float = 30.0, max_wait_s: Optional[float] = None, verbose: bool = True):
        self.path = Path(path)
        self.poll_s = float(poll_s)
        self.stale_s = float(stale_s)
        self.heartbeat_s = float(heartbeat_s)
        self.max_wait_s = max_wait_s
        self.verbose = bool(verbose)
        self.wait_s = 0.0
        self._stop = None
        self._thread = None
        self._acquired = False

    def _beat(self):
        while self._stop is not None and not self._stop.is_set():
            self._stop.wait(self.heartbeat_s)
            if self._stop.is_set():
                break
            try:
                os.utime(self.path, None)
            except OSError:
                pass

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                os.mkdir(self.path)
                self._acquired = True
                break
            except FileExistsError:
                pass
            except OSError:
                time.sleep(0.1)
                continue
            # lock exists: stale?
            try:
                age = time.time() - os.stat(self.path).st_mtime
            except FileNotFoundError:
                continue
            if age > self.stale_s:
                try:
                    if self.path.is_dir():
                        os.rmdir(self.path)
                    else:
                        self.path.unlink()
                    if self.verbose:
                        print(f"[lock] broke stale lock (age {age:.0f}s > {self.stale_s:.0f}s)", flush=True)
                    continue
                except OSError:
                    pass
            if self.max_wait_s is not None and (time.time() - t0) > self.max_wait_s:
                raise TimeoutError(f"heavy_eval.lock busy for > {self.max_wait_s:.0f}s")
            time.sleep(self.poll_s)
        self.wait_s = time.time() - t0
        if self.verbose:
            print(f"[lock] acquired after {self.wait_s:.1f}s", flush=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="heavy-lock-heartbeat", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._acquired:
            try:
                os.rmdir(self.path)
            except OSError:
                pass
            self._acquired = False
        if self.verbose:
            print("[lock] released", flush=True)
        return False


# ---------------------------------------------------------------------------
# small utils
# ---------------------------------------------------------------------------
def git_info(repo: Path = ROOT) -> dict:
    out = {"git_sha": None, "git_dirty": None}
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git_sha"] = r.stdout.strip()
        r = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo), capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git_dirty"] = bool(r.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return out


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def _peak_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
    except Exception:  # noqa: BLE001
        return _rss_mb()


def _ort_version() -> Optional[str]:
    try:
        import onnxruntime as ort
        return str(ort.__version__)
    except Exception:  # noqa: BLE001
        return None


def _cpu_name() -> str:
    return platform.processor() or platform.machine() or "unknown"


def _stats_ms(vals: Sequence[float]) -> dict:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return {"mean": None, "p50": None, "p95": None, "max": None, "n": 0}
    xs_sorted = sorted(xs)
    p = lambda q: xs_sorted[min(len(xs_sorted) - 1, int(round(q * (len(xs_sorted) - 1))))]
    return {"mean": round(float(np.mean(xs)), 3), "p50": round(p(0.5), 3),
            "p95": round(p(0.95), 3), "max": round(max(xs), 3), "n": len(xs)}


# ---------------------------------------------------------------------------
# RunningNormalizer preview adapter (Task 0.5 method guarded by hasattr)
# ---------------------------------------------------------------------------
class MTKVBlocked(RuntimeError):
    """Raised when MT-KV cannot run (e.g. Task 0.5 preview_normalize missing)."""


def preview_normalize_tail(norm, raw_tail: np.ndarray, *, blend: bool) -> np.ndarray:
    """Call ``RunningNormalizer.preview_normalize`` (read-only, Task 0.5) or raise MTKVBlocked.

    We never reimplement the primary preview path here; if Task 0.5 has not landed, the adapter
    raises :class:`MTKVBlocked` with an actionable message.
    """
    if not hasattr(norm, "preview_normalize"):
        raise MTKVBlocked(
            "RunningNormalizer.preview_normalize missing (Task 0.5 not landed in "
            "frost/stream/stateful_encoder.py); MT-KV probe ticks are BLOCKED until Task 0.5 lands")
    raw = np.ascontiguousarray(np.asarray(raw_tail, dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw_tail must be [128, n], got {raw.shape}")
    if raw.shape[1] == 0:
        return np.zeros((se.N_MELS, 0), dtype=np.float32)
    # snapshot spine stats to verify the preview is read-only (debug guard, cheap)
    c0, m0, v0 = int(norm.count), norm.mean.copy(), norm.m2.copy()
    pend0 = norm._pending.shape[1]
    out = norm.preview_normalize(raw, blend_tail=bool(blend))
    if (int(norm.count) != c0 or not np.array_equal(norm.mean, m0) or not np.array_equal(norm.m2, v0)
            or int(norm._pending.shape[1]) != pend0):
        raise RuntimeError("RunningNormalizer.preview_normalize mutated normalizer state (Task 0.5 contract violated)")
    out = np.ascontiguousarray(np.asarray(out, dtype=np.float32))
    if out.shape != raw.shape:
        raise RuntimeError(f"preview_normalize returned {out.shape}, expected {raw.shape}")
    return out


# ---------------------------------------------------------------------------
# snapshots / encoder subclass
# ---------------------------------------------------------------------------
def copy_enc_state(state: dict, *, deep: bool = True) -> dict:
    """Copy a ``StatefulParakeetEncoder.snapshot_state`` dict (arrays copied iff deep)."""
    def cp_dict(d):
        return {k: (np.array(v, copy=True) if deep else v) for k, v in d.items()}
    return {
        "conv_state": cp_dict(state["conv_state"]),
        "past_key": cp_dict(state["past_key"]),
        "past_value": cp_dict(state["past_value"]),
        "mel": np.array(state["mel"], copy=True) if deep else state["mel"],
        "mel_start": int(state["mel_start"]),
        "n_mel": int(state["n_mel"]),
        "cache_len": int(state["cache_len"]),
        "past_len": int(state["past_len"]),
        "n_chunks": int(state["n_chunks"]),
        "cache8": np.array(state["cache8"], copy=True) if deep else state["cache8"],
        "finished": bool(state["finished"]),
        "linpos_prefix_s": float(state.get("linpos_prefix_s", 0.0)),
    }


def copy_tdt_state(state: dict, *, deep: bool = True) -> dict:
    """Copy an ``IncrementalTDT.snapshot_state`` dict."""
    return {
        "dec_out": np.array(state["dec_out"], copy=True) if deep else state["dec_out"],
        "states": [np.array(s, copy=True) if deep else s for s in state["states"]],
        "tf": int(state["tf"]),
        "next_frame": int(state["next_frame"]),
        "n_frames": int(state["n_frames"]),
        "joins": int(state["joins"]),
        "n_pieces": int(state["n_pieces"]),
        "n_trace": int(state["n_trace"]),
    }


class MTKVEncoder(se.StatefulParakeetEncoder):
    """``StatefulParakeetEncoder`` whose IOBinding runs copy the full ``E``-row graph output.

    ``_run_chunk`` only keeps ``out[0, :, :core]`` and drops lookahead rows; overriding
    ``_io_run`` captures ``out[0]`` (shape [1024, E]) before the ORT output buffer is reused.
    ``run_tick_captured`` calls the unmodified ``_run_chunk`` logic and returns
    ``(ChunkResult, full_frames [E, 1024])``.  No state-machine logic is duplicated.
    """

    def __init__(self, *args, **kwargs):
        self._mkv_captured: list = []
        super().__init__(*args, **kwargs)

    def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
        d = super()._io_run(feeds, E, T_total)
        out = d["outputs"]
        self._mkv_captured.append({
            "E": int(E), "T_total": int(T_total),
            "outputs": np.array(out[0], dtype=np.float32, copy=True, order="C"),
        })
        return d

    def run_tick_captured(self, T_expected: Optional[int] = None):
        """Run one unmodified ``_run_chunk`` and return ``(chunk, full E-row frames [E,1024])``."""
        self._mkv_captured.clear()
        ch = self._run_chunk(T_expected)
        full = None
        if self._mkv_captured:
            cap = self._mkv_captured[-1]
            if cap["E"] != int(ch.T_new) or cap["T_total"] != int(ch.T_total):
                raise RuntimeError(f"captured tick mismatch: {cap['E']}/{cap['T_total']} vs "
                                   f"{ch.T_new}/{ch.T_total}")
            full = np.ascontiguousarray(cap["outputs"].T)  # [E, 1024]
        elif int(ch.T_new) == int(ch.core) and int(ch.T_new) < int(self.core_q):
            # partial tail chunk (E < core_q) takes the plain session.run path; core == E rows
            full = np.ascontiguousarray(ch.frames, dtype=np.float32)
        else:
            raise RuntimeError("MTKVEncoder needs IOBinding capture for chunks with E >= core_q "
                               "(use_iobinding=True and a real ORT InferenceSession)")
        if full.shape != (int(ch.T_new), se.ENC_DIM):
            raise RuntimeError(f"captured full frames {full.shape} != ({ch.T_new}, {se.ENC_DIM})")
        return ch, full


# ---------------------------------------------------------------------------
# MT-KV two-zone engine
# ---------------------------------------------------------------------------
class MTKVEngine:
    """Standalone MT-KV driver: immutable spine + ephemeral probe ticks + exact commit ticks."""

    def __init__(self, encoder: MTKVEncoder, tdt_decoder: se.TDTDecoder, *,
                 q_tick: int = Q_TICK_DEFAULT, q_commit: int = Q_COMMIT_DEFAULT,
                 a_commit: int = A_COMMIT_DEFAULT, a_min: int = A_MIN_DEFAULT,
                 preview_mode: str = "auto", spec_tail: bool = False,
                 keep_commit_frames: bool = True, horizons: Sequence[int] = (6, 8, 12, 16, 20)):
        if not isinstance(encoder, MTKVEncoder):
            raise TypeError("encoder must be an MTKVEncoder (full-output capture subclass)")
        if int(encoder.core_q) != int(q_commit) or int(encoder.lookahead) != int(a_commit):
            raise ValueError(
                f"MT-KV prototype requires the encoder built/instantiated for Q_commit={q_commit}, "
                f"A_commit={a_commit}; got core_q={encoder.core_q}, lookahead={encoder.lookahead}")
        if int(encoder.left_cache or -1) != SNAP_WINDOW or int(encoder.cache_window or -1) != SNAP_WINDOW:
            raise ValueError(f"MT-KV prototype requires L=W={SNAP_WINDOW} (got {encoder.left_cache}/{encoder.cache_window})")
        if encoder.mask_mode != "chunk_full" or encoder.hide_lookahead_keys:
            raise ValueError("MT-KV prototype requires mask_mode='chunk_full', hide_lookahead_keys=False")
        if not getattr(encoder, "_has_halo_graph", False):
            raise ValueError("MT-KV needs the conv_halo graph option (halo_scale input); build the session with "
                             "graph_opts=DEFAULT_GRAPH_OPTS + ('conv_halo',)")
        if preview_mode not in ("auto", "frozen", "blend"):
            raise ValueError(f"preview_mode must be auto|frozen|blend, got {preview_mode!r}")
        self.enc = encoder
        self.tdt_decoder = tdt_decoder
        self.tdt = se.IncrementalTDT(tdt_decoder)
        self.norm = se.RunningNormalizer()
        self.norm.set_encoder_geometry(int(encoder.core_q), int(encoder.lookahead))  # U24 legacy schedule
        self.q_tick, self.q_commit, self.a_commit, self.a_min = int(q_tick), int(q_commit), int(a_commit), int(a_min)
        self.e_commit = self.q_commit + self.a_commit
        self.schedule = cycle_schedule(self.q_tick, self.q_commit, self.a_commit, self.a_min)
        self.preview_mode = preview_mode
        self.spec_tail = bool(spec_tail)
        self.keep_commit_frames = bool(keep_commit_frames)
        self.horizons = tuple(int(h) for h in horizons)
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        self.enc.reset()
        self.enc.conv_halo = "none"
        self.enc.set_chunk_halo_policy(None)
        self.tdt.reset()
        self.norm.reset()
        self.norm.set_encoder_geometry(int(self.enc.core_q), int(self.enc.lookahead))
        self.norm_out = np.zeros((se.N_MELS, 0), dtype=np.float32)  # finalized normalized frames
        self.raw_seen = 0
        self.spine_s = 0
        self.spine_enc = copy_enc_state(self.enc.snapshot_state(), deep=True)
        self.spine_tdt = copy_tdt_state(self.tdt.snapshot_state(), deep=True)
        self.chunk_idx = 0
        self.committed_ids: list[int] = []
        self.committed_pieces: list[str] = []
        self.ticks: list[dict] = []
        self.chunks: list[dict] = []
        self._eos_done = False
        self._utt_key = ""
        self._utt_ref = ""

    # -- normalizer feeding / two-view window --------------------------------
    def _feed_raw(self, raw_new: np.ndarray) -> None:
        raw = np.ascontiguousarray(np.asarray(raw_new, dtype=np.float32))
        if raw.size == 0:
            return
        if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
            raise ValueError(f"raw_new must be [128, n], got {raw.shape}")
        normed = np.asarray(self.norm.update(raw), dtype=np.float32)
        self.raw_seen += int(raw.shape[1])
        if normed.shape[1]:
            self.norm_out = (normed if self.norm_out.size == 0
                             else np.ascontiguousarray(np.concatenate([self.norm_out, normed], axis=1),
                                                       dtype=np.float32))
        if int(self.norm_out.shape[1]) != int(self.norm.count):
            raise RuntimeError(f"normalizer finalized output len {self.norm_out.shape[1]} != count {self.norm.count}")
        if self.raw_seen != int(self.norm.count) + int(self.norm._pending.shape[1]):
            raise RuntimeError(f"raw_seen {self.raw_seen} != count {self.norm.count} + pending "
                               f"{self.norm._pending.shape[1]}")

    def _mel_window_for_tick(self, s: int, E: int, abs_end: int):
        """Return ``(mel [128, 8E or 8+8E], preview_frames, blend_used)`` for a tick at spine ``s``.

        Uses finalized spine normalized frames plus read-only ``preview_normalize`` of the raw
        pending tail; never mutates the normalizer.
        """
        mel_start = 0 if s == 0 else se.SUBSAMPLE * s - se.SUBSAMPLE
        if abs_end > self.raw_seen:
            raise RuntimeError(f"tick mel end {abs_end} > raw_seen {self.raw_seen}")
        final_end = min(int(abs_end), int(self.norm.count))
        base = (self.norm_out[:, mel_start:final_end] if final_end > mel_start
                else np.zeros((se.N_MELS, 0), dtype=np.float32))
        preview_n = max(0, int(abs_end) - int(self.norm.count))
        blend_used = False
        if preview_n:
            pending = self.norm._pending
            if pending.shape[1] < preview_n:
                raise RuntimeError(f"pending mel {pending.shape[1]} < preview need {preview_n}")
            raw_tail = pending[:, :preview_n]
            if self.preview_mode == "blend":
                blend_used = True
            elif self.preview_mode == "auto":
                blend_used = (int(self.norm.count) == 0)  # warmup before first finalized block
            else:  # frozen
                blend_used = False
            prev = preview_normalize_tail(self.norm, raw_tail, blend=blend_used)
            mel = (prev if base.shape[1] == 0
                   else np.ascontiguousarray(np.concatenate([base, prev], axis=1), dtype=np.float32))
        else:
            mel = np.ascontiguousarray(base, dtype=np.float32)
        want = (se.SUBSAMPLE * E) if s == 0 else (se.SUBSAMPLE + se.SUBSAMPLE * E)
        if mel.shape[1] != want:
            raise RuntimeError(f"tick E={E} at s={s}: window mel len {mel.shape[1]} != {want}")
        return mel, int(preview_n), bool(blend_used)

    def _restore_spine_encoder(self) -> None:
        st = copy_enc_state(self.spine_enc, deep=False)  # fresh dicts; arrays shared, never mutated in place
        self.enc.restore_state(st)
        self.enc.conv_halo = "none"
        self.enc.set_chunk_halo_policy(None)

    def _fork_encoder(self, mel: np.ndarray, mel_start: int, abs_end: int, s: int) -> None:
        st = copy_enc_state(self.spine_enc, deep=False)
        st["mel"] = np.ascontiguousarray(mel, dtype=np.float32)
        st["mel_start"] = int(mel_start)
        st["n_mel"] = int(abs_end)
        st["cache_len"] = int(s)
        st["past_len"] = int(self.spine_enc["past_len"])
        st["finished"] = False
        self.enc.restore_state(st)

    def _restore_spine_tdt(self) -> None:
        self.tdt.restore_state(copy_tdt_state(self.spine_tdt, deep=False))

    # -- ticks ---------------------------------------------------------------
    def _probe_tick(self, s: int, E: int, kind: str, halo_scale: float = 1.0) -> dict:
        wall0 = time.perf_counter()
        abs_end = se.SUBSAMPLE * (s + E)
        mel_start = 0 if s == 0 else se.SUBSAMPLE * s - se.SUBSAMPLE
        mel, preview_n, blend_used = self._mel_window_for_tick(s, E, abs_end)
        rows_emit = int(E - self.a_min)
        if rows_emit <= 0:
            raise RuntimeError(f"probe E={E} emits no rows (a_min={self.a_min})")
        self._fork_encoder(mel, mel_start, abs_end, s)
        self.enc.conv_halo = se.normalize_halo_mode("mean" if halo_scale >= 0.5 else "none")
        self.enc.set_chunk_halo_policy(None)
        try:
            # E < core_q (warmup 10/14) takes the plain tail path: pass T_expected=s+E so
            # _run_chunk's short conv_state_next guard accepts it (state is discarded after probe).
            T_exp = (s + E) if E < int(self.enc.core_q) else None
            ch, full = self.enc.run_tick_captured(T_exp)
            enc_s = float(ch.enc_s)
        finally:
            self._restore_spine_encoder()
        if int(ch.T_new) != int(E) or int(ch.emitted_before) != int(s):
            raise RuntimeError(f"probe tick geometry mismatch E={E} s={s}: T_new={ch.T_new} emitted={ch.emitted_before}")
        # provisional decode from the spine TDT state on rows [0 .. E-a_min)
        self._restore_spine_tdt()
        probe_frames = np.ascontiguousarray(full[:rows_emit], dtype=np.float32)
        t0 = time.perf_counter()
        recs = self.tdt.feed(probe_frames)
        dec_s = time.perf_counter() - t0
        self._restore_spine_tdt()
        tokens = []
        for r in recs:
            frame = int(r["frame"])
            local_j = frame - int(s)
            h = (int(s) + int(E) - 1) - frame
            if h < self.a_min:
                raise RuntimeError(f"probe token horizon {h} < a_min {self.a_min} (frame={frame}, s={s}, E={E})")
            tokens.append({"frame": frame, "local_j": local_j, "horizon": h,
                           "token": int(r["token"]), "piece": str(r["piece"]), "t_s": float(r["t_s"])})
        snap_text = se.TDTDecoder.pieces_to_text(list(self.committed_pieces) + [t["piece"] for t in tokens])
        tick = {
            "kind": str(kind), "spine_s": int(s), "tick_E": int(E), "halo_scale": float(halo_scale),
            "rows_emitted": int(rows_emit), "preview_frames": int(preview_n), "preview_blend": bool(blend_used),
            "enc_s": round(enc_s, 6), "dec_s": round(float(dec_s), 6),
            "wall_ms": round((time.perf_counter() - wall0) * 1000.0, 3),
            "n_tokens": len(tokens), "tokens": tokens, "display_text_snapshot": snap_text,
        }
        self.ticks.append(tick)
        return tick

    def _commit_tick(self, s: int, E: int, abs_end: int) -> dict:
        wall0 = time.perf_counter()
        if int(E) != self.e_commit:
            raise RuntimeError(f"commit tick must have E={self.e_commit}, got {E}")
        mel_start = 0 if s == 0 else se.SUBSAMPLE * s - se.SUBSAMPLE
        mel, preview_n, blend_used = self._mel_window_for_tick(s, E, abs_end)
        if preview_n != 0 or int(self.norm.count) != int(abs_end):
            raise RuntimeError(
                f"commit tick at s={s} requires finalized normalizer frames up to {abs_end}; "
                f"count={self.norm.count}, preview_n={preview_n} (normalizer boundary alignment violation)")
        self._fork_encoder(mel, mel_start, abs_end, s)
        self.enc.conv_halo = "none"          # exact U24 zero-pad policy (halo_scale=0.0)
        self.enc.set_chunk_halo_policy(None)
        ch, full = self.enc.run_tick_captured(None)
        enc_s = float(ch.enc_s)
        if int(ch.T_new) != self.e_commit or int(ch.core) != self.q_commit or int(ch.emitted_before) != int(s):
            raise RuntimeError(f"commit tick geometry mismatch: E={ch.T_new} core={ch.core} emitted={ch.emitted_before} "
                               f"(expected E={self.e_commit}, core={self.q_commit}, s={s})")
        core_frames = np.asarray(ch.frames, dtype=np.float32)
        if core_frames.shape != (self.q_commit, se.ENC_DIM):
            raise RuntimeError(f"commit core frames shape {core_frames.shape}")
        if not np.array_equal(core_frames, full[: self.q_commit]):
            raise RuntimeError("captured full rows disagree with ChunkResult.frames on commit core")
        # promote core rows to the immutable spine: TDT commits permanently
        self._restore_spine_tdt()
        t0 = time.perf_counter()
        recs = self.tdt.feed(core_frames)
        dec_s = time.perf_counter() - t0
        core_tokens = [{"frame": int(r["frame"]), "local_j": int(r["frame"]) - int(s),
                        "token": int(r["token"]), "piece": str(r["piece"]), "t_s": float(r["t_s"])}
                       for r in recs]
        self.committed_ids.extend(t["token"] for t in core_tokens)
        self.committed_pieces.extend(t["piece"] for t in core_tokens)
        new_spine_tdt = copy_tdt_state(self.tdt.snapshot_state(), deep=True)
        spec_tokens = []
        if self.spec_tail and int(ch.T_new) > int(ch.core):
            la_frames = np.ascontiguousarray(full[ch.core:ch.T_new], dtype=np.float32)
            z = self.tdt.snapshot_state()
            t1 = time.perf_counter()
            srecs = self.tdt.feed(la_frames)
            spec_ms = (time.perf_counter() - t1) * 1000.0
            for r in srecs:
                j = int(r["frame"]) - int(s)
                spec_tokens.append({"frame": int(r["frame"]), "local_j": j, "horizon": int(E) - 1 - j,
                                    "token": int(r["token"]), "piece": str(r["piece"])})
            self.tdt.restore_state(z)
        else:
            spec_ms = 0.0
        new_spine_enc = copy_enc_state(self.enc.snapshot_state(), deep=True)
        new_s = int(s) + self.q_commit
        chunk_idx = int(self.chunk_idx)
        self.chunk_idx += 1
        chunk = {
            "chunk": chunk_idx, "kind": "commit", "spine_s_before": int(s), "spine_s_after": new_s,
            "T_new": int(ch.T_new), "core": int(ch.core), "E": int(ch.T_new),
            "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "T_total": int(ch.T_total), "past_len": int(ch.cache_len_before),
            "halo_scale": float(ch.conv_halo_scale), "preview_frames": 0, "preview_blend": False,
            "n_tokens": len(core_tokens), "tokens": core_tokens,
            "enc_s": round(enc_s, 6), "dec_s": round(float(dec_s), 6),
            "spec_tail_ms": round(float(spec_ms), 3), "spec_tail_tokens": spec_tokens,
            "wall_ms": round((time.perf_counter() - wall0) * 1000.0, 3),
            "frames": core_frames.copy() if self.keep_commit_frames else None,
        }
        self.chunks.append(chunk)
        # advance the immutable spine
        self.spine_enc = new_spine_enc
        self.spine_tdt = new_spine_tdt
        self.spine_s = new_s
        self.enc.conv_halo = "none"
        return chunk

    def _run_eos(self, raw_mel: np.ndarray) -> None:
        if self._eos_done:
            return
        self._eos_done = True
        raw_total = int(raw_mel.shape[1])
        raw_rem = raw_mel[:, self.raw_seen:raw_total]
        if raw_rem.shape[1]:
            normed = np.asarray(self.norm.update(raw_rem), dtype=np.float32)
            self.raw_seen = raw_total
            if normed.shape[1]:
                self.norm_out = (normed if self.norm_out.size == 0
                                 else np.ascontiguousarray(np.concatenate([self.norm_out, normed], axis=1),
                                                           dtype=np.float32))
        tail = np.asarray(self.norm.flush(), dtype=np.float32)
        if tail.shape[1]:
            self.norm_out = np.ascontiguousarray(np.concatenate([self.norm_out, tail], axis=1), dtype=np.float32)
        if int(self.norm_out.shape[1]) != raw_total:
            raise RuntimeError(f"EOS normalized frame count {self.norm_out.shape[1]} != raw_total {raw_total}")
        s = int(self.spine_s)
        mel_start = 0 if s == 0 else se.SUBSAMPLE * s - se.SUBSAMPLE
        st = copy_enc_state(self.spine_enc, deep=False)
        st["mel"] = np.ascontiguousarray(self.norm_out[:, mel_start:], dtype=np.float32)
        st["mel_start"] = int(mel_start)
        st["n_mel"] = int(raw_total)
        st["cache_len"] = int(s)
        st["past_len"] = int(self.spine_enc["past_len"])
        st["finished"] = False
        self.enc.restore_state(st)
        self.enc.conv_halo = "none"
        self.enc.set_chunk_halo_policy(None)
        tail_chunks = self.enc.finish()
        for ch in tail_chunks:
            core_frames = np.asarray(ch.frames, dtype=np.float32)
            t0 = time.perf_counter()
            recs = self.tdt.feed(core_frames)
            dec_s = time.perf_counter() - t0
            core_tokens = [{"frame": int(r["frame"]), "local_j": int(r["frame"]) - int(ch.emitted_before),
                            "token": int(r["token"]), "piece": str(r["piece"]), "t_s": float(r["t_s"])}
                           for r in recs]
            self.committed_ids.extend(t["token"] for t in core_tokens)
            self.committed_pieces.extend(t["piece"] for t in core_tokens)
            chunk = {
                "chunk": int(self.chunk_idx), "kind": "eos_tail",
                "spine_s_before": int(ch.emitted_before), "spine_s_after": int(ch.emitted_after),
                "T_new": int(ch.T_new), "core": int(ch.core), "E": int(ch.T_new),
                "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
                "T_total": int(ch.T_total), "past_len": int(ch.cache_len_before),
                "halo_scale": float(ch.conv_halo_scale), "preview_frames": 0, "preview_blend": False,
                "n_tokens": len(core_tokens), "tokens": core_tokens,
                "enc_s": round(float(ch.enc_s), 6), "dec_s": round(float(dec_s), 6),
                "spec_tail_ms": 0.0, "spec_tail_tokens": [],
                "wall_ms": round((float(ch.enc_s) + float(dec_s)) * 1000.0, 3),
                "frames": core_frames.copy() if self.keep_commit_frames else None,
            }
            self.chunks.append(chunk)
            self.chunk_idx += 1
        self.spine_s = int(self.enc.cache_len)
        self.spine_enc = copy_enc_state(self.enc.snapshot_state(), deep=True)
        self.spine_tdt = copy_tdt_state(self.tdt.snapshot_state(), deep=True)

    # -- utterance + row summary --------------------------------------------
    def run_utterance(self, raw_mel: np.ndarray, *, key: str = "", ref: str = "",
                      dur_s: Optional[float] = None) -> dict:
        raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
        if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
            raise ValueError(f"raw_mel must be [128, n], got {raw.shape}")
        self.reset()
        self._utt_key, self._utt_ref = str(key), str(ref)
        raw_total = int(raw.shape[1])
        wall0 = time.perf_counter()
        t_expected = (raw_total + se.SUBSAMPLE - 1) // se.SUBSAMPLE
        while self.spine_s < t_expected:
            s = int(self.spine_s)
            if s == 0:
                plan = [(int(E), "warmup_probe", 1.0) for E in self.schedule["warmup_probes"]]
            else:
                plan = [(int(E), "steady_probe", 1.0) for E in self.schedule["steady_probes"]]
            plan.append((int(self.e_commit), "commit", 0.0))
            progressed = False
            unready = False
            for E, kind, halo in plan:
                abs_end = se.SUBSAMPLE * (s + E)
                if raw_total < abs_end:
                    unready = True
                    break
                raw_new = raw[:, self.raw_seen:abs_end]
                self._feed_raw(raw_new)
                if kind == "commit":
                    self._commit_tick(s, E, abs_end)
                    progressed = True
                    break
                self._probe_tick(s, E, kind, halo)
            if unready or not progressed:
                break
        if self.spine_s < t_expected or not self._eos_done:
            self._run_eos(raw)
        wall_s = time.perf_counter() - wall0
        return self._row(key=key, ref=ref, raw_total=raw_total, dur_s=dur_s, wall_s=wall_s)

    def _row(self, *, key: str, ref: str, raw_total: int, dur_s: Optional[float], wall_s: float) -> dict:
        text = se.TDTDecoder.pieces_to_text(self.committed_pieces)
        commit_chunks = [c for c in self.chunks if c["kind"] == "commit"]
        tail_chunks = [c for c in self.chunks if c["kind"] == "eos_tail"]
        probe_ticks = [t for t in self.ticks if t["kind"].endswith("_probe")]
        # probe-token survival vs committed spine token stream, cutoff by horizon >= h
        probe_surv = {}
        for h in self.horizons:
            seq = [tok["token"] for t in probe_ticks for tok in t["tokens"] if tok["horizon"] >= h]
            probe_surv[str(h)] = survival_rate(seq, self.committed_ids)
        # extra decode overhead vs committed decode (per tick)
        probe_dec_ms = [t["dec_s"] * 1000.0 for t in probe_ticks]
        probe_wall_ms = [t["wall_ms"] for t in probe_ticks]
        commit_ms = [(c["enc_s"] + c["dec_s"]) * 1000.0 for c in commit_chunks + tail_chunks]
        tick_ms_all = [c["wall_ms"] for c in commit_chunks + tail_chunks] + probe_wall_ms
        row = {
            "key": key, "ref": ref, "dur_s": (round(float(dur_s), 3) if dur_s is not None
                                              else round(raw_total / 100.0, 3)),
            "raw_mel_frames": int(raw_total), "T_expected": int((raw_total + se.SUBSAMPLE - 1) // se.SUBSAMPLE),
            "committed_text": text, "committed_ids": list(self.committed_ids),
            "committed_pieces": list(self.committed_pieces), "n_committed_tokens": len(self.committed_ids),
            "n_chunks_commit": len(commit_chunks), "n_chunks_eos_tail": len(tail_chunks),
            "n_probe_ticks": len(probe_ticks),
            "probe_token_survival_by_h": probe_surv,
            "n_probe_tokens": sum(t["n_tokens"] for t in probe_ticks),
            "enc_s_total": round(sum(c["enc_s"] for c in self.chunks), 6),
            "enc_s_commit": round(sum(c["enc_s"] for c in commit_chunks), 6),
            "enc_s_eos": round(sum(c["enc_s"] for c in tail_chunks), 6),
            "enc_s_probe": round(sum(t["enc_s"] for t in probe_ticks), 6),
            "dec_s_total": round(sum(c["dec_s"] for c in self.chunks) + sum(t["dec_s"] for t in probe_ticks), 6),
            "probe_dec_ms_stats": _stats_ms(probe_dec_ms),
            "probe_wall_ms_stats": _stats_ms(probe_wall_ms),
            "chunk_ms_stats": _stats_ms(commit_ms),
            "tick_ms_stats": _stats_ms(tick_ms_all),
            "chunk_tick_ms_stats": _stats_ms([c["wall_ms"] for c in commit_chunks + tail_chunks]),
            "chunk_ms_list": [round(float(x), 3) for x in commit_ms],
            "tick_ms_list": [round(float(x), 3) for x in tick_ms_all],
            "wall_s": round(float(wall_s), 3),
            "rss_mb": _rss_mb(),
            "peak_rss_mb": _peak_rss_mb(),
            "ticks": self.ticks, "chunks": self.chunks,
        }
        return row


# ---------------------------------------------------------------------------
# U24 baseline + commit-parity comparison
# ---------------------------------------------------------------------------
def run_u24_baseline(session, tdt_decoder: se.TDTDecoder, raw_mel: np.ndarray, *,
                     core_q: int = 16, lookahead: int = 24, keep_frames: bool = True) -> dict:
    """Exact U24 path for parity: RunningNormalizer update+flush, feed_mel+finish, incremental TDT.

    Normalizer.update is chunk-split invariant and flush() matches session.finish(), so feeding
    the full normalized mel to the encoder yields the same chunk sequence as live streaming.
    """
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(int(core_q), int(lookahead))
    nm = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    norm_mel = nm if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([nm, tail], axis=1), dtype=np.float32)
    enc = se.StatefulParakeetEncoder(
        session, core_q=int(core_q), lookahead=int(lookahead), left_cache=128, cache_window=128,
        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
    enc.conv_halo = "none"
    enc.set_chunk_halo_policy(None)
    tdt = se.IncrementalTDT(tdt_decoder)
    tdt.reset()
    chunks = list(enc.feed_mel(norm_mel)) + list(enc.finish())
    chunk_recs = []
    ids: list[int] = []
    pieces: list[str] = []
    for ch in chunks:
        t0 = time.perf_counter()
        recs = tdt.feed(ch.frames)
        dec_s = time.perf_counter() - t0
        toks = [{"frame": int(r["frame"]), "token": int(r["token"]), "piece": str(r["piece"]), "t_s": float(r["t_s"])}
                for r in recs]
        ids.extend(t["token"] for t in toks)
        pieces.extend(t["piece"] for t in toks)
        chunk_recs.append({
            "chunk": int(ch.chunk), "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "T_new": int(ch.T_new), "core": int(ch.core), "T_total": int(ch.T_total),
            "past_len": int(ch.cache_len_before), "halo_scale": float(ch.conv_halo_scale),
            "n_tokens": len(toks), "tokens": toks, "enc_s": round(float(ch.enc_s), 6),
            "dec_s": round(float(dec_s), 6),
            "frames": np.asarray(ch.frames, dtype=np.float32).copy() if keep_frames else None,
        })
    return {
        "committed_text": se.TDTDecoder.pieces_to_text(pieces),
        "committed_ids": ids, "committed_pieces": pieces, "chunks": chunk_recs,
        "norm_mel_frames": int(norm_mel.shape[1]),
    }


def compare_parity(mtkv_row: dict, baseline: dict, *, atol: float = 0.0) -> dict:
    """Compare MT-KV committed chunks/tokens against the U24 baseline (bit-exact gate)."""
    ma = list(mtkv_row.get("committed_ids", []))
    ba = list(baseline.get("committed_ids", []))
    token_equal = (ma == ba)
    token_diffs = abs(len(ma) - len(ba)) + sum(1 for x, y in zip(ma, ba) if x != y)
    mc = list(mtkv_row.get("chunks", []))
    bc = list(baseline.get("chunks", []))
    maxabs = 0.0
    geom_mismatch = []
    compared = 0
    for i in range(max(len(mc), len(bc))):
        if i >= len(mc) or i >= len(bc):
            geom_mismatch.append({"chunk": i, "reason": "chunk_count_mismatch"})
            continue
        a, b = mc[i], bc[i]
        same_geom = (int(a["emitted_before"]) == int(b["emitted_before"]) and int(a["core"]) == int(b["core"])
                     and int(a["T_new"]) == int(b["T_new"]))
        fa, fb = a.get("frames"), b.get("frames")
        d = None
        if fa is not None and fb is not None and fa.shape == fb.shape:
            d = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
            maxabs = max(maxabs, d)
            compared += 1
        if not same_geom or d is None:
            geom_mismatch.append({"chunk": i, "same_geom": bool(same_geom), "frame_diff": d,
                                  "E": [a.get("T_new"), b.get("T_new")], "core": [a.get("core"), b.get("core")],
                                  "emitted_before": [a.get("emitted_before"), b.get("emitted_before")]})
    exact = bool(token_equal and len(mc) == len(bc) and not geom_mismatch and maxabs <= atol)
    return {
        "exact": exact, "token_equal": bool(token_equal), "n_token_diffs": int(token_diffs),
        "maxabs_commit_frames": float(maxabs), "atol": float(atol),
        "n_chunks_mtkv": len(mc), "n_chunks_u24": len(bc), "n_chunks_compared": compared,
        "geom_mismatch": geom_mismatch[:8],
    }


# ---------------------------------------------------------------------------
# §8.3 mandatory JSON schema + checkpoint/resume
# ---------------------------------------------------------------------------
def new_result_schema(*, experiment_id: str, track: str = "A", config: Optional[dict] = None,
                      dataset: Optional[dict] = None, runtime: Optional[dict] = None,
                      notes: str = "") -> dict:
    gi = git_info()
    return {
        "experiment_id": str(experiment_id),
        "track": str(track),
        "timestamp_iso": utc_now_iso(),
        "git_sha": gi["git_sha"],
        "git_dirty": gi["git_dirty"],
        "runtime": {
            "ort_version": None, "ep": "CPUExecutionProvider", "threads": 2,
            "cpu": _cpu_name(), "contention_flag": False, **(runtime or {}),
        },
        "config": {
            "q_tick": Q_TICK_DEFAULT, "q_commit": Q_COMMIT_DEFAULT, "a_commit": A_COMMIT_DEFAULT,
            "a_min": A_MIN_DEFAULT, "L": SNAP_WINDOW, "W": SNAP_WINDOW,
            "normalizer": "running_two_view", "boundary_fix": "mean_halo",
            "rescue": "off", "final_pass": "off", **(config or {}),
        },
        "dataset": {
            "name": None, "n_utts": 0, "audio_s": 0.0, "scorer": "whisper_proxy", **(dataset or {}),
        },
        "accuracy": {
            "offline_anchor_wer": None, "spine_pure_wer": None, "spine_effective_wer": None,
            "mutable_wer_by_h": {"4": None, "6": None, "8": None, "12": None},
            "token_survival_by_h": {"4": None, "6": None, "8": None, "12": None},
            "flicker_edits_per_100w": None,
            "fallback_count": 0, "rescue_count": 0, "empty_count": 0, "loop_4gram_count": 0,
            "commit_exact_vs_u24": None,
        },
        "latency_s": {
            "tick_s": 0.1, "ttft_p50": None, "mutable_lag_p50": None, "mutable_lag_p95": None,
            "spine_lag_p50": None, "spine_lag_p95": None, "eos_finalize_p50": None,
        },
        "compute": {
            "e2e_rtf": None, "enc_rtf": None, "probe_rtf": None, "dec_rtf": None, "verify_rtf": None,
            "chunk_ms_mean": None, "chunk_ms_p50": None, "chunk_ms_p95": None, "chunk_ms_max": None,
            "peak_rss_mb": None, "steady_rss_mb": None, "cold_start_s": None,
        },
        "gate_verdict": "DIAGNOSTIC",
        "notes": str(notes),
    }


def _count_loop_4gram(text: str) -> bool:
    """Simple 4-gram repetition loop detector (4-gram repeated >= 4x consecutively or count>=6)."""
    words = (text or "").split()
    if len(words) < 16:
        return False
    for i in range(len(words) - 15):
        g = tuple(words[i:i + 4])
        reps = 1
        j = i + 4
        while j + 4 <= len(words) and tuple(words[j:j + 4]) == g:
            reps += 1
            j += 4
        if reps >= 4:
            return True
    return False


def row_without_frames(row: dict) -> dict:
    """JSON-safe checkpoint row: drop raw frame arrays, keep tokens/ticks/timings."""
    out = {k: v for k, v in row.items() if k not in ("chunks", "ticks")}
    out["chunks"] = [{k: v for k, v in c.items() if k != "frames"} for c in row.get("chunks", [])]
    out["ticks"] = list(row.get("ticks", []))
    return out


class Checkpoint:
    """Per-utterance JSONL checkpoint with signature guard + resume (same pattern as full_libri_bench)."""

    def __init__(self, ckpt_dir: Path, signature: dict):
        self.dir = Path(ckpt_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.dir / "run_signature.json"
        self.rows_path = self.dir / "rows.jsonl"
        if self.sig_path.exists():
            old = json.loads(self.sig_path.read_text(encoding="utf-8"))
            if old != signature:
                raise RuntimeError(f"checkpoint dir {self.dir} belongs to a different run signature; "
                                   f"use a fresh --ckpt-dir. old={old} new={signature}")
        else:
            if self.rows_path.exists() and self.rows_path.stat().st_size > 0:
                raise RuntimeError(f"{self.rows_path} exists without run_signature.json; use a fresh --ckpt-dir")
            self.sig_path.write_text(json.dumps(signature, indent=1, sort_keys=True), encoding="utf-8")

    def load_rows(self) -> dict:
        rows: dict[str, dict] = {}
        if not self.rows_path.exists():
            return rows
        with self.rows_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001 - tolerate truncated tail line
                    continue
                if "key" in r:
                    rows[str(r["key"])] = r
        return rows

    def append(self, row: dict) -> None:
        with self.rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def aggregate_rows(rows: list[dict], args, runtime: dict, *, lock_wait_s: float = 0.0,
                   extra_notes: str = "") -> dict:
    """Aggregate per-utterance checkpoint rows into the mandatory §8.3 JSON schema."""
    rows = sorted(rows, key=lambda r: r.get("key", ""))
    audio_s = float(sum(float(r.get("dur_s") or 0.0) for r in rows))
    edits = sum(int((r.get("committed_wer") or {}).get("edits", 0)) for r in rows)
    words = sum(int((r.get("committed_wer") or {}).get("words", 0)) for r in rows)
    penalty = sum(int((r.get("committed_wer") or {}).get("penalty", 0)) for r in rows)
    spine_wer = round(100.0 * (edits + penalty) / words, 4) if words > 0 else None
    # token survival by horizon (matched / n pooled over rows)
    surv_keys = sorted({k for r in rows for k in (r.get("probe_token_survival_by_h") or {})}, key=lambda x: int(x))
    surv_agg = {}
    for k in surv_keys:
        matched = sum(int(r["probe_token_survival_by_h"][k]["matched"]) for r in rows
                      if k in (r.get("probe_token_survival_by_h") or {}))
        n = sum(int(r["probe_token_survival_by_h"][k]["n"]) for r in rows
                if k in (r.get("probe_token_survival_by_h") or {}))
        surv_agg[k] = round(matched / n, 6) if n else None
    enc_s = float(sum(float(r.get("enc_s_total") or 0.0) for r in rows))
    enc_probe = float(sum(float(r.get("enc_s_probe") or 0.0) for r in rows))
    dec_s = float(sum(float(r.get("dec_s_total") or 0.0) for r in rows))
    wall_s = float(sum(float(r.get("wall_s") or 0.0) for r in rows))
    chunk_ms = [float(x) for r in rows for x in (r.get("chunk_ms_list") or [])]
    tick_ms = [float(x) for r in rows for x in (r.get("tick_ms_list") or [])]
    cs = _stats_ms(chunk_ms)
    parity_rows = [r["parity"] for r in rows if isinstance(r.get("parity"), dict)]
    parity_exact = all(bool(p.get("exact")) for p in parity_rows) if parity_rows else None
    maxabs_commit = max((float(p.get("maxabs_commit_frames", 0.0)) for p in parity_rows), default=None)
    empties = sum(1 for r in rows if not (r.get("committed_text") or "").strip())
    loops = sum(1 for r in rows if _count_loop_4gram(r.get("committed_text") or ""))
    # mutable WER scaffolding: left null until offline replay policy is fixed (raw per-tick tokens stored in rows)
    mutable_wer_by_h = {k: None for k in ("4", "6", "8", "12")}
    token_survival_by_h = {k: surv_agg.get(k) for k in ("4", "6", "8", "12")}
    for k in ("16", "20"):
        if k in surv_agg:
            token_survival_by_h[k] = surv_agg[k]
    cfg = {
        "q_tick": int(args.q_tick), "q_commit": int(args.q_commit), "a_commit": int(args.a_commit),
        "a_min": int(args.a_min), "L": 128, "W": 128,
        "normalizer": "running_two_view", "preview_mode": str(args.preview_mode),
        "boundary_fix": "mean_halo_probe_zero_pad_commit", "rescue": "off", "final_pass": "off",
        "spec_tail": bool(args.spec_tail), "parity": bool(args.parity),
        "graph_opts": list(se.DEFAULT_GRAPH_OPTS) + ["conv_halo"],
    }
    experiment_id = f"exp1b_mtkv_q{args.q_tick}_c{args.q_commit}_a{args.a_commit}_amin{args.a_min}"
    res = new_result_schema(
        experiment_id=experiment_id, track="A", config=cfg,
        dataset={"name": str(args.dataset), "n_utts": len(rows), "audio_s": round(audio_s, 2),
                 "scorer": "whisper_proxy"},
        runtime=runtime,
        notes=extra_notes,
    )
    res["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    res["accuracy"]["spine_pure_wer"] = spine_wer
    res["accuracy"]["token_survival_by_h"] = token_survival_by_h
    res["accuracy"]["mutable_wer_by_h"] = mutable_wer_by_h
    res["accuracy"]["empty_count"] = int(empties)
    res["accuracy"]["loop_4gram_count"] = int(loops)
    res["accuracy"]["commit_exact_vs_u24"] = parity_exact
    res["compute"]["e2e_rtf"] = round(wall_s / audio_s, 5) if audio_s > 0 else None
    res["compute"]["enc_rtf"] = round((enc_s + enc_probe) / audio_s, 5) if audio_s > 0 else None
    res["compute"]["probe_rtf"] = round(enc_probe / audio_s, 5) if audio_s > 0 else None
    res["compute"]["dec_rtf"] = round(dec_s / audio_s, 5) if audio_s > 0 else None
    res["compute"]["chunk_ms_mean"] = cs["mean"]
    res["compute"]["chunk_ms_p50"] = cs["p50"]
    res["compute"]["chunk_ms_p95"] = cs["p95"]
    res["compute"]["chunk_ms_max"] = cs["max"]
    res["compute"]["peak_rss_mb"] = max((float(r.get("peak_rss_mb") or 0.0) for r in rows), default=None) or None
    res["compute"]["steady_rss_mb"] = (round(float(np.mean([float(r.get("rss_mb")) for r in rows
                                                              if r.get("rss_mb") is not None])), 1)
                                       if any(r.get("rss_mb") is not None for r in rows) else None)
    # gate verdict (diagnostic unless the full 12-canary parity gate was run)
    if parity_exact is False:
        verdict = "FAIL"
        why = f"commit parity failed (maxabs_commit_frames={maxabs_commit})"
    elif empties or loops:
        verdict = "FAIL"
        why = f"collapse gate failed: empty_count={empties}, loop_4gram_count={loops}"
    elif (args.dataset == "canaries" and {r["key"] for r in rows} >= set(CANARY_12)
          and parity_exact is True and not empties and not loops):
        verdict = "PASS"
        why = "12-canary parity + collapse scaffold gate passed (timing/paced clocks still separate)"
    else:
        verdict = "DIAGNOSTIC"
        why = "partial canary/parity diagnostic run; not a gate verdict"
    res["gate_verdict"] = verdict
    res["diagnostics"] = {
        "why_verdict": why,
        "lock_wait_s": round(float(lock_wait_s), 3),
        "parity_rows": len(parity_rows),
        "maxabs_commit_frames": maxabs_commit,
        "pooled_probe_token_survival_by_h": surv_agg,
        "tick_ms_stats": _stats_ms(tick_ms),
        "chunk_ms_stats": cs,
        "enc_s_total": round(enc_s + enc_probe, 4), "enc_s_commit_eos": round(enc_s, 4),
        "enc_s_probe": round(enc_probe, 4), "dec_s_total": round(dec_s, 4),
        "wall_s_total": round(wall_s, 4),
        "note": ("metrics scaffolding: token_survival_by_h is LCS(probe tokens with horizon>=h, committed token ids); "
                 "mutable_wer_by_h left null pending the settled replay definition (raw per-tick tokens are in ckpt rows)"),
    }
    return res


# ---------------------------------------------------------------------------
# runtime + dataset helpers
# ---------------------------------------------------------------------------
def _load_exp1a():
    try:
        from experiments import exp1a_lookahead as e1a
    except Exception:  # noqa: BLE001
        import exp1a_lookahead as e1a
    return e1a


def preview_capability() -> dict:
    has = hasattr(se.RunningNormalizer, "preview_normalize")
    return {"preview_normalize": bool(has), "blend_tail_kw": bool(has)}


def build_runtime(args):
    """Build the standalone ORT runtime (threads=2, conv_halo graph from rewind cache)."""
    graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
    enc_path = None
    if args.model_dir:
        enc_path = se.resolve_model_paths(args.model_dir).encoder
    cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
    t0 = time.perf_counter()
    session = se.build_encoder_session(enc_path, lookahead_q=int(args.core_q), threads=int(args.threads),
                                       cache_dir=cache_dir, verbose=True, check=True, graph_opts=graph_opts)
    enc = MTKVEncoder(session, core_q=int(args.core_q), lookahead=int(args.lookahead),
                      left_cache=SNAP_WINDOW, cache_window=SNAP_WINDOW, mask_mode="chunk_full",
                      hide_lookahead_keys=False, use_iobinding=True, conv_halo="none",
                      relpos_single_max=bool(getattr(args, "relpos_single_max", False)))
    if not getattr(enc, "_has_halo_graph", False):
        raise RuntimeError("encoder graph lacks halo_scale input; MT-KV needs conv_halo graph_opts")
    tdt_decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
    build_s = time.perf_counter() - t0
    print(f"[mtkv] runtime ready in {build_s:.1f}s: graph_opts={enc.graph_opts} halo_graph={enc._has_halo_graph} "
          f"linpos={enc.use_linpos} pretransposed={enc.linpos_pretransposed} "
          f"preview_normalize={preview_capability()['preview_normalize']}", flush=True)
    return session, enc, tdt_decoder, build_s


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 1B MT-KV prototype skeleton (two-zone clean spine + ephemeral probes)")
    ap.add_argument("--dataset", default="canaries",
                    help="canaries | libri90 | long27 | tv | sample282 (sample282 is pre-normalized: unsupported here)")
    ap.add_argument("--keys", default="", help="comma-separated key filter (e.g. known:258,test-clean:1630)")
    ap.add_argument("--limit", type=int, default=0, help="limit number of utterances (0 = all)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--core-q", type=int, default=Q_COMMIT_DEFAULT)
    ap.add_argument("--lookahead", type=int, default=A_COMMIT_DEFAULT)
    ap.add_argument("--q-tick", type=int, default=Q_TICK_DEFAULT)
    ap.add_argument("--q-commit", type=int, default=Q_COMMIT_DEFAULT)
    ap.add_argument("--a-commit", type=int, default=A_COMMIT_DEFAULT)
    ap.add_argument("--a-min", type=int, default=A_MIN_DEFAULT)
    ap.add_argument("--preview-mode", choices=["auto", "frozen", "blend"], default="auto")
    ap.add_argument("--relpos-single-max", action=argparse.BooleanOptionalAction, default=False,
                    help="Exp 1D.1: serve linear_pos from the bit-exact single-max RelPos slice cache "
                         "(ORT parity PASS on 726 chunks; default off for scaffold reproducibility)")
    ap.add_argument("--parity", action=argparse.BooleanOptionalAction, default=True,
                    help="run U24 baseline on the same raw mel and compare committed chunks/tokens (default: on)")
    ap.add_argument("--spec-tail", action="store_true", help="also run Exp 1A speculative TDT on commit lookahead rows")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="patched-graph cache dir (default wave12/rewind_onnx_cache)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=None,
                    help="seconds to wait for heavy_eval.lock before giving up (default: wait indefinitely)")
    ap.add_argument("--check-env", action="store_true", help="print capability/asset status without ORT or lock")
    ap.add_argument("--dry-run", action="store_true", help="load raw mels + print plan without ORT or lock")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sched = cycle_schedule(args.q_tick, args.q_commit, args.a_commit, args.a_min)
        if args.core_q != args.q_commit or args.lookahead != args.a_commit:
            raise ValueError("this prototype requires --core-q == --q-commit and --lookahead == --a-commit "
                             f"(got {args.core_q}/{args.lookahead} vs {args.q_commit}/{args.a_commit})")
    except Exception as e:  # noqa: BLE001
        print(f"[mtkv] invalid config: {e}", file=sys.stderr)
        return 1

    cap = preview_capability()
    notes = [f"schedule: warmup={sched['warmup_probes']} steady={sched['steady_probes']} commit={sched['e_commit']}"]
    if args.check_env:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
        payload = {
            "schedule": sched, "preview": cap, "canary_12": list(CANARY_12),
            "cache_dir": str(cache_dir), "cache_files": sorted(p.name for p in cache_dir.glob("*")) if cache_dir.exists() else [],
            "blocked": not cap["preview_normalize"],
        }
        if not cap["preview_normalize"]:
            payload["blocked_reason"] = ("RunningNormalizer.preview_normalize missing (Task 0.5 not landed); "
                                         "probe ticks cannot use the read-only two-view normalizer")
        print(json.dumps(payload, indent=1))
        return 0

    # blocked check (preview_normalize is needed for every probe tick; commit ticks alone are not MT-KV)
    if not cap["preview_normalize"]:
        msg = ("BLOCKED: RunningNormalizer.preview_normalize missing (Task 0.5 not landed in "
               "frost/stream/stateful_encoder.py). MT-KV probe ticks cannot run.")
        print("[mtkv] " + msg, file=sys.stderr)
        if args.out_json:
            res = new_result_schema(experiment_id="exp1b_mtkv_blocked", track="A",
                                    dataset={"name": str(args.dataset), "n_utts": 0, "audio_s": 0.0},
                                    notes=msg)
            res["gate_verdict"] = "BLOCKED"
            res["diagnostics"] = {"blocked": True, "reason": msg, "schedule": sched}
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        return 2

    # load dataset items (raw log-mels; cache under wave15)
    try:
        e1a = _load_exp1a()
        keys = [k.strip() for k in args.keys.split(",") if k.strip()] or None
        if args.dataset == "sample282":
            raise ValueError("sample282_runmels.npz holds already-normalized mels; MT-KV needs raw mels for the "
                             "two-view normalizer. Use libri90/long27/tv/canaries.")
        items = e1a.load_dataset_items(ROOT, TMP, args.dataset, keys=keys, limit=(args.limit or None))
        for it in items:
            if it.get("is_normalized"):
                raise ValueError(f"dataset item {it.get('key')} is pre-normalized; MT-KV requires raw mels")
    except Exception as e:  # noqa: BLE001
        print(f"[mtkv] dataset error: {e}", file=sys.stderr)
        return 1
    if not items:
        print("[mtkv] no items selected", file=sys.stderr)
        return 1
    print(f"[mtkv] dataset={args.dataset} n={len(items)} audio_s={sum(float(it.get('dur_s') or 0) for it in items):.1f} "
          f"preview_mode={args.preview_mode} parity={args.parity} spec_tail={args.spec_tail}", flush=True)
    if args.dry_run:
        for it in items:
            rm = it.get("raw_mel")
            print(f"  key={it['key']} dur_s={it.get('dur_s')} raw_mel={None if rm is None else rm.shape} "
                  f"ref_words={len((it.get('ref') or '').split())}")
        return 0

    ckpt = None
    done_rows: dict[str, dict] = {}
    if args.ckpt_dir:
        sig = {
            "experiment_id": f"exp1b_mtkv_q{args.q_tick}_c{args.q_commit}_a{args.a_commit}_amin{args.a_min}",
            "dataset": args.dataset, "keys": [it["key"] for it in items], "threads": int(args.threads),
            "q_tick": int(args.q_tick), "q_commit": int(args.q_commit), "a_commit": int(args.a_commit),
            "a_min": int(args.a_min), "preview_mode": str(args.preview_mode), "parity": bool(args.parity),
            "spec_tail": bool(args.spec_tail), "relpos_single_max": bool(args.relpos_single_max),
            "graph_opts": list(se.DEFAULT_GRAPH_OPTS) + ["conv_halo"],
            "normalizer": "running_two_view",
        }
        ckpt = Checkpoint(Path(args.ckpt_dir), sig)
        done_rows = ckpt.load_rows()
        skipped = [it["key"] for it in items if it["key"] in done_rows]
        if skipped:
            print(f"[mtkv] resuming: {len(skipped)}/{len(items)} rows already in {ckpt.rows_path}", flush=True)

    runtime = {"threads": int(args.threads), "ort_version": _ort_version(), "cpu": _cpu_name()}
    lock_wait_s = 0.0
    rows_this_run: list[dict] = []
    wn = None
    try:
        e1a = _load_exp1a()
        wn = e1a.get_whisper_normalizer()
    except Exception:  # noqa: BLE001
        wn = None
    try:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s = lock.wait_s
            session, enc, tdt_decoder, build_s = build_runtime(args)
            runtime["cold_start_s"] = round(build_s, 2)
            engine = MTKVEngine(enc, tdt_decoder, q_tick=args.q_tick, q_commit=args.q_commit,
                                a_commit=args.a_commit, a_min=args.a_min, preview_mode=args.preview_mode,
                                spec_tail=args.spec_tail, keep_commit_frames=bool(args.parity))
            for idx, it in enumerate(items):
                key = str(it["key"])
                if key in done_rows:
                    continue
                raw = np.asarray(it["raw_mel"], dtype=np.float32)
                ref = str(it.get("ref") or "")
                t0 = time.perf_counter()
                row = engine.run_utterance(raw, key=key, ref=ref, dur_s=float(it.get("dur_s") or raw.shape[1] / 100.0))
                row["committed_text"] = str(row.get("committed_text") or "")
                row["committed_wer"] = (e1a.wer_counts(ref, row["committed_text"], wn) if hasattr(e1a, "wer_counts")
                                        else None)
                if args.parity:
                    base = run_u24_baseline(session, tdt_decoder, raw, core_q=args.core_q, lookahead=args.lookahead,
                                            keep_frames=True)
                    parity = compare_parity(row, base, atol=0.0)
                    parity["u24_committed_text"] = base["committed_text"]
                    row["parity"] = parity
                row_out = row_without_frames(row)
                if ckpt is not None:
                    ckpt.append(row_out)
                done_rows[key] = row_out
                rows_this_run.append(row_out)
                msg = (f"[mtkv] {idx + 1}/{len(items)} {key}: tok={row['n_committed_tokens']} "
                       f"chunks={row['n_chunks_commit']}+{row['n_chunks_eos_tail']} ticks={row['n_probe_ticks']} "
                       f"enc_s={row['enc_s_total']:.2f} wall={row['wall_s']:.2f}s")
                if args.parity:
                    msg += (f" parity_exact={row['parity']['exact']} tok_diffs={row['parity']['n_token_diffs']} "
                            f"maxabs={row['parity']['maxabs_commit_frames']:.3g}")
                print(msg, flush=True)
    except MTKVBlocked as e:
        msg = f"BLOCKED: {e}"
        print("[mtkv] " + msg, file=sys.stderr)
        if args.out_json:
            res = new_result_schema(experiment_id="exp1b_mtkv_blocked", track="A", notes=msg)
            res["gate_verdict"] = "BLOCKED"
            res["diagnostics"] = {"blocked": True, "reason": msg}
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        return 2
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return 1

    all_rows = list(done_rows.values())
    res = aggregate_rows(all_rows, args, runtime, lock_wait_s=lock_wait_s,
                         extra_notes="; ".join(notes) + f"; run_rows={len(rows_this_run)} resumed_rows={len(all_rows)-len(rows_this_run)}")
    res["experiment_id"] = f"exp1b_mtkv_q{args.q_tick}_c{args.q_commit}_a{args.a_commit}_amin{args.a_min}"
    if args.ckpt_dir:
        res["ckpt_dir"] = str(args.ckpt_dir)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=_json_default),
                                       encoding="utf-8")
        print(f"[mtkv] wrote {args.out_json} verdict={res['gate_verdict']}", flush=True)
    else:
        print(json.dumps({k: res[k] for k in ("experiment_id", "dataset", "accuracy", "compute", "gate_verdict")},
                         indent=1, default=_json_default), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

