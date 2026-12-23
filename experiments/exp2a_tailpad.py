#!/usr/bin/env python3
"""Exp 2A -- ephemeral mid-utterance raw-log-mel tail pads at ``A_min=6``.

This is a coding harness, not a result report.  It implements the UNTESTED Phase-2
padding grid from ``docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md`` without changing
any tracked engine file:

* the immutable MT-KV spine is exactly the usual U24/Q16 clean spine;
* every probe is forked from that spine and discarded after decoding;
* ``floor_const`` and ``exp_fade`` pads are built in **raw log-mel**, never audio;
* ``norm_zero`` is the plan's explicit normalized-mel control;
* only real rows ``[0 : E-a_min]`` are decoded.  Synthetic rows are never fed to
  TDT and token horizons are always measured against the real, unpadded edge.
  Every pad length ``P`` is in encoder/conv frames, hence raw/normalized log-mel
  constructors append exactly ``8*P`` columns (and fade ``tau=8P/3`` mel columns).

The paired control is an unpadded, mean-halo probe on the same utterance.  Rows
retain every commit/probe token trace, per-probe noise-floor summaries, blank /
collapse counters, and a documented latest-coverage replay used for WER(h) and
flicker.  All pad construction and replay scheduling is pure numpy/Python and is
unit-tested in ``tests/test_exp2_pads.py``.

No ORT session is constructed by ``--dry-run``, ``--check-env`` or module import.
Real runs are guarded by ``heavy_eval.lock`` and support signed JSONL resume.
"""
from __future__ import annotations

import argparse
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
WAVE15 = TMP / "wave15"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402

A_MIN = 6
Q_TICK = 4
Q_COMMIT = 16
A_COMMIT = 24
HORIZONS = (4, 6, 8, 12)
DB_PER_NAT = 10.0 / math.log(10.0)  # raw log-mel is ln(power + 2^-24)
DEFAULT_DATASETS = ("libri90", "long27", "canaries")
PAD_LENGTHS = {"floor_const": (4, 8, 16, 24), "exp_fade": (8, 16), "norm_zero": (8, 16)}
EXPERIMENT_ID = "exp2a_tailpad_q16_a6"


# ---------------------------------------------------------------------------
# Pure numpy raw-log-mel noise floor + pad construction
# ---------------------------------------------------------------------------
def _raw_mel(raw_mel: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw_mel must be float32-compatible [128, T], got {raw.shape}")
    if raw.shape[1] == 0 and not allow_empty:
        raise ValueError("raw_mel history must contain at least one frame")
    if not np.isfinite(raw).all():
        raise ValueError("raw_mel contains NaN or infinity")
    return raw


def broadband_energy_db(raw_mel: np.ndarray) -> np.ndarray:
    """Exact broadband frame energy in dB from natural-log power mel columns.

    For each frame this computes ``10*log10(mean_b exp(raw[b, t]))`` in float64.
    The max-shifted log-sum-exp avoids overflow.  This definition does not confuse
    a mean of per-bin dB with mean linear power and is deterministic on all finite
    inputs, including constant frames.
    """
    raw = _raw_mel(raw_mel, allow_empty=True)
    if raw.shape[1] == 0:
        return np.zeros((0,), dtype=np.float64)
    x = raw.astype(np.float64)
    mx = np.max(x, axis=0)
    log_mean_power = mx + np.log(np.mean(np.exp(x - mx[None, :]), axis=0))
    return DB_PER_NAT * log_mean_power


def measure_noise_floor(raw_mel: np.ndarray, *, percentile: float = 5.0) -> dict:
    """Measure a causal per-utterance/per-prefix noise floor, per mel bin.

    Frames at or below the running percentile of broadband frame energy are
    selected; their **raw log-mel columns are averaged per bin**.  The returned
    ``floor_raw`` therefore remains in the model's raw log-mel domain.  ``floor_db``
    is exactly ``10/log(10) * floor_raw`` (not a second, incompatible estimator).
    """
    raw = _raw_mel(raw_mel)
    p = float(percentile)
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"percentile must be in [0, 100], got {p}")
    x = raw.astype(np.float64)
    mx = np.max(x, axis=0)
    energy_nat = mx + np.log(np.mean(np.exp(x - mx[None, :]), axis=0))
    energy_db = DB_PER_NAT * energy_nat
    # Select in the underlying natural-log domain, then convert the threshold.
    # This avoids a one-ulp affine-conversion discrepancy at an exact percentile
    # frame and makes the <= threshold inclusion rule deterministic.
    threshold_nat = float(np.percentile(energy_nat, p))
    threshold_db = DB_PER_NAT * threshold_nat
    selected = np.flatnonzero(energy_nat <= threshold_nat)
    if selected.size == 0:  # defensive; percentile of a non-empty array always selects >=1
        selected = np.array([int(np.argmin(energy_db))], dtype=np.int64)
    floor64 = np.mean(raw[:, selected].astype(np.float64), axis=1)
    floor_raw = floor64.astype(np.float32)
    # Report dB for the exact float32 raw floor that is actually injected.
    floor_db = DB_PER_NAT * floor_raw.astype(np.float64)
    if not (np.isfinite(floor_raw).all() and np.isfinite(floor_db).all()):
        raise FloatingPointError("non-finite noise-floor estimate")
    return {
        "percentile": p,
        "frame_count": int(raw.shape[1]),
        "selected_count": int(selected.size),
        "selected_frames": selected.astype(np.int64),
        "frame_energy_db": energy_db,
        "threshold_db": threshold_db,
        "floor_raw": floor_raw,
        "floor_db": floor_db,
    }


def floor_const_pad(raw_history: np.ndarray, pad_frames: int, *, percentile: float = 5.0) -> tuple[np.ndarray, dict]:
    """Repeat the causal raw-log-mel floor for ``P`` encoder frames (``8P`` mels)."""
    p = int(pad_frames)
    if p < 1:
        raise ValueError(f"floor_const requires P >= 1 encoder frame, got {p}")
    stats = measure_noise_floor(raw_history, percentile=percentile)
    stats["pad_encoder_frames"] = p
    stats["pad_mel_frames"] = se.SUBSAMPLE * p
    pad = np.repeat(stats["floor_raw"][:, None], se.SUBSAMPLE * p, axis=1).astype(np.float32, copy=False)
    return np.ascontiguousarray(pad), stats


def exp_fade_pad(raw_history: np.ndarray, pad_frames: int, *, percentile: float = 5.0,
                 tau_frames: Optional[float] = None) -> tuple[np.ndarray, dict]:
    """Exponentially fade from the last real raw-mel frame to the noise floor.

    ``P`` counts encoder/conv frames, hence the raw-mel pad has ``8P`` columns.
    ``tau`` defaults to ``P/3`` encoder frames = ``8P/3`` raw-mel frames as
    pre-registered.  Samples are at integer raw-mel offsets ``0..8P-1``.  The
    usual exponential is endpoint-renormalized so the first synthetic column
    equals ``mel[:, now-1]`` and the last equals the floor exactly (rather than
    leaving an ``exp(-3)`` residual).  Both assignments are explicit to make the
    endpoint contract independent of rounding.  A custom ``tau_frames`` is also
    expressed in raw-mel frames.
    """
    p = int(pad_frames)
    if p < 2:
        raise ValueError(f"exp_fade requires P >= 2 encoder frames (start and floor endpoints), got {p}")
    raw = _raw_mel(raw_history)
    stats = measure_noise_floor(raw, percentile=percentile)
    n_mel = se.SUBSAMPLE * p
    tau = float(n_mel / 3.0 if tau_frames is None else tau_frames)
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau_frames must be finite and > 0 raw-mel frames, got {tau}")
    t = np.arange(n_mel, dtype=np.float64)
    decay = np.exp(-t / tau)
    tail = math.exp(-float(n_mel - 1) / tau)
    weights = (decay - tail) / (1.0 - tail)
    start = raw[:, -1].astype(np.float64)
    floor = stats["floor_raw"].astype(np.float64)
    pad64 = floor[:, None] + (start - floor)[:, None] * weights[None, :]
    pad = pad64.astype(np.float32)
    pad[:, 0] = raw[:, -1]
    pad[:, -1] = stats["floor_raw"]
    if not np.isfinite(pad).all():
        raise FloatingPointError("non-finite exponential fade")
    stats = dict(stats)
    stats["pad_encoder_frames"] = p
    stats["pad_mel_frames"] = n_mel
    stats["tau_frames"] = tau  # raw-mel frames; equals 8P/3 by default
    stats["tau_encoder_frames"] = tau / se.SUBSAMPLE
    stats["fade_weights"] = weights
    return np.ascontiguousarray(pad), stats


def normalized_zero_pad(pad_frames: int) -> np.ndarray:
    """The plan's ``norm_zero`` control: ``8P`` exact normalized-mel zero columns."""
    p = int(pad_frames)
    if p < 1:
        raise ValueError(f"norm_zero requires P >= 1 encoder frame, got {p}")
    return np.zeros((se.N_MELS, se.SUBSAMPLE * p), dtype=np.float32)


def build_raw_tail_pad(raw_history: np.ndarray, kind: str, pad_frames: int, *,
                       percentile: float = 5.0) -> tuple[np.ndarray, dict]:
    """Build a raw-domain pad; ``norm_zero`` is rejected with its domain reason."""
    kind = str(kind).strip().lower()
    if kind == "floor_const":
        return floor_const_pad(raw_history, pad_frames, percentile=percentile)
    if kind == "exp_fade":
        return exp_fade_pad(raw_history, pad_frames, percentile=percentile)
    if kind == "norm_zero":
        raise ValueError("norm_zero is constructed after preview normalization, not in raw log-mel")
    raise ValueError(f"unknown raw tail pad {kind!r}; choose floor_const|exp_fade")


def floor_stats_summary(stats: dict, *, include_bins: bool = False) -> dict:
    """JSON-safe exact floor summary (128 dB bins optionally retained)."""
    floor_raw = np.asarray(stats["floor_raw"], dtype=np.float32)
    floor_db = np.asarray(stats["floor_db"], dtype=np.float64)
    out = {
        "percentile": float(stats["percentile"]),
        "frame_count": int(stats["frame_count"]),
        "selected_count": int(stats["selected_count"]),
        "threshold_db": float(stats["threshold_db"]),
        "floor_db_mean": float(np.mean(floor_db)),
        "floor_db_min": float(np.min(floor_db)),
        "floor_db_max": float(np.max(floor_db)),
        "floor_raw_sha256": hashlib.sha256(np.ascontiguousarray(floor_raw).tobytes()).hexdigest(),
        "energy_db_min": float(np.min(stats["frame_energy_db"])),
        "energy_db_max": float(np.max(stats["frame_energy_db"])),
    }
    if "pad_encoder_frames" in stats:
        out["pad_encoder_frames"] = int(stats["pad_encoder_frames"])
        out["pad_mel_frames"] = int(stats["pad_mel_frames"])
    if "tau_frames" in stats:
        out["tau_mel_frames"] = float(stats["tau_frames"])
        out["tau_encoder_frames"] = float(stats["tau_encoder_frames"])
    if include_bins:
        out["floor_db_by_bin"] = [float(x) for x in floor_db]
        out["selected_frames"] = [int(x) for x in stats["selected_frames"]]
    return out


def hidden_cosine_rel_l2(probe_frames: np.ndarray, whole_frames: np.ndarray) -> dict:
    """Per-real-row probe/whole final-hidden cosine and relative-L2 summaries.

    Inputs must already be aligned to the same absolute real encoder rows.  The
    caller slices off every synthetic pad row before invoking this pure helper.
    """
    p = np.asarray(probe_frames, dtype=np.float32)
    w = np.asarray(whole_frames, dtype=np.float32)
    if p.ndim != 2 or w.ndim != 2 or p.shape != w.shape or p.shape[0] < 1:
        raise ValueError(f"probe/whole hidden arrays must be aligned non-empty [T,D], got {p.shape}/{w.shape}")
    if not (np.isfinite(p).all() and np.isfinite(w).all()):
        raise ValueError("non-finite probe/whole hidden values")
    p64, w64 = p.astype(np.float64), w.astype(np.float64)
    pn = np.linalg.norm(p64, axis=1)
    wn = np.linalg.norm(w64, axis=1)
    denom = pn * wn
    dot = np.sum(p64 * w64, axis=1)
    cosine = np.zeros_like(denom)
    np.divide(dot, denom, out=cosine, where=denom > 0.0)
    cosine[(pn == 0.0) & (wn == 0.0)] = 1.0
    rel_l2 = np.linalg.norm(p64 - w64, axis=1) / np.maximum(wn, 1e-12)
    return {
        "n_rows": int(p.shape[0]), "cosine_mean": float(np.mean(cosine)),
        "cosine_min": float(np.min(cosine)), "rel_l2_mean": float(np.mean(rel_l2)),
        "rel_l2_max": float(np.max(rel_l2)),
    }


def _pool_hidden_metrics(metrics: Sequence[dict]) -> dict:
    valid = [m for m in metrics if m and int(m.get("n_rows", 0)) > 0]
    n = sum(int(m["n_rows"]) for m in valid)
    if not n:
        return {"n_rows": 0, "cosine_mean": None, "rel_l2_mean": None,
                "cosine_min": None, "rel_l2_max": None}
    return {
        "n_rows": int(n),
        "cosine_mean": float(sum(m["cosine_mean"] * m["n_rows"] for m in valid) / n),
        "rel_l2_mean": float(sum(m["rel_l2_mean"] * m["n_rows"] for m in valid) / n),
        "cosine_min": float(min(m["cosine_min"] for m in valid)),
        "rel_l2_max": float(max(m["rel_l2_max"] for m in valid)),
    }


def pad_grid() -> list[dict]:
    """Pre-registered Exp 2A grid, including the paired unpadded control."""
    out = [{"variant": "unpadded_mean", "kind": "none", "P": 0, "domain": "none", "halo": "mean"}]
    for kind, lengths in PAD_LENGTHS.items():
        for p in lengths:
            out.append({"variant": f"{kind}_p{p}", "kind": kind, "P": int(p),
                        "domain": "normalized" if kind == "norm_zero" else "raw_log_mel", "halo": "mean"})
    return out


# ---------------------------------------------------------------------------
# Latest-coverage offline replay (pure token-log scheduling; no ORT)
# ---------------------------------------------------------------------------
def _spine_tokens_by_frame(chunks: Sequence[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for ch in chunks:
        for tok in ch.get("tokens", []):
            out.setdefault(int(tok["frame"]), []).append(tok)
    return out


def coverage_schedule(ticks: Sequence[dict], horizon: int) -> dict[int, int]:
    """Map real encoder frame -> latest probe tick covering it at ``horizon``.

    A probe at spine ``s`` with real width ``E`` decodes rows ``[s, s+E-a_min)``.
    At horizon ``h`` the covered interval is intersected with ``frame <= s+E-1-h``.
    Later ticks replace earlier coverage, matching a mutable display refresh.
    Synthetic pad rows never enter this schedule because ``real_E``/``tick_E`` is
    used, never ``padded_E``.
    """
    h = int(horizon)
    coverage: dict[int, int] = {}
    for i, tick in enumerate(ticks):
        if not str(tick.get("kind", "")).endswith("_probe"):
            continue
        s = int(tick["spine_s"])
        real_e = int(tick.get("real_E", tick["tick_E"]))
        a_min = int(tick.get("a_min", A_MIN))
        rows_emit = int(tick.get("rows_emitted", real_e - a_min))
        lo = s
        hi = min(s + rows_emit, s + real_e - h)
        for frame in range(lo, max(lo, hi)):
            coverage[frame] = i
    return coverage


def replay_tokens_at_horizon(ticks: Sequence[dict], chunks: Sequence[dict], horizon: int,
                             *, total_frames: Optional[int] = None) -> list[dict]:
    """Latest-probe coverage with clean-spine fallback on uncovered frames.

    This is the harness's explicit WER(h) replay definition.  A covered frame uses
    the latest probe's tokens (including *zero* tokens, so probe blank-outs are not
    silently repaired by the spine).  An uncovered frame uses final clean-spine
    tokens.  Frame ownership prevents duplicate tokens across overlapping probes.
    """
    probe_ticks = [t for t in ticks if str(t.get("kind", "")).endswith("_probe")]
    coverage_all = coverage_schedule(ticks, horizon)
    # coverage_schedule indexes the original tick list; use direct lookup there.
    spine = _spine_tokens_by_frame(chunks)
    if total_frames is None:
        candidates = list(coverage_all) + list(spine)
        total_frames = (max(candidates) + 1) if candidates else 0
    by_tick_tokens: dict[tuple[int, int], list[dict]] = {}
    for original_i, tick in enumerate(ticks):
        if not str(tick.get("kind", "")).endswith("_probe"):
            continue
        for tok in tick.get("tokens", []):
            if int(tok.get("horizon", -10**9)) >= int(horizon):
                by_tick_tokens.setdefault((original_i, int(tok["frame"])), []).append(tok)
    out: list[dict] = []
    for frame in range(max(0, int(total_frames))):
        tick_i = coverage_all.get(frame)
        if tick_i is None:
            out.extend(spine.get(frame, []))
        else:
            out.extend(by_tick_tokens.get((tick_i, frame), []))
    if not probe_ticks and not chunks:
        return []
    return out


def display_snapshot(tick: dict, horizon: int) -> str:
    """Committed-prefix text + current real probe tokens with horizon >= h."""
    pieces = list(tick.get("spine_pieces", []))
    pieces.extend(str(t["piece"]) for t in tick.get("tokens", []) if int(t.get("horizon", -10**9)) >= int(horizon))
    return se.TDTDecoder.pieces_to_text(pieces)


def _word_edits(a: str, b: str) -> int:
    from frost.wer import _edit_distance
    return int(_edit_distance((a or "").lower().split(), (b or "").lower().split()))


def analyze_probe_row(row: dict, *, wn=None) -> dict:
    """Attach replay WER inputs, flicker, punctuation and blank/collapse metrics."""
    ticks = list(row.get("ticks", []))
    chunks = list(row.get("chunks", []))
    ref = str(row.get("ref", ""))
    total_frames = int(row.get("T_expected", 0))
    spine_ids = [int(x) for x in row.get("committed_ids", [])]
    spine_text = str(row.get("committed_text", ""))
    spine_words = len(e1a._norm_text(wn, spine_text).split())
    replay: dict[str, dict] = {}
    flicker: dict[str, dict] = {}
    for h in HORIZONS:
        toks = replay_tokens_at_horizon(ticks, chunks, h, total_frames=total_frames)
        text = se.TDTDecoder.pieces_to_text([str(t["piece"]) for t in toks])
        replay_ids = [int(t["token"]) for t in toks]
        mutable_ids = [int(tok["token"]) for t in ticks if str(t.get("kind", "")).endswith("_probe")
                       for tok in t.get("tokens", []) if int(tok.get("horizon", -10**9)) >= int(h)]
        matched = e1a.lcs_length(mutable_ids, spine_ids)
        snapshots = [display_snapshot(t, h) for t in ticks if str(t.get("kind", "")).endswith("_probe")]
        revisions = sum(_word_edits(a, b) for a, b in zip(snapshots, snapshots[1:]))
        replay[str(h)] = {
            "text": text, "replay_n_tokens": len(replay_ids), "n_tokens": len(mutable_ids),
            "token_survival_vs_spine": (round(matched / len(mutable_ids), 6) if mutable_ids else None),
            "token_lcs_matched": int(matched),
            "wer": e1a.wer_counts(ref, text, wn),
        }
        flicker[str(h)] = {
            "revision_edits": int(revisions), "spine_words": int(spine_words),
            "edits_per_100w": (round(100.0 * revisions / spine_words, 6) if spine_words else None),
            "n_snapshots": len(snapshots),
        }
    probes = [t for t in ticks if str(t.get("kind", "")).endswith("_probe")]
    blank = sum(1 for t in probes if int(t.get("n_tokens", 0)) == 0)
    speech_blank = sum(1 for t in probes if int(t.get("n_tokens", 0)) == 0 and bool(t.get("speech_active")))
    run = max_run = 0
    for t in probes:
        if int(t.get("n_tokens", 0)) == 0 and bool(t.get("speech_active")):
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    early_eos_ticks = sum(1 for t in probes if any(any(c in str(tok.get("piece", "")) for c in ".?!")
                                                   for tok in t.get("tokens", [])))
    early_eos_tokens = sum(1 for t in probes for tok in t.get("tokens", [])
                           if any(c in str(tok.get("piece", "")) for c in ".?!"))
    text6 = replay["6"]["text"]
    row["probe_replay_by_h"] = replay
    row["flicker_by_h"] = flicker
    row["collapse_blank_metrics"] = {
        "probe_ticks": len(probes), "blank_probe_ticks": int(blank),
        "speech_active_blank_probe_ticks": int(speech_blank),
        "max_speech_active_blank_run": int(max_run),
        "probe_collapse_count": int(max_run >= 2),
        "empty_replay_h6_count": int(not text6.strip()),
        "loop_4gram_h6_count": int(mtkv._count_loop_4gram(text6)),
    }
    row["punctuation_metrics"] = {
        "replay_h6_sentence_punctuation_count": int(sum(text6.count(c) for c in ".?!")),
        "early_eos_probe_tokens": int(early_eos_tokens),
        "early_eos_probe_ticks": int(early_eos_ticks),
    }
    return row


# ---------------------------------------------------------------------------
# Probe-only MT-KV adapter
# ---------------------------------------------------------------------------
class TailPadEngine(mtkv.MTKVEngine):
    """MT-KV engine overriding only ephemeral ``_probe_tick`` construction."""

    def __init__(self, *args, pad_kind: str = "none", pad_frames: int = 0,
                 halo_mode: str = "mean", floor_percentile: float = 5.0, **kwargs):
        self.pad_kind = str(pad_kind).strip().lower()
        self.pad_frames = int(pad_frames)
        self.halo_mode = se.normalize_halo_mode(halo_mode)
        self.floor_percentile = float(floor_percentile)
        self._raw_current: Optional[np.ndarray] = None
        # Optional [T_expected,1024] whole-file hidden anchor, shared by variants.
        self.whole_frames: Optional[np.ndarray] = None
        if self.pad_kind == "none":
            if self.pad_frames != 0:
                raise ValueError("pad_kind='none' requires P=0")
        elif self.pad_kind not in PAD_LENGTHS:
            raise ValueError(f"unknown pad_kind {self.pad_kind!r}")
        elif self.pad_frames not in PAD_LENGTHS[self.pad_kind]:
            raise ValueError(f"{self.pad_kind} P must be in {PAD_LENGTHS[self.pad_kind]}, got {self.pad_frames}")
        super().__init__(*args, **kwargs)

    def run_utterance(self, raw_mel: np.ndarray, **kwargs) -> dict:
        self._raw_current = _raw_mel(raw_mel)
        row = super().run_utterance(self._raw_current, **kwargs)
        full_floor = measure_noise_floor(self._raw_current, percentile=self.floor_percentile)
        row["utterance_noise_floor"] = floor_stats_summary(full_floor, include_bins=True)
        row["probe_vs_whole_hidden"] = _pool_hidden_metrics(
            [t.get("probe_vs_whole_hidden") for t in self.ticks])
        row["pad_config"] = {"kind": self.pad_kind, "P": self.pad_frames,
                             "halo": self.halo_mode, "floor_percentile": self.floor_percentile}
        return row

    def _probe_tick(self, s: int, E: int, kind: str, halo_scale: float = 1.0) -> dict:
        del halo_scale  # the experiment config, not the commit policy, controls probe halo
        wall0 = time.perf_counter()
        s, E = int(s), int(E)
        abs_end = se.SUBSAMPLE * (s + E)
        mel_start = 0 if s == 0 else se.SUBSAMPLE * s - se.SUBSAMPLE
        real_mel, preview_n, blend_used = self._mel_window_for_tick(s, E, abs_end)
        if self._raw_current is None or abs_end > self._raw_current.shape[1]:
            raise RuntimeError("TailPadEngine has no causal raw history through this probe")
        raw_history = self._raw_current[:, :abs_end]
        p = self.pad_frames
        pad_stats = None
        if p:
            if self.pad_kind == "norm_zero":
                pad_norm = normalized_zero_pad(p)
                # Full-utterance floor diagnostics are already attached by
                # run_utterance; do not charge this control for unused per-tick stats.
                pad_stats = None
            else:
                raw_pad, pad_stats_raw = build_raw_tail_pad(
                    raw_history, self.pad_kind, p, percentile=self.floor_percentile)
                pad_stats = floor_stats_summary(pad_stats_raw)
                # When preview blending is active, include real pending + synthetic frames
                # in the temporary stats, but retain the already-built real normalized
                # window unchanged.  Only the appended pad columns are consumed.
                if preview_n:
                    pending_raw = self.norm._pending[:, :preview_n]
                    joined = np.ascontiguousarray(np.concatenate([pending_raw, raw_pad], axis=1))
                    joined_norm = mtkv.preview_normalize_tail(self.norm, joined, blend=blend_used)
                    pad_norm = np.ascontiguousarray(joined_norm[:, -raw_pad.shape[1]:])
                else:
                    pad_norm = mtkv.preview_normalize_tail(self.norm, raw_pad, blend=blend_used)
            if pad_norm.shape != (se.N_MELS, se.SUBSAMPLE * p):
                raise RuntimeError(f"normalized pad shape {pad_norm.shape} != (128, {se.SUBSAMPLE * p})")
            mel = np.ascontiguousarray(np.concatenate([real_mel, pad_norm], axis=1))
        else:
            mel = real_mel
        padded_E = E + p
        self._fork_encoder(mel, mel_start, abs_end + se.SUBSAMPLE * p, s)
        self.enc.conv_halo = self.halo_mode
        self.enc.set_chunk_halo_policy(None)
        # _run_chunk caps E at core_q + encoder.lookahead.  Temporarily widen
        # that runner-side cap for P>E_remaining pads (the combined graph itself
        # has dynamic E); restore U24 before any commit/other engine can run.
        original_lookahead = int(self.enc.lookahead)
        self.enc.lookahead = max(0, padded_E - int(self.enc.core_q))
        try:
            # Short warmup graphs need a tail-shaped T_expected.  The fork is
            # discarded, so its core width has no effect on the immutable spine.
            T_exp = (s + padded_E) if padded_E < int(self.enc.core_q) else None
            ch, full = self.enc.run_tick_captured(T_exp)
            enc_s = float(ch.enc_s)
        finally:
            self.enc.lookahead = original_lookahead
            self._restore_spine_encoder()
        if int(ch.T_new) != padded_E or int(ch.emitted_before) != s:
            raise RuntimeError(f"padded probe geometry mismatch E={E} P={p} s={s}: "
                               f"T_new={ch.T_new} emitted={ch.emitted_before}")
        rows_emit = E - int(self.a_min)
        if rows_emit <= 0:
            raise RuntimeError(f"real probe E={E} emits no rows at a_min={self.a_min}")
        if full.shape[0] != padded_E:
            raise RuntimeError(f"captured rows {full.shape} do not equal padded E={padded_E}")
        hidden = None
        if self.whole_frames is not None:
            whole_real = np.asarray(self.whole_frames[s:s + rows_emit], dtype=np.float32)
            # Same real-row slice as TDT: no synthetic hidden row is ever scored.
            hidden = hidden_cosine_rel_l2(full[:rows_emit], whole_real)
        self._restore_spine_tdt()
        # Hard guarantee: P synthetic rows are sliced off before TDT.
        real_frames = np.ascontiguousarray(full[:rows_emit], dtype=np.float32)
        t0 = time.perf_counter()
        recs = self.tdt.feed(real_frames)
        dec_s = time.perf_counter() - t0
        self._restore_spine_tdt()
        tokens = []
        for r in recs:
            frame = int(r["frame"])
            if not (s <= frame < s + rows_emit):
                raise RuntimeError(f"synthetic/out-of-range probe token frame {frame} at s={s} rows={rows_emit}")
            local_j = frame - s
            horizon = (s + E - 1) - frame  # REAL right edge, never padded_E
            if horizon < self.a_min:
                raise RuntimeError(f"real probe token horizon {horizon} < a_min={self.a_min}")
            tokens.append({"frame": frame, "local_j": local_j, "horizon": horizon,
                           "token": int(r["token"]), "piece": str(r["piece"]), "t_s": float(r["t_s"])})
        raw_lo = min(abs_end, se.SUBSAMPLE * s)
        raw_hi = min(abs_end, se.SUBSAMPLE * (s + rows_emit))
        active_slice = raw_history[:, raw_lo:raw_hi]
        raw_max = float(np.max(active_slice)) if active_slice.shape[1] else None
        spine_pieces = list(self.committed_pieces)
        snap_text = se.TDTDecoder.pieces_to_text(spine_pieces + [t["piece"] for t in tokens])
        tick = {
            "kind": str(kind), "spine_s": s, "tick_E": E, "real_E": E,
            "padded_E": padded_E, "pad_kind": self.pad_kind, "pad_frames": p,
            "pad_mel_frames": se.SUBSAMPLE * p, "pad_position_mel": abs_end,
            "pad_position_s": float(abs_end / 100.0), "a_min": int(self.a_min),
            "halo_scale": float(ch.conv_halo_scale), "rows_emitted": rows_emit,
            "synthetic_rows_decoded": 0, "preview_frames": int(preview_n),
            "preview_blend": bool(blend_used), "noise_floor": pad_stats,
            "probe_vs_whole_hidden": hidden,
            "speech_active": bool(raw_max is not None and raw_max > se.GATE_RAW_MEL_MAX),
            "raw_mel_max": raw_max, "enc_s": round(enc_s, 6), "dec_s": round(float(dec_s), 6),
            "wall_ms": round((time.perf_counter() - wall0) * 1000.0, 3),
            "n_tokens": len(tokens), "tokens": tokens, "spine_pieces": spine_pieces,
            "display_text_snapshot": snap_text,
        }
        self.ticks.append(tick)
        return tick


# ---------------------------------------------------------------------------
# Checkpoint rows + paired metrics
# ---------------------------------------------------------------------------
def finalize_run(row: dict, *, wn=None) -> dict:
    row["committed_wer"] = e1a.wer_counts(str(row.get("ref", "")), str(row.get("committed_text", "")), wn)
    return analyze_probe_row(row, wn=wn)


def json_safe_run(row: dict) -> dict:
    """Drop activation arrays while preserving every token/chunk/probe trace."""
    return mtkv.row_without_frames(row)


def _pct_change(new: float, old: float) -> Optional[float]:
    # None means undefined (zero baseline); callers separately flag new-from-zero
    # events so a surge is neither hidden nor serialized as non-standard Infinity.
    if old == 0:
        return None
    return 100.0 * (new - old) / old


def paired_comparison(control: dict, variant: dict) -> dict:
    """Per-utterance Exp 2A pass/kill fields versus unpadded mean-halo."""
    out: dict = {"wer_delta_pp_by_h": {}, "flicker_rel_drop_pct_by_h": {}}
    for h in HORIZONS:
        k = str(h)
        cw, vw = control["probe_replay_by_h"][k]["wer"], variant["probe_replay_by_h"][k]["wer"]
        c = 100.0 * (cw["edits"] + cw["penalty"]) / cw["words"] if cw["words"] else None
        v = 100.0 * (vw["edits"] + vw["penalty"]) / vw["words"] if vw["words"] else None
        out["wer_delta_pp_by_h"][k] = (v - c) if c is not None and v is not None else None
        cf = control["flicker_by_h"][k]["edits_per_100w"]
        vf = variant["flicker_by_h"][k]["edits_per_100w"]
        out["flicker_rel_drop_pct_by_h"][k] = (None if cf in (None, 0) or vf is None else 100.0 * (cf - vf) / cf)
    cb = control["collapse_blank_metrics"]
    vb = variant["collapse_blank_metrics"]
    cp = control["punctuation_metrics"]
    vp = variant["punctuation_metrics"]
    out.update({
        "new_probe_collapses": int(vb["probe_collapse_count"] - cb["probe_collapse_count"]),
        "new_loops_h6": int(vb["loop_4gram_h6_count"] - cb["loop_4gram_h6_count"]),
        "speech_blank_tick_delta": int(vb["speech_active_blank_probe_ticks"] - cb["speech_active_blank_probe_ticks"]),
        "punctuation_delta_count": int(vp["replay_h6_sentence_punctuation_count"] - cp["replay_h6_sentence_punctuation_count"]),
        "punctuation_delta_pct": _pct_change(vp["replay_h6_sentence_punctuation_count"],
                                               cp["replay_h6_sentence_punctuation_count"]),
        "punctuation_new_from_zero": bool(cp["replay_h6_sentence_punctuation_count"] == 0 and
                                           vp["replay_h6_sentence_punctuation_count"] > 0),
        "early_eos_delta_pct": _pct_change(vp["early_eos_probe_tokens"], cp["early_eos_probe_tokens"]),
        "early_eos_new_from_zero": bool(cp["early_eos_probe_tokens"] == 0 and vp["early_eos_probe_tokens"] > 0),
        "latency_delta_ms_per_probe": float(variant["probe_wall_ms_stats"]["mean"] - control["probe_wall_ms_stats"]["mean"])
        if variant["probe_wall_ms_stats"].get("n") and control["probe_wall_ms_stats"].get("n") else None,
    })
    return out


# ---------------------------------------------------------------------------
# Mandatory §8.3 aggregation
# ---------------------------------------------------------------------------
def _pool_wer(runs: Sequence[dict], horizon: int) -> Optional[float]:
    counts = [r["probe_replay_by_h"][str(horizon)]["wer"] for r in runs]
    edits = sum(int(w["edits"]) for w in counts)
    penalty = sum(int(w["penalty"]) for w in counts)
    words = sum(int(w["words"]) for w in counts)
    return round(100.0 * (edits + penalty) / words, 4) if words else None


def _pool_spine_wer(runs: Sequence[dict]) -> Optional[float]:
    edits = sum(int(r["committed_wer"]["edits"]) for r in runs)
    penalty = sum(int(r["committed_wer"]["penalty"]) for r in runs)
    words = sum(int(r["committed_wer"]["words"]) for r in runs)
    return round(100.0 * (edits + penalty) / words, 4) if words else None


def _variant_aggregate(rows: Sequence[dict], variant: str) -> dict:
    runs = [r["runs"][variant] for r in rows]
    audio_s = sum(float(r.get("dur_s", 0.0)) for r in rows)
    enc_s = sum(float(r.get("enc_s_total", 0.0)) + float(r.get("enc_s_probe", 0.0)) for r in runs)
    dec_s = sum(float(r.get("dec_s_total", 0.0)) for r in runs)
    wall_s = sum(float(r.get("wall_s", 0.0)) for r in runs)
    probe_wall = [float(t["wall_ms"]) for r in runs for t in r.get("ticks", [])]
    chunk_ms = [float(x) for r in runs for x in r.get("chunk_ms_list", [])]
    flicker = {}
    survival = {}
    for h in HORIZONS:
        edits = sum(int(r["flicker_by_h"][str(h)]["revision_edits"]) for r in runs)
        words = sum(int(r["flicker_by_h"][str(h)]["spine_words"]) for r in runs)
        flicker[str(h)] = round(100.0 * edits / words, 6) if words else None
        matched = sum(int(r["probe_replay_by_h"][str(h)]["token_lcs_matched"]) for r in runs)
        n_tokens = sum(int(r["probe_replay_by_h"][str(h)]["n_tokens"]) for r in runs)
        survival[str(h)] = round(matched / n_tokens, 6) if n_tokens else None
    collapse = {
        key: sum(int(r["collapse_blank_metrics"][key]) for r in runs)
        for key in ("blank_probe_ticks", "speech_active_blank_probe_ticks", "probe_collapse_count",
                    "empty_replay_h6_count", "loop_4gram_h6_count")
    }
    punct = {
        key: sum(int(r["punctuation_metrics"][key]) for r in runs)
        for key in ("replay_h6_sentence_punctuation_count", "early_eos_probe_tokens", "early_eos_probe_ticks")
    }
    hidden = _pool_hidden_metrics([r.get("probe_vs_whole_hidden") for r in runs])
    hidden["diagnostic_utts"] = sum(1 for r in runs if int((r.get("probe_vs_whole_hidden") or {}).get("n_rows", 0)) > 0)
    return {
        "n_utts": len(runs), "audio_s": round(audio_s, 3),
        "spine_pure_wer": _pool_spine_wer(runs),
        "mutable_wer_by_h": {str(h): _pool_wer(runs, h) for h in HORIZONS},
        "token_survival_by_h": survival,
        "flicker_edits_per_100w_by_h": flicker,
        "collapse_blank_metrics": collapse, "punctuation_metrics": punct,
        "probe_vs_whole_hidden": hidden,
        "compute": {
            "e2e_rtf": round(wall_s / audio_s, 5) if audio_s else None,
            "enc_rtf": round(enc_s / audio_s, 5) if audio_s else None,
            "dec_rtf": round(dec_s / audio_s, 5) if audio_s else None,
            "probe_wall_ms": mtkv._stats_ms(probe_wall), "chunk_ms": mtkv._stats_ms(chunk_ms),
        },
    }


def aggregate_results(rows: Sequence[dict], args, runtime: dict, *, lock_wait_s: float = 0.0,
                      variants: Optional[Sequence[str]] = None) -> dict:
    names = list(variants or [v["variant"] for v in pad_grid()])
    aggs = {name: _variant_aggregate(rows, name) for name in names}
    baseline = aggs["unpadded_mean"]
    comparisons = {}
    for name in names:
        if name == "unpadded_mean":
            continue
        a, b = baseline, aggs[name]
        spec = next(v for v in pad_grid() if v["variant"] == name)
        deltas = {str(h): (round(a["mutable_wer_by_h"][str(h)] - b["mutable_wer_by_h"][str(h)], 4)
                           if a["mutable_wer_by_h"][str(h)] is not None and b["mutable_wer_by_h"][str(h)] is not None else None)
                  for h in HORIZONS}  # positive = improvement
        flick_drop = {str(h): (None if baseline["flicker_edits_per_100w_by_h"][str(h)] in (None, 0)
                               or b["flicker_edits_per_100w_by_h"][str(h)] is None else
                               100.0 * (baseline["flicker_edits_per_100w_by_h"][str(h)] -
                                        b["flicker_edits_per_100w_by_h"][str(h)]) /
                               baseline["flicker_edits_per_100w_by_h"][str(h)]) for h in HORIZONS}
        lat = None
        if baseline["compute"]["probe_wall_ms"]["n"] and b["compute"]["probe_wall_ms"]["n"]:
            lat = round(b["compute"]["probe_wall_ms"]["mean"] - baseline["compute"]["probe_wall_ms"]["mean"], 4)
        punct_old = baseline["punctuation_metrics"]["replay_h6_sentence_punctuation_count"]
        punct_new = b["punctuation_metrics"]["replay_h6_sentence_punctuation_count"]
        eos_old = baseline["punctuation_metrics"]["early_eos_probe_tokens"]
        eos_new = b["punctuation_metrics"]["early_eos_probe_tokens"]
        punct_delta = _pct_change(punct_new, punct_old)
        eos_delta = _pct_change(eos_new, eos_old)
        new_collapses = b["collapse_blank_metrics"]["probe_collapse_count"] - baseline["collapse_blank_metrics"]["probe_collapse_count"]
        new_loops = b["collapse_blank_metrics"]["loop_4gram_h6_count"] - baseline["collapse_blank_metrics"]["loop_4gram_h6_count"]
        accuracy_pass = all(deltas[str(h)] is not None and deltas[str(h)] >= 0.8 for h in (4, 6))
        flicker_pass = flick_drop["6"] is not None and flick_drop["6"] >= 5.0
        latency_ok = spec["P"] > 16 or (lat is not None and lat <= 50.0)
        punctuation_ok = not ((punct_old == 0 and punct_new > 0) or (eos_old == 0 and eos_new > 0) or
                              (punct_delta is not None and punct_delta > 15.0) or
                              (eos_delta is not None and eos_delta > 15.0))
        comparisons[name] = {
            "wer_improvement_pp_by_h_vs_unpadded": deltas,
            "flicker_rel_drop_pct_by_h": flick_drop,
            "latency_delta_ms_per_probe": lat,
            "new_probe_collapses": int(new_collapses), "new_loops_h6": int(new_loops),
            "punctuation_delta_pct": punct_delta, "early_eos_delta_pct": eos_delta,
            "pass_criteria": {"wer_h4_and_h6_ge_0_8pp": bool(accuracy_pass),
                              "flicker_h6_rel_drop_ge_5pct": bool(flicker_pass),
                              "latency_le_50ms_for_p_le_16": bool(latency_ok),
                              "punctuation_early_eos_surge_le_15pct": bool(punctuation_ok),
                              "no_new_collapse_or_loop": bool(new_collapses <= 0 and new_loops <= 0)},
            "kill_criteria": {
                "wer_h6_worse_or_within_plus_minus_0_2pp": bool(deltas["6"] is not None and deltas["6"] <= 0.2),
                "punctuation_or_early_eos_jump_gt_15pct": not punctuation_ok,
            },
        }
        comparisons[name]["pass"] = bool((accuracy_pass or flicker_pass) and latency_ok and punctuation_ok
                                          and new_collapses <= 0 and new_loops <= 0)
    full_default = (not args.keys and not args.limit and set(args.datasets.split(",")) >= set(DEFAULT_DATASETS))
    any_pass = any(c.get("pass") for c in comparisons.values())
    all_kill = bool(comparisons) and all(c["kill_criteria"]["wer_h6_worse_or_within_plus_minus_0_2pp"]
                                        for c in comparisons.values())
    any_punctuation_kill = any(c["kill_criteria"]["punctuation_or_early_eos_jump_gt_15pct"]
                               for c in comparisons.values())
    verdict = "PASS" if full_default and any_pass else ("FAIL" if full_default and all_kill else "DIAGNOSTIC")
    cfg = {"q_tick": Q_TICK, "q_commit": Q_COMMIT, "a_commit": A_COMMIT, "a_min": A_MIN,
           "L": 128, "W": 128, "normalizer": f"running_two_view_{args.preview_mode}",
           "boundary_fix": "mean_halo_probe_zero_pad_commit", "rescue": "off", "final_pass": "off",
           "pad_grid": pad_grid(), "horizons": list(HORIZONS), "whole_hidden_diagnostic_utts": int(args.whole_hidden)}
    res = mtkv.new_result_schema(
        experiment_id=EXPERIMENT_ID, track="A", config=cfg,
        dataset={"name": str(args.datasets), "n_utts": len(rows),
                 "audio_s": round(sum(float(r.get("dur_s", 0.0)) for r in rows), 2), "scorer": "whisper_proxy"},
        runtime=runtime,
        notes="UNTESTED hypothesis harness; positive WER deltas in diagnostics are improvements vs same-utterance unpadded mean-halo.")
    res["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    res["accuracy"].update({
        "spine_pure_wer": baseline["spine_pure_wer"], "spine_effective_wer": baseline["spine_pure_wer"],
        "mutable_wer_by_h": baseline["mutable_wer_by_h"],
        "token_survival_by_h": baseline["token_survival_by_h"],
        "flicker_edits_per_100w": baseline["flicker_edits_per_100w_by_h"]["6"],
        "empty_count": baseline["collapse_blank_metrics"]["empty_replay_h6_count"],
        "loop_4gram_count": baseline["collapse_blank_metrics"]["loop_4gram_h6_count"],
        # Exp 2A checks all padded spines against its MT-KV control; direct U24
        # graph/frame parity is measured explicitly by Exp 2B instead.
        "commit_exact_vs_u24": None,
    })
    res["latency_s"]["tick_s"] = Q_TICK * se.FRAME_S
    res["compute"].update({
        "e2e_rtf": baseline["compute"]["e2e_rtf"], "enc_rtf": baseline["compute"]["enc_rtf"],
        "dec_rtf": baseline["compute"]["dec_rtf"],
        "chunk_ms_mean": baseline["compute"]["chunk_ms"]["mean"],
        "chunk_ms_p50": baseline["compute"]["chunk_ms"]["p50"],
        "chunk_ms_p95": baseline["compute"]["chunk_ms"]["p95"],
        "chunk_ms_max": baseline["compute"]["chunk_ms"]["max"],
    })
    res["gate_verdict"] = verdict
    res["diagnostics"] = {
        "control_variant": "unpadded_mean", "variants": aggs, "paired_comparisons": comparisons,
        "commit_ids_exact_vs_unpadded_control": (all(bool(r.get("spine_ids_exact_vs_control", False)) for r in rows)
                                                 if rows else None),
        "latest_coverage_replay": ("For each h, each real frame uses the latest probe covering it at that horizon "
                                   "(zero tokens included); uncovered frames use clean-spine tokens. No synthetic row is eligible."),
        "token_survival_definition": "LCS(all mutable probe token ids at horizon>=h, final spine ids) / mutable probe token count; spine replay fallback is excluded.",
        "lock_wait_s": round(float(lock_wait_s), 3),
        "kill_evaluation": {"all_variants_wer_h6_worse_or_within_plus_minus_0_2pp": bool(all_kill),
                            "any_variant_punctuation_or_early_eos_jump_gt_15pct": bool(any_punctuation_kill)},
        "full_preregistered_dataset_gate": bool(full_default),
        "noise_floor_definition": "5th percentile of 10*log10(mean_b exp(raw_logmel_b,t)); average selected raw columns per bin; dB=10/ln(10)*raw",
    }
    return res


# ---------------------------------------------------------------------------
# CLI / ORT runtime (lock-guarded only below the dry-run return)
# ---------------------------------------------------------------------------
def whole_hidden_running(session, raw_mel: np.ndarray) -> np.ndarray:
    """Whole-file final hidden anchor using the same RunningNormalizer schedule."""
    raw = _raw_mel(raw_mel)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(Q_COMMIT, A_COMMIT)
    released = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    norm_mel = (released if tail.shape[1] == 0 else
                np.ascontiguousarray(np.concatenate([released, tail], axis=1)))
    return np.ascontiguousarray(se.single_shot_encode(session, norm_mel), dtype=np.float32)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 2A raw-log-mel tail padding inside clean-spine MT-KV probes")
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                    help="comma list: libri90,long27,canaries (default), plus tv,monsoon6 if assets exist")
    ap.add_argument("--keys", default="", help="optional comma key filter applied to each dataset")
    ap.add_argument("--limit", type=int, default=0, help="limit utterances per dataset (0=all)")
    ap.add_argument("--variants", default="all", help="all or comma variant ids (unpadded_mean is always included)")
    ap.add_argument("--preview-mode", choices=("auto", "frozen", "blend"), default="auto")
    ap.add_argument("--floor-percentile", type=float, default=5.0)
    ap.add_argument("--whole-hidden", type=int, default=10, metavar="N",
                    help="probe-vs-whole hidden cosine/rel-L2 on first N work items (0=off; default 10)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="load raw mels and print pad plan; no ORT or lock")
    return ap.parse_args(argv)


def _selected_variants(arg: str) -> list[dict]:
    grid = pad_grid()
    by_name = {v["variant"]: v for v in grid}
    if str(arg).strip().lower() == "all":
        return grid
    wanted = [x.strip() for x in str(arg).split(",") if x.strip()]
    bad = [x for x in wanted if x not in by_name]
    if bad:
        raise ValueError(f"unknown Exp 2A variants {bad}; choose from {list(by_name)}")
    if "unpadded_mean" not in wanted:
        wanted.insert(0, "unpadded_mean")
    return [by_name[x] for x in wanted]


def _load_work(args) -> list[tuple[str, dict]]:
    work = []
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] or None
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        items = e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(args.limit or None))
        for item in items:
            if item.get("is_normalized"):
                raise ValueError(f"{ds}:{item.get('key')} is pre-normalized; Exp 2A requires raw log-mel")
            work.append((ds, item))
    if not work:
        raise ValueError("no dataset items selected")
    return work


def _signature(args, work, specs) -> dict:
    return {"experiment_id": EXPERIMENT_ID, "datasets": args.datasets,
            "keys": [f"{ds}:{it['key']}" for ds, it in work], "threads": int(args.threads),
            "variants": [v["variant"] for v in specs], "preview_mode": args.preview_mode,
            "floor_percentile": float(args.floor_percentile), "whole_hidden": int(args.whole_hidden), "a_min": A_MIN,
            "q_tick": Q_TICK, "q_commit": Q_COMMIT, "a_commit": A_COMMIT}


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        specs = _selected_variants(args.variants)
        if not (0.0 <= float(args.floor_percentile) <= 100.0):
            raise ValueError("floor percentile must be in [0,100]")
        if int(args.whole_hidden) < 0:
            raise ValueError("--whole-hidden must be >= 0")
        if not hasattr(se.RunningNormalizer, "preview_normalize"):
            raise RuntimeError("BLOCKED: RunningNormalizer.preview_normalize is required for read-only probe padding")
    except Exception as exc:  # noqa: BLE001
        print(f"[exp2a] invalid/blocked config: {exc}", file=sys.stderr)
        return 2
    if args.check_env:
        print(json.dumps({"experiment_id": EXPERIMENT_ID, "datasets": args.datasets,
                          "variants": specs, "heavy_lock": str(mtkv.HEAVY_LOCK),
                          "heavy_lock_busy": mtkv.HEAVY_LOCK.exists(), "whole_hidden_diagnostic_utts": args.whole_hidden,
                          "preview_normalize": True, "ort_required_only_after_dry_run": True}, indent=1))
        return 0
    try:
        work = _load_work(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[exp2a] dataset error: {exc}", file=sys.stderr)
        return 1
    print(f"[exp2a] n={len(work)} variants={[v['variant'] for v in specs]}", flush=True)
    if args.dry_run:
        for ds, item in work:
            raw = _raw_mel(item["raw_mel"])
            floor = floor_stats_summary(measure_noise_floor(raw, percentile=args.floor_percentile))
            probes = mtkv.cycle_schedule(Q_TICK, Q_COMMIT, A_COMMIT, A_MIN)
            print(f"  {ds}:{item['key']} raw_mel={raw.shape} P={[v['P'] for v in specs]} "
                  f"warmup_E={probes['warmup_probes']} steady_E={probes['steady_probes']} "
                  f"floor_db_mean={floor['floor_db_mean']:.4f} selected={floor['selected_count']}/{floor['frame_count']} "
                  f"whole_hidden={args.whole_hidden > 0}")
        return 0

    ckpt = None
    done: dict[str, dict] = {}
    if args.ckpt_dir:
        ckpt = mtkv.Checkpoint(Path(args.ckpt_dir), _signature(args, work, specs))
        done = ckpt.load_rows()
        if done:
            print(f"[exp2a] resuming {len(done)} rows", flush=True)
    runtime = {"threads": int(args.threads), "ort_version": mtkv._ort_version(), "cpu": mtkv._cpu_name()}
    wn = e1a.get_whisper_normalizer()
    lock_wait_s = 0.0
    rows_this_run = 0
    whole_hidden_s_total = 0.0
    try:
        with mtkv.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s = lock.wait_s
            cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
            enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
            graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
            t0 = time.perf_counter()
            session = se.build_encoder_session(enc_path, lookahead_q=Q_COMMIT, threads=int(args.threads),
                                               cache_dir=cache_dir, verbose=True, check=True, graph_opts=graph_opts)
            enc = mtkv.MTKVEncoder(session, core_q=Q_COMMIT, lookahead=A_COMMIT,
                                   left_cache=128, cache_window=128, mask_mode="chunk_full",
                                   hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
            tdt = se.TDTDecoder(args.model_dir, threads=int(args.threads))
            runtime["cold_start_s"] = round(time.perf_counter() - t0, 2)
            engines = {
                spec["variant"]: TailPadEngine(
                    enc, tdt, q_tick=Q_TICK, q_commit=Q_COMMIT, a_commit=A_COMMIT, a_min=A_MIN,
                    preview_mode=args.preview_mode, keep_commit_frames=False,
                    pad_kind=spec["kind"], pad_frames=spec["P"], halo_mode=spec["halo"],
                    floor_percentile=args.floor_percentile)
                for spec in specs
            }
            for idx, (ds, item) in enumerate(work):
                unique_key = f"{ds}:{item['key']}"
                if unique_key in done:
                    continue
                raw = _raw_mel(item["raw_mel"])
                ref = str(item.get("ref") or "")
                # One shared whole-file anchor per diagnostic utterance, not one
                # per pad variant.  This ORT call is inside HeavyLock.
                whole = None
                if idx < int(args.whole_hidden):
                    whole_t0 = time.perf_counter()
                    whole = whole_hidden_running(session, raw)
                    whole_hidden_s_total += time.perf_counter() - whole_t0
                runs = {}
                for spec in specs:
                    name = spec["variant"]
                    engines[name].whole_frames = whole
                    row = engines[name].run_utterance(raw, key=str(item["key"]), ref=ref,
                                                      dur_s=float(item.get("dur_s") or raw.shape[1] / 100.0))
                    runs[name] = json_safe_run(finalize_run(row, wn=wn))
                control_ids = runs["unpadded_mean"]["committed_ids"]
                spine_exact = all(runs[name]["committed_ids"] == control_ids for name in runs)
                comparisons = {name: paired_comparison(runs["unpadded_mean"], runs[name])
                               for name in runs if name != "unpadded_mean"}
                out_row = {"key": unique_key, "utterance_key": str(item["key"]), "dataset": ds,
                           "ref": ref, "dur_s": float(item.get("dur_s") or raw.shape[1] / 100.0),
                           "runs": runs, "paired_vs_unpadded": comparisons,
                           "spine_ids_exact_vs_control": bool(spine_exact)}
                if ckpt is not None:
                    ckpt.append(out_row)
                done[unique_key] = out_row
                rows_this_run += 1
                print(f"[exp2a] {idx + 1}/{len(work)} {unique_key}: spine_exact={spine_exact} "
                      f"control_wer6={runs['unpadded_mean']['probe_replay_by_h']['6']['wer']['wer']} "
                      f"variants={len(runs) - 1}", flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    result = aggregate_results(list(done.values()), args, runtime, lock_wait_s=lock_wait_s,
                               variants=[v["variant"] for v in specs])
    result["diagnostics"]["run_rows"] = rows_this_run
    result["diagnostics"]["resumed_rows"] = len(done) - rows_this_run
    result["diagnostics"]["whole_hidden_extra_encoder_s"] = round(whole_hidden_s_total, 4)
    result["diagnostics"]["whole_hidden_compute_note"] = "Excluded from streaming RTF; reported separately as diagnostic whole-file encoder work."
    if args.ckpt_dir:
        result["ckpt_dir"] = str(args.ckpt_dir)
    if args.out_json:
        path = Path(args.out_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=mtkv._json_default), encoding="utf-8")
        print(f"[exp2a] wrote {path} verdict={result['gate_verdict']}", flush=True)
    else:
        print(json.dumps({k: result[k] for k in ("experiment_id", "accuracy", "gate_verdict", "diagnostics")},
                         indent=1, default=mtkv._json_default), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
