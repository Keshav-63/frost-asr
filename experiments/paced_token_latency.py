#!/usr/bin/env python3
"""PACED real-time token-emission latency harness for FROST stateful streaming.

The real path feeds cached *raw* log-mels through the same causal RunningNormalizer and
``StatefulParakeetSession`` used by U24/U24H14.  Feeds use absolute monotonic deadlines:
10 raw-mel frames are 100 ms of audio, and at ``rate=R`` frame ``n`` becomes available at
``stream_start + n * 0.01 / R``.  Compute never moves a deadline; if it overruns, later
feeds start late and the lateness is recorded rather than hidden.

Token lag is ``token_visible_wall_s - token_t_s / rate``.  Token-visible time is the
session ``on_chunk`` callback (after incremental TDT), while a non-invasive instance tap
on ``encoder._run_chunk`` separately records encoder completion.  MT-KV probes, when
requested, use ``MTKVEngine``'s provisional tick records and are stored in a separate
stream; preview text is never concatenated with committed text.

Pure simulation uses the same pacer/timeline with deterministic fake chunks and an
injectable clock.  Neither simulation nor ``--dry-run`` imports ONNX Runtime, creates a
model session, or touches ``heavy_eval.lock``.  Real model execution is HeavyLock guarded,
checkpointable per utterance, and refused below 1.0 GiB free disk.

Examples (from the repo root)::

  python experiments/paced_token_latency.py --config u24 --datasets canaries,libri90 `
      --libri90-limit 10 --rate 1.0 --out-json results/paced_token_latency_u24.json `
      --ckpt-dir results/paced_token_latency_u24_ckpt
  python experiments/paced_token_latency.py --config u24h14 --datasets canaries,libri90 `
      --libri90-limit 10 --rate 1.0 --out-json results/paced_token_latency_u24h14.json `
      --ckpt-dir results/paced_token_latency_u24h14_ckpt
  python experiments/paced_token_latency.py --simulate --datasets simulated --dry-run

``e2e_rtf`` includes pacing and is therefore about 1.0 for a healthy 1x run;
``compute_rtf`` excludes sleeping and answers whether the machine can sustain real time.
Percentiles are linear (type-7) over pooled events, except TTFT/EOS which are per utterance.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE15 = TMP / "wave15"
HEAVY_LOCK = TMP / "heavy_eval.lock"
MIN_FREE_BYTES = 1024**3  # default floor when a new ~0.6 GB patched graph must be written
MIN_FREE_CACHED_BYTES = 256 * 1024**2  # cache-hit floor: only small JSON/JSONL outputs are written
MEL_FRAME_S = 0.01
ENC_FRAME_S = 0.08

from frost.stream import stateful_encoder as se  # noqa: E402  (no ORT import at module load)
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments.mtkv_proto import HeavyLock  # noqa: E402,F401  (shared lock implementation)


# ---------------------------------------------------------------------------
# Clocks and pure statistics
# ---------------------------------------------------------------------------
class MonotonicClock:
    """Production clock; all recorded timestamps come from ``time.monotonic``."""

    label = "time.monotonic"

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            time.sleep(seconds)


class FakeClock:
    """Deterministic clock for pure tests and scripted simulation."""

    label = "FakeClock"

    def __init__(self, start: float = 0.0):
        self.t = float(start)

    def now(self) -> float:
        return float(self.t)

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"clock advance must be finite and >= 0, got {seconds}")
        self.t += seconds


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear/type-7 percentile, with no numpy-version-dependent percentile API."""
    xs = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not xs:
        return None
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0,1], got {q}")
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def time_stats(values: Sequence[float]) -> dict:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "n": len(xs),
        "mean": round(float(np.mean(xs)), 9),
        "p50": round(float(percentile(xs, 0.50)), 9),
        "p95": round(float(percentile(xs, 0.95)), 9),
        "max": round(max(xs), 9),
    }


def _get(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _pieces_to_text(pieces: Sequence[str]) -> str:
    return "".join(pieces).replace("▁", " ").strip()


# ---------------------------------------------------------------------------
# Disk preflight and checkpoint/resume (both pure/injectable)
# ---------------------------------------------------------------------------
class DiskPreflightError(RuntimeError):
    pass


def _graph_cache_hit(cache_dir) -> bool:
    """True when the la16 patched graph already exists on disk (no ~0.6 GB rewrite needed)."""
    cache = Path(cache_dir) if cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
    try:
        return any(p.stat().st_size > 10_000_000 for p in cache.glob("stateful_encoder_la16_*.onnx"))
    except OSError:
        return False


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
    """Return free-space evidence or refuse to start below the required floor.

    Default floor is 1.0 GiB (room for a fresh patched graph); a cache-hit run may pass an
    explicit smaller ``min_free_bytes`` down to the absolute 256 MiB output-only floor.
    """
    required = int(min_free_bytes)
    if required < MIN_FREE_CACHED_BYTES:
        raise ValueError(f"minimum cannot be lowered below {MIN_FREE_CACHED_BYTES} bytes (256 MiB)")
    target = Path(path)
    probe = _existing_parent(target)
    free = int(usage(str(probe)).free)
    report = {
        "path": str(target), "probe_path": str(probe), "free_bytes": free,
        "required_free_bytes": required, "free_gib": round(free / 1024**3, 4),
        "ok": free >= required,
    }
    if free < required:
        raise DiskPreflightError(
            f"disk preflight refused paced latency run: {probe} has {free / 1024**3:.3f} GiB free; "
            f"requires >= {required / 1024**3:.3f} GiB before dataset/output/graph work")
    return report


class Checkpoint:
    """Per-utterance JSONL checkpoint with a full run-signature guard."""

    def __init__(self, directory: Path, signature: dict):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.dir / "run_signature.json"
        self.rows_path = self.dir / "rows.jsonl"
        if self.sig_path.exists():
            old = json.loads(self.sig_path.read_text(encoding="utf-8"))
            if old != signature:
                raise RuntimeError(f"checkpoint {self.dir} has a different run signature; use a fresh --ckpt-dir")
        else:
            if self.rows_path.exists() and self.rows_path.stat().st_size > 0:
                raise RuntimeError(f"{self.rows_path} exists without run_signature.json; use a fresh --ckpt-dir")
            self.sig_path.write_text(json.dumps(signature, indent=1, sort_keys=True), encoding="utf-8")

    def load_rows(self) -> dict:
        rows = {}
        if not self.rows_path.exists():
            return rows
        with self.rows_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001 - tolerate only a truncated/corrupt tail line
                    continue
                if "row_id" in row or "key" in row:
                    rid = str(row.get("row_id") or row["key"])
                    rows[rid] = row
        return rows

    def append(self, row: dict) -> None:
        with self.rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# Timeline recording and per-utterance metrics
# ---------------------------------------------------------------------------
class Timeline:
    """Monotonic event recorder.  Committed and provisional streams are disjoint."""

    def __init__(self, *, key: str, dataset: str, config: str, rate: float, clock,
                 measurement_label: str, late_tolerance_s: float = 0.001):
        self.key = str(key)
        self.dataset = str(dataset)
        self.config = str(config).lower()
        self.rate = float(rate)
        self.clock = clock
        self.measurement_label = str(measurement_label)
        self.late_tolerance_s = float(late_tolerance_s)
        self.start_abs: Optional[float] = None
        self.end_abs: Optional[float] = None
        self.start_monotonic_s: Optional[float] = None
        self.end_monotonic_s: Optional[float] = None
        self.feeds: list[dict] = []
        self.chunks: list[dict] = []
        self.committed_tokens: list[dict] = []
        self.provisional_tokens: list[dict] = []
        self.encoder_completions: list[dict] = []
        self.committed_pieces: list[str] = []
        self.provisional_pieces: list[str] = []  # records only; never exposed as committed text
        self._enc_by_id: dict[int, dict] = {}
        self._last_chunk_wall = {"committed": None, "provisional": None}
        self._last_token_wall = {"committed": None, "provisional": None}
        self.compute_s = 0.0
        self.eos_finalize_s: Optional[float] = None

    def begin(self) -> None:
        if self.start_abs is not None:
            raise RuntimeError("timeline already started")
        self.start_abs = float(self.clock.now())
        self.start_monotonic_s = self.start_abs

    def wall(self) -> float:
        if self.start_abs is None:
            raise RuntimeError("timeline.begin() must precede events")
        return float(self.clock.now()) - self.start_abs

    def note_encoder_done(self, chunk) -> None:
        now = float(self.clock.now())
        rec = {
            "chunk": int(_get(chunk, "chunk", -1)),
            "monotonic_s": now,
            "wall_s": now - float(self.start_abs),
        }
        self.encoder_completions.append(rec)
        self._enc_by_id[id(chunk)] = rec

    def on_chunk(self, chunk) -> None:
        enc = self._enc_by_id.pop(id(chunk), None)
        self._record_chunk(chunk, _get(chunk, "tokens", []), "committed",
                           None if enc is None else enc["wall_s"])

    def on_provisional_chunk(self, chunk) -> None:
        enc = self._enc_by_id.pop(id(chunk), None)
        self._record_chunk(chunk, _get(chunk, "tokens", []), "provisional",
                           None if enc is None else enc["wall_s"])

    def record_mtkv_tick(self, tick: dict, *, stream: str, enc_done_wall_s: Optional[float]) -> None:
        """Record an MT-KV probe/commit return without merging preview into the spine."""
        self._record_chunk(tick, tick.get("tokens", []), stream, enc_done_wall_s)

    def _record_chunk(self, meta, tokens: Sequence, stream: str,
                      enc_done_wall_s: Optional[float]) -> None:
        if stream not in ("committed", "provisional"):
            raise ValueError(f"unknown token stream {stream!r}")
        visible = self.wall()
        previous_chunk = self._last_chunk_wall[stream]
        chunk_idx = int(_get(meta, "chunk", len([c for c in self.chunks if c["stream"] == stream])))
        kind = str(_get(meta, "kind", "commit" if stream == "committed" else "probe"))
        enc_s = float(_get(meta, "enc_s", 0.0) or 0.0)
        dec_s = float(_get(meta, "dec_s", 0.0) or 0.0)
        chunk_rec = {
            "chunk": chunk_idx, "stream": stream, "kind": kind,
            "core": _get(meta, "core"), "T_new": _get(meta, "T_new", _get(meta, "tick_E")),
            "emitted_before": _get(meta, "emitted_before", _get(meta, "spine_s")),
            "emitted_after": _get(meta, "emitted_after"),
            "audio_ready_s": _get(meta, "audio_ready_s"),
            "enc_done_wall_s": enc_done_wall_s,
            "visible_wall_s": visible,
            "inter_chunk_gap_s": None if previous_chunk is None else visible - previous_chunk,
            "enc_s": enc_s, "dec_s": dec_s,
            "compute_ms": 1000.0 * (enc_s + dec_s),
            "n_tokens": len(tokens),
            "encoder_timestamp_label": self.measurement_label if enc_done_wall_s is not None else "NOT_MEASURED",
        }
        self.chunks.append(chunk_rec)
        self._last_chunk_wall[stream] = visible
        token_list = self.committed_tokens if stream == "committed" else self.provisional_tokens
        piece_list = self.committed_pieces if stream == "committed" else self.provisional_pieces
        for source in tokens:
            frame = int(_get(source, "frame"))
            t_s = float(_get(source, "t_s", (frame + 1) * ENC_FRAME_S))
            piece = str(_get(source, "piece", ""))
            previous = self._last_token_wall[stream]
            rec = {
                "stream": stream, "kind": kind, "chunk": chunk_idx,
                "emission_index": len(token_list), "source_index": _get(source, "index"),
                "frame": frame, "token": int(_get(source, "token", -1)), "piece": piece,
                "t_s": t_s, "wall_s": visible,
                "lag_s": visible - t_s / self.rate,
                "inter_token_gap_s": None if previous is None else visible - previous,
                "monotonic_s": float(self.clock.now()),
                "measurement_label": self.measurement_label,
            }
            # MT-KV probe provenance is diagnostic only; it never alters committed records.
            if stream == "provisional":
                rec["horizon"] = _get(source, "horizon")
            token_list.append(rec)
            piece_list.append(piece)
            self._last_token_wall[stream] = visible

    def feed_start(self, *, frame_start: int, frame_end: int, scheduled_wall_s: float) -> dict:
        now_abs = float(self.clock.now())
        actual = now_abs - float(self.start_abs)
        rec = {
            "feed": len(self.feeds), "frame_start": int(frame_start), "frame_end": int(frame_end),
            "scheduled_wall_s": float(scheduled_wall_s), "feed_start_wall_s": actual,
            "feed_end_wall_s": None, "lateness_s": max(0.0, actual - scheduled_wall_s),
            "monotonic_s": now_abs,
        }
        self.feeds.append(rec)
        return rec

    def feed_end(self, rec: dict) -> None:
        now = float(self.clock.now())
        end = now - float(self.start_abs)
        rec["feed_end_wall_s"] = end
        rec["compute_s"] = end - float(rec["feed_start_wall_s"])
        self.compute_s += float(rec["compute_s"])

    def record_finish(self, start_abs: float, end_abs: float) -> None:
        self.eos_finalize_s = float(end_abs - start_abs)
        self.compute_s += self.eos_finalize_s
        self.end_abs = float(end_abs)
        self.end_monotonic_s = self.end_abs

    def token_content(self, stream: str = "committed") -> list[tuple]:
        """Pacing-independent token signature used by the pure equivalence tests."""
        toks = self.committed_tokens if stream == "committed" else self.provisional_tokens
        return [(t["frame"], t["token"], t["piece"], t["t_s"]) for t in toks]

    def finalize(self, *, raw_mel_frames: int, reset_s: float, source_dur_s: Optional[float] = None,
                 row_id: Optional[str] = None) -> dict:
        if self.end_abs is None:
            self.end_abs = float(self.clock.now())
            self.end_monotonic_s = self.end_abs
        wall_s = self.end_abs - float(self.start_abs)
        audio_s = int(raw_mel_frames) * MEL_FRAME_S
        budget_s = audio_s / self.rate
        committed_lags = [t["lag_s"] for t in self.committed_tokens]
        provisional_lags = [t["lag_s"] for t in self.provisional_tokens]
        committed_gaps = [t["inter_token_gap_s"] for t in self.committed_tokens
                          if t["inter_token_gap_s"] is not None]
        provisional_gaps = [t["inter_token_gap_s"] for t in self.provisional_tokens
                            if t["inter_token_gap_s"] is not None]
        committed_chunk_gaps = [c["inter_chunk_gap_s"] for c in self.chunks
                                if c["stream"] == "committed" and c["inter_chunk_gap_s"] is not None]
        provisional_chunk_gaps = [c["inter_chunk_gap_s"] for c in self.chunks
                                  if c["stream"] == "provisional" and c["inter_chunk_gap_s"] is not None]
        late = [f["lateness_s"] for f in self.feeds]
        late_count = sum(1 for x in late if x > self.late_tolerance_s)
        first = self.committed_tokens[0] if self.committed_tokens else None
        first_probe = self.provisional_tokens[0] if self.provisional_tokens else None
        compute_rtf = self.compute_s / audio_s if audio_s > 0.0 else None
        enc_s = sum(float(c["enc_s"]) for c in self.chunks)
        dec_s = sum(float(c["dec_s"]) for c in self.chunks)
        probe_enc_s = sum(float(c["enc_s"]) for c in self.chunks if c["stream"] == "provisional")
        chunk_ms = [float(c["compute_ms"]) for c in self.chunks if c["stream"] == "committed"]
        fell_behind = bool(late_count or (compute_rtf is not None and compute_rtf > 1.0))
        provisional_label = ("NOT_MEASURED" if self.config == "mtkv" else "NOT_APPLICABLE")
        if first_probe is not None:
            provisional_label = self.measurement_label
        return {
            "row_id": str(row_id or f"{self.dataset}:{self.key}"),
            "key": self.key, "dataset": self.dataset, "config": self.config,
            "measurement_label": self.measurement_label, "clock": getattr(self.clock, "label", type(self.clock).__name__),
            "rate": self.rate, "raw_mel_frames": int(raw_mel_frames), "dur_s": audio_s,
            "source_dur_s": source_dur_s, "start_monotonic_s": self.start_monotonic_s,
            "end_monotonic_s": self.end_monotonic_s, "reset_s": float(reset_s), "wall_s": wall_s,
            "audio_budget_wall_s": budget_s, "compute_s": self.compute_s,
            "TTFT_wall_s": None if first is None else first["wall_s"],
            "first_token_audio_t_s": None if first is None else first["t_s"],
            "first_committed_lag_s": None if first is None else first["lag_s"],
            "provisional_TTFT_wall_s": None if first_probe is None else first_probe["wall_s"],
            "provisional_first_token_audio_t_s": None if first_probe is None else first_probe["t_s"],
            "provisional_measurement_label": provisional_label,
            "committed_token_lag_s_stats": time_stats(committed_lags),
            "provisional_token_lag_s_stats": time_stats(provisional_lags),
            "inter_token_gap_s_stats": time_stats(committed_gaps),
            "provisional_inter_token_gap_s_stats": time_stats(provisional_gaps),
            "inter_chunk_gap_s_stats": time_stats(committed_chunk_gaps),
            "provisional_inter_chunk_gap_s_stats": time_stats(provisional_chunk_gaps),
            "chunk_compute_ms_stats": time_stats(chunk_ms),
            "e2e_rtf": wall_s / audio_s if audio_s > 0.0 else None,
            "compute_rtf": compute_rtf,
            "throughput_x_realtime": audio_s / self.compute_s if self.compute_s > 0.0 else None,
            "enc_rtf": enc_s / audio_s if audio_s > 0.0 else None,
            "dec_rtf": dec_s / audio_s if audio_s > 0.0 else None,
            "probe_enc_rtf": probe_enc_s / audio_s if audio_s > 0.0 and self.config == "mtkv" else None,
            "max_feed_lateness_s": max(late, default=0.0),
            "late_feed_count": int(late_count), "late_tolerance_s": self.late_tolerance_s,
            "max_audio_backlog_s": max(late, default=0.0) * self.rate,
            "fell_behind_audio": fell_behind,
            "end_lateness_s": max(0.0, wall_s - budget_s),
            "eos_finalize_s": self.eos_finalize_s,
            "committed_text": _pieces_to_text(self.committed_pieces),
            "committed_token_content": self.token_content("committed"),
            "n_committed_tokens": len(self.committed_tokens), "n_provisional_tokens": len(self.provisional_tokens),
            "feeds": self.feeds, "chunks": self.chunks,
            "encoder_completions": self.encoder_completions,
            "committed_tokens": self.committed_tokens, "provisional_tokens": self.provisional_tokens,
        }


def run_paced_utterance(adapter, raw_mel: np.ndarray, *, key: str = "sim", dataset: str = "simulated",
                        config: str = "u24", rate: float = 1.0, feed_ms: float = 100.0,
                        clock=None, measurement_label: str = "SIMULATED",
                        late_tolerance_ms: float = 1.0, source_dur_s: Optional[float] = None,
                        row_id: Optional[str] = None) -> dict:
    """Run one adapter on an absolute real-time schedule and return its full timeline row.

    ``adapter`` implements ``reset(timeline)``, ``feed(raw_mel_slice)`` and ``finish()``.
    Optional ``extra_feed_frames(total)`` inserts MT-KV probe/commit readiness boundaries.
    Reset/model initialization is outside stream wall time and reported separately as ``reset_s``.
    """
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw_mel must be [128,n], got {raw.shape}")
    rate = float(rate)
    feed_ms = float(feed_ms)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"rate must be finite and > 0, got {rate}")
    if not math.isfinite(feed_ms) or feed_ms <= 0.0:
        raise ValueError(f"feed_ms must be finite and > 0, got {feed_ms}")
    clock = clock or MonotonicClock()
    total = int(raw.shape[1])
    timeline = Timeline(key=key, dataset=dataset, config=config, rate=rate, clock=clock,
                        measurement_label=measurement_label,
                        late_tolerance_s=float(late_tolerance_ms) / 1000.0)
    reset0 = float(clock.now())
    adapter.reset(timeline)
    reset_s = float(clock.now()) - reset0
    step = max(1, int(round(feed_ms / (MEL_FRAME_S * 1000.0))))
    endpoints = set(range(step, total, step))
    if total:
        endpoints.add(total)
    extra_fn = getattr(adapter, "extra_feed_frames", None)
    if callable(extra_fn):
        for endpoint in extra_fn(total):
            endpoint = int(endpoint)
            if endpoint <= 0 or endpoint > total:
                raise ValueError(f"adapter feed boundary {endpoint} outside 1..{total}")
            endpoints.add(endpoint)
    timeline.begin()
    start_abs = float(timeline.start_abs)
    pos = 0
    for end in sorted(endpoints):
        scheduled = end * MEL_FRAME_S / rate
        target_abs = start_abs + scheduled
        clock.sleep(max(0.0, target_abs - float(clock.now())))
        feed_rec = timeline.feed_start(frame_start=pos, frame_end=end, scheduled_wall_s=scheduled)
        adapter.feed(raw[:, pos:end])
        timeline.feed_end(feed_rec)
        pos = end
    if pos != total:
        raise AssertionError(f"feed position {pos} != raw mel total {total}")
    finish0 = float(clock.now())
    adapter.finish()
    finish1 = float(clock.now())
    timeline.record_finish(finish0, finish1)
    return timeline.finalize(raw_mel_frames=total, reset_s=reset_s, source_dur_s=source_dur_s, row_id=row_id)


# ---------------------------------------------------------------------------
# Real U24/U24H14 adapter and encoder-completion tap
# ---------------------------------------------------------------------------
class EncoderCompletionTap:
    """Per-instance wrapper; no production/tracked source is modified."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.timeline: Optional[Timeline] = None
        self._original = encoder._run_chunk
        encoder._run_chunk = self._run_chunk

    def _run_chunk(self, T_expected=None):
        chunk = self._original(T_expected)
        if self.timeline is not None:
            self.timeline.note_encoder_done(chunk)
        return chunk


class SessionRawMelAdapter:
    """Cached raw mel -> causal normalizer -> existing stateful session."""

    def __init__(self, session, config_name: str):
        self.session = session
        self.cfg = se.get_stream_config(config_name)
        self.tap = EncoderCompletionTap(session.encoder)
        self.norm = None
        self.timeline: Optional[Timeline] = None

    def reset(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.session.reset()
        self.norm = se.RunningNormalizer()
        # H14 intentionally retains steady Q16/A24 normalizer geometry across its A16 chunk 0.
        self.norm.set_encoder_geometry(int(self.cfg.core_q), int(self.cfg.lookahead))
        self.tap.timeline = timeline
        self.session.on_chunk = timeline.on_chunk
        self.session.on_provisional_chunk = timeline.on_provisional_chunk

    def extra_feed_frames(self, total: int) -> list[int]:
        """Insert exact full-window boundaries (notably H14's non-100 ms-aligned frame 256)."""
        first_a = int(self.cfg.chunk0_lookahead if self.cfg.chunk0_lookahead is not None else self.cfg.lookahead)
        first = se.SUBSAMPLE * (int(self.cfg.core_q) + first_a)
        steady0 = se.SUBSAMPLE * (2 * int(self.cfg.core_q) + int(self.cfg.lookahead))
        endpoints = ([first] if first <= int(total) else [])
        endpoints += list(range(steady0, int(total) + 1, se.SUBSAMPLE * int(self.cfg.core_q)))
        return sorted(set(endpoints))

    def feed(self, raw_new: np.ndarray) -> None:
        normed = np.asarray(self.norm.update(raw_new), dtype=np.float32)
        if normed.shape[1]:
            self.session.feed_mel(normed)

    def finish(self) -> None:
        tail = np.asarray(self.norm.flush(), dtype=np.float32)
        if tail.shape[1]:
            self.session.feed_mel(tail)
        self.session.finish()


# ---------------------------------------------------------------------------
# Optional paced MT-KV adapter (provisional records remain display-only)
# ---------------------------------------------------------------------------
class MTKVPacedAdapter:
    def __init__(self, engine):
        self.engine = engine
        self.tap = EncoderCompletionTap(engine.enc)
        self.timeline: Optional[Timeline] = None
        self._plan: list[tuple[int, str]] = []
        self._plan_pos = 0
        self._raw_parts: list[np.ndarray] = []

    def _new_plan(self) -> None:
        s = int(self.engine.spine_s)
        if s == 0:
            self._plan = [(int(E), "warmup_probe") for E in self.engine.schedule["warmup_probes"]]
        else:
            self._plan = [(int(E), "steady_probe") for E in self.engine.schedule["steady_probes"]]
        self._plan.append((int(self.engine.e_commit), "commit"))
        self._plan_pos = 0

    def reset(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.engine.reset()
        self.tap.timeline = timeline
        self._raw_parts = []
        self._new_plan()

    def extra_feed_frames(self, total: int) -> list[int]:
        """Union with regular feeds so no regular feed crosses a commit boundary."""
        out: list[int] = []
        s = 0
        schedule = self.engine.schedule
        while True:
            plan = ([(int(E), "warmup_probe") for E in schedule["warmup_probes"]] if s == 0 else
                    [(int(E), "steady_probe") for E in schedule["steady_probes"]])
            plan.append((int(self.engine.e_commit), "commit"))
            progressed = False
            for E, kind in plan:
                end = se.SUBSAMPLE * (s + E)
                if end > total:
                    return sorted(set(out))
                out.append(end)
                if kind == "commit":
                    s += int(self.engine.q_commit)
                    progressed = True
                    break
            if not progressed:
                break
        return sorted(set(out))

    def _last_enc_wall(self, before: int) -> Optional[float]:
        events = self.timeline.encoder_completions
        return float(events[-1]["wall_s"]) if len(events) > before else None

    def feed(self, raw_new: np.ndarray) -> None:
        self._raw_parts.append(np.ascontiguousarray(raw_new))
        self.engine._feed_raw(raw_new)
        while self._plan_pos < len(self._plan):
            s = int(self.engine.spine_s)
            E, kind = self._plan[self._plan_pos]
            abs_end = se.SUBSAMPLE * (s + E)
            if int(self.engine.raw_seen) < abs_end:
                break
            before = len(self.timeline.encoder_completions)
            if kind == "commit":
                tick = self.engine._commit_tick(s, E, abs_end)
                self.timeline.record_mtkv_tick(tick, stream="committed",
                                               enc_done_wall_s=self._last_enc_wall(before))
                self._new_plan()
            else:
                tick = self.engine._probe_tick(s, E, kind, 1.0)
                self.timeline.record_mtkv_tick(tick, stream="provisional",
                                               enc_done_wall_s=self._last_enc_wall(before))
                self._plan_pos += 1

    def finish(self) -> None:
        raw = (np.ascontiguousarray(np.concatenate(self._raw_parts, axis=1)) if self._raw_parts
               else np.zeros((se.N_MELS, 0), dtype=np.float32))
        chunk0 = len(self.engine.chunks)
        enc0 = len(self.timeline.encoder_completions)
        self.engine._run_eos(raw)
        new_chunks = self.engine.chunks[chunk0:]
        enc_events = self.timeline.encoder_completions[enc0:]
        for i, chunk in enumerate(new_chunks):
            enc_wall = float(enc_events[i]["wall_s"]) if i < len(enc_events) else None
            self.timeline.record_mtkv_tick(chunk, stream="committed", enc_done_wall_s=enc_wall)


# ---------------------------------------------------------------------------
# Deterministic fake encoder/session for pure tests and --simulate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimChunkSpec:
    ready_frame: int                 # raw-mel frame at which this chunk can run
    tokens: tuple                    # (global encoder frame, token id, sentencepiece piece), ...
    enc_s: float = 0.01
    dec_s: float = 0.001
    core: int = 16
    T_new: int = 40


def default_sim_script(config: str, raw_total: int) -> list[SimChunkSpec]:
    """Schedule-only fake: U24 chunk 0 at 3.20 s, H14 at 2.56 s, then 4.48 s/+1.28 s."""
    name = str(config).lower()
    first = 256 if name == "u24h14" else 320
    # Both schedules have their second full chunk at raw frame 448; H14 has a 1.92 s ramp gap.
    steady = list(range(448, int(raw_total) + 1, 128))
    ready = ([first] if first <= int(raw_total) else []) + steady
    specs = []
    for i, end in enumerate(ready):
        emitted = i * 16
        toks = ((emitted + 2, 100 + 2 * i, f"▁sim{2 * i}"),
                (emitted + 5, 101 + 2 * i, f"▁tok{2 * i + 1}"))
        specs.append(SimChunkSpec(end, toks, enc_s=0.216 if i == 0 else 0.202, dec_s=0.004))
    return specs


class SimulatedRawMelAdapter:
    """Fake encoder+session: scripted content is independent of wall-clock pacing."""

    def __init__(self, script: Sequence[SimChunkSpec], clock=None):
        self.script = list(script)
        self.clock = clock or FakeClock()
        self.timeline: Optional[Timeline] = None
        self.fed_frames = 0
        self.next_chunk = 0
        self.next_token = 0
        self.finished = False

    def reset(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.clock = timeline.clock
        self.fed_frames = 0
        self.next_chunk = 0
        self.next_token = 0
        self.finished = False

    def extra_feed_frames(self, total: int) -> list[int]:
        return [int(s.ready_frame) for s in self.script if 0 < int(s.ready_frame) <= int(total)]

    def feed(self, raw_new: np.ndarray) -> None:
        self.fed_frames += int(raw_new.shape[1])
        self._emit(only_ready=True)

    def _emit(self, *, only_ready: bool) -> None:
        while self.next_chunk < len(self.script):
            spec = self.script[self.next_chunk]
            if only_ready and int(spec.ready_frame) > self.fed_frames:
                break
            ci = int(self.next_chunk)
            self.clock.sleep(float(spec.enc_s))
            audio_ready = float(spec.ready_frame) * MEL_FRAME_S
            chunk = SimpleNamespace(
                chunk=ci, frames=np.zeros((int(spec.core), se.ENC_DIM), dtype=np.float32),
                core=int(spec.core), T_new=int(spec.T_new), emitted_before=ci * 16,
                emitted_after=ci * 16 + int(spec.core), audio_ready_s=audio_ready,
                enc_s=float(spec.enc_s), dec_s=float(spec.dec_s), tokens=[],
            )
            self.timeline.note_encoder_done(chunk)
            self.clock.sleep(float(spec.dec_s))
            chunk.tokens = [SimpleNamespace(
                index=self.next_token + j, frame=int(frame), token=int(token), piece=str(piece),
                t_s=(int(frame) + 1) * ENC_FRAME_S, lag_s=audio_ready - (int(frame) + 1) * ENC_FRAME_S,
                chunk=ci, chunk_audio_ready_s=audio_ready,
            ) for j, (frame, token, piece) in enumerate(spec.tokens)]
            self.next_token += len(chunk.tokens)
            self.timeline.on_chunk(chunk)
            self.next_chunk += 1

    def finish(self) -> None:
        if not self.finished:
            self._emit(only_ready=False)  # deterministic tail flush for scripted tail chunks
            self.finished = True


# ---------------------------------------------------------------------------
# §8.3 result schema and aggregation
# ---------------------------------------------------------------------------
def aggregate_rows(rows: Sequence[dict], args, runtime: Optional[dict] = None, *,
                   lock_wait_s: float = 0.0, measurement_label: Optional[str] = None,
                   planned_n: int = 0, extra_notes: str = "") -> dict:
    rows = sorted(list(rows), key=lambda r: str(r.get("row_id") or r.get("key") or ""))
    label = measurement_label or ("SIMULATED" if args.simulate else "MEASURED")
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    compute_s = sum(float(r.get("compute_s") or 0.0) for r in rows)
    committed = [t for r in rows for t in r.get("committed_tokens", [])]
    provisional = [t for r in rows for t in r.get("provisional_tokens", [])]
    committed_lags = [float(t["lag_s"]) for t in committed]
    provisional_lags = [float(t["lag_s"]) for t in provisional]
    token_gaps = [float(t["inter_token_gap_s"]) for t in committed if t.get("inter_token_gap_s") is not None]
    probe_gaps = [float(t["inter_token_gap_s"]) for t in provisional if t.get("inter_token_gap_s") is not None]
    chunk_gaps = [float(c["inter_chunk_gap_s"]) for r in rows for c in r.get("chunks", [])
                  if c.get("stream") == "committed" and c.get("inter_chunk_gap_s") is not None]
    probe_chunk_gaps = [float(c["inter_chunk_gap_s"]) for r in rows for c in r.get("chunks", [])
                        if c.get("stream") == "provisional" and c.get("inter_chunk_gap_s") is not None]
    ttfts = [float(r["TTFT_wall_s"]) for r in rows if r.get("TTFT_wall_s") is not None]
    probe_ttfts = [float(r["provisional_TTFT_wall_s"]) for r in rows if r.get("provisional_TTFT_wall_s") is not None]
    eos = [float(r["eos_finalize_s"]) for r in rows if r.get("eos_finalize_s") is not None]
    ttft_stats = time_stats(ttfts)
    lag_stats = time_stats(committed_lags)
    probe_lag_stats = time_stats(provisional_lags)
    token_gap_stats = time_stats(token_gaps)
    chunk_gap_stats = time_stats(chunk_gaps)
    eos_stats = time_stats(eos)
    chunk_ms = [1000.0 * (float(c.get("enc_s") or 0.0) + float(c.get("dec_s") or 0.0))
                for r in rows for c in r.get("chunks", []) if c.get("stream") == "committed"]
    chunk_ms_stats = time_stats(chunk_ms)  # values are ms; keys intentionally parallel _stats_ms
    enc_s = sum(float(c.get("enc_s") or 0.0) for r in rows for c in r.get("chunks", []))
    dec_s = sum(float(c.get("dec_s") or 0.0) for r in rows for c in r.get("chunks", []))
    probe_enc_s = sum(float(c.get("enc_s") or 0.0) for r in rows for c in r.get("chunks", [])
                      if c.get("stream") == "provisional")
    cfg_name = str(args.config).lower()
    cfg = se.get_stream_config("U24" if cfg_name == "mtkv" else cfg_name)
    boundary = "chunk0_mean_halo_then_zero_pad" if cfg_name == "u24h14" else (
        "mean_halo_probe_zero_pad_commit" if cfg_name == "mtkv" else "zero_pad")
    result = mtkv.new_result_schema(
        experiment_id=f"paced_token_latency_{cfg_name}", track="A",
        config={
            "q_tick": 4 if cfg_name == "mtkv" else None, "q_commit": 16,
            "a_commit": 24, "a_min": 6 if cfg_name == "mtkv" else None,
            "L": int(cfg.left_cache), "W": int(cfg.cache_window),
            "normalizer": "running_two_view" if cfg_name == "mtkv" else "running_raw_mel",
            "boundary_fix": boundary, "rescue": "off", "final_pass": "off",
            "config_name": cfg_name, "rate": float(args.rate), "feed_ms": float(args.feed_ms),
            "simulation": bool(args.simulate), "provisional_policy": "separate_display_only_never_committed",
        },
        dataset={"name": str(args.datasets), "n_utts": len(rows), "audio_s": round(audio_s, 6),
                 "scorer": "not_scored_latency_only"},
        runtime=runtime or {}, notes=extra_notes,
    )
    result["measurement_label"] = label
    result["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    result["accuracy"]["empty_count"] = sum(1 for r in rows if not (r.get("committed_text") or "").strip())
    result["latency_s"].update({
        "tick_s": float(args.feed_ms) / 1000.0,
        "ttft_p50": ttft_stats["p50"], "ttft_p95": ttft_stats["p95"],
        "token_lag_p50": lag_stats["p50"], "token_lag_p95": lag_stats["p95"],
        "spine_lag_p50": lag_stats["p50"], "spine_lag_p95": lag_stats["p95"],
        "mutable_lag_p50": probe_lag_stats["p50"], "mutable_lag_p95": probe_lag_stats["p95"],
        "inter_token_gap_p50": token_gap_stats["p50"], "inter_token_gap_p95": token_gap_stats["p95"],
        "inter_chunk_gap_p50": chunk_gap_stats["p50"], "inter_chunk_gap_p95": chunk_gap_stats["p95"],
        "provisional_ttft_p50": time_stats(probe_ttfts)["p50"],
        "provisional_ttft_p95": time_stats(probe_ttfts)["p95"],
        "provisional_inter_token_gap_p50": time_stats(probe_gaps)["p50"],
        "provisional_inter_token_gap_p95": time_stats(probe_gaps)["p95"],
        "provisional_inter_chunk_gap_p50": time_stats(probe_chunk_gaps)["p50"],
        "provisional_inter_chunk_gap_p95": time_stats(probe_chunk_gaps)["p95"],
        "eos_finalize_p50": eos_stats["p50"], "eos_finalize_p95": eos_stats["p95"],
    })
    result["compute"].update({
        "e2e_rtf": wall_s / audio_s if audio_s > 0.0 else None,
        "compute_rtf": compute_s / audio_s if audio_s > 0.0 else None,
        "throughput_x_realtime": audio_s / compute_s if compute_s > 0.0 else None,
        "enc_rtf": enc_s / audio_s if audio_s > 0.0 else None,
        "dec_rtf": dec_s / audio_s if audio_s > 0.0 else None,
        "probe_rtf": probe_enc_s / audio_s if audio_s > 0.0 and cfg_name == "mtkv" else None,
        "chunk_ms_mean": chunk_ms_stats["mean"], "chunk_ms_p50": chunk_ms_stats["p50"],
        "chunk_ms_p95": chunk_ms_stats["p95"], "chunk_ms_max": chunk_ms_stats["max"],
    })
    result["gate_verdict"] = "DIAGNOSTIC"
    result["diagnostics"] = {
        "measurement_label": label,
        "planned_utterances": int(planned_n),
        "lock_wait_s": float(lock_wait_s),
        "pacing": "absolute monotonic deadlines; raw mel=100 frames/s; compute overruns delay later feeds",
        "lag_definition": "token_visible_wall_s - token_t_s / rate; visible=on_chunk/probe return",
        "token_timestamp_granularity": "one callback timestamp per chunk; tokens within a chunk share that timestamp",
        "ttft_definition": "first committed token-visible wall timestamp minus stream start (model/reset build excluded)",
        "percentile_definition": "linear/type-7; token metrics pooled, TTFT/EOS per utterance",
        "rtf_definition": "e2e_rtf includes pacing; compute_rtf excludes sleep and includes feed+finish work",
        "fell_behind_definition": "feed lateness > tolerance or compute_rtf > 1; EOS tail work alone is not falling behind",
        "provisional_policy": "MT-KV preview tokens are separate records and are never mixed with committed text",
        "provisional_measurement_label": (
            label if provisional else ("NOT_MEASURED" if cfg_name == "mtkv" else "NOT_APPLICABLE")),
        "ttft_s_stats": ttft_stats, "token_lag_s_stats": lag_stats,
        "provisional_token_lag_s_stats": probe_lag_stats,
        "inter_token_gap_s_stats": token_gap_stats, "inter_chunk_gap_s_stats": chunk_gap_stats,
        "eos_finalize_s_stats": eos_stats,
        "max_feed_lateness_s": max((float(r.get("max_feed_lateness_s") or 0.0) for r in rows), default=0.0),
        "late_feed_count": sum(int(r.get("late_feed_count") or 0) for r in rows),
        "fell_behind_audio_count": sum(1 for r in rows if r.get("fell_behind_audio")),
        "run_rows": len(rows), "resumed_rows": sum(1 for r in rows if r.get("resumed")),
    }
    result["utterances"] = rows
    return result


# ---------------------------------------------------------------------------
# Runtime construction and CLI
# ---------------------------------------------------------------------------
def _load_exp1a():
    try:
        from experiments import exp1a_lookahead as e1a
    except Exception:  # noqa: BLE001
        import exp1a_lookahead as e1a
    return e1a


def build_real_adapter(args):
    """Build ORT objects.  Caller must hold HeavyLock; never called by simulation/dry-run."""
    cfg_name = str(args.config).lower()
    cache_dir = args.cache_dir or str(TMP / "wave12" / "rewind_onnx_cache")
    t0 = time.perf_counter()
    if cfg_name in ("u24", "u24h14"):
        session = se.StatefulParakeetSession.from_pretrained(
            cfg_name.upper(), normalizer="running", threads=int(args.threads), model_dir=args.model_dir,
            cache_dir=cache_dir, verbose=True, check=True, final_pass="off", rescue="off")
        adapter = SessionRawMelAdapter(session, cfg_name)
    elif cfg_name == "mtkv":
        if not mtkv.preview_capability()["preview_normalize"]:
            raise mtkv.MTKVBlocked("RunningNormalizer.preview_normalize is required for paced MT-KV probes")
        runtime_args = SimpleNamespace(
            core_q=16, lookahead=24, threads=int(args.threads), model_dir=args.model_dir,
            cache_dir=cache_dir, relpos_single_max=False)
        _session, enc, decoder, _build_s = mtkv.build_runtime(runtime_args)
        engine = mtkv.MTKVEngine(enc, decoder, preview_mode=str(args.preview_mode), keep_commit_frames=False)
        adapter = MTKVPacedAdapter(engine)
    else:
        raise ValueError(f"unknown config {cfg_name!r}")
    cold_start = time.perf_counter() - t0
    runtime = {
        "threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
        "ort_version": mtkv._ort_version(), "ep": "CPUExecutionProvider",
        "cold_start_s": round(cold_start, 6), "graph_cache_dir": cache_dir,
    }
    return adapter, runtime


def _absolute(path: Optional[str]) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_work_items(args) -> list[tuple[str, dict]]:
    datasets = [d.strip().lower() for d in str(args.datasets).split(",") if d.strip()]
    keys = [k.strip() for k in str(args.keys).split(",") if k.strip()] or None
    if datasets == ["simulated"]:
        if not args.simulate:
            raise ValueError("--datasets simulated requires --simulate")
        n = int(args.limit or 2)
        work = []
        for i in range(n):
            total = 600 + 40 * i
            work.append(("simulated", {
                "key": f"sim{i}", "ref": "", "dur_s": total * MEL_FRAME_S,
                "raw_mel": np.zeros((se.N_MELS, total), dtype=np.float32), "is_normalized": False,
            }))
        return work
    if "simulated" in datasets:
        raise ValueError("simulated cannot be combined with cached datasets")
    e1a = _load_exp1a()
    work = []
    for ds in datasets:
        limit = args.libri90_limit if ds == "libri90" and args.libri90_limit is not None else args.limit
        items = e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(int(limit) if limit else None))
        work.extend((ds, item) for item in items)
    return work


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="PACED wall-clock token TTFT/lag/gap/RTF harness (U24/U24H14/MT-KV)")
    ap.add_argument("--config", default="u24", help="u24 | u24h14 | mtkv (one config per output/checkpoint)")
    ap.add_argument("--datasets", default="canaries,libri90",
                    help="comma list via exp1a loaders: canaries,libri90,tv,long27,...; simulated with --simulate")
    ap.add_argument("--keys", default="", help="optional comma-separated key filter applied to each cached dataset")
    ap.add_argument("--limit", type=int, default=0, help="per-dataset limit (0=all; simulated item count when nonzero)")
    ap.add_argument("--libri90-limit", type=int, default=None, help="override --limit only for libri90 (e.g. 10)")
    ap.add_argument("--rate", type=float, default=1.0, help="simulated audio rate: 1.0=real time, >1=faster")
    ap.add_argument("--feed-ms", type=float, default=100.0, help="regular raw-mel feed quantum (default 100 ms)")
    ap.add_argument("--late-tolerance-ms", type=float, default=1.0, help="deadline lateness counted as behind (default 1 ms)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="patched graph cache (default wave12/rewind_onnx_cache)")
    ap.add_argument("--preview-mode", choices=["auto", "frozen", "blend"], default="auto", help="MT-KV only")
    ap.add_argument("--out-json", default="results/paced_token_latency.json")
    ap.add_argument("--ckpt-dir", default=None, help="optional per-utterance JSONL checkpoint/resume directory")
    ap.add_argument("--lock-max-wait", type=float, default=None, help="heavy_eval.lock wait limit in seconds")
    ap.add_argument("--simulate", action="store_true", help="deterministic fake session; no ORT or heavy lock")
    ap.add_argument("--dry-run", action="store_true", help="validate/preflight/list plan; no ORT or heavy lock")
    return ap.parse_args(argv)


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    args.config = str(args.config).strip().lower()
    out_path = _absolute(args.out_json)
    ckpt_path = _absolute(args.ckpt_dir)
    try:
        if args.config not in ("u24", "u24h14", "mtkv"):
            raise ValueError("--config must be u24, u24h14 or mtkv")
        if args.rate <= 0.0 or not math.isfinite(args.rate):
            raise ValueError("--rate must be finite and > 0")
        if args.feed_ms <= 0.0 or not math.isfinite(args.feed_ms):
            raise ValueError("--feed-ms must be finite and > 0")
        if args.late_tolerance_ms < 0.0 or not math.isfinite(args.late_tolerance_ms):
            raise ValueError("--late-tolerance-ms must be finite and >= 0")
        if args.limit < 0 or (args.libri90_limit is not None and args.libri90_limit < 0):
            raise ValueError("dataset limits must be >= 0")
        required = MIN_FREE_CACHED_BYTES if _graph_cache_hit(args.cache_dir) else MIN_FREE_BYTES
        preflight = [disk_space_preflight(p, min_free_bytes=required) for p in (WAVE15, out_path, ckpt_path) if p is not None]
        work = load_work_items(args)
        if not work:
            raise ValueError("no utterances selected")
    except (DiskPreflightError, ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        print(f"[paced] preflight/dataset error: {e}", file=sys.stderr)
        return 2 if isinstance(e, DiskPreflightError) else 1

    total_audio = sum(float(it.get("dur_s") or np.asarray(it["raw_mel"]).shape[1] * MEL_FRAME_S) for _ds, it in work)
    print(f"[paced] config={args.config} mode={'SIMULATED' if args.simulate else 'REAL'} n={len(work)} "
          f"audio_s={total_audio:.2f} rate={args.rate}x feed_ms={args.feed_ms} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        for ds, it in work:
            print(f"  {ds:10s} {it['key']} raw_mel={np.asarray(it['raw_mel']).shape} dur_s={it.get('dur_s')}", flush=True)
        result = aggregate_rows([], args, runtime={
            "threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
            "ort_version": None, "ep": "NOT_RUN_NO_ORT", "cold_start_s": None,
        }, measurement_label="NOT_MEASURED", planned_n=len(work),
            extra_notes="DRY-RUN: no inference, no heavy lock; all latency metrics intentionally null")
        result["diagnostics"]["disk_preflight"] = preflight
        _write_result(out_path, result)
        print(f"[paced] dry-run wrote {out_path}; no ORT session and no heavy_eval.lock", flush=True)
        return 0

    signature = {
        "experiment_id": f"paced_token_latency_{args.config}", "schema_version": 1,
        "config": args.config, "datasets": str(args.datasets),
        "row_ids": [f"{ds}:{it['key']}" for ds, it in work],
        "rate": float(args.rate), "feed_ms": float(args.feed_ms),
        "late_tolerance_ms": float(args.late_tolerance_ms), "threads": int(args.threads),
        "simulate": bool(args.simulate), "preview_mode": str(args.preview_mode),
        "model_dir": args.model_dir, "cache_dir": args.cache_dir,
    }
    done: dict = {}
    ckpt = None
    try:
        if ckpt_path is not None:
            ckpt = Checkpoint(ckpt_path, signature)
            done = ckpt.load_rows()
            if done:
                print(f"[paced] resume: {len(done)}/{len(work)} rows checkpointed", flush=True)
        pending = [(ds, it) for ds, it in work if f"{ds}:{it['key']}" not in done]
        rows_this_run = 0
        lock_wait_s = 0.0
        if args.simulate:
            runtime = {"threads": 0, "cpu": platform.processor() or platform.machine(),
                       "ort_version": None, "ep": "SIMULATED_NO_ORT", "cold_start_s": 0.0}
            lock_context = contextlib.nullcontext(SimpleNamespace(wait_s=0.0))
            adapter = None
        else:
            runtime = {"threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
                       "ort_version": None, "ep": "CPUExecutionProvider", "cold_start_s": None}
            # A fully resumed run needs neither ORT nor the shared heavy lock.
            lock_context = (HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) if pending
                            else contextlib.nullcontext(SimpleNamespace(wait_s=0.0)))
            adapter = None
        with lock_context as lock:
            lock_wait_s = float(getattr(lock, "wait_s", 0.0))
            if pending and not args.simulate:
                adapter, built_runtime = build_real_adapter(args)
                runtime.update(built_runtime)
            for index, (ds, item) in enumerate(work):
                rid = f"{ds}:{item['key']}"
                if rid in done:
                    continue
                raw = np.asarray(item.get("raw_mel"), dtype=np.float32)
                if item.get("is_normalized"):
                    raise ValueError(f"{rid} is pre-normalized; this causal raw-mel pacer requires raw_mel")
                if args.simulate:
                    adapter = SimulatedRawMelAdapter(default_sim_script(args.config, int(raw.shape[1])))
                row = run_paced_utterance(
                    adapter, raw, key=str(item["key"]), dataset=ds, config=args.config,
                    rate=float(args.rate), feed_ms=float(args.feed_ms),
                    measurement_label="SIMULATED" if args.simulate else "MEASURED",
                    late_tolerance_ms=float(args.late_tolerance_ms),
                    source_dur_s=float(item.get("dur_s")) if item.get("dur_s") is not None else None,
                    row_id=rid)
                done[rid] = row
                rows_this_run += 1
                if ckpt is not None:
                    ckpt.append(row)
                print(f"[paced] {index + 1}/{len(work)} {rid}: TTFT={row['TTFT_wall_s']}s "
                      f"lag_p50={row['committed_token_lag_s_stats']['p50']}s "
                      f"late_feeds={row['late_feed_count']} compute_rtf={row['compute_rtf']}", flush=True)
        all_rows = list(done.values())
        result = aggregate_rows(
            all_rows, args, runtime=runtime, lock_wait_s=lock_wait_s,
            measurement_label="SIMULATED" if args.simulate else "MEASURED", planned_n=len(work),
            extra_notes=(f"run_rows={rows_this_run}; resumed_rows={len(all_rows) - rows_this_run}; "
                         "latency-only diagnostic, not an accuracy/gate verdict"))
        result["diagnostics"]["disk_preflight"] = preflight
        result["diagnostics"]["run_rows"] = rows_this_run
        result["diagnostics"]["resumed_rows"] = len(all_rows) - rows_this_run
        if ckpt_path is not None:
            result["ckpt_dir"] = str(ckpt_path)
        _write_result(out_path, result)
        print(f"[paced] wrote {out_path} label={result['measurement_label']} "
              f"ttft_p50={result['latency_s']['ttft_p50']} lag_p50={result['latency_s']['token_lag_p50']}", flush=True)
        return 0
    except mtkv.MTKVBlocked as e:
        print(f"[paced] BLOCKED: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
