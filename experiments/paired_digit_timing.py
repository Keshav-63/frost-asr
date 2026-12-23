#!/usr/bin/env python3
"""Paired Earnings22 timing: ``final_pass=off`` versus ``final_pass=digit``.

The default run times the first 40 chunks from the deterministic Earnings22-AA
ordering, twice per arm in the same process and quiet window.  For every chunk,
rep 1 runs ``off,digit`` and rep 2 runs ``digit,off`` (an ABBA counterbalance).
A single ORT-backed session is reused; ``reset()`` and the final-pass mode are
fresh for every arm, and audio decoding is outside the timed region.

This module has no third-party imports at module import time, so its pairing and
statistics helpers are unit-testable without ORT or a model.  Running ``main``
is the only path that loads audio, builds a session, or acquires heavy_eval.lock.

Default output: results/earnings22_digit_paired_timing.json
Default checkpoint: %LOCALAPPDATA%/Temp/opencode/wave15/task01c_paired_digit_ckpt
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
HEAVY_LOCK = TMP / "heavy_eval.lock"
DEFAULT_CACHE = TMP / "earnings22_aa_chunked"
DEFAULT_CKPT = TMP / "wave15" / "task01c_paired_digit_ckpt"
DEFAULT_OUT = ROOT / "results" / "earnings22_digit_paired_timing.json"
DEFAULT_DIGIT_METADATA = ROOT / "results" / "earnings22_digit_bench.json"
DEFAULT_DIGIT_REFERENCE = TMP / "wave13_work" / "earnings22_digit_ckpt" / "chunks.jsonl"
ARMS = ("off", "digit")
SIGNATURE_SCHEMA = "frost.earnings22.paired_digit_timing.signature.v1"
EXPERIMENT_ID = "task01c_earnings22_paired_digit_timing"


# ---------------------------------------------------------------------------
# Pure scheduling, text comparison, and statistics helpers (no model imports)
# ---------------------------------------------------------------------------
def arm_order_for_rep(rep: int) -> tuple[str, str]:
    """1-based repetition order: odd AB, even BA; rep 2 cancels rep 1 drift."""
    rep = int(rep)
    if rep < 1:
        raise ValueError("rep is 1-based and must be >= 1")
    return ARMS if rep % 2 else tuple(reversed(ARMS))


def select_chunks(chunks: Sequence[dict], limit: int = 40) -> list[dict]:
    """Match earnings22_aa_bench.py: parent_id order, chunk_index, then prefix."""
    limit = int(limit)
    if limit < 0:
        raise ValueError("limit must be >= 0 (0 means all chunks)")
    parent_ids = sorted({str(c["parent_id"]) for c in chunks})
    parent_order = {pid: i for i, pid in enumerate(parent_ids)}
    ordered = sorted(chunks, key=lambda c: (parent_order[str(c["parent_id"])], int(c["chunk_index"])))
    if limit:
        ordered = ordered[:limit]
    out = []
    for ordinal, chunk in enumerate(ordered):
        row = dict(chunk)
        row["_ordinal"] = ordinal
        out.append(row)
    return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compare_transcript(archived: Optional[str], current: str) -> dict:
    """Exact archived-digit comparison plus bounded-context character opcodes."""
    current = current or ""
    if archived is None:
        return {
            "archived_found": False,
            "text_equal": None,
            "archived_sha256": None,
            "current_sha256": _sha256_text(current),
            "diff": [],
        }
    archived = archived or ""
    changes = []
    matcher = difflib.SequenceMatcher(None, archived, current, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changes.append({
            "tag": tag,
            "archived_pos": [i1, i2],
            "current_pos": [j1, j2],
            "archived": archived[i1:i2],
            "current": current[j1:j2],
            "archived_context": archived[max(0, i1 - 60):min(len(archived), i2 + 60)],
            "current_context": current[max(0, j1 - 60):min(len(current), j2 + 60)],
        })
    return {
        "archived_found": True,
        "text_equal": archived == current,
        "archived_sha256": _sha256_text(archived),
        "current_sha256": _sha256_text(current),
        "diff": changes,
    }


def _finite(values) -> list[float]:
    out = []
    for value in values:
        value = float(value)
        if math.isfinite(value):
            out.append(value)
    return out


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    vals = sorted(_finite(values))
    if not vals:
        return None
    pos = (len(vals) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def distribution(values) -> dict:
    vals = _finite(values)
    return {
        "n": len(vals),
        "total": math.fsum(vals) if vals else 0.0,
        "mean": statistics.fmean(vals) if vals else None,
        "median": statistics.median(vals) if vals else None,
        "p95": _percentile(vals, 0.95),
        "min": min(vals) if vals else None,
        "max": max(vals) if vals else None,
    }


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


def pair_runs(rows: Sequence[dict]) -> list[dict]:
    """Return complete off/digit pairs, one per (chunk_ordinal, rep)."""
    grouped: dict[tuple[int, int], dict[str, dict]] = {}
    for row in rows:
        arm = str(row["arm"])
        if arm not in ARMS:
            raise ValueError(f"unexpected arm {arm!r}")
        key = (int(row["chunk_ordinal"]), int(row["rep"]))
        arms = grouped.setdefault(key, {})
        if arm in arms:
            raise ValueError(f"duplicate checkpoint row for chunk/rep/arm {key + (arm,)}")
        arms[arm] = row

    pairs = []
    for (ordinal, rep), arms in sorted(grouped.items()):
        if set(arms) != set(ARMS):
            continue
        off, digit = arms["off"], arms["digit"]
        off_audio = float(off["audio_s"])
        digit_audio = float(digit["audio_s"])
        off_wall = float(off["wall_s"])
        digit_wall = float(digit["wall_s"])
        audio_s = (off_audio + digit_audio) / 2.0
        off_rtf = _ratio(off_wall, off_audio)
        digit_rtf = _ratio(digit_wall, digit_audio)
        order = tuple(sorted(ARMS, key=lambda arm: int(arms[arm]["order_index"])))
        pairs.append({
            "chunk_ordinal": ordinal,
            "id": off["id"],
            "parent_id": off["parent_id"],
            "chunk_index": int(off["chunk_index"]),
            "rep": rep,
            "audio_s": audio_s,
            "audio_s_match": math.isclose(off_audio, digit_audio, rel_tol=0.0, abs_tol=1e-6),
            "arm_order": list(order),
            "order_matches_plan": order == arm_order_for_rep(rep),
            "off_wall_s": off_wall,
            "digit_wall_s": digit_wall,
            "wall_delta_s": digit_wall - off_wall,
            "wall_delta_ms": 1000.0 * (digit_wall - off_wall),
            "off_rtf": off_rtf,
            "digit_rtf": digit_rtf,
            "rtf_delta_digit_minus_off": (digit_rtf - off_rtf) if off_rtf is not None and digit_rtf is not None else None,
            "enc_delta_s": float(digit.get("enc_s", 0.0)) - float(off.get("enc_s", 0.0)),
            "dec_delta_s": float(digit.get("dec_s", 0.0)) - float(off.get("dec_s", 0.0)),
            "whole_file_refinement_delta_s": (
                float(digit.get("whole_file_refinement_wall_s", 0.0))
                - float(off.get("whole_file_refinement_wall_s", 0.0))
            ),
            "final_pass_delta_s": (
                float(digit.get("final_pass_wall_s", 0.0)) - float(off.get("final_pass_wall_s", 0.0))
            ),
            "digit_transcript_sanity": digit.get("archived_digit_comparison"),
            "off_text_empty": not bool(off.get("text")),
            "digit_text_empty": not bool(digit.get("text")),
        })
    return pairs


def per_chunk_deltas(pairs: Sequence[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for pair in pairs:
        grouped.setdefault(int(pair["chunk_ordinal"]), []).append(pair)
    out = []
    for ordinal, items in sorted(grouped.items()):
        items = sorted(items, key=lambda p: int(p["rep"]))
        first = items[0]
        deltas = [float(p["wall_delta_s"]) for p in items]
        out.append({
            "chunk_ordinal": ordinal,
            "id": first["id"],
            "parent_id": first["parent_id"],
            "chunk_index": first["chunk_index"],
            "audio_s": distribution(p["audio_s"] for p in items)["mean"],
            "n_pairs": len(items),
            "reps": [int(p["rep"]) for p in items],
            "wall_delta_ms_by_rep": {str(p["rep"]): float(p["wall_delta_ms"]) for p in items},
            "off_wall_s_mean": statistics.fmean(float(p["off_wall_s"]) for p in items),
            "digit_wall_s_mean": statistics.fmean(float(p["digit_wall_s"]) for p in items),
            "wall_delta_s_mean": statistics.fmean(deltas),
            "wall_delta_ms_mean": 1000.0 * statistics.fmean(deltas),
            "wall_delta_ms_median": 1000.0 * statistics.median(deltas),
        })
    return out


def _paired_rows(rows: Sequence[dict], pairs: Sequence[dict]) -> list[dict]:
    complete = {(int(p["chunk_ordinal"]), int(p["rep"])) for p in pairs}
    return [r for r in rows if (int(r["chunk_ordinal"]), int(r["rep"])) in complete]


def arm_summary(rows: Sequence[dict], arm: str) -> dict:
    selected = [r for r in rows if r["arm"] == arm]
    audio = math.fsum(float(r["audio_s"]) for r in selected)
    wall = math.fsum(float(r["wall_s"]) for r in selected)
    enc = math.fsum(float(r.get("enc_s", 0.0)) for r in selected)
    dec = math.fsum(float(r.get("dec_s", 0.0)) for r in selected)
    by_chunk: dict[int, list[float]] = {}
    for row in selected:
        by_chunk.setdefault(int(row["chunk_ordinal"]), []).append(float(row["wall_s"]))
    chunk_means = [statistics.fmean(values) for _, values in sorted(by_chunk.items())]
    chunk_ms = [float(v) for row in selected for v in row.get("chunk_ms", [])]
    text_sources: dict[str, int] = {}
    for row in selected:
        source = str(row.get("text_source") or "unknown")
        text_sources[source] = text_sources.get(source, 0) + 1
    return {
        "label": "MEASURED" if selected else "NOT_MEASURED",
        "n_runs": len(selected),
        "n_unique_chunks": len(by_chunk),
        "audio_s": audio,
        "wall_s": distribution(r["wall_s"] for r in selected),
        "per_chunk_mean_wall_s": distribution(chunk_means),
        "enc_s": distribution(r.get("enc_s", 0.0) for r in selected),
        "dec_s": distribution(r.get("dec_s", 0.0) for r in selected),
        "final_pass_wall_s": distribution(r.get("final_pass_wall_s", 0.0) for r in selected),
        "whole_file_refinement_wall_s": distribution(
            r.get("whole_file_refinement_wall_s", 0.0) for r in selected
        ),
        "total_wall_s": wall,
        "total_enc_s": enc,
        "total_dec_s": dec,
        "e2e_rtf": _ratio(wall, audio),
        "enc_rtf": _ratio(enc, audio),
        "dec_rtf": _ratio(dec, audio),
        "chunk_ms": distribution(chunk_ms),
        "final_pass_count": sum(1 for r in selected if (r.get("final_pass_stats") or {}).get("applied")),
        "whole_file_refinement_count": sum(1 for r in selected if r.get("whole_file_refinement_ran")),
        "rescue_count": sum(int(r.get("rescue_count", 0)) for r in selected),
        "text_source_counts": text_sources,
    }


def transcript_sanity_summary(rows: Sequence[dict], expected_digit_runs: int) -> dict:
    digit_rows = [r for r in rows if r["arm"] == "digit"]
    comparisons = [r.get("archived_digit_comparison") for r in digit_rows]
    compared = [c for c in comparisons if c and c.get("archived_found")]
    different = []
    missing = []
    for row, comparison in zip(digit_rows, comparisons):
        item = {
            "chunk_ordinal": int(row["chunk_ordinal"]),
            "id": row["id"],
            "rep": int(row["rep"]),
            "comparison": comparison,
        }
        if not comparison or not comparison.get("archived_found"):
            missing.append(item)
        elif not comparison.get("text_equal"):
            different.append(item)
    complete = len(digit_rows) == int(expected_digit_runs) and not missing
    return {
        "label": "MEASURED" if complete else ("PARTIAL_MEASURED" if digit_rows else "NOT_MEASURED"),
        "n_digit_runs": len(digit_rows),
        "expected_digit_runs": int(expected_digit_runs),
        "n_compared": len(compared),
        "n_equal": sum(1 for c in compared if c.get("text_equal")),
        "n_different": len(different),
        "n_missing_archived": len(missing),
        "all_equal": (not different) if complete and digit_rows else None,
        "differences": different,
        "missing": missing,
    }


def summarize_timing(rows: Sequence[dict], n_chunks: int, reps: int) -> dict:
    """Summarize complete pairs only; partial checkpoints never skew the arms."""
    rows = list(rows)
    pairs = pair_runs(rows)
    paired = _paired_rows(rows, pairs)
    expected_pairs = {(ordinal, rep) for ordinal in range(int(n_chunks)) for rep in range(1, int(reps) + 1)}
    present_pairs = {(int(p["chunk_ordinal"]), int(p["rep"])) for p in pairs}
    expected_runs = {(ordinal, rep, arm) for ordinal, rep in expected_pairs for arm in ARMS}
    present_runs = {(int(r["chunk_ordinal"]), int(r["rep"]), str(r["arm"])) for r in rows}
    complete = expected_runs == present_runs and expected_pairs == present_pairs
    label = "MEASURED" if complete and rows else ("PARTIAL_MEASURED" if rows else "NOT_MEASURED")

    arms = {arm: arm_summary(paired, arm) for arm in ARMS}
    off_total = math.fsum(float(p["off_wall_s"]) for p in pairs)
    digit_total = math.fsum(float(p["digit_wall_s"]) for p in pairs)
    deltas = [float(p["wall_delta_s"]) for p in pairs]
    off_audio = arms["off"]["audio_s"]
    digit_audio = arms["digit"]["audio_s"]
    off_rtf = arms["off"]["e2e_rtf"]
    digit_rtf = arms["digit"]["e2e_rtf"]
    overhead = {
        "label": "MEASURED" if pairs else "NOT_MEASURED",
        "complete": complete,
        "n_pairs": len(pairs),
        "basis": "digit minus off; mean over paired chunk repetitions (one unit = one chunk run)",
        "absolute_ms_per_chunk": 1000.0 * statistics.fmean(deltas) if deltas else None,
        "median_absolute_ms_per_chunk": 1000.0 * statistics.median(deltas) if deltas else None,
        "percent_vs_off": 100.0 * (digit_total / off_total - 1.0) if off_total else None,
        "aggregate_rtf_delta": digit_rtf - off_rtf if off_rtf is not None and digit_rtf is not None else None,
        "paired_off_wall_s": off_total,
        "paired_digit_wall_s": digit_total,
        "paired_off_rtf": off_rtf,
        "paired_digit_rtf": digit_rtf,
        "paired_off_audio_s": off_audio,
        "paired_digit_audio_s": digit_audio,
    }
    unique_audio_by_chunk: dict[int, float] = {}
    for row in rows:
        unique_audio_by_chunk.setdefault(int(row["chunk_ordinal"]), float(row["audio_s"]))
    return {
        "label": label,
        "complete": complete,
        "design": {
            "schedule": "per chunk: rep 1 off,digit; rep 2 digit,off; subsequent reps continue AB/BA",
            "counterbalance": "ABBA for the required two reps",
            "fresh_reset_per_arm": True,
            "same_session_same_quiet_window": True,
            "audio_decode_excluded": True,
            "timer": "time.perf_counter",
            "refinement_timing": "finish(defer_refinement=True), then externally timed apply_pending_refinement()",
            "arm_statistics_use_complete_pairs_only": True,
        },
        "n_chunks_requested": int(n_chunks),
        "reps_requested": int(reps),
        "expected_runs": 2 * int(n_chunks) * int(reps),
        "n_checkpoint_runs": len(rows),
        "n_paired_runs": len(paired),
        "n_complete_pairs": len(pairs),
        "missing_runs": [
            {"chunk_ordinal": ordinal, "rep": rep, "arm": arm}
            for ordinal, rep, arm in sorted(expected_runs - present_runs)
        ],
        "unexpected_runs": [
            {"chunk_ordinal": ordinal, "rep": rep, "arm": arm}
            for ordinal, rep, arm in sorted(present_runs - expected_runs)
        ],
        "unique_chunk_audio_s": math.fsum(unique_audio_by_chunk.values()),
        "arms": arms,
        "digit_overhead": overhead,
        "paired_deltas": pairs,
        "per_chunk_deltas": per_chunk_deltas(pairs),
        "digit_transcript_sanity": transcript_sanity_summary(paired, int(n_chunks) * int(reps)),
    }


# ---------------------------------------------------------------------------
# Mandatory result schema (same fields as mtkv_proto.new_result_schema)
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_info(repo: Path = ROOT) -> dict:
    out = {"git_sha": None, "git_dirty": None}
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            out["git_sha"] = result.stdout.strip()
        result = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo), capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            out["git_dirty"] = bool(result.stdout.strip())
    except Exception:  # noqa: BLE001 - provenance must not block a result write
        pass
    return out


def _cpu_name() -> str:
    return platform.processor() or platform.machine() or "unknown"


def _rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return float(psutil.Process().memory_info().rss) / 2**20
    except Exception:  # noqa: BLE001 - optional provenance only
        return None


def new_result_schema(*, experiment_id: str = EXPERIMENT_ID, track: str = "A",
                      config: Optional[dict] = None, dataset: Optional[dict] = None,
                      runtime: Optional[dict] = None, notes: str = "",
                      git: Optional[dict] = None) -> dict:
    gi = git_info() if git is None else git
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
            "q_tick": None, "q_commit": 16, "a_commit": 24,
            "a_min": None, "L": 128, "W": 128,
            "normalizer": "running", "boundary_fix": "none",
            "rescue": "off", "final_pass": "paired:off,digit", **(config or {}),
        },
        "dataset": {
            "name": None, "n_utts": 0, "audio_s": 0.0,
            "scorer": "none (timing and exact transcript sanity only)", **(dataset or {}),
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
            "tick_s": None, "ttft_p50": None, "mutable_lag_p50": None, "mutable_lag_p95": None,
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


# ---------------------------------------------------------------------------
# Shared heavy_eval.lock: mkdir, owner.json, heartbeat, stale recovery
# ---------------------------------------------------------------------------
class HeavyLock:
    """Cooperative directory lock compatible with experiments/mtkv_proto.py."""

    def __init__(self, path: Path = HEAVY_LOCK, *, poll_s: float = 5.0, stale_s: float = 900.0,
                 heartbeat_s: float = 30.0, max_wait_s: Optional[float] = None, verbose: bool = True):
        self.path = Path(path)
        self.owner_path = self.path / "owner.json"
        self.poll_s = float(poll_s)
        self.stale_s = float(stale_s)
        self.heartbeat_s = float(heartbeat_s)
        self.max_wait_s = max_wait_s
        self.verbose = bool(verbose)
        self.wait_s = 0.0
        self._stop: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None
        self._acquired = False
        self._token = uuid.uuid4().hex

    def _touch(self) -> None:
        try:
            os.utime(self.owner_path, None)
        except OSError:
            pass
        try:
            os.utime(self.path, None)
        except OSError:
            pass

    def _beat(self) -> None:
        while self._stop is not None and not self._stop.is_set():
            self._stop.wait(self.heartbeat_s)
            if self._stop.is_set():
                break
            self._touch()

    def _age_s(self) -> Optional[float]:
        try:
            mtimes = [os.stat(self.path).st_mtime]
        except FileNotFoundError:
            return None
        try:
            mtimes.append(os.stat(self.owner_path).st_mtime)
        except OSError:
            pass
        return time.time() - max(mtimes)

    def _break_stale(self, age: float) -> None:
        if self.path.is_dir():
            for name in ("owner.json", "owner.json.tmp"):
                try:
                    (self.path / name).unlink()
                except OSError:
                    pass
            os.rmdir(self.path)
        else:
            self.path.unlink()
        if self.verbose:
            print(f"[lock] broke stale lock (age {age:.0f}s > {self.stale_s:.0f}s)", flush=True)

    def _write_owner(self) -> None:
        owner = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "token": self._token,
            "script": str(Path(__file__).resolve()),
            "acquired_iso": utc_now_iso(),
            "heartbeat_s": self.heartbeat_s,
            "stale_s": self.stale_s,
        }
        tmp = self.path / "owner.json.tmp"
        tmp.write_text(json.dumps(owner, indent=1), encoding="utf-8")
        os.replace(tmp, self.owner_path)
        self._touch()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        while True:
            try:
                os.mkdir(self.path)
                self._acquired = True
                try:
                    self._write_owner()
                except Exception:
                    self._acquired = False
                    try:
                        os.rmdir(self.path)
                    except OSError:
                        pass
                    raise
                break
            except FileExistsError:
                pass
            except OSError:
                time.sleep(0.1)
                continue
            age = self._age_s()
            if age is None:
                continue
            if age > self.stale_s:
                try:
                    self._break_stale(age)
                    continue
                except OSError:
                    pass
            if self.max_wait_s is not None and time.time() - started > self.max_wait_s:
                raise TimeoutError(f"heavy_eval.lock busy for > {self.max_wait_s:.0f}s")
            time.sleep(self.poll_s)
        self.wait_s = time.time() - started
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
                owner = json.loads(self.owner_path.read_text(encoding="utf-8"))
                owns_lock = owner.get("token") == self._token
            except Exception:  # noqa: BLE001 - never remove a possibly replaced lock
                owns_lock = False
            if owns_lock:
                try:
                    self.owner_path.unlink()
                except OSError:
                    pass
                try:
                    os.rmdir(self.path)
                except OSError:
                    pass
            self._acquired = False
        if self.verbose:
            print("[lock] released", flush=True)
        return False


# ---------------------------------------------------------------------------
# Runtime I/O and inference wrapper (called only by main)
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _archived_config(metadata: dict) -> dict:
    config = metadata["config"]
    final_pass = str(config["final_pass"])
    if final_pass != "digit":
        raise ValueError(f"archived benchmark final_pass must be digit, got {final_pass!r}")
    rescue = str(config["rescue"]).split()[0]
    normalizer = str(config["normalizer"]).split()[0]
    return {
        "config_name": str(config["config_name"]),
        "conv_halo": str(config["conv_halo"]),
        "graph_opts": list(config["graph_opts"]),
        "normalizer": normalizer,
        "threads": int(config["threads"]),
        "rescue": rescue,
        "provisional_enabled": False,
        "structure_enabled": False,
        "archived_final_pass": final_pass,
    }


def _reference_by_id(path: Path) -> dict[str, dict]:
    out = {}
    for row in _load_jsonl(path):
        chunk_id = str(row["id"])
        if chunk_id in out:
            raise ValueError(f"duplicate id {chunk_id!r} in archived digit rows {path}")
        out[chunk_id] = row
    return out


def _make_signature(chunks: Sequence[dict], reps: int, archived: dict,
                    reference_path: Path, reference_sha256: str) -> dict:
    return {
        "schema": SIGNATURE_SCHEMA,
        "dataset": "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
        "selection": "parent_id ascending, chunk_index ascending, prefix limit",
        "selected_chunks": [
            {
                "chunk_ordinal": int(c["_ordinal"]), "id": c["id"], "parent_id": c["parent_id"],
                "chunk_index": int(c["chunk_index"]), "file_name": c["file_name"],
            }
            for c in chunks
        ],
        "reps": int(reps),
        "arm_orders_by_rep": {str(rep): list(arm_order_for_rep(rep)) for rep in range(1, int(reps) + 1)},
        "archived_config": archived,
        "archived_digit_reference": str(reference_path),
        "archived_digit_reference_sha256": reference_sha256,
        "refinement_timing": "deferred finish + externally timed apply_pending_refinement",
    }


def _check_ckpt_signature(ckpt_dir: Path, signature: dict) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "run_signature.json"
    if path.exists():
        old = _load_json(path)
        if old != signature:
            raise RuntimeError(
                f"checkpoint {ckpt_dir} has a different run signature; use a fresh --ckpt-dir and --out-json"
            )
        return
    existing = [p for p in ckpt_dir.glob("*.jsonl") if p.stat().st_size > 0]
    if existing:
        raise RuntimeError(f"checkpoint {ckpt_dir} has unsigned JSONL rows; refusing to mix runs")
    path.write_text(json.dumps(signature, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _load_checkpoint(path: Path) -> dict[tuple[int, int, str], dict]:
    done = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (int(row["chunk_ordinal"]), int(row["rep"]), str(row["arm"]))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                # A process can be killed after a partial final line; complete earlier rows remain usable.
                continue
            if key[2] not in ARMS:
                raise RuntimeError(f"unexpected arm in checkpoint {path}: {key[2]!r}")
            done[key] = row
    return done


def _run_one(sess, se, audio, chunk: dict, *, rep: int, arm: str, order_index: int,
             schedule_index: int, archived_reference: Optional[dict]) -> dict:
    """Run one arm; reset/mode changes and audio decoding are outside the timer."""
    sess.final_pass = se.normalize_final_pass(arm)
    sess.reset()
    started = time.perf_counter()
    streamed = sess.feed_audio(audio)
    finished = sess.finish(defer_refinement=True)
    streaming_wall = time.perf_counter() - started
    refinement_ran = bool(sess.refinement_pending)
    refinement_wall = 0.0
    if refinement_ran:
        refine_started = time.perf_counter()
        applied = sess.apply_pending_refinement()
        refinement_wall = time.perf_counter() - refine_started
        if not applied:
            raise RuntimeError("refinement was pending but apply_pending_refinement() returned False")
    wall = time.perf_counter() - started
    chunks = list(streamed.chunks) + list(finished.chunks)
    final_stats = sess.final_pass_stats or {}
    final_pass_applied = bool(final_stats.get("applied"))
    text_source = str(sess.text_source)
    reference_text = None if archived_reference is None else str(archived_reference.get("text") or "")
    comparison = compare_transcript(reference_text, sess.text) if arm == "digit" else None
    return {
        "chunk_ordinal": int(chunk["_ordinal"]),
        "id": chunk["id"],
        "parent_id": chunk["parent_id"],
        "chunk_index": int(chunk["chunk_index"]),
        "file_name": chunk["file_name"],
        "rep": int(rep),
        "arm": arm,
        "order_index": int(order_index),
        "schedule_index": int(schedule_index),
        "audio_s": float(len(audio)) / 16000.0,
        "metadata_duration_s": float(chunk["duration"]),
        "wall_s": float(wall),
        "streaming_wall_s": float(streaming_wall),
        "enc_s": float(sum(ch.enc_s for ch in chunks)),
        "dec_s": float(sum(ch.dec_s for ch in chunks)),
        "n_model_chunks": len(chunks),
        "chunk_ms": [1000.0 * float(ch.enc_s) for ch in chunks],
        "whole_file_refinement_ran": refinement_ran,
        "whole_file_refinement_wall_s": float(refinement_wall),
        "final_pass_wall_s": float(refinement_wall) if final_pass_applied else 0.0,
        "fallback_wall_s": float(refinement_wall) if text_source == "fallback_whole" else 0.0,
        "fallback_elapsed_s": sess.fallback_elapsed_s,
        "final_pass_stats": final_stats,
        "text_source": text_source,
        "n_tokens": int(len(sess.tokens)),
        "text": sess.text,
        "stream_text": sess.stream_text,
        "collapse_alert": finished.collapse_alert,
        "rescued": bool(sess.rescued),
        "rescue_count": int(sess.rescue_count),
        "archived_digit_chunk_ordinal": (
            None if archived_reference is None else int(archived_reference["chunk_ordinal"])
        ),
        "archived_digit_text_source": (
            None if archived_reference is None else archived_reference.get("text_source")
        ),
        "archived_digit_comparison": comparison,
    }


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _result_document(summary: dict, *, signature: dict, archived_metadata_path: Path,
                     reference_path: Path, ckpt_dir: Path, out_json: Path,
                     model_load_s: float, lock_wait_s: float, ort_version: Optional[str]) -> dict:
    config = signature["archived_config"]
    runtime = {
        "ort_version": ort_version,
        "threads": config["threads"],
        "contention_flag": False,
        "heavy_lock_wait_s": float(lock_wait_s),
        "contention_note": "Cooperative heavy_eval.lock held; run in an otherwise quiet window (external load is not measurable here).",
    }
    result = new_result_schema(
        config={
            "q_commit": signature.get("actual_geometry", {}).get("core_q", 16),
            "a_commit": signature.get("actual_geometry", {}).get("lookahead", 24),
            "L": signature.get("actual_geometry", {}).get("left_cache", 128),
            "W": signature.get("actual_geometry", {}).get("cache_window", 128),
            "normalizer": config["normalizer"],
            "rescue": config["rescue"],
            "config_name": config["config_name"],
            "conv_halo": config["conv_halo"],
            "graph_opts": config["graph_opts"],
            "provisional_enabled": False,
            "structure_enabled": False,
        },
        dataset={
            "name": signature["dataset"],
            "n_utts": summary["n_chunks_requested"],
            "audio_s": summary["unique_chunk_audio_s"],
            "selection": signature["selection"],
            "selected_chunk_ids": [c["id"] for c in signature["selected_chunks"]],
        },
        runtime=runtime,
        notes=(
            "Paired timing only; no WER is inferred. The contended archived 0.2301 RTF is not used. "
            "digit overhead includes end-to-end wall differences, including collapse fallback in either arm. "
            "final_pass_wall_s excludes fallback_whole and is separately reported from whole_file_refinement_wall_s."
        ),
    )
    result["measurement_label"] = summary["label"]
    result["gate_verdict"] = "MEASURED" if summary["complete"] else "INCOMPLETE"
    result["paired_timing"] = summary
    result["run_signature"] = signature
    result["provenance"] = {
        "archived_digit_metadata": str(archived_metadata_path),
        "archived_digit_reference": str(reference_path),
        "checkpoint_dir": str(ckpt_dir),
        "output_json": str(out_json),
    }
    result["latency_s"]["eos_finalize_p50"] = {
        arm: summary["arms"][arm]["whole_file_refinement_wall_s"]["median"] for arm in ARMS
    }
    result["accuracy"].update({
        "fallback_count": sum(
            summary["arms"][arm]["text_source_counts"].get("fallback_whole", 0) for arm in ARMS
        ),
        "rescue_count": sum(summary["arms"][arm]["rescue_count"] for arm in ARMS),
        "empty_count": sum(
            int(pair["off_text_empty"]) + int(pair["digit_text_empty"])
            for pair in summary["paired_deltas"]
        ),
        "loop_4gram_count": None,
        "digit_transcript_all_equal": summary["digit_transcript_sanity"]["all_equal"],
        "accuracy_note": "No WER or loop metric is measured; fallback/rescue/empty counts are over paired runs, not unique chunks.",
    })
    result["compute"].update({
        "e2e_rtf": {arm: summary["arms"][arm]["e2e_rtf"] for arm in ARMS},
        "enc_rtf": {arm: summary["arms"][arm]["enc_rtf"] for arm in ARMS},
        "dec_rtf": {arm: summary["arms"][arm]["dec_rtf"] for arm in ARMS},
        "chunk_ms_mean": {arm: summary["arms"][arm]["chunk_ms"]["mean"] for arm in ARMS},
        "chunk_ms_p50": {arm: summary["arms"][arm]["chunk_ms"]["median"] for arm in ARMS},
        "chunk_ms_p95": {arm: summary["arms"][arm]["chunk_ms"]["p95"] for arm in ARMS},
        "chunk_ms_max": {arm: summary["arms"][arm]["chunk_ms"]["max"] for arm in ARMS},
        "cold_start_s": float(model_load_s),
        "steady_rss_mb": _rss_mb(),
        "digit_overhead": summary["digit_overhead"],
    })
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=40, help="chunks from deterministic prefix; 0 = all (default 40)")
    parser.add_argument("--reps", type=int, default=2, help="counterbalanced repetitions per arm (default 2)")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--digit-metadata", type=Path, default=DEFAULT_DIGIT_METADATA)
    parser.add_argument("--digit-reference", type=Path, default=DEFAULT_DIGIT_REFERENCE)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--lock-max-wait-s", type=float, default=None, help="default: wait indefinitely")
    args = parser.parse_args(argv)
    if args.limit < 0 or args.reps < 1:
        parser.error("--limit must be >= 0 and --reps must be >= 1")

    archived_metadata = _load_json(args.digit_metadata)
    archived = _archived_config(archived_metadata)
    reference = _reference_by_id(args.digit_reference)
    reference_sha256 = _file_sha256(args.digit_reference)

    # Reuse the committed benchmark's exact metadata/audio loading and deterministic subset logic.
    from experiments import earnings22_aa_bench as e22
    from frost.stream import stateful_encoder as se

    metadata_chunks, _parents = e22.ensure_metadata(args.cache_dir)
    chunks = select_chunks(metadata_chunks, args.limit)
    if not chunks:
        raise ValueError("empty Earnings22 chunk selection")
    if args.limit and len(chunks) != args.limit:
        raise ValueError(f"requested --limit {args.limit}, but dataset only supplied {len(chunks)}")
    audio_paths = e22.ensure_audio(args.cache_dir, chunks, workers=args.download_workers)
    signature = _make_signature(chunks, args.reps, archived, args.digit_reference, reference_sha256)
    print(f"[paired] {len(chunks)} chunks x {args.reps} reps x 2 arms = {2 * len(chunks) * args.reps} runs", flush=True)

    with HeavyLock(max_wait_s=args.lock_max_wait_s) as lock:
        load_started = time.perf_counter()
        sess = se.StatefulParakeetSession.from_pretrained(
            config=archived["config_name"], normalizer=archived["normalizer"], threads=archived["threads"],
            final_pass="off", provisional_enabled=False, structure_enabled=False,
            conv_halo=archived["conv_halo"], rescue=archived["rescue"], graph_opts=archived["graph_opts"],
        )
        model_load_s = time.perf_counter() - load_started
        actual = {
            "config_resolved": se.get_stream_config(archived["config_name"]).name,
            "core_q": int(sess.encoder.core_q),
            "lookahead": int(sess.encoder.lookahead),
            "left_cache": sess.encoder.left_cache,
            "cache_window": sess.encoder.cache_window,
            "conv_halo": se.normalize_halo_mode(sess.encoder.conv_halo),
            "graph_opts": list(sess.encoder.graph_opts),
            "rescue_resolved": str(sess.rescue_mode),
            "normalizer": archived["normalizer"],
            "threads": archived["threads"],
        }
        expected = {
            "config_resolved": archived["config_name"],
            "conv_halo": archived["conv_halo"],
            "graph_opts": archived["graph_opts"],
            "rescue_resolved": archived["rescue"],
        }
        for key, value in expected.items():
            if actual[key] != value:
                raise RuntimeError(f"live session differs from archived digit bench: {key}: {actual[key]!r} != {value!r}")
        reference_signature_path = args.digit_reference.parent / "run_signature.json"
        if reference_signature_path.exists():
            old = _load_json(reference_signature_path)
            for actual_key, old_key in (
                ("config_resolved", "config_resolved"), ("core_q", "core_q"), ("lookahead", "lookahead"),
                ("left_cache", "left_cache"), ("cache_window", "cache_window"), ("conv_halo", "conv_halo"),
                ("graph_opts", "graph_opts"), ("rescue_resolved", "rescue"),
            ):
                if old_key in old and actual[actual_key] != old[old_key]:
                    raise RuntimeError(
                        f"live session differs from archived run signature: {old_key}: "
                        f"{actual[actual_key]!r} != {old[old_key]!r}"
                    )
        signature["actual_geometry"] = actual
        _check_ckpt_signature(args.ckpt_dir, signature)
        ckpt_path = args.ckpt_dir / "runs.jsonl"
        done = _load_checkpoint(ckpt_path)
        print(f"[paired] model loaded in {model_load_s:.2f}s; checkpoint has {len(done)} runs", flush=True)

        try:
            with ckpt_path.open("a", encoding="utf-8") as checkpoint:
                for chunk in chunks:
                    pending_for_chunk = [
                        (rep, arm) for rep in range(1, args.reps + 1) for arm in arm_order_for_rep(rep)
                        if (int(chunk["_ordinal"]), rep, arm) not in done
                    ]
                    if not pending_for_chunk:
                        continue
                    audio = e22.read_audio(audio_paths[chunk["file_name"]])
                    for rep in range(1, args.reps + 1):
                        for order_index, arm in enumerate(arm_order_for_rep(rep)):
                            key = (int(chunk["_ordinal"]), rep, arm)
                            if key in done:
                                continue
                            schedule_index = ((int(chunk["_ordinal"]) * args.reps + (rep - 1)) * 2 + order_index)
                            row = _run_one(
                                sess, se, audio, chunk, rep=rep, arm=arm, order_index=order_index,
                                schedule_index=schedule_index, archived_reference=reference.get(chunk["id"]),
                            )
                            checkpoint.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                            checkpoint.flush()
                            done[key] = row
                            comparison = row["archived_digit_comparison"]
                            equality = "-" if comparison is None else str(comparison["text_equal"])
                            print(
                                f"[paired] chunk {key[0] + 1}/{len(chunks)} rep {rep}/{args.reps} "
                                f"{arm:5s} wall={row['wall_s']:.3f}s refine={row['whole_file_refinement_wall_s']:.3f}s "
                                f"archived_equal={equality}",
                                flush=True,
                            )
        finally:
            rows = [done[key] for key in sorted(done)]
            summary = summarize_timing(rows, len(chunks), args.reps)
            try:
                import onnxruntime as ort
                ort_version = ort.__version__
            except Exception:  # noqa: BLE001 - version provenance only
                ort_version = None
            result = _result_document(
                summary, signature=signature, archived_metadata_path=args.digit_metadata,
                reference_path=args.digit_reference, ckpt_dir=args.ckpt_dir, out_json=args.out_json,
                model_load_s=model_load_s, lock_wait_s=lock.wait_s, ort_version=ort_version,
            )
            _atomic_json(args.out_json, result)
            print(f"[paired] wrote {args.out_json} ({summary['label']})", flush=True)

    if not summary["complete"]:
        print(f"[paired] incomplete: {summary['n_checkpoint_runs']}/{summary['expected_runs']} checkpoint runs", flush=True)
        return 2
    overhead = summary["digit_overhead"]
    print(
        f"[paired] MEASURED digit overhead: {overhead['absolute_ms_per_chunk']:.2f} ms/chunk, "
        f"{overhead['percent_vs_off']:.3f}% vs off; RTF off={overhead['paired_off_rtf']:.5f} "
        f"digit={overhead['paired_digit_rtf']:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
