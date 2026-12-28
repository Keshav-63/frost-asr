#!/usr/bin/env python3
"""Wave-17 Step 3 — small-E encoder timing + unmodified (Q, A) mean-halo baseline.

Scope (docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md v2, Step 3):

1. Direct small-E encoder timing curve (E in {5, 6, 7, 8, 9, 10, 12, 14}) on the
   existing ``frost/stream/stateful_encoder.py`` direct-path patched graph
   (``threads=2``, one persistent persistent session, 3 warm-ups + 10 timed reps
   at steady ``past_len=128``, quiet-window guard, steady + peak RSS).  Measured
   p50/p95 are reported as measured; an OLS fit over measured E is included only
   as a clearly labelled DERIVED diagnostic and is never used for verdicts.

2. Unmodified frozen ``encoder.int8.onnx`` with ``conv_halo="mean"`` and the
   aligned ``RunningNormalizer`` on the strictly disjoint ``dev_screen`` split
   (30 clips = 20 test-clean + 10 test-other; Libri90/long27/TV/canaries/calib
   never used for selection):
     * candidates (paced on the documented 1x work-conserving stream clock):
       Q5/A3 (E=8), Q6/A3 (E=9), Q5/A4 (E=9)
     * diagnostics: Q6/A4 (E=10), Q6/A6 (E=12), Q8/A6 (E=14).  By default these
       are computed *unpaced* (compute / WER / emission diagnostics only) and
       therefore carry ``latency=null`` + a reason; pass ``--pace-diagnostics``
       to measure them on the same 1x work-conserving stream clock.
     * U24 control (Q16/A24, zero-pad, aligned normalizer): unpaced dev_screen
       re-baseline under the current primary scorer (allowed control; NOT
       locked eval; never a selection candidate).

Scoring contract (docs/wave17_research/EVALUATION_CONTRACT.md):
  * PRIMARY: official HF Open ASR Leaderboard components via
    ``experiments.wave17_eval_contract.py:oasr_wer`` /
    ``oasr_wer_per_utterance`` (EnglishTextNormalizer +
    kaldialign merge_compounds=True), pooled micro.  This is what dev_screen
    selection and the U24 re-baseline use.
  * SECONDARY diagnostic: raw HF ``evaluate``/jiwer ``wer_default`` (preserves
    case + punctuation), labelled ``raw_hf_wer`` and never primary.
  * LEGACY: Whisper-proxy (explicit EnglishTextNormalizer), labelled
    ``legacy_whisper_proxy`` and never mixed with OASR or raw HF.

Paced-lag contract:
  * ``paced=true`` rows were run on the documented sequential work-conserving
    stream clock (``A_k = max(D_k, C_{k-1})``, ``C_k = A_k + work_k`` at 1x,
    100 ms feed quantum) via ``experiments/paced_token_latency.py``.
  * ``alignment_clock="model_clock"``: token event audio time is the frozen TDT
    frame grid ``t_s = (frame + 1) * 0.08`` (not independent acoustic forced
    alignment); ``model_clock_lag_s`` / ``wall_lag_p50_s`` / ``wall_lag_p95_s``
    are real paced stream-clock lags under that declared clock.
  * ``gate_eligible`` is ``paced and alignment_clock == "acoustic_forced"`` per
    the evaluation contract, so Step 3 paced rows are explicitly
    ``gate_eligible=false`` (model-clock fallback) while ``stream_time_measured``
    records that real paced stream time was measured.  Unpaced compute is NOT
    stream time: such rows have ``paced=false``, ``alignment_clock=null``,
    ``gate_eligible=false`` and ``latency=null`` plus a clear reason.

Safety / reproducibility:
  * Every ORT phase acquires ``heavy_eval.lock`` (``HeavyLock``), re-asserts
    ``onnxruntime==1.22.0``, ``threads==2``, >= 2 GiB free disk and <= 1 live
    encoder session (``EncoderSessionGuard``); the direct-path cached ONNX
    loader is reused from ``stateful_encoder.build_encoder_session``.
  * Four-way split enforced in code before any ORT phase: calib_train (20
    stage-0, nested to 180 stage-2), calib_dev (10 stage-0, nested to 40
    stage-2), dev_screen (exactly 30 = 20 clean + 10 other), locked_eval
    (Libri90 + long27 + TV + CANARY_12 + u24_paced22; metadata only).  A
    reusable split manifest JSON is saved under ``TMP/wave17`` and embedded in
    the result JSON as ``splits`` (stage 0) + ``split_book`` (nested full).
  * Per-E timing rows and per-(config, clip) baseline rows are checkpointed in
    JSONL (raw references + hypotheses retained for official rescoring) and
    resumed after signature validation.
  * No ORT/model work happens at import, ``--check-env`` or ``--dry-run``.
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
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE17 = TMP / "wave17"
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402

HeavyLock = e1a.HeavyLock

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
EXPERIMENT_ID = "wave17_step3_small_e_baseline"
SCHEMA_VERSION = "wave17.step3.v2_oasr"
DEFAULT_OUT = ROOT / "results" / "wave17_step3_small_e_baseline.json"
DEFAULT_SPLIT_JSON = WAVE17 / "wave17_splits.json"
DEFAULT_CKPT_DIR = WAVE17 / "step3_ckpt"
DEFAULT_CACHE_ROOT = WAVE17 / "onnx_cache"
DEFAULT_MODEL_DIR = ROOT / "models-native" / "parakeet06b-v2"
DEFAULT_SPLIT_SEED = 20261225

REQUIRED_ORT_VERSION = "1.22.0"
REQUIRED_THREADS = 2
MIN_FREE_BYTES = 2 * 1024 ** 3  # hard >= 2 GiB disk floor for every ORT phase

GRAPH_OPTS = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
BASELINE_L = 128
BASELINE_W = 128
CANDIDATE_HALO = "mean"
CONTROL_HALO = "none"  # stock U24 = zero pad (halo_scale=0.0)
NORMALIZER_KIND = "running_aligned"

TIMING_E = (5, 6, 7, 8, 9, 10, 12, 14)
TIMING_WARMUPS = 3
TIMING_REPS = 10
TIMING_SESSION_Q = 5
TIMING_MEL_MIN_FRAMES = 2400

RATE = 1.0
FEED_MS = 100.0
MEL_FRAME_S = paced.MEL_FRAME_S  # 0.01 s per raw-mel frame

HARD_COMPUTE_RTF = 0.20
HARD_WALL_LAG_MAX_S = 0.56
PLAN_KILL_T7_MS = 76.0
PLAN_KILL_T9_MS = 80.0
PLAN_OVERHEAD_RTF_FALLBACK = 0.0121  # 0.0035 TDT + 0.0086 mel/norm/Python (plan DERIVED)
LEGACY_WHISPER_PROXY_TARGET_PERCENT = 4.0  # legacy plan target; never applied to OASR/raw HF

TIMING_QUIET_CPU_MAX = 25.0
TIMING_QUIET_INTERVAL_S = 0.5
TIMING_QUIET_CONSECUTIVE = 2
TIMING_QUIET_MAX_WAIT_S = 120.0

PRIMARY_SCORER = eval_contract.OASR_SCORER_NAME
PRIMARY_SCORER_IMPLEMENTATION = (
    "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)")
PRIMARY_NORMALIZER_REVISION = eval_contract.OASR_NORMALIZER_REVISION

MODEL_CLOCK_GATE_REASON = (
    "model_clock fallback: token event audio time uses the frozen TDT frame grid "
    "t_s=(frame+1)*0.08, not independent acoustic forced alignment; per the Wave-17 "
    "evaluation contract this is paced model-clock lag, not gate-eligible acoustic lag")
WORK_CONSERVING_LAG_DEF = (
    "sequential work-conserving 1x stream clock: A_k=max(D_k,C_{k-1}), C_k=A_k+work_k; "
    "token lag = C_k - stream_start - t_s (t_s=(frame+1)*0.08, model clock)")
DIAGNOSTIC_UNPACED_REASON = (
    "diagnostic-only geometry evaluated unpaced by default (compute/WER/emission diagnostics "
    "only; 100 ms feed deadlines were not run). Unpaced compute is not stream time, so "
    "latency is null; pass --pace-diagnostics to run the 1x work-conserving stream clock")
CONTROL_UNPACED_REASON = (
    "U24 control is an unpaced dev_screen primary-scorer (OASR) re-baseline control, not a "
    "wall-lag candidate; no 1x stream clock was run, so latency is null")
TIMING_LATENCY_REASON = "encoder-only small-E chunk timing; no stream latency measured"


class Step3Error(RuntimeError):
    """Base error for Wave-17 Step 3."""


class DiskPreflightError(Step3Error):
    pass


class OrtVersionError(Step3Error):
    pass


class ThreadsAssertionError(Step3Error):
    pass


class SplitDisciplineError(Step3Error):
    pass


# ---------------------------------------------------------------------------
# geometry configurations (candidates -> diagnostics -> U24 control)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GeometryConfig:
    name: str
    role: str                 # candidate | diagnostic | control
    core_q: int
    lookahead: int
    halo: str
    description: str

    @property
    def E(self) -> int:
        return int(self.core_q + self.lookahead)

    @property
    def geometry(self) -> str:
        return f"Q{self.core_q}/A{self.lookahead}"


CONFIGS = {
    "q5a3": GeometryConfig("q5a3", "candidate", 5, 3, CANDIDATE_HALO,
                           "wall-lag-feasible candidate Q5/A3 (E=8), mean halo, aligned running norm"),
    "q6a3": GeometryConfig("q6a3", "candidate", 6, 3, CANDIDATE_HALO,
                           "wall-lag-feasible candidate Q6/A3 (E=9), mean halo, aligned running norm"),
    "q5a4": GeometryConfig("q5a4", "candidate", 5, 4, CANDIDATE_HALO,
                           "wall-lag-feasible candidate Q5/A4 (E=9), mean halo, aligned running norm"),
    "q6a4": GeometryConfig("q6a4", "diagnostic", 6, 4, CANDIDATE_HALO,
                           "diagnostic point Q6/A4 (E=10), mean halo, aligned running norm"),
    "q6a6": GeometryConfig("q6a6", "diagnostic", 6, 6, CANDIDATE_HALO,
                           "diagnostic point Q6/A6 (E=12), mean halo, aligned running norm"),
    "q8a6": GeometryConfig("q8a6", "diagnostic", 8, 6, CANDIDATE_HALO,
                           "diagnostic point Q8/A6 (E=14), mean halo, aligned running norm"),
    "u24_control": GeometryConfig("u24_control", "control", 16, 24, CONTROL_HALO,
                                 "stock U24 zero-pad control for dev_screen OASR re-baseline; "
                                 "not locked eval, not a selection candidate"),
}
CONFIG_ORDER = ("q5a3", "q6a3", "q5a4", "q6a4", "q6a6", "q8a6", "u24_control")
ROLE_CONFIGS = {role: [n for n in CONFIG_ORDER if CONFIGS[n].role == role]
                for role in ("candidate", "diagnostic", "control")}


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def to_jsonable(obj):
    """Recursively convert numpy/Path values into strict-JSON-safe Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json_atomic(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(to_jsonable(payload), indent=1, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _cpu_name() -> str:
    return platform.processor() or platform.machine() or "unknown"


def _default_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return round(float(psutil.Process().memory_info().rss) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        return None


def _default_peak_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak is not None:
            return round(float(peak) / 2 ** 20, 1)
        return round(float(info.rss) / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        return _default_rss_mb()


def _installed_ort_version() -> str:
    import onnxruntime as ort  # lazy: only called inside a lock-held ORT phase
    return str(ort.__version__)


def _metadata_ort_version() -> Optional[str]:
    try:
        from importlib.metadata import version as pkg_version
        return str(pkg_version("onnxruntime"))
    except Exception:  # noqa: BLE001
        return None


def jiwer_version() -> str:
    from importlib.metadata import version as pkg_version
    return str(pkg_version("jiwer"))


# ---------------------------------------------------------------------------
# pure statistics
# ---------------------------------------------------------------------------
def linear_percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear/type-7 percentile; deterministic, no numpy-version dependence."""
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not xs:
        return None
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0,1], got {q}")
    pos = q * (len(xs) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def numeric_stats(values: Sequence[float], *, digits: int = 6) -> dict:
    xs = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(xs),
        "mean": round(float(np.mean(xs)), digits),
        "p50": round(float(linear_percentile(xs, 0.50)), digits),
        "p95": round(float(linear_percentile(xs, 0.95)), digits),
        "min": round(min(xs), digits),
        "max": round(max(xs), digits),
    }


# ---------------------------------------------------------------------------
# four-way split discipline (pure + filesystem manifest helpers)
# ---------------------------------------------------------------------------
def normalize_pair(value) -> tuple[str, int]:
    if isinstance(value, dict):
        split = value.get("set", value.get("split", value.get("dataset")))
        idx = value.get("idx", value.get("index"))
        if split is None or idx is None:
            raise SplitDisciplineError(f"bad split item {value!r}")
        value = (split, idx)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("cal:"):
            text = text[4:]
        if ":" not in text:
            raise SplitDisciplineError(f"bad Libri pair {value!r}")
        split, idx_text = text.rsplit(":", 1)
        try:
            value = (split, int(idx_text))
        except ValueError as exc:
            raise SplitDisciplineError(f"bad Libri pair {value!r}") from exc
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SplitDisciplineError(f"bad Libri pair {value!r}")
    split, idx = str(value[0]), int(value[1])
    if split not in ("test-clean", "test-other") or idx < 0:
        raise SplitDisciplineError(f"bad Libri pair {value!r}")
    return split, idx


def normalize_pairs(values) -> list[tuple[str, int]]:
    if isinstance(values, dict):
        for key in ("items", "keys", "pairs", "clips"):
            if key in values:
                values = values[key]
                break
    if not isinstance(values, (list, tuple)):
        raise SplitDisciplineError("split must be a list of (set, idx) pairs")
    return [normalize_pair(v) for v in values]


def _pair_counts(pairs: Sequence[tuple[str, int]]) -> dict:
    return {"n": len(pairs), "test-clean": sum(1 for s, _ in pairs if s == "test-clean"),
            "test-other": sum(1 for s, _ in pairs if s == "test-other")}


def resolve_locked_eval(libri_meta: Sequence[dict], long_meta: Sequence[dict],
                        canary_keys: Sequence[str] = e1a.CANARY_12) -> dict:
    """Resolve every held-out Libri pair + TV + u24_paced22 from metadata only."""
    libri_pairs = sorted({(str(m["set"]), int(m["idx"])) for m in libri_meta})
    long_pairs = sorted({(str(m["set"]), int(m["idx"])) for m in long_meta})
    long_by_key = {str(m.get("key")): m for m in long_meta if m.get("key")}
    canary_pairs: set = set()
    for key in canary_keys:
        k = str(key)
        if k in long_by_key:
            m = long_by_key[k]
            canary_pairs.add((str(m["set"]), int(m["idx"])))
            continue
        if ":" not in k:
            raise SplitDisciplineError(f"cannot resolve canary key {k!r}")
        prefix, tail = k.rsplit(":", 1)
        if not tail.isdigit():
            raise SplitDisciplineError(f"cannot resolve canary key {k!r}")
        idx = int(tail)
        if prefix in ("test-clean", "test-other"):
            canary_pairs.add((prefix, idx))
            continue
        if prefix.startswith("known"):
            matches = [m for m in long_meta if int(m["idx"]) == idx]
            if not matches:
                matches = [m for m in libri_meta if int(m["idx"]) == idx]
            if not matches:
                raise SplitDisciplineError(f"cannot resolve canary key {k!r}")
            for m in matches:  # safe superset when clean/other indices collide
                canary_pairs.add((str(m["set"]), int(m["idx"])))
            continue
        split = prefix.split("_")[0]
        if split in ("test-clean", "test-other"):
            canary_pairs.add((split, idx))
            continue
        raise SplitDisciplineError(f"cannot resolve canary key {k!r}")
    held = set(libri_pairs) | set(long_pairs) | canary_pairs
    libri_keys = [str(m.get("key") or f"{m['set']}:{int(m['idx'])}") for m in libri_meta]
    long_keys = [str(m.get("key") or f"{m['set']}:{int(m['idx'])}") for m in long_meta]
    u24_keys = [str(k) for k in canary_keys] + libri_keys[:10]
    return {
        "description": "Locked evaluation sets: Libri90 + long27 + TV + CANARY_12 + u24_paced22",
        "libri90": {"n": len(libri_pairs), "pairs": [list(p) for p in libri_pairs], "keys": libri_keys},
        "long27": {"n": len(long_pairs), "pairs": [list(p) for p in long_pairs], "keys": long_keys},
        "tv": {"n": 1, "keys": ["tv"], "note": "testing_video_english_16k.wav; no LibriSpeech pair"},
        "canaries": {"n": len(list(canary_keys)), "keys": [str(k) for k in canary_keys],
                     "resolved_pairs": [list(p) for p in sorted(canary_pairs)]},
        "u24_paced22": {"n": len(u24_keys), "composition": "CANARY_12 (12) + first 10 Libri90 clips (10)",
                        "keys": u24_keys,
                        "source_protocol": "experiments/paced_token_latency.py (u24_paced22)"},
        "held_out_libri_pair_count": len(held),
        "held_out_libri_pairs": [list(p) for p in sorted(held)],
    }


def locked_held_out_pairs(libri_meta: Sequence[dict], long_meta: Sequence[dict],
                          canary_keys: Sequence[str] = e1a.CANARY_12) -> set:
    manifest = resolve_locked_eval(libri_meta, long_meta, canary_keys)
    return {normalize_pair(p) for p in manifest["held_out_libri_pairs"]}


def _assert_pair_list(name: str, pairs: Sequence[tuple[str, int]], expected_n: int,
                      expected_clean: int, expected_other: int) -> set:
    s = set(pairs)
    if len(pairs) != len(s):
        raise SplitDisciplineError(f"{name} contains duplicate clips")
    if len(pairs) != int(expected_n):
        raise SplitDisciplineError(f"{name} has {len(pairs)} clips, expected {expected_n}")
    c = sum(1 for sp, _ in pairs if sp == "test-clean")
    o = sum(1 for sp, _ in pairs if sp == "test-other")
    if (c, o) != (int(expected_clean), int(expected_other)):
        raise SplitDisciplineError(
            f"{name} must be {expected_clean} test-clean + {expected_other} test-other, got {c}+{o}")
    return s


def validate_split_sets(splits: dict, split_book: dict, held_out_pairs: set) -> dict:
    """Enforce exact four-way disjointness + nested stage sizes for split JSON/result."""
    held = {normalize_pair(p) for p in held_out_pairs}
    out = {}
    for key in ("calib_train", "calib_dev", "dev_screen"):
        if key not in splits or key not in split_book:
            raise SplitDisciplineError(f"split manifest missing {key!r}")
        out[key] = normalize_pairs(split_book[key])
    stage0 = {k: normalize_pairs(splits[k]) for k in ("calib_train", "calib_dev", "dev_screen")}

    train = out["calib_train"]
    dev = out["calib_dev"]
    screen = out["dev_screen"]
    s_train = _assert_pair_list("split_book.calib_train", train, 180, 90, 90)
    s_dev = _assert_pair_list("split_book.calib_dev", dev, 40, 20, 20)
    s_screen = _assert_pair_list("split_book.dev_screen", screen, 30, 20, 10)
    st_train = _assert_pair_list("splits.calib_train", stage0["calib_train"], 20, 10, 10)
    st_dev = _assert_pair_list("splits.calib_dev", stage0["calib_dev"], 10, 5, 5)
    st_screen = _assert_pair_list("splits.dev_screen", stage0["dev_screen"], 30, 20, 10)
    sets = [s_train, s_dev, s_screen]
    stage0_sets = [st_train, st_dev, st_screen]
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = stage0_sets[i] & stage0_sets[j]
            if overlap:
                raise SplitDisciplineError(f"splits sets overlap: {sorted(overlap)[:5]}")
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = sets[i] & sets[j]
            if overlap:
                raise SplitDisciplineError(f"split sets overlap: {sorted(overlap)[:5]}")
    for name, s in (("calib_train", s_train), ("calib_dev", s_dev), ("dev_screen", s_screen)):
        leak = s & held
        if leak:
            raise SplitDisciplineError(
                f"{name} intersects locked_eval (Libri90/long27/canaries): {sorted(leak)[:5]}")
    for name, s in (("splits.calib_train", st_train), ("splits.calib_dev", st_dev),
                    ("splits.dev_screen", st_screen)):
        leak = s & held
        if leak:
            raise SplitDisciplineError(
                f"{name} intersects locked_eval (Libri90/long27/canaries): {sorted(leak)[:5]}")
    if stage0["calib_train"] != train[:20]:
        raise SplitDisciplineError("stage-0 calib_train is not the first 20 clips of split_book.calib_train")
    if stage0["calib_dev"] != dev[:10]:
        raise SplitDisciplineError("stage-0 calib_dev is not the first 10 clips of split_book.calib_dev")
    if stage0["dev_screen"] != screen:
        raise SplitDisciplineError("stage-0 dev_screen differs from split_book.dev_screen")
    # nested Stage-1 prefixes (60 train / 20 dev), stratified
    _assert_pair_list("split_book.calib_train[:60]", train[:60], 60, 30, 30)
    _assert_pair_list("split_book.calib_dev[:20]", dev[:20], 20, 10, 10)
    return {"splits": stage0, "split_book": out}


def draw_split_indices(clean_idxs: Sequence[int], other_idxs: Sequence[int],
                       held_out_pairs: set, *, seed: int = DEFAULT_SPLIT_SEED) -> dict:
    """Deterministic nested stratified draw: Stage0 20/10, Stage1 60/20, Stage2 180/40, dev_screen 30."""
    held = {normalize_pair(p) for p in held_out_pairs}
    clean = sorted({int(i) for i in clean_idxs if ("test-clean", int(i)) not in held})
    other = sorted({int(i) for i in other_idxs if ("test-other", int(i)) not in held})
    if len(clean) < 130 or len(other) < 120:
        raise SplitDisciplineError(
            f"insufficient non-held-out parquet rows: need >=130 clean and >=120 other, "
            f"have {len(clean)} clean / {len(other)} other")
    rng = np.random.default_rng(int(seed))
    c = [clean[i] for i in rng.permutation(len(clean))]
    o = [other[i] for i in rng.permutation(len(other))]
    tc, to = c[:90], o[:90]
    dc, do = c[90:110], o[90:110]
    sc, so = c[110:130], o[110:120]

    def cp(idx, split):
        return (split, int(idx))

    train_full = ([cp(i, "test-clean") for i in tc[:10]] + [cp(i, "test-other") for i in to[:10]]
                  + [cp(i, "test-clean") for i in tc[10:30]] + [cp(i, "test-other") for i in to[10:30]]
                  + [cp(i, "test-clean") for i in tc[30:90]] + [cp(i, "test-other") for i in to[30:90]])
    dev_full = ([cp(i, "test-clean") for i in dc[:5]] + [cp(i, "test-other") for i in do[:5]]
                + [cp(i, "test-clean") for i in dc[5:10]] + [cp(i, "test-other") for i in do[5:10]]
                + [cp(i, "test-clean") for i in dc[10:20]] + [cp(i, "test-other") for i in do[10:20]])
    screen = [cp(i, "test-clean") for i in sc] + [cp(i, "test-other") for i in so]
    splits = {"calib_train": [[s, i] for s, i in train_full[:20]],
              "calib_dev": [[s, i] for s, i in dev_full[:10]],
              "dev_screen": [[s, i] for s, i in screen]}
    split_book = {"calib_train": [[s, i] for s, i in train_full],
                  "calib_dev": [[s, i] for s, i in dev_full],
                  "dev_screen": [[s, i] for s, i in screen]}
    return {"splits": splits, "split_book": split_book}


def build_split_manifest(inputs: dict, *, seed: int = DEFAULT_SPLIT_SEED) -> dict:
    canary_keys = list(inputs.get("canary_keys") or e1a.CANARY_12)
    libri_meta = list(inputs["libri_meta"])
    long_meta = list(inputs["long_meta"])
    locked = resolve_locked_eval(libri_meta, long_meta, canary_keys)
    held = locked_held_out_pairs(libri_meta, long_meta, canary_keys)
    drawn = draw_split_indices(inputs["clean_idxs"], inputs["other_idxs"], held, seed=seed)
    validated = validate_split_sets(drawn["splits"], drawn["split_book"], held)
    manifest = {
        "schema_version": "wave17.split.v1",
        "experiment_id": EXPERIMENT_ID,
        "created_utc": utc_now_iso(),
        "seed": int(seed),
        "source": "librispeech_test_clean_other_parquet_unused_indices",
        "stage_sizes": {
            "stage0": {"calib_train": 20, "calib_dev": 10, "dev_screen": 30},
            "stage1": {"calib_train": 60, "calib_dev": 20},
            "stage2": {"calib_train": 180, "calib_dev": 40},
        },
        "splits": validated["splits"],
        "split_book": validated["split_book"],
        "dev_screen_composition": {"test-clean": 20, "test-other": 10},
        "split_counts": {k: _pair_counts(v) for k, v in validated["split_book"].items()},
        "locked_eval": locked,
        "disjoint": True,
        "disjoint_checks": {
            "calib_train_vs_calib_dev": True, "calib_train_vs_dev_screen": True,
            "calib_dev_vs_dev_screen": True, "all_vs_locked_eval": True,
            "dev_screen_exact_20_clean_10_other": True, "nested_stage_sizes": True,
        },
        "calibration_disjoint_from_eval": True,
        "locked_eval_used_for_tuning": False,
    }
    return to_jsonable(manifest)


def collect_split_inputs(tmp: Path = TMP) -> dict:
    """Read LibriSpeech metadata + parquet row counts (no audio decode, no ORT)."""
    wf = Path(tmp) / "wave9_wavefront"
    libri_meta = json.loads((wf / "meta_libri90.json").read_text(encoding="utf-8"))
    long_meta = json.loads((wf / "meta_long27.json").read_text(encoding="utf-8"))
    import pyarrow.parquet as pq
    base = Path(tmp) / "librispeech"
    n_clean = int(pq.ParquetFile(base / "test.clean.parquet").metadata.num_rows)
    n_other = int(pq.ParquetFile(base / "test.other.parquet").metadata.num_rows)
    return {"libri_meta": libri_meta, "long_meta": long_meta,
            "clean_idxs": list(range(n_clean)), "other_idxs": list(range(n_other)),
            "canary_keys": list(e1a.CANARY_12)}


def _validate_manifest(manifest: dict, inputs: dict) -> dict:
    if not isinstance(manifest, dict) or "splits" not in manifest or "split_book" not in manifest:
        raise SplitDisciplineError("split JSON missing 'splits'/'split_book'")
    canary_keys = list(inputs.get("canary_keys") or e1a.CANARY_12)
    held = locked_held_out_pairs(inputs["libri_meta"], inputs["long_meta"], canary_keys)
    validate_split_sets(manifest["splits"], manifest["split_book"], held)
    return manifest


def build_or_load_split_manifest(split_json: Path, inputs: dict, *,
                                 seed: int = DEFAULT_SPLIT_SEED) -> dict:
    """Reuse a validated split JSON, or draw deterministically and save it atomically."""
    path = Path(split_json)
    if path.exists():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise SplitDisciplineError(f"cannot read split JSON {path}: {exc}") from exc
        _validate_manifest(manifest, inputs)
        manifest["loaded_from"] = str(path)
        return manifest
    manifest = build_split_manifest(inputs, seed=seed)
    _write_json_atomic(path, manifest)
    manifest["loaded_from"] = str(path)
    return manifest


def load_pair_items(pairs: Sequence, *, row_loader=None, mel_transform=None,
                    role: str = "dev_screen") -> list[dict]:
    """Load raw log-mels + raw reference text for exact (split, idx) pairs."""
    norm_pairs = [normalize_pair(p) for p in pairs]
    row_loader = row_loader or e1a._parquet_rows
    mel_transform = mel_transform or e1a._raw_logmel
    by_split: dict[str, list[int]] = {}
    for split, idx in norm_pairs:
        by_split.setdefault(split, []).append(idx)
    rows_by_split = {split: row_loader(split, sorted(set(idxs)))
                     for split, idxs in by_split.items()}
    items = []
    seen = set()
    for split, idx in norm_pairs:
        key = f"{split}:{idx}"
        if key in seen:
            raise SplitDisciplineError(f"duplicate pair {key} in split item load")
        seen.add(key)
        row = rows_by_split[split][idx]
        audio = np.asarray(row["audio"], dtype=np.float32)
        raw = np.ascontiguousarray(mel_transform(audio), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != se.N_MELS or raw.shape[1] < 1:
            raise ValueError(f"{key}: raw mel must be [128, n], got {raw.shape}")
        items.append({
            "key": key, "set": split, "idx": int(idx), "role": role, "dataset": "dev_screen",
            "group": "clean" if split == "test-clean" else "other",
            "ref": str(row["text"]),
            "dur_s": round(float(len(audio)) / 16000.0, 4),
            "source_dur_s": round(float(len(audio)) / 16000.0, 4),
            "raw_mel": raw,
        })
    return items


# ---------------------------------------------------------------------------
# evaluation contract scoring (OASR primary; raw HF secondary; legacy separate)
# ---------------------------------------------------------------------------
def _oasr_per_utterance_row(ref: str, hyp: str) -> dict:
    per = eval_contract.oasr_wer_per_utterance(str(ref), str(hyp))
    out = dict(per)
    out.update({
        "scorer": eval_contract.OASR_SCORER_NAME,
        "implementation": PRIMARY_SCORER_IMPLEMENTATION,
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
    return "EnglishTextNormalizer" if wn is not None else "unavailable"


def legacy_proxy_from_scores(ref: str, hyp: str, wn) -> dict:
    """Legacy Whisper-proxy WER with explicit normalizer; fail loudly if unavailable."""
    if wn is None:
        raise RuntimeError(
            "Whisper EnglishTextNormalizer unavailable; legacy Whisper-proxy must be "
            "separately labeled and cannot be computed without its explicit normalizer")
    counts = e1a.wer_counts(ref, hyp, wn)
    pct = (round(100.0 * float(counts["wer"]), 6) if counts.get("wer") is not None else None)
    return {
        "scorer": "whisper_proxy",
        "normalizer": _legacy_normalizer_name(wn),
        "wer": counts,
        "wer_percent": pct,
        "ref_normalized": e1a._norm_text(wn, ref),
        "hypothesis_normalized": e1a._norm_text(wn, hyp),
        "note": "legacy Whisper-proxy diagnostic, NOT OASR and NOT raw HF WER",
    }


def score_ref_hyp(ref: str, hyp: str, wn) -> dict:
    """Per-utterance primary OASR + secondary raw HF + separately labelled legacy proxy."""
    oasr = _oasr_per_utterance_row(ref, hyp)
    raw_hf = _raw_hf_per_utterance_row(ref, hyp)
    legacy = legacy_proxy_from_scores(ref, hyp, wn)
    return {
        "oasr_wer": oasr,
        "oasr_wer_percent": oasr["wer_percent"],
        "raw_hf_wer": raw_hf,
        "raw_hf_wer_percent": raw_hf["wer_percent"],
        "raw_hf_wer_note": "raw HF evaluate/jiwer wer_default on raw text; secondary diagnostic only, NOT primary OASR",
        "legacy_whisper_proxy": legacy,
        "legacy_whisper_proxy_wer_percent": legacy["wer_percent"],
    }


def pooled_legacy_proxy(rows: Sequence[dict]) -> dict:
    edits = words = penalty = 0
    normalizer = None
    for r in rows:
        leg = r.get("legacy_whisper_proxy") or {}
        if normalizer is None:
            normalizer = leg.get("normalizer")
        wer = leg.get("wer") or {}
        edits += int(wer.get("edits", 0))
        words += int(wer.get("words", 0))
        penalty += int(wer.get("penalty", 0))
    fraction = ((edits + penalty) / words) if words else None
    return {
        "scorer": "whisper_proxy",
        "normalizer": normalizer,
        "pooled_wer": {"n_rows": len(rows), "edits": int(edits), "words": int(words),
                       "penalty": int(penalty),
                       "wer": round(fraction, 6) if fraction is not None else None,
                       "wer_percent": round(100.0 * fraction, 5) if fraction is not None else None},
        "wer_fraction": round(fraction, 6) if fraction is not None else None,
        "wer_percent": round(100.0 * fraction, 5) if fraction is not None else None,
        "note": "legacy Whisper-proxy diagnostic, NOT OASR and NOT raw HF WER; never mixed",
    }


# ---------------------------------------------------------------------------
# emission / collapse / join-statistics helpers
# ---------------------------------------------------------------------------
def raw_core_max(raw: np.ndarray, pos_core: int, core: int) -> Optional[float]:
    lo = int(pos_core)
    hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(core))
    return float(np.max(raw[:, lo:hi])) if hi > lo else None


def emitting_frame_recall(trace: Sequence[dict], teacher_frames: np.ndarray,
                          teacher_tokens: Optional[np.ndarray] = None) -> dict:
    """Emitting-frame recall vs frozen offline teacher (same definition as Step 4)."""
    teacher = np.asarray(teacher_frames, dtype=np.int64).reshape(-1)
    hyp_frames = np.asarray([int(r["frame"]) for r in trace], dtype=np.int64)
    hyp_tokens = np.asarray([int(r["token"]) for r in trace], dtype=np.int64)
    teacher_set = set(int(x) for x in teacher)
    matches = sum(int(f) in teacher_set for f in hyp_frames)
    token_matches = 0
    if teacher_tokens is not None:
        tok_by_frame = {int(f): int(y) for f, y in
                        zip(teacher, np.asarray(teacher_tokens).reshape(-1))}
        token_matches = sum(tok_by_frame.get(int(f)) == int(y)
                            for f, y in zip(hyp_frames, hyp_tokens))
    return {
        "teacher_emitting_frames": len(teacher_set),
        "hyp_emitting_frames": int(len(hyp_frames)),
        "matched_frames": int(matches),
        "matched_frame_tokens": int(token_matches),
        "recall": (matches / len(teacher_set)) if teacher_set else None,
        "token_recall": (token_matches / len(teacher_set)) if teacher_set else None,
    }


def pool_emitting(rows: Sequence[dict]) -> dict:
    per = [r["emitting_frame"] for r in rows if isinstance(r.get("emitting_frame"), dict)]
    teacher = sum(int(p.get("teacher_emitting_frames", 0)) for p in per)
    hyp = sum(int(p.get("hyp_emitting_frames", 0)) for p in per)
    matched = sum(int(p.get("matched_frames", 0)) for p in per)
    tok = sum(int(p.get("matched_frame_tokens", 0)) for p in per)
    return {
        "teacher_emitting_frames": int(teacher), "hyp_emitting_frames": int(hyp),
        "matched_frames": int(matched), "matched_frame_tokens": int(tok),
        "emitting_frame_recall": round(matched / teacher, 6) if teacher else None,
        "emitting_frame_token_recall": round(tok / teacher, 6) if teacher else None,
    }


class JoinStatsRecorder:
    """Read-only TDT join statistics recorded for the exact logits already computed.

    ``IncrementalTDT.feed`` calls ``self._join(enc_frame, dec_out)`` for every
    join; wrapping ``itdt._join`` records argmax token (blank or not) and
    argmax duration (0..4) without mutating logits or decode decisions.
    """

    def __init__(self):
        self.n_joins = 0
        self.n_blank = 0
        self.duration_hist = [0] * int(se.N_DUR)

    def wrap_join(self, join_fn: Callable):
        def _wrapped(enc_frame, dec_out):
            logits = join_fn(enc_frame, dec_out)
            flat = np.asarray(logits).reshape(-1)
            y = int(np.argmax(flat[:se.VOCAB]))
            skip = int(np.argmax(flat[se.VOCAB:se.VOCAB + se.N_DUR]))
            self.n_joins += 1
            if y == se.BLANK_ID:
                self.n_blank += 1
            self.duration_hist[skip] += 1
            return logits
        _wrapped._wave17_recorder = self  # type: ignore[attr-defined]
        return _wrapped

    def install(self, itdt) -> None:
        itdt._join = self.wrap_join(itdt._join)

    @property
    def blank_rate(self) -> Optional[float]:
        return round(self.n_blank / self.n_joins, 6) if self.n_joins else None

    def duration_hist_normalized(self) -> Optional[list]:
        if not self.n_joins:
            return None
        return [round(c / self.n_joins, 6) for c in self.duration_hist]


# ---------------------------------------------------------------------------
# preflight assertions: ORT 1.22.0, threads 2, HeavyLock, >= 2 GiB disk, 1 session
# ---------------------------------------------------------------------------
def require_ort_122(version) -> str:
    got = str(version)
    if got != REQUIRED_ORT_VERSION:
        raise OrtVersionError(
            f"onnxruntime=={REQUIRED_ORT_VERSION} is required, got {got!r}")
    return got


def require_threads_2(threads) -> int:
    t = int(threads)
    if t != REQUIRED_THREADS:
        raise ThreadsAssertionError(f"threads must be exactly {REQUIRED_THREADS}, got {t}")
    return t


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
    """Return free-space evidence or refuse below the hard 2 GiB floor."""
    required = int(min_free_bytes)
    if required < MIN_FREE_BYTES:
        raise ValueError(
            f"minimum cannot be lowered below {MIN_FREE_BYTES} bytes (2 GiB)")
    target = Path(path)
    probe = _existing_parent(target)
    free = int(usage(str(probe)).free)
    report = {
        "path": str(target), "probe_path": str(probe), "free_bytes": free,
        "required_free_bytes": required, "free_gib": round(free / 1024 ** 3, 4),
        "ok": free >= required,
    }
    if free < required:
        raise DiskPreflightError(
            f"disk preflight refused Wave-17 Step 3: {probe} has {free / 1024 ** 3:.3f} GiB free; "
            f"requires >= {required / 1024 ** 3:.3f} GiB before any ORT phase")
    return report


def _dedup_paths(paths: Sequence[str | Path]) -> list[Path]:
    out, seen = [], set()
    for p in paths:
        if p is None:
            continue
        q = Path(p)
        probe = _existing_parent(q)
        key = str(probe).lower()
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out


def preflight_ort_phase(phase: str, *, threads, ort_version_getter: Callable[[], str],
                        disk_paths: Sequence[str | Path], heavy_lock_held: bool,
                        lock_wait_s: float = 0.0, min_free_bytes: int = MIN_FREE_BYTES,
                        usage=shutil.disk_usage) -> dict:
    """Assert every guard required for an ORT phase; return auditable evidence."""
    if not heavy_lock_held:
        raise Step3Error(f"phase {phase!r}: HeavyEvalLock must be held for every ORT phase")
    t = require_threads_2(threads)
    raw_version = ort_version_getter()
    version = require_ort_122(raw_version)
    disk = [disk_space_preflight(p, min_free_bytes=min_free_bytes, usage=usage)
            for p in _dedup_paths(disk_paths)]
    return {
        "phase": str(phase), "ort_version": version,
        "required_ort_version": REQUIRED_ORT_VERSION, "ort_version_asserted": True,
        "threads": t, "threads_asserted": True,
        "heavy_lock_held": True, "lock_wait_s": round(float(lock_wait_s), 3),
        "min_free_bytes": int(min_free_bytes), "disk_preflight": disk, "disk_ok": True,
        "one_encoder_session_asserted": True,
    }


class EncoderSessionGuard:
    """Assert that at most one encoder ORT session is alive at a time."""

    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.total_acquired = 0
        self.labels: list[str] = []

    @contextlib.contextmanager
    def acquire(self, label: str):
        if self.active >= 1:
            raise Step3Error(
                f"one encoder session at a time required; {label!r} requested while "
                f"{self.labels!r} is still active")
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.total_acquired += 1
        self.labels.append(str(label))
        try:
            yield self
        finally:
            self.active -= 1

    def stats(self) -> dict:
        return {"max_concurrent_encoder_sessions": int(self.max_active),
                "total_encoder_sessions_acquired": int(self.total_acquired),
                "active_encoder_sessions": int(self.active),
                "phases": list(self.labels),
                "one_encoder_session_asserted": bool(self.max_active <= 1)}


# ---------------------------------------------------------------------------
# quiet window + small-E timing curve (persistent session, 3 warm-ups + 10 reps)
# ---------------------------------------------------------------------------
def await_quiet_window(cpu_percent_fn: Callable[[float], float], *,
                       threshold: float = TIMING_QUIET_CPU_MAX,
                       interval_s: float = TIMING_QUIET_INTERVAL_S,
                       consecutive: int = TIMING_QUIET_CONSECUTIVE,
                       max_wait_s: float = TIMING_QUIET_MAX_WAIT_S,
                       now_fn: Callable[[], float] = time.monotonic) -> dict:
    """Wait for ``consecutive`` CPU samples <= threshold; report honest outcome."""
    threshold = float(threshold)
    consecutive = max(1, int(consecutive))
    t0 = float(now_fn())
    samples: list[float] = []
    ok_run = 0
    while True:
        v = float(cpu_percent_fn(float(interval_s)))
        samples.append(round(v, 2))
        ok_run = ok_run + 1 if v <= threshold else 0
        elapsed = float(now_fn()) - t0
        if ok_run >= consecutive:
            return {"available": True, "ok": True, "cpu_percent_last": round(v, 2),
                    "threshold_percent": threshold, "samples": samples,
                    "waited_s": round(elapsed, 3), "consecutive_required": consecutive}
        if elapsed >= float(max_wait_s):
            return {"available": True, "ok": False, "cpu_percent_last": round(v, 2),
                    "threshold_percent": threshold, "samples": samples,
                    "waited_s": round(elapsed, 3), "consecutive_required": consecutive,
                    "reason": f"CPU stayed above {threshold}% for {max_wait_s}s"}


def default_cpu_sampler() -> Optional[Callable[[float], float]]:
    try:
        import psutil  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    if not hasattr(psutil, "cpu_percent"):
        return None
    return lambda interval_s: float(psutil.cpu_percent(interval=float(interval_s)))


def check_quiet_window(threshold: float = TIMING_QUIET_CPU_MAX,
                       max_wait_s: float = TIMING_QUIET_MAX_WAIT_S) -> dict:
    sampler = default_cpu_sampler()
    if sampler is None:
        return {"available": False, "ok": None,
                "reason": "psutil unavailable; quiet window could not be verified"}
    return await_quiet_window(sampler, threshold=threshold, max_wait_s=max_wait_s)


def timing_specs(e_values: Sequence[int] = TIMING_E) -> list[dict]:
    return [{
        "row_id": f"timing:E{int(E)}", "E": int(E), "session_core_q": TIMING_SESSION_Q,
        "lookahead_for_E": int(E) - TIMING_SESSION_Q, "core": TIMING_SESSION_Q,
        "W": BASELINE_W, "T_total": BASELINE_W + int(E), "halo": CANDIDATE_HALO,
        "warmups": TIMING_WARMUPS, "reps": TIMING_REPS,
    } for E in e_values]


def measure_timing_curve(encoder, mel_long: np.ndarray, *,
                         e_values: Sequence[int] = TIMING_E,
                         session_Q: int = TIMING_SESSION_Q,
                         warmups: int = TIMING_WARMUPS, reps: int = TIMING_REPS,
                         W: int = BASELINE_W,
                         perf_counter: Callable[[], float] = time.perf_counter,
                         rss_fn: Optional[Callable[[], Optional[float]]] = _default_rss_mb,
                         peak_fn: Optional[Callable[[], Optional[float]]] = _default_peak_rss_mb,
                         quiet_fn: Optional[Callable[[], dict]] = None,
                         max_chunks_per_e: int = 600) -> list[dict]:
    """Time full-window steady chunks for each E on ONE persistent encoder object."""
    if int(getattr(encoder, "core_q", -1)) != int(session_Q):
        raise ValueError(
            f"encoder core_q {getattr(encoder, 'core_q', None)} != timing session Q={session_Q}")
    mel = np.ascontiguousarray(mel_long, dtype=np.float32)
    if mel.ndim != 2 or mel.shape[0] != se.N_MELS:
        raise ValueError(f"mel_long must be [128, n], got {mel.shape}")
    if int(warmups) < 0 or int(reps) < 1:
        raise ValueError("warmups must be >=0 and reps >=1")
    rows: list[dict] = []
    for E in e_values:
        E = int(E)
        if E < int(session_Q):
            raise ValueError(f"E={E} < session Q={session_Q}")
        lookahead = E - int(session_Q)
        encoder.reset()
        encoder.lookahead = int(lookahead)
        encoder.conv_halo = CANDIDATE_HALO
        if hasattr(encoder, "set_chunk_halo_policy"):
            encoder.set_chunk_halo_policy(None)
        encoder._mel = mel
        encoder._mel_start = 0
        encoder.n_mel = int(mel.shape[1])
        quiet = quiet_fn() if quiet_fn is not None else {
            "available": False, "ok": None, "reason": "quiet_fn not provided"}
        rep_ms: list[float] = []
        rep_enc_ms: list[float] = []
        warm_ms: list[float] = []
        n_chunks = 0
        steady_warm = 0
        steady_first_chunk: Optional[int] = None
        rss_steady: Optional[float] = None
        rss_samples: list[float] = []
        prefix_before: Optional[float] = None
        while len(rep_ms) < int(reps):
            n_chunks += 1
            if n_chunks > int(max_chunks_per_e):
                raise RuntimeError(
                    f"timing E={E}: no {warmups}+{reps} steady chunks within {max_chunks_per_e} calls")
            t0 = perf_counter()
            ch = encoder._run_chunk(None)
            dt_ms = 1000.0 * (perf_counter() - t0)
            if int(ch.T_new) != E:
                raise RuntimeError(f"timing chunk E mismatch: requested E={E}, got T_new={ch.T_new}")
            if int(ch.core) != int(session_Q):
                raise RuntimeError(
                    f"timing chunk core mismatch: expected {session_Q}, got {ch.core}")
            steady = (int(ch.cache_len_before) == int(W) and int(ch.T_total) == int(W + E))
            if not steady:
                continue
            if steady_first_chunk is None:
                steady_first_chunk = n_chunks
            if steady_warm < int(warmups):
                warm_ms.append(round(dt_ms, 4))
                steady_warm += 1
                if steady_warm == int(warmups):
                    prefix_before = float(getattr(encoder, "linpos_prefix_s", 0.0) or 0.0)
                    rss_steady = rss_fn() if rss_fn is not None else None
                continue
            if prefix_before is None:
                prefix_before = float(getattr(encoder, "linpos_prefix_s", 0.0) or 0.0)
                rss_steady = rss_fn() if rss_fn is not None else None
            rep_ms.append(round(dt_ms, 4))
            rep_enc_ms.append(round(1000.0 * float(ch.enc_s), 4))
            if rss_fn is not None and len(rep_ms) in (1, int(reps)):
                sample = rss_fn()
                if sample is not None:
                    rss_samples.append(sample)
        prefix_after = float(getattr(encoder, "linpos_prefix_s", 0.0) or 0.0)
        st = numeric_stats(rep_ms, digits=4)
        est = numeric_stats(rep_enc_ms, digits=4)
        peak = peak_fn() if peak_fn is not None else None
        rows.append({
            "row_id": f"timing:E{E}", "phase": "timing", "E": E,
            "session_core_q": int(session_Q), "lookahead_for_E": int(lookahead),
            "core": int(session_Q), "W": int(W), "T_total": int(W + E), "past_len": int(W),
            "halo": CANDIDATE_HALO, "warmups": int(warmups), "reps": int(reps),
            "warmup_ms": warm_ms, "reps_ms": rep_ms, "enc_s_ms": rep_enc_ms,
            "n": len(rep_ms), "mean_ms": st["mean"], "p50_ms": st["p50"], "p95_ms": st["p95"],
            "min_ms": st["min"], "max_ms": st["max"],
            "enc_s_p50_ms": est["p50"], "enc_s_p95_ms": est["p95"],
            "steady_rss_mb": rss_steady, "steady_rss_samples_mb": rss_samples,
            "peak_rss_mb": peak,
            "linpos_prefix_ms_during_reps": round(1000.0 * (prefix_after - prefix_before), 4),
            "chunks_to_steady": steady_first_chunk, "quiet_window": quiet,
            "measurement": "MEASURED", "paced": False, "alignment_clock": None,
            "gate_eligible": False, "stream_time_measured": False, "latency": None,
            "latency_reason": TIMING_LATENCY_REASON,
        })
    return rows


def summarize_timing_rows(rows: Sequence[dict]) -> dict:
    by_e = {int(r["E"]): r for r in rows if r.get("n", 0) >= 1}
    items = []
    by_e_ms = {}
    pts = []
    for E in TIMING_E:
        r = by_e.get(E)
        if r is None:
            items.append({"E": E, "measured": False, "n": 0, "p50_ms": None, "p95_ms": None,
                          "mean_ms": None, "min_ms": None, "max_ms": None})
            by_e_ms[str(E)] = {"p50": None, "p95": None, "n": 0}
            continue
        items.append({
            "E": E, "measured": True, "n": int(r["n"]),
            "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"], "mean_ms": r["mean_ms"],
            "min_ms": r["min_ms"], "max_ms": r["max_ms"],
            "reps_ms": list(r.get("reps_ms") or []), "warmup_ms": list(r.get("warmup_ms") or []),
            "T_total": r.get("T_total"), "session_core_q": r.get("session_core_q"),
            "lookahead_for_E": r.get("lookahead_for_E"),
            "steady_rss_mb": r.get("steady_rss_mb"), "peak_rss_mb": r.get("peak_rss_mb"),
            "linpos_prefix_ms_during_reps": r.get("linpos_prefix_ms_during_reps"),
            "quiet_window": r.get("quiet_window"),
        })
        by_e_ms[str(E)] = {"p50": r["p50_ms"], "p95": r["p95_ms"], "n": int(r["n"])}
        if r.get("p50_ms") is not None:
            pts.append((E, float(r["p50_ms"])))
    derived_fit = None
    if len(pts) >= 2:
        xs = np.asarray([p[0] for p in pts], dtype=np.float64)
        ys = np.asarray([p[1] for p in pts], dtype=np.float64)
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = intercept + slope * xs
        ss_res = float(np.sum((ys - pred) ** 2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        derived_fit = {
            "label": "DERIVED_NOT_MEASUREMENT",
            "note": ("ordinary least-squares line over measured E only; shown for audit context, "
                     "NEVER used for verdicts, selection or extrapolation, and never presented as "
                     "a measured point"),
            "intercept_ms": round(float(intercept), 4),
            "slope_ms_per_E": round(float(slope), 4),
            "r2": round(1.0 - ss_res / ss_tot, 6) if ss_tot > 0 else None,
            "measured_E_span": [int(min(xs)), int(max(xs))],
            "residuals_ms": {str(int(e)): round(float(y - (intercept + slope * e)), 4)
                             for e, y in pts},
            "extrapolated_points": None,
            "used_for_verdicts": False,
        }
    complete = all(by_e.get(E) is not None and int(by_e[E]["n"]) == TIMING_REPS for E in TIMING_E)
    rss_steady = [r["steady_rss_mb"] for r in by_e.values() if r.get("steady_rss_mb") is not None]
    rss_peak = [r["peak_rss_mb"] for r in by_e.values() if r.get("peak_rss_mb") is not None]
    quiet_flags = [(r.get("quiet_window") or {}).get("ok") for r in by_e.values()]
    return {
        "phase": "timing",
        "measurement_label": "MEASURED" if by_e else "NOT_MEASURED",
        "measurement": "MEASURED" if by_e else "NOT_MEASURED",
        "E_list": list(TIMING_E), "warmups": TIMING_WARMUPS, "reps": TIMING_REPS,
        "session_core_q": TIMING_SESSION_Q, "W": BASELINE_W, "halo": CANDIDATE_HALO,
        "steady_definition": "past_len(cache_len_before)==128 and T_total==128+E; first 3 steady chunks warm-up, next 10 timed",
        "n_rows": len(by_e), "complete": bool(complete),
        "rows": list(rows), "by_E": items, "by_E_ms": by_e_ms,
        "derived_ols_fit": derived_fit,
        "rss": {
            "steady_rss_mb_max": max(rss_steady) if rss_steady else None,
            "steady_rss_mb_min": min(rss_steady) if rss_steady else None,
            "peak_rss_mb_max": max(rss_peak) if rss_peak else None,
        },
        "quiet_window_ok": (all(f is not False for f in quiet_flags)
                            if by_e and all(f is not None for f in quiet_flags)
                            else (None if not by_e or any(f is None for f in quiet_flags) else False)),
        "alignment_clock": None, "paced": False, "gate_eligible": False,
        "stream_time_measured": False, "latency": None, "latency_reason": TIMING_LATENCY_REASON,
        "method_notes": [
            "Encoder-only full-window chunk timing on one persistent Q=5 patched-graph session "
            "(direct-path cached ONNX, threads=2, halo=mean, IOBinding on).",
            "At each E the lookahead is set to E-5 so the call computes exactly E rows with "
            "steady KV past_len=128 (T_total=128+E); non-steady chunks are excluded.",
            "3 warm-up chunks are discarded per E (prefix-cache warm); 10 reps are reported "
            "as honest outer chunk-call ms p50/p95 (linear type-7).",
            "The timing phase is encoder-only and never reports stream latency.",
        ],
    }


def build_timing_mel(raw_mel: np.ndarray, *, min_frames: int = TIMING_MEL_MIN_FRAMES) -> np.ndarray:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    a_max = max(int(E) - TIMING_SESSION_Q for E in TIMING_E)
    norm = e2e.normalized_running_mel(raw, TIMING_SESSION_Q, a_max)
    if norm.shape[1] < 1:
        raise ValueError("cannot build timing mel from empty clip")
    reps = int(math.ceil(float(min_frames) / float(norm.shape[1])))
    return np.ascontiguousarray(np.tile(norm, (1, max(1, reps))), dtype=np.float32)


# ---------------------------------------------------------------------------
# RTS Q5/E7 + Q6/E9 timing-fit verdict (separate from small-Q/A selection)
# ---------------------------------------------------------------------------
def evaluate_rts_timing(timing_summary: dict, config_summaries: dict) -> dict:
    """Project RTS Q5/E7, Q6/E9 RTF/lag from MEASURED T(7), T(9); never from a fit."""
    by_e = timing_summary.get("by_E_ms") or {}
    paced_tiny = []
    for name in ROLE_CONFIGS["candidate"] + ROLE_CONFIGS["diagnostic"]:
        s = config_summaries.get(name)
        if s and s.get("paced") and s.get("compute_rtf") is not None and s.get("enc_rtf") is not None:
            paced_tiny.append(float(s["compute_rtf"]) - float(s["enc_rtf"]))
    if paced_tiny:
        overhead_rtf = round(float(np.median(paced_tiny)), 6)
        overhead_source = "MEASURED_MEDIAN_PACED_BASELINE_COMPUTE_MINUS_ENC_RTF"
    else:
        overhead_rtf = float(PLAN_OVERHEAD_RTF_FALLBACK)
        overhead_source = "PLAN_DERIVED_0.0121_FALLBACK_NOT_MEASURED"

    def one(Q: int, E: int, kill_threshold_ms: float) -> dict:
        hop_s = se.FRAME_S * int(Q)
        rec = by_e.get(str(E)) or {}
        t50, t95 = rec.get("p50"), rec.get("p95")
        out = {
            "Q": int(Q), "E": int(E), "audio_s_per_hop": round(hop_s, 4),
            "measured_T_ms_p50": t50, "measured_T_ms_p95": t95,
            "measured_from": f"timing phase row E={E} (steady T_total=128+{E})",
            "plan_kill_threshold_ms": float(kill_threshold_ms),
            "T_ms_p50_le_plan_kill_threshold": (bool(t50 <= kill_threshold_ms) if t50 is not None else None),
            "paced": False, "alignment_clock": "model_clock", "gate_eligible": False,
            "stream_time_measured": False,
            "measurement_kind": "PROJECTED_FROM_MEASURED_TIMING_NOT_AN_RTS_RUN",
            "latency": None,
            "latency_reason": "projected lower bound only; no RTS stream was built or timed in Step 3",
        }
        if t50 is None:
            out.update({
                "encoder_rtf_p50": None, "encoder_rtf_p95": None,
                "projected_compute_rtf_p50": None, "projected_compute_rtf_p95": None,
                "rtf_fit": "UNMEASURED", "rtf_fit_p95": "UNMEASURED",
                "lag_lower_bound_s_p50": None, "lag_fit": "UNMEASURED",
                "verdict": "UNMEASURED",
                "reasons": [f"measured timing row E={E} is missing; extrapolated fit is forbidden"],
            })
            return out
        enc50 = (float(t50) / 1000.0) / hop_s
        enc95 = (float(t95) / 1000.0) / hop_s if t95 is not None else None
        proj50 = enc50 + overhead_rtf
        proj95 = (enc95 + overhead_rtf) if enc95 is not None else None
        lag_lb = hop_s + float(t50) / 1000.0 + overhead_rtf * hop_s
        rtf_fit = proj50 <= HARD_COMPUTE_RTF
        rtf_fit_p95 = (proj95 <= HARD_COMPUTE_RTF) if proj95 is not None else None
        lag_fit = lag_lb <= HARD_WALL_LAG_MAX_S
        verdict = ("FIT" if (rtf_fit and lag_fit) else
                   ("RTF_FIT_LAG_FAIL" if rtf_fit else "FAIL"))
        reasons = [
            f"projected compute RTF p50 {proj50:.4f} vs <= {HARD_COMPUTE_RTF:.2f} "
            f"(enc RTF p50 {enc50:.4f} + measured/fallback overhead {overhead_rtf:.4f})",
            f"lag lower bound p50 {lag_lb:.4f}s = hop {hop_s:.3f}s + T(E) {float(t50)/1000.0:.4f}s "
            f"+ overhead*hop {overhead_rtf*hop_s:.4f}s vs <= {HARD_WALL_LAG_MAX_S:.2f}s "
            f"(model-clock; excludes controller/code overhead)",
            f"T({E}) p50 {float(t50):.2f} ms vs plan pre-kill reference {kill_threshold_ms:.0f} ms",
        ]
        out.update({
            "encoder_rtf_p50": round(enc50, 6), "encoder_rtf_p95": round(enc95, 6) if enc95 is not None else None,
            "projected_compute_rtf_p50": round(proj50, 6),
            "projected_compute_rtf_p95": round(proj95, 6) if proj95 is not None else None,
            "rtf_fit": "FIT" if rtf_fit else "FAIL",
            "rtf_fit_p95": ("FIT" if rtf_fit_p95 else "FAIL") if rtf_fit_p95 is not None else "UNMEASURED",
            "lag_lower_bound_s_p50": round(lag_lb, 6),
            "lag_fit": "FIT" if lag_fit else "FAIL",
            "lag_fit_lower_bound_definition": "Q*0.08 + T(E)_p50/1000 + overhead_rtf*Q*0.08 (model clock)",
            "lag_alignment_clock": "model_clock",
            "verdict": verdict, "reasons": reasons,
        })
        return out

    q5 = one(5, 7, PLAN_KILL_T7_MS)
    q6 = one(6, 9, PLAN_KILL_T9_MS)
    v5, v6 = q5["verdict"], q6["verdict"]
    if v5 == "FIT" and v6 == "FIT":
        overall = "BOTH_Q5_E7_AND_Q6_E9_FIT"
    elif v5 == "FIT":
        overall = "Q5_E7_FIT_Q6_E9_NOT_FIT"
    elif v6 == "FIT":
        overall = "Q6_E9_FIT_Q5_E7_NOT_FIT"
    elif "UNMEASURED" in (v5, v6):
        overall = "UNMEASURED"
    else:
        overall = "NEITHER_FITS"
    return {
        "label": "RTS_TIMING_FIT_VERDICT (reported separately from small-Q/A candidate selection)",
        "decided_from": "MEASURED small-E timing curve rows E=7 and E=9 only; no extrapolated fit",
        "overhead_rtf": overhead_rtf, "overhead_rtf_source": overhead_source,
        "budget": {"hard_compute_rtf": HARD_COMPUTE_RTF, "hard_wall_lag_max_s": HARD_WALL_LAG_MAX_S,
                   "lag_model": "paced_work_conserving_stream_clock_under_model_clock_alignment",
                   "note": "projected lower bound assumes RTS fuses new+refresh frames into ONE "
                           "encoder call and adds only baseline-measured decoder/frontend overhead"},
        "q5_e7": q5, "q6_e9": q6, "overall_verdict": overall,
        "alignment_clock": "model_clock", "paced": False, "gate_eligible": False,
        "stream_time_measured": False, "latency": None,
        "latency_reason": ("projected lower bound only; no RTS stream was built or timed in Step 3"),
        "notes": [
            "Timing-fit verdict only. It does not measure RTS accuracy, which remains untested.",
            "Measured T(E) p50/p95 come from the persistent small-E encoder timing phase; the "
            "OLS line in timing.derived_ols_fit is DERIVED_NOT_MEASUREMENT and is not used here.",
            "Model-clock projected lag is a lower bound under the evaluation contract; real RTS "
            "also pays controller/refresh Python overhead and cannot claim acoustic gate eligibility.",
        ],
    }


# ---------------------------------------------------------------------------
# paced tiny-Q adapter + row builders (unmodified weights, mean halo, aligned norm)
# ---------------------------------------------------------------------------
class TinyRawMelAdapter:
    """Cached raw mel -> aligned RunningNormalizer -> existing stateful encoder -> IncrementalTDT.

    Implements the ``paced.run_paced_utterance`` adapter contract and records
    per-chunk encoder completion timestamps on the timeline. Only one encoder
    session is ever referenced (no second encoder/session is created here).
    """

    def __init__(self, encoder, tdt_decoder, cfg: GeometryConfig, raw_mel: np.ndarray):
        if int(getattr(encoder, "core_q", -1)) != int(cfg.core_q):
            raise ValueError(
                f"encoder core_q {getattr(encoder, 'core_q', None)} != config Q={cfg.core_q}")
        if getattr(encoder, "_wave17_tap_owner", None) is not None:
            raise RuntimeError("encoder already has a Wave-17 completion tap installed")
        self.encoder = encoder
        self.tdt_decoder = tdt_decoder
        self.cfg = cfg
        self.raw_mel = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
        self._orig_run_chunk = encoder._run_chunk
        encoder._wave17_tap_owner = self
        self._tap_installed = False
        self.timeline = None
        self.norm = None
        self.tdt = None
        self.join_recorder = None
        self.chunks: list = []

    def reset(self, timeline) -> None:
        self.timeline = timeline
        enc = self.encoder
        enc.reset()
        enc.lookahead = int(self.cfg.lookahead)
        enc.conv_halo = str(self.cfg.halo)
        enc.set_chunk_halo_policy(None)
        self.norm = se.RunningNormalizer()
        self.norm.set_encoder_geometry(int(self.cfg.core_q), int(self.cfg.lookahead))
        self.tdt = se.IncrementalTDT(self.tdt_decoder, collect_join_stats=True)
        self.join_recorder = JoinStatsRecorder()
        self.join_recorder.install(self.tdt)
        self.chunks = []
        orig = self._orig_run_chunk

        def _tap(T_expected=None):
            ch = orig(T_expected)
            timeline.note_encoder_done(ch)
            return ch

        enc._run_chunk = _tap
        self._tap_installed = True

    def restore(self) -> None:
        enc = self.encoder
        if getattr(enc, "_wave17_tap_owner", None) is self:
            if self._tap_installed:
                enc._run_chunk = self._orig_run_chunk
            enc._wave17_tap_owner = None
            self._tap_installed = False

    def extra_feed_frames(self, total: int) -> list[int]:
        """Exact full-window end-mel boundaries aligned to the running normalizer."""
        total = int(total)
        q, a = int(self.cfg.core_q), int(self.cfg.lookahead)
        first = se.SUBSAMPLE * (q + a)
        stride = se.SUBSAMPLE * q
        if first <= 0:
            return []
        ends = [first] if first <= total else []
        ends.extend(range(first + stride, total + 1, stride))
        return sorted(set(ends))

    def _consume(self, chunks) -> None:
        for ch in chunks:
            t0 = time.perf_counter()
            recs = self.tdt.feed(ch.frames)
            ds = time.perf_counter() - t0
            ch.tokens = recs
            ch.dec_s = float(ds)
            ch.tokens_cumulative = len(self.tdt.pieces)
            ch.raw_mel_max = raw_core_max(self.raw_mel, ch.pos_core, ch.core)
            ch.joiner = dict(self.tdt.last_feed_stats or {})
            ch.join_stats = (dict(self.tdt.last_join_stats)
                             if self.tdt.last_join_stats is not None else None)
            self.chunks.append(ch)
            self.timeline.on_chunk(ch)

    def feed(self, raw_new: np.ndarray) -> None:
        normed = np.asarray(self.norm.update(np.asarray(raw_new, dtype=np.float32)),
                            dtype=np.float32)
        if normed.shape[1]:
            self._consume(self.encoder.feed_mel(normed))

    def finish(self) -> None:
        tail = np.asarray(self.norm.flush(), dtype=np.float32)
        if tail.shape[1]:
            self._consume(self.encoder.feed_mel(tail))
        self._consume(self.encoder.finish())


def compute_offline_teacher(session, tdt_decoder, norm_mel: np.ndarray, ref: str, wn) -> dict:
    """Frozen offline teacher: single-shot full-context encode + batch greedy TDT."""
    norm = np.ascontiguousarray(np.asarray(norm_mel, dtype=np.float32))
    frames = se.single_shot_encode(session, norm)
    text, joins, trace = se.batch_tdt(tdt_decoder, frames, return_trace=True)
    emit_frames = np.asarray([int(r["frame"]) for r in trace], dtype=np.int64)
    emit_tokens = np.asarray([int(r["token"]) for r in trace], dtype=np.int64)
    scores = score_ref_hyp(ref, text, wn)
    return {
        "text": str(text), "hypothesis": str(text), "ref": str(ref),
        "teacher_kind": ("single_shot_offline_encoder_same_aligned_running_mel_"
                         "whole_file_zero_pad_halo0"),
        "n_encoder_frames": int(len(frames)), "n_joins": int(joins), "n_tokens": len(trace),
        "emitting_frames": [int(x) for x in emit_frames],
        "emitting_tokens": [int(x) for x in emit_tokens],
        "token_ids": [int(r["token"]) for r in trace],
        "oasr_wer": scores["oasr_wer"], "oasr_wer_percent": scores["oasr_wer_percent"],
        "raw_hf_wer": scores["raw_hf_wer"], "raw_hf_wer_percent": scores["raw_hf_wer_percent"],
        "legacy_whisper_proxy": scores["legacy_whisper_proxy"],
    }


def _trace_rows(trace: Sequence[dict]) -> list[dict]:
    out = []
    for i, t in enumerate(trace):
        frame = int(t["frame"])
        out.append({
            "index": int(t.get("index", i)), "frame": frame, "token": int(t["token"]),
            "piece": str(t["piece"]), "t_s": float(t.get("t_s", (frame + 1) * se.FRAME_S)),
        })
    return out


def _common_row_fields(item: dict, cfg: GeometryConfig, raw: np.ndarray, text: str,
                       trace: Sequence[dict], join_recorder: JoinStatsRecorder,
                       teacher: dict, wn, chunks: Sequence) -> dict:
    ref = str(item.get("ref") or "")
    audio_s = round(float(raw.shape[1]) * MEL_FRAME_S, 4)
    scores = score_ref_hyp(ref, text, wn)
    emit = emitting_frame_recall(trace, teacher["emitting_frames"], teacher["emitting_tokens"])
    collapse = e2e._collapse_fields(chunks, text)
    n_joins = int(join_recorder.n_joins)
    n_blank = int(join_recorder.n_blank)
    return {
        "key": str(item["key"]), "dataset": "dev_screen", "set": str(item["set"]),
        "idx": int(item["idx"]), "group": str(item["group"]),
        "config": cfg.name, "role": cfg.role,
        "ref": ref, "hypothesis": str(text), "transcript": str(text),
        "committed_text": str(text), "committed_ids": [int(t["token"]) for t in trace],
        "committed_pieces": [str(t["piece"]) for t in trace], "trace": _trace_rows(trace),
        "n_committed_tokens": len(trace),
        "dur_s": audio_s, "audio_s": audio_s,
        "source_dur_s": round(float(item.get("dur_s") or 0.0), 4),
        "raw_mel_frames": int(raw.shape[1]),
        "T_expected": int((raw.shape[1] + se.SUBSAMPLE - 1) // se.SUBSAMPLE),
        "halo": cfg.halo, "normalizer": f"running_aligned_Q{cfg.core_q}_A{cfg.lookahead}",
        "oasr_wer": scores["oasr_wer"], "oasr_wer_percent": scores["oasr_wer_percent"],
        "raw_hf_wer": scores["raw_hf_wer"], "raw_hf_wer_percent": scores["raw_hf_wer_percent"],
        "raw_hf_wer_note": scores["raw_hf_wer_note"],
        "legacy_whisper_proxy": scores["legacy_whisper_proxy"],
        "legacy_whisper_proxy_wer_percent": scores["legacy_whisper_proxy_wer_percent"],
        "offline_teacher": teacher,
        "emitting_frame": emit,
        "emitting_frame_recall": emit["recall"],
        "emitting_frame_token_recall": emit["token_recall"],
        "n_joins": n_joins, "n_blank_joins": n_blank,
        "blank_rate": round(n_blank / n_joins, 6) if n_joins else None,
        "duration_hist": [int(x) for x in join_recorder.duration_hist],
        "duration_hist_normalized": join_recorder.duration_hist_normalized(),
        "empty": bool(collapse["empty"]), "loop_4gram": bool(collapse["loop_4gram"]),
        "collapsed": bool(collapse["collapsed"]),
        "collapse_flagged": bool(collapse["collapse_flagged"]),
        "collapse_alert": collapse["collapse_alert"],
        "collapse_reasons": list(collapse["collapse_reasons"]),
    }


def _chunk_rows_from_objects(chunks: Sequence) -> list[dict]:
    out = []
    for ch in chunks:
        out.append({
            "chunk": int(ch.chunk), "core": int(ch.core), "T_new": int(ch.T_new),
            "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "past_len": int(ch.cache_len_before), "T_total": int(ch.T_total),
            "audio_ready_s": round(float(ch.audio_ready_s), 6),
            "halo_scale": round(float(ch.conv_halo_scale), 4),
            "enc_s": round(float(ch.enc_s), 6), "dec_s": round(float(ch.dec_s), 6),
            "n_tokens": len(ch.tokens),
        })
    return out


def _compact_timeline_chunks(chunks: Sequence[dict]) -> list[dict]:
    out = []
    for c in chunks or []:
        out.append({
            "chunk": int(c.get("chunk", -1)), "core": c.get("core"), "T_new": c.get("T_new"),
            "emitted_before": c.get("emitted_before"), "emitted_after": c.get("emitted_after"),
            "audio_ready_s": (round(float(c["audio_ready_s"]), 6)
                              if c.get("audio_ready_s") is not None else None),
            "enc_done_wall_s": (round(float(c["enc_done_wall_s"]), 6)
                                if c.get("enc_done_wall_s") is not None else None),
            "visible_wall_s": (round(float(c["visible_wall_s"]), 6)
                               if c.get("visible_wall_s") is not None else None),
            "enc_s": round(float(c.get("enc_s") or 0.0), 6),
            "dec_s": round(float(c.get("dec_s") or 0.0), 6),
            "compute_ms": round(float(c.get("compute_ms") or 0.0), 4),
            "n_tokens": int(c.get("n_tokens") or 0),
        })
    return out


def evaluate_unpaced_item(encoder, tdt_decoder, session, raw_mel: np.ndarray, item: dict,
                          cfg: GeometryConfig, wn, *, latency_reason: str) -> dict:
    """Unpaced raw-mel replay: compute/WER/emission diagnostics only; latency is null.

    Unpaced compute is NOT stream time; no paced lag or e2e stream claim is made.
    """
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    encoder.reset()
    encoder.lookahead = int(cfg.lookahead)
    encoder.conv_halo = str(cfg.halo)
    encoder.set_chunk_halo_policy(None)
    t0 = time.perf_counter()
    norm_mel = e2e.normalized_running_mel(raw, int(cfg.core_q), int(cfg.lookahead))
    tdt = se.IncrementalTDT(tdt_decoder, collect_join_stats=True)
    recorder = JoinStatsRecorder()
    recorder.install(tdt)
    chunks = []
    enc_s = dec_s = 0.0
    for ch in list(encoder.feed_mel(norm_mel)) + list(encoder.finish()):
        d0 = time.perf_counter()
        recs = tdt.feed(ch.frames)
        ds = time.perf_counter() - d0
        ch.tokens = recs
        ch.dec_s = float(ds)
        ch.tokens_cumulative = len(tdt.pieces)
        ch.raw_mel_max = raw_core_max(raw, ch.pos_core, ch.core)
        ch.joiner = dict(tdt.last_feed_stats or {})
        ch.join_stats = (dict(tdt.last_join_stats)
                         if tdt.last_join_stats is not None else None)
        chunks.append(ch)
        enc_s += float(ch.enc_s)
        dec_s += float(ds)
    compute_s = time.perf_counter() - t0
    text = tdt.text
    teacher = compute_offline_teacher(session, tdt_decoder, norm_mel, str(item["ref"]), wn)
    row = _common_row_fields(item, cfg, raw, text, tdt.trace, recorder, teacher, wn, chunks)
    audio_s = float(row["audio_s"])
    chunk_rows = _chunk_rows_from_objects(chunks)
    chunk_ms = [round(1000.0 * (c["enc_s"] + c["dec_s"]), 3) for c in chunk_rows]
    cstats = numeric_stats(chunk_ms, digits=3)
    row.update({
        "row_id": f"dev_screen:{item['key']}:{cfg.name}",
        "paced": False, "alignment_clock": None, "gate_eligible": False,
        "stream_time_measured": False, "latency": None,
        "latency_reason": str(latency_reason),
        "compute_s": round(compute_s, 6), "enc_s": round(enc_s, 6),
        "dec_s": round(dec_s, 6),
        "enc_rtf": round(enc_s / audio_s, 6) if audio_s > 0 else None,
        "dec_rtf": round(dec_s / audio_s, 6) if audio_s > 0 else None,
        "compute_rtf": round(compute_s / audio_s, 6) if audio_s > 0 else None,
        "e2e_paced_rtf": None, "e2e_rtf": None,
        "unpaced_wall_s": round(compute_s, 6),
        "compute_time_kind": "UNPACED_COMPUTE_NOT_STREAM_TIME",
        "n_chunks": len(chunks),
        "n_full_lookahead_chunks": sum(
            1 for ch in chunks if int(ch.core) == int(cfg.core_q) and int(ch.T_new) == int(cfg.E)),
        "chunks": chunk_rows, "chunk_ms_list": chunk_ms,
        "chunk_ms_stats": {"mean": cstats["mean"], "p50": cstats["p50"],
                           "p95": cstats["p95"], "max": cstats["max"], "n": cstats["n"]},
    })
    return row


def chunk_work_seconds(chunks: Sequence[dict]) -> tuple[float, float]:
    """Sum encoder/decoder work from a paced timeline's chunk records."""
    enc = sum(float(c.get("enc_s") or 0.0) for c in chunks)
    dec = sum(float(c.get("dec_s") or 0.0) for c in chunks)
    return enc, dec


def evaluate_paced_item(encoder, tdt_decoder, session, raw_mel: np.ndarray, item: dict,
                        cfg: GeometryConfig, wn, *, clock=None,
                        measurement_label: str = "MEASURED", adapter_factory=None) -> dict:
    """Paced 1x work-conserving stream-clock run + frozen offline teacher + metrics."""
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    adapter = (adapter_factory or TinyRawMelAdapter)(encoder, tdt_decoder, cfg, raw)
    rid = f"dev_screen:{item['key']}:{cfg.name}"
    try:
        trow = paced.run_paced_utterance(
            adapter, raw, key=str(item["key"]), dataset="dev_screen", config=cfg.name,
            rate=RATE, feed_ms=FEED_MS, clock=clock or paced.MonotonicClock(),
            measurement_label=measurement_label, source_dur_s=float(item.get("dur_s") or 0.0),
            row_id=rid)
        tdt = adapter.tdt
        recorder = adapter.join_recorder
        chunks = list(adapter.chunks)
    finally:
        adapter.restore()
    text = tdt.text
    if text != trow["committed_text"]:
        raise RuntimeError(f"{rid}: adapter text {text!r} != timeline text {trow['committed_text']!r}")
    norm_mel = e2e.normalized_running_mel(raw, int(cfg.core_q), int(cfg.lookahead))
    teacher = compute_offline_teacher(session, tdt_decoder, norm_mel, str(item["ref"]), wn)
    row = _common_row_fields(item, cfg, raw, text, tdt.trace, recorder, teacher, wn, chunks)
    lags = [round(float(t["lag_s"]), 6) for t in trow["committed_tokens"]]
    tstats = dict(trow["committed_token_lag_s_stats"])
    latency = {
        "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
        "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "lag_definition": WORK_CONSERVING_LAG_DEF,
        "wall_lag_p50_s": tstats["p50"], "wall_lag_p95_s": tstats["p95"],
        "model_clock_lag_s": tstats,
        "ttft_s": trow["TTFT_wall_s"], "eos_finalize_s": trow["eos_finalize_s"],
        "late_feed_count": int(trow["late_feed_count"]),
        "max_feed_lateness_s": round(float(trow["max_feed_lateness_s"]), 6),
        "fell_behind_audio": bool(trow["fell_behind_audio"]),
        "n_tokens": len(lags), "token_lags_s": lags,
        "n_feed_events": len(trow["feeds"]),
    }
    chunks_compact = _compact_timeline_chunks(trow["chunks"])
    chunk_ms = [float(c["compute_ms"]) for c in chunks_compact]
    cstats = numeric_stats(chunk_ms, digits=3)
    # paced_token_latency stores per-chunk encoder/decoder work; it does not
    # expose top-level enc_s/dec_s keys.
    enc_s, dec_s = chunk_work_seconds(trow["chunks"])
    row.update({
        "row_id": rid,
        "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
        "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "stream_time_measured": True, "latency": latency, "latency_reason": None,
        "compute_s": round(float(trow["compute_s"]), 6),
        "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
        "enc_rtf": round(float(trow["enc_rtf"]), 6),
        "dec_rtf": round(float(trow["dec_rtf"]), 6),
        "compute_rtf": round(float(trow["compute_rtf"]), 6),
        "e2e_paced_rtf": round(float(trow["e2e_rtf"]), 6),
        "e2e_rtf": round(float(trow["e2e_rtf"]), 6),
        "wall_s": round(float(trow["wall_s"]), 6),
        "compute_time_kind": "WORK_CONSERVING_1X_STREAM_CLOCK_COMPUTE_WORK",
        "n_chunks": len(chunks_compact),
        "n_full_lookahead_chunks": sum(
            1 for ch in chunks if int(ch.core) == int(cfg.core_q) and int(ch.T_new) == int(cfg.E)),
        "chunks": chunks_compact, "chunk_ms_list": chunk_ms,
        "chunk_ms_stats": {"mean": cstats["mean"], "p50": cstats["p50"],
                           "p95": cstats["p95"], "max": cstats["max"], "n": cstats["n"]},
    })
    return row


# ---------------------------------------------------------------------------
# per-config summaries, candidate selection, RTS verdict assembly
# ---------------------------------------------------------------------------
def _latency_reason_for(cfg: GeometryConfig, paced: bool) -> Optional[str]:
    if paced:
        return None
    if cfg.role == "control":
        return CONTROL_UNPACED_REASON
    return DIAGNOSTIC_UNPACED_REASON


def _compact_row_for_json(r: dict) -> dict:
    out = {k: copy.deepcopy(v) for k, v in r.items() if k not in (
        "trace", "chunks", "offline_teacher", "latency", "legacy_whisper_proxy",
        "oasr_wer", "raw_hf_wer")}
    out["oasr_wer"] = copy.deepcopy(r.get("oasr_wer"))
    out["raw_hf_wer"] = copy.deepcopy(r.get("raw_hf_wer"))
    leg = copy.deepcopy(r.get("legacy_whisper_proxy") or {})
    out["legacy_whisper_proxy"] = {
        k: leg.get(k) for k in ("scorer", "normalizer", "wer", "wer_percent", "note")
    }
    t = r.get("offline_teacher") or {}
    out["offline_teacher"] = {
        "text": t.get("text"), "oasr_wer_percent": t.get("oasr_wer_percent"),
        "raw_hf_wer_percent": t.get("raw_hf_wer_percent"),
        "legacy_whisper_proxy_wer_percent": (t.get("legacy_whisper_proxy") or {}).get("wer_percent"),
        "n_tokens": t.get("n_tokens"), "n_joins": t.get("n_joins"),
        "n_encoder_frames": t.get("n_encoder_frames"),
    }
    lat = r.get("latency")
    if isinstance(lat, dict):
        out["latency"] = {k: v for k, v in lat.items() if k != "token_lags_s"}
    else:
        out["latency"] = None
    return out


def _group_summary(sub_rows: Sequence[dict]) -> dict:
    if not sub_rows:
        return {"n": 0, "oasr_wer_percent": None, "raw_hf_wer_percent": None,
                "legacy_whisper_proxy_wer_percent": None}
    refs = [str(r.get("ref") or "") for r in sub_rows]
    hyps = [str(r.get("hypothesis") if r.get("hypothesis") is not None
                else r.get("committed_text") or "") for r in sub_rows]
    try:
        oasr = eval_contract.pooled_oasr_wer_from_rows([r["oasr_wer"] for r in sub_rows])
        oasr_pct = oasr["pooled_wer_percent"]
    except Exception:  # noqa: BLE001
        oasr_pct = None
    try:
        raw_hf_pct = eval_contract.hf_wer(refs, hyps)["pooled_wer_percent"]
    except Exception:  # noqa: BLE001
        raw_hf_pct = None
    legacy = pooled_legacy_proxy(sub_rows)
    return {"n": len(sub_rows), "oasr_wer_percent": oasr_pct,
            "raw_hf_wer_percent": raw_hf_pct,
            "legacy_whisper_proxy_wer_percent": legacy.get("wer_percent")}


def summarize_baseline_config(cfg: GeometryConfig, rows: Sequence[dict], *, paced: bool,
                              encoder_cache_dir: str, expected_keys: Optional[Sequence[str]] = None) -> dict:
    rows_sorted = sorted(list(rows), key=lambda r: str(r.get("key")))
    n = len(rows_sorted)
    keys = [str(r.get("key")) for r in rows_sorted]
    if expected_keys is None:
        complete = (n == 30 and len(set(keys)) == n)
    else:
        complete = (n == len(expected_keys) and set(keys) == set(expected_keys))
    audio_s = float(sum(float(r.get("audio_s", r.get("dur_s", 0.0)) or 0.0) for r in rows_sorted))
    refs = [str(r.get("ref") or "") for r in rows_sorted]
    hyps = [str(r.get("hypothesis") if r.get("hypothesis") is not None
                else r.get("committed_text") or "") for r in rows_sorted]
    oasr = raw_hf = None
    if rows_sorted:
        try:
            oasr = eval_contract.oasr_wer(refs, hyps)
        except Exception:  # noqa: BLE001
            oasr = None
        try:
            raw_hf = eval_contract.hf_wer(refs, hyps)
        except Exception:  # noqa: BLE001
            raw_hf = None
    legacy = pooled_legacy_proxy(rows_sorted)
    emit = pool_emitting(rows_sorted)
    n_joins = sum(int(r.get("n_joins") or 0) for r in rows_sorted)
    n_blank = sum(int(r.get("n_blank_joins") or 0) for r in rows_sorted)
    blank_rate = round(n_blank / n_joins, 6) if n_joins else None
    duration_hist = [sum(int((r.get("duration_hist") or [0] * se.N_DUR)[i]) for r in rows_sorted)
                     for i in range(se.N_DUR)]
    duration_hist_norm = ([round(c / n_joins, 6) for c in duration_hist] if n_joins else None)
    empty_count = sum(1 for r in rows_sorted if r.get("empty"))
    loop_count = sum(1 for r in rows_sorted if r.get("loop_4gram"))
    collapse_count = sum(1 for r in rows_sorted if r.get("collapsed"))
    detector_count = sum(1 for r in rows_sorted if r.get("collapse_flagged"))
    enc_s = sum(float(r.get("enc_s") or 0.0) for r in rows_sorted)
    dec_s = sum(float(r.get("dec_s") or 0.0) for r in rows_sorted)
    compute_s = sum(float(r.get("compute_s") or 0.0) for r in rows_sorted)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows_sorted) if paced else None
    enc_rtf = round(enc_s / audio_s, 6) if audio_s > 0 else None
    dec_rtf = round(dec_s / audio_s, 6) if audio_s > 0 else None
    compute_rtf = round(compute_s / audio_s, 6) if audio_s > 0 else None
    e2e_paced_rtf = (round(wall_s / audio_s, 6)
                     if paced and wall_s is not None and audio_s > 0 else None)
    chunk_ms = [float(x) for r in rows_sorted for x in (r.get("chunk_ms_list") or [])]
    cstats = numeric_stats(chunk_ms, digits=3)
    paced_measured = bool(paced and rows_sorted)
    if paced_measured:
        lags = [float(x) for r in rows_sorted
                for x in ((r.get("latency") or {}).get("token_lags_s") or [])]
        tstats = numeric_stats(lags, digits=6)
        ttfts = [float((r.get("latency") or {})["ttft_s"]) for r in rows_sorted
                 if (r.get("latency") or {}).get("ttft_s") is not None]
        ttft_stats = numeric_stats(ttfts, digits=6)
        latency = {
            "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
            "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
            "lag_definition": WORK_CONSERVING_LAG_DEF,
            "wall_lag_p50_s": tstats["p50"], "wall_lag_p95_s": tstats["p95"],
            "model_clock_lag_s": tstats, "ttft_s": ttft_stats,
            "late_feed_count": sum(int((r.get("latency") or {}).get("late_feed_count") or 0)
                                   for r in rows_sorted),
            "max_feed_lateness_s": max(
                [float((r.get("latency") or {}).get("max_feed_lateness_s") or 0.0)
                 for r in rows_sorted] or [0.0]),
            "n_paced_clips": sum(1 for r in rows_sorted if r.get("paced")), "n_clips": n,
        }
        alignment_clock, gate_eligible, stream_time_measured = "model_clock", False, True
        latency_reason = None
    elif paced and not rows_sorted:
        latency = None
        alignment_clock, gate_eligible, stream_time_measured = None, False, False
        latency_reason = "NOT_MEASURED: paced config has no rows yet (dry-run or no data); latency null"
    else:
        latency = None
        alignment_clock, gate_eligible, stream_time_measured = None, False, False
        latency_reason = _latency_reason_for(cfg, False)
    wall_lag_p50 = latency["wall_lag_p50_s"] if latency else None
    wall_lag_p95 = latency["wall_lag_p95_s"] if latency else None
    checks = {
        "complete_30": bool(complete),
        "compute_rtf_le_0.20": bool(compute_rtf is not None and compute_rtf <= HARD_COMPUTE_RTF),
        "wall_lag_p50_le_0.56": bool(wall_lag_p50 is not None and wall_lag_p50 <= HARD_WALL_LAG_MAX_S),
        "wall_lag_p95_le_0.56": bool(wall_lag_p95 is not None and wall_lag_p95 <= HARD_WALL_LAG_MAX_S),
        "no_empty": bool(empty_count == 0),
        "no_loop_4gram": bool(loop_count == 0),
        "paced": bool(paced),
        "blank_rate_in_0_1": bool(blank_rate is not None and 0.0 <= blank_rate <= 1.0),
    }
    reasons: list[str] = []
    if not complete:
        reasons.append(f"incomplete dev_screen rows ({n}/{len(expected_keys) if expected_keys else 30})")
    if not paced:
        reasons.append("unpaced: latency null (no work-conserving stream clock measured)")
    elif wall_lag_p50 is None or wall_lag_p50 > HARD_WALL_LAG_MAX_S:
        reasons.append(f"paced model-clock wall_lag_p50 {wall_lag_p50} > {HARD_WALL_LAG_MAX_S}s")
    if compute_rtf is None or compute_rtf > HARD_COMPUTE_RTF:
        reasons.append(f"compute_rtf {compute_rtf} > {HARD_COMPUTE_RTF}")
    if empty_count:
        reasons.append(f"empty_count={empty_count}")
    if loop_count:
        reasons.append(f"loop_4gram_count={loop_count}")
    if blank_rate is None:
        reasons.append("blank_rate missing (zero joins)")
    feasible = len(reasons) == 0
    by_group = {}
    for group in ("clean", "other"):
        sub = [r for r in rows_sorted if r.get("group") == group]
        by_group[group] = _group_summary(sub)
    oasr_pct = oasr["pooled_wer_percent"] if oasr else None
    raw_hf_pct = raw_hf["pooled_wer_percent"] if raw_hf else None
    return to_jsonable({
        "name": cfg.name, "config": cfg.name, "role": cfg.role, "geometry": cfg.geometry,
        "core_q": int(cfg.core_q), "lookahead": int(cfg.lookahead), "E": int(cfg.E),
        "halo": cfg.halo, "description": cfg.description,
        "status": "MEASURED" if rows_sorted else "NOT_RUN",
        "measurement_label": "MEASURED" if rows_sorted else "NOT_MEASURED",
        "n_clips": n, "complete_30": bool(complete), "audio_s": round(audio_s, 4),
        "primary_scorer": PRIMARY_SCORER, "scorer": PRIMARY_SCORER,
        "scorer_implementation": PRIMARY_SCORER_IMPLEMENTATION,
        "normalizer_revision": PRIMARY_NORMALIZER_REVISION,
        "oasr_wer": oasr, "oasr_wer_fraction": (oasr["pooled_wer"] if oasr else None),
        "oasr_wer_percent": oasr_pct,
        "dev_screen_wer_percent": oasr_pct,
        "raw_hf_wer": raw_hf, "raw_hf_wer_fraction": (raw_hf["pooled_wer"] if raw_hf else None),
        "raw_hf_wer_percent": raw_hf_pct,
        "raw_hf_wer_note": ("raw HF evaluate/jiwer wer_default on raw texts; secondary diagnostic "
                            "only, NOT primary OASR"),
        "legacy_whisper_proxy": legacy,
        "legacy_whisper_proxy_wer_percent": legacy.get("wer_percent"),
        "by_group": by_group,
        "blank_rate": blank_rate, "n_joins": int(n_joins), "n_blank_joins": int(n_blank),
        "duration_hist": duration_hist, "duration_hist_normalized": duration_hist_norm,
        "empty_count": int(empty_count), "empty_rate": (round(empty_count / n, 6) if n else None),
        "loop_4gram_count": int(loop_count),
        "loop_4gram_rate": (round(loop_count / n, 6) if n else None),
        "collapse_count": int(collapse_count),
        "detector_collapse_count": int(detector_count),
        "emitting_frame_recall": emit.get("emitting_frame_recall"),
        "emitting_frame_token_recall": emit.get("emitting_frame_token_recall"),
        "emitting_frame": emit,
        "enc_s": round(enc_s, 5), "dec_s": round(dec_s, 5), "compute_s": round(compute_s, 5),
        "wall_s": round(wall_s, 5) if wall_s is not None else None,
        "enc_rtf": enc_rtf, "dec_rtf": dec_rtf, "compute_rtf": compute_rtf,
        "e2e_paced_rtf": e2e_paced_rtf,
        "wall_lag_p50_s": wall_lag_p50, "wall_lag_p95_s": wall_lag_p95,
        "paced": bool(paced), "paced_measured": bool(paced_measured),
        "alignment_clock": alignment_clock,
        "gate_eligible": bool(gate_eligible),
        "gate_eligible_reason": (MODEL_CLOCK_GATE_REASON if paced_measured
                                 else ("unpaced (no stream clock): gate_eligible=false; also no acoustic forced alignment"
                                       if not paced else "no measured rows yet (dry-run/empty)")),
        "stream_time_measured": bool(stream_time_measured),
        "latency": latency, "latency_reason": latency_reason,
        "chunk_ms_stats": {"mean": cstats["mean"], "p50": cstats["p50"],
                           "p95": cstats["p95"], "max": cstats["max"], "n": cstats["n"]},
        "n_full_lookahead_chunks": sum(int(r.get("n_full_lookahead_chunks") or 0)
                                       for r in rows_sorted),
        "checks": checks,
        "feasible_step3_engineering": bool(feasible),
        "feasible_for_selection": bool(feasible and cfg.role == "candidate"),
        "feasibility_reasons": reasons,
        "encoder_cache_dir": str(encoder_cache_dir),
        "rows": [_compact_row_for_json(r) for r in rows_sorted],
    })


def select_small_qa_candidate(config_summaries: dict) -> dict:
    """Select among wall-lag-feasible candidates on dev_screen using primary OASR WER."""
    candidates = list(ROLE_CONFIGS["candidate"])
    diagnostics = list(ROLE_CONFIGS["diagnostic"])
    control = list(ROLE_CONFIGS["control"])
    ranking = []
    for name in candidates:
        s = config_summaries.get(name) or {}
        cfg = CONFIGS[name]
        oasr = s.get("oasr_wer_percent")
        compute_rtf = s.get("compute_rtf")
        lag50 = s.get("wall_lag_p50_s")
        reasons: list[str] = []
        if not s.get("complete_30"):
            reasons.append(f"incomplete dev_screen rows ({s.get('n_clips')}/30)")
        if not s.get("paced"):
            reasons.append("unpaced: latency null (no work-conserving stream clock measured)")
        elif lag50 is None or float(lag50) > HARD_WALL_LAG_MAX_S:
            reasons.append(f"paced model-clock wall_lag_p50 {lag50} > {HARD_WALL_LAG_MAX_S}s")
        if compute_rtf is None or float(compute_rtf) > HARD_COMPUTE_RTF:
            reasons.append(f"compute_rtf {compute_rtf} > {HARD_COMPUTE_RTF}")
        if int(s.get("empty_count") or 0):
            reasons.append(f"empty_count={int(s.get('empty_count'))}")
        if int(s.get("loop_4gram_count") or 0):
            reasons.append(f"loop_4gram_count={int(s.get('loop_4gram_count'))}")
        if s.get("blank_rate") is None:
            reasons.append("blank_rate missing")
        if oasr is None:
            reasons.append("primary OASR WER missing")
        feasible = len(reasons) == 0
        ranking.append({
            "name": name, "available": bool(s.get("status") == "MEASURED"),
            "complete_30": bool(s.get("complete_30")), "feasible": feasible,
            "oasr_wer_percent": oasr,
            "dev_screen_wer_percent": s.get("dev_screen_wer_percent"),
            "raw_hf_wer_percent": s.get("raw_hf_wer_percent"),
            "legacy_whisper_proxy_wer_percent": s.get("legacy_whisper_proxy_wer_percent"),
            "blank_rate": s.get("blank_rate"),
            "compute_rtf": compute_rtf,
            "wall_lag_p50_s": lag50,
            "wall_lag_p95_s": s.get("wall_lag_p95_s"),
            "paced": bool(s.get("paced")), "alignment_clock": s.get("alignment_clock"),
            "gate_eligible": bool(s.get("gate_eligible")),
            "stream_time_measured": bool(s.get("stream_time_measured")),
            "empty_count": s.get("empty_count"), "loop_4gram_count": s.get("loop_4gram_count"),
            "feasibility_reasons": reasons,
            "selection_basis": "oasr_wer_percent (primary pooled OASR, micro)",
            "E": int(cfg.E),
        })
    available = [r for r in ranking if r["available"] and r["oasr_wer_percent"] is not None]
    feasible_rows = [r for r in available if r["feasible"]]
    safe_rows = [r for r in available
                 if r["complete_30"] and int(r.get("empty_count") or 0) == 0
                 and int(r.get("loop_4gram_count") or 0) == 0]
    pool = feasible_rows or safe_rows or available
    if not pool:
        selected = None
        feasible_found = False
        verdict = "INCOMPLETE"
    else:
        best = min(pool, key=lambda r: (
            float(r["oasr_wer_percent"]),
            float(r["compute_rtf"]) if r["compute_rtf"] is not None else float("inf"),
            int(CONFIGS[r["name"]].E), r["name"]))
        selected = best["name"]
        feasible_found = bool(best["feasible"])
        if feasible_found:
            verdict = f"SELECTED_FEASIBLE:{selected}"
        elif safe_rows:
            verdict = f"SELECTED_BEST_FALLBACK_NO_FEASIBLE_CANDIDATE:{selected}"
        else:
            verdict = f"SELECTED_FALLBACK_INCOMPLETE:{selected}"
    return {
        "label": "SMALL_QA_CANDIDATE_SELECTION (separate from RTS timing-fit verdict)",
        "selection_split": "dev_screen ONLY (30 clips: 20 test-clean + 10 test-other); locked_eval never run or tuned",
        "primary_scorer": PRIMARY_SCORER, "scorer": "hf_open_asr_leaderboard",
        "secondary_diagnostic_scorer": "raw_hf_wer (jiwer wer_default; not used for selection)",
        "legacy_scorer": "whisper_proxy (separate; not used for selection)",
        "selection_rule": (
            "Among complete (30/30), reliable (0 empty, 0 loop_4gram), paced candidates meeting "
            "compute_rtf<=0.20 and paced model-clock wall_lag_p50<=0.56s, choose the lowest pooled "
            "primary OASR WER percent. If none is feasible, choose the lowest-OASR complete safe "
            "candidate as an explicitly flagged fallback (feasible_candidate_found=false)."),
        "candidates": candidates, "diagnostics": diagnostics, "control": control,
        "ranking": ranking, "selected": selected,
        "feasible_candidate_found": bool(feasible_found), "verdict": verdict,
        "notes": [
            "Primary selection metric is official OASR WER (EnglishTextNormalizer + kaldialign "
            "merge_compounds=True), pooled micro on dev_screen.",
            "Raw HF WER (case/punctuation preserved) is an optional secondary diagnostic; legacy "
            "Whisper-proxy is reported separately; none are mixed in selection.",
            "Diagnostic geometries and the U24 control are never selection candidates.",
            "Plan <=4% target remains a legacy Whisper-proxy reference only; no OASR threshold is "
            "independently frozen here, and selection is relative on dev_screen.",
        ],
    }


def build_raw_best_geometry(selected_name: Optional[str], config_summaries: dict) -> Optional[dict]:
    if not selected_name or selected_name not in config_summaries:
        return None
    s = config_summaries[selected_name]
    if s.get("oasr_wer_percent") is None or s.get("blank_rate") is None:
        return None
    cfg = CONFIGS[selected_name]
    return to_jsonable({
        "name": cfg.name, "config": cfg.name, "geometry": cfg.geometry,
        "core_q": int(cfg.core_q), "lookahead": int(cfg.lookahead), "E": int(cfg.E),
        "role": cfg.role,
        "primary_scorer": PRIMARY_SCORER,
        "raw_dev_screen_oasr_wer_percent": s["oasr_wer_percent"],
        "dev_screen_oasr_wer_percent": s["oasr_wer_percent"],
        "oasr_wer_percent": s["oasr_wer_percent"],
        "oasr_wer_fraction": s.get("oasr_wer_fraction"),
        "dev_screen_wer_percent": s["oasr_wer_percent"],
        "raw_hf_wer_percent": s.get("raw_hf_wer_percent"),
        "raw_hf_wer_fraction": s.get("raw_hf_wer_fraction"),
        "raw_hf_wer_note": ("secondary diagnostic only (raw HF evaluate/jiwer wer_default); "
                            "NOT primary OASR"),
        "dev_screen_legacy_whisper_proxy_wer_percent": s.get("legacy_whisper_proxy_wer_percent"),
        "legacy_whisper_proxy_wer_percent": s.get("legacy_whisper_proxy_wer_percent"),
        "blank_rate": s["blank_rate"], "dev_screen_blank_rate": s["blank_rate"],
        "raw_blank_rate": s["blank_rate"],
        "n_joins": s.get("n_joins"), "n_blank_joins": s.get("n_blank_joins"),
        "compute_rtf": s.get("compute_rtf"), "enc_rtf": s.get("enc_rtf"),
        "e2e_paced_rtf": s.get("e2e_paced_rtf"),
        "wall_lag_p50_s": s.get("wall_lag_p50_s"), "wall_lag_p95_s": s.get("wall_lag_p95_s"),
        "paced": bool(s.get("paced")), "alignment_clock": s.get("alignment_clock"),
        "gate_eligible": bool(s.get("gate_eligible")),
        "stream_time_measured": bool(s.get("stream_time_measured")),
        "empty_count": s.get("empty_count"), "loop_4gram_count": s.get("loop_4gram_count"),
        "emitting_frame_recall": s.get("emitting_frame_recall"),
        "feasible_candidate_found": bool(s.get("feasible_for_selection")),
        "selection_feasible": bool(s.get("feasible_for_selection")),
        "encoder_cache_dir": s.get("encoder_cache_dir"),
        "selection_rule": "selected on dev_screen ONLY by lowest primary OASR WER among Step-3 feasible candidates",
        "note": ("Geometry-bound pooled dev_screen values for Step 4; primary is OASR. "
                 "Legacy Whisper-proxy is separate and never mixed."),
    })


# ---------------------------------------------------------------------------
# result assembly (pure)
# ---------------------------------------------------------------------------
def _pacing_policy_text(pace_diagnostics: bool) -> str:
    return ("candidates paced on 1x work-conserving stream clock; diagnostics "
            + ("paced" if pace_diagnostics else "unpaced (latency=null + reason)")
            + "; U24 control unpaced (latency=null + reason)")


def assemble_result(*, split_manifest: dict, timing_rows: Sequence[dict],
                    baseline_rows: Sequence[dict], phase_evidence: Sequence[dict],
                    runtime: Optional[dict], pacing_by_config: dict,
                    encoder_cache_dir_by_config: dict, expected_dev_keys: Sequence[str],
                    error: Optional[str] = None, dry_run: bool = False,
                    written_paths: Optional[dict] = None,
                    model_evidence: Optional[dict] = None,
                    session_guard_stats: Optional[dict] = None) -> dict:
    timing_summary = summarize_timing_rows(timing_rows)
    summaries = {}
    for name in CONFIG_ORDER:
        cfg = CONFIGS[name]
        paced = bool(pacing_by_config.get(name, False))
        rows = [r for r in baseline_rows if r.get("config") == name]
        summaries[name] = summarize_baseline_config(
            cfg, rows, paced=paced,
            encoder_cache_dir=str(encoder_cache_dir_by_config.get(name, "")),
            expected_keys=expected_dev_keys if cfg.role != "control" or expected_dev_keys else None)
    selection = select_small_qa_candidate(summaries)
    raw_best = build_raw_best_geometry(selection.get("selected"), summaries)
    rts_verdict = evaluate_rts_timing(timing_summary, summaries)

    any_measured = bool(timing_rows or baseline_rows)
    all_baseline_complete = all(bool(summaries[name]["complete_30"]) for name in CONFIG_ORDER)
    complete = bool((not dry_run) and error is None and timing_summary["complete"]
                    and all_baseline_complete)
    if dry_run:
        measurement_label = "NOT_MEASURED"
    elif complete:
        measurement_label = "MEASURED"
    elif any_measured:
        measurement_label = "PARTIAL"
    else:
        measurement_label = "NOT_MEASURED"

    guarded = dict(session_guard_stats or {})
    max_active = int(guarded.get("max_concurrent_encoder_sessions", 0) or 0)
    phases = [to_jsonable(p) for p in phase_evidence]
    ran_phases = [p for p in phases if not p.get("skipped")]
    ort_asserted = bool(ran_phases) and all(
        p.get("ort_version_asserted") is True for p in ran_phases)
    threads_asserted = bool(ran_phases) and all(
        p.get("threads_asserted") is True for p in ran_phases)
    lock_asserted = bool(ran_phases) and all(
        p.get("heavy_lock_held") is True for p in ran_phases)
    runtime_out = {
        "ort_version": (runtime or {}).get("ort_version"),
        "required_ort_version": REQUIRED_ORT_VERSION,
        "ort_version_asserted": ort_asserted,
        "threads": REQUIRED_THREADS, "threads_asserted": threads_asserted,
        "ep": ("NOT_RUN_NO_ORT" if dry_run else "CPUExecutionProvider"),
        "cpu": (runtime or {}).get("cpu") or _cpu_name(),
        "min_free_bytes_required": MIN_FREE_BYTES,
        "heavy_lock_path": str(HEAVY_LOCK), "heavy_lock_asserted_for_all_ort_phases": lock_asserted,
        "one_encoder_session_asserted": bool(max_active <= 1),
        "max_concurrent_encoder_sessions": max_active,
        "encoder_sessions_acquired": int(guarded.get("total_encoder_sessions_acquired", 0) or 0),
        "session_guard": guarded,
        "phases": phases,
        "model": model_evidence or {
            "encoder_weights": "unmodified frozen encoder.int8.onnx",
            "weights_modified": False,
            "graph_transform_only": "cached patched graph (linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask+conv_halo); no weight edits",
            "evidence": None,
        },
    }
    dev_pairs = normalize_pairs(split_manifest.get("splits", {}).get("dev_screen", []))
    expected_dev_keys = list(expected_dev_keys) if expected_dev_keys else [f"{s}:{i}" for s, i in dev_pairs]
    audio_s = None
    for name in CONFIG_ORDER:
        rows = [r for r in baseline_rows if r.get("config") == name]
        if rows:
            audio_s = round(sum(float(r.get("audio_s") or 0.0) for r in rows), 4)
            break
    result = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "timestamp_iso": utc_now_iso(),
        "measurement_label": measurement_label,
        "complete": complete,
        "gate_verdict": "DIAGNOSTIC",
        "primary_scorer": PRIMARY_SCORER,
        "scorer": PRIMARY_SCORER,
        "scorer_implementation": PRIMARY_SCORER_IMPLEMENTATION,
        "normalizer_revision": PRIMARY_NORMALIZER_REVISION,
        "secondary_diagnostic_scorer": "raw_hf_wer (jiwer.process_words / wer_default; NOT primary)",
        "legacy_scorer": "whisper_proxy (EnglishTextNormalizer; NOT OASR and NOT raw HF)",
        "metric_units": {
            "*_wer_percent": "percent = 100 * pooled micro (S+D+I)/N (except legacy Whisper-proxy which is its own labeled metric)",
            "blank_rate": "fraction in [0,1] = n_blank_joins / n_joins (TDT argmax over 1025-way vocab)",
            "duration_hist": "counts of TDT argmax duration bins 0..4 over all joins",
            "emitting_frame_recall": "pooled matched hyp emitting frames / teacher emitting frames (frozen offline teacher; same definition as Step 4)",
            "wall_lag_p50_s / wall_lag_p95_s": "paced 1x work-conserving stream-clock token lag under alignment_clock=model_clock; null when unpaced",
            "compute_rtf": "compute work (normalizer+encoder+decoder+Python; excludes sleeps) / audio_s",
            "e2e_paced_rtf": "paced wall time incl. sleeps / audio_s; only for paced rows, null otherwise",
            "timing_p50_ms / timing_p95_ms": "measured outer chunk-call ms at steady past_len=128; linear type-7 percentile over 10 reps",
        },
        "thresholds": {
            "legacy_plan_whisper_proxy_target_percent": LEGACY_WHISPER_PROXY_TARGET_PERCENT,
            "legacy_plan_target_applies_to": "legacy Whisper-proxy ONLY; NOT applied to OASR or raw HF",
            "oasr_target_percent": None,
            "oasr_target_status": "No independent OASR threshold frozen for Step 3; dev_screen selection is relative",
            "raw_hf_target_percent": None,
            "hard_compute_rtf": HARD_COMPUTE_RTF,
            "hard_wall_lag_max_s": HARD_WALL_LAG_MAX_S,
            "candidate_feasibility": ("complete 30/30 dev_screen AND compute_rtf<=0.20 AND paced "
                                      "model-clock wall_lag_p50<=0.56s AND empty=0 AND loop_4gram=0; "
                                      "engineering feasibility, not acoustic-gate eligibility"),
        },
        "field_definitions": {
            "paced": ("true iff the row/config latency was measured on the documented 1x sequential "
                      "work-conserving stream clock A_k=max(D_k,C_{k-1}), C_k=A_k+work_k; false for "
                      "unpaced compute/replay (unpaced compute is NOT stream time)"),
            "alignment_clock": ("event audio clock for lag: 'acoustic_forced' (independent forced "
                                "alignment) or 'model_clock' (frozen TDT frame grid t_s=(frame+1)*0.08); "
                                "null when unpaced"),
            "gate_eligible": ("per Wave-17 evaluation contract: decoupled from raw HF; strictly "
                              "paced AND alignment_clock=='acoustic_forced'. Step 3 has no independent "
                              "forced alignment, so all Step 3 rows are gate_eligible=false; paced rows "
                              "carry stream_time_measured=true and are explicit model-clock paced lags"),
            "stream_time_measured": "true iff a real 1x work-conserving stream clock was run (paced rows only)",
            "latency": "null whenever paced=false, with a non-empty latency_reason",
            "legacy_whisper_proxy": "separate legacy metric; never mixed with primary OASR or secondary raw HF",
            "derived_ols_fit": "DERIVED_NOT_MEASUREMENT diagnostic line; never used for verdicts",
        },
        "runtime": runtime_out,
        "config": {
            "experiment": "Wave-17 Step 3 small-E timing + unmodified (Q,A) mean-halo baseline",
            "plan": "docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md v2 Step 3",
            "timing": {"E_list": list(TIMING_E), "warmups": TIMING_WARMUPS, "reps": TIMING_REPS,
                       "session_core_q": TIMING_SESSION_Q, "W": BASELINE_W, "halo": CANDIDATE_HALO,
                       "steady_definition": "past_len==128 and T_total==128+E"},
            "baseline_configs": {
                name: {"name": name, "role": CONFIGS[name].role,
                       "core_q": CONFIGS[name].core_q, "lookahead": CONFIGS[name].lookahead,
                       "E": CONFIGS[name].E, "halo": CONFIGS[name].halo,
                       "paced": bool(pacing_by_config.get(name, False)),
                       "description": CONFIGS[name].description}
                for name in CONFIG_ORDER
            },
            "candidate_halo": CANDIDATE_HALO, "control_halo": CONTROL_HALO,
            "normalizer": NORMALIZER_KIND, "L": BASELINE_L, "W": BASELINE_W,
            "graph_opts": list(GRAPH_OPTS),
            "encoder_weights": "unmodified frozen encoder.int8.onnx (no weight edits)",
            "rescue": "off", "final_pass": "off",
            "rate": RATE, "feed_ms": FEED_MS,
            "pacing_policy": _pacing_policy_text(bool(pacing_by_config.get("q6a4", False))),
            "pace_diagnostics": bool(pacing_by_config.get("q6a4", False)),
            "quiet_window": {"cpu_max_percent": TIMING_QUIET_CPU_MAX,
                             "interval_s": TIMING_QUIET_INTERVAL_S,
                             "consecutive": TIMING_QUIET_CONSECUTIVE,
                             "max_wait_s": TIMING_QUIET_MAX_WAIT_S},
        },
        "splits": split_manifest.get("splits"),
        "split_book": split_manifest.get("split_book"),
        "split_discipline": {
            "seed": split_manifest.get("seed"),
            "source": split_manifest.get("source"),
            "stage_sizes": split_manifest.get("stage_sizes"),
            "split_counts": split_manifest.get("split_counts"),
            "disjoint": True, "disjoint_checks": split_manifest.get("disjoint_checks"),
            "calibration_disjoint_from_eval": True,
            "locked_eval_used_for_tuning": False,
            "split_json": split_manifest.get("loaded_from"),
            "stage0": {"calib_train": 20, "calib_dev": 10, "dev_screen": 30},
            "nested_full": {"calib_train": 180, "calib_dev": 40, "dev_screen": 30},
            "dev_screen_composition": {"test-clean": 20, "test-other": 10},
            "note": ("splits = exact Stage-0 20/10/30 used by Step 3; split_book = nested 180/40/30 "
                     "reusable for Step-4 20/10 and 180/40 probes (first 20/10 equal splits)."),
        },
        "locked_eval": {
            "run": False, "tuned_on": False,
            "reason": ("Step 3 evaluates dev_screen only; locked_eval is never run or tuned here. "
                       "Its names/pairs are resolved from metadata solely for disjointness enforcement."),
            "manifest": split_manifest.get("locked_eval"),
        },
        "timing": timing_summary,
        "rts_timing_verdict": rts_verdict,
        "baseline": {
            "dataset": "dev_screen", "n_clips": len(expected_dev_keys),
            "composition": {"test-clean": 20, "test-other": 10},
            "audio_s": audio_s,
            "pacing_policy": _pacing_policy_text(bool(pacing_by_config.get("q6a4", False))),
            "configs": summaries,
            "all_configs_complete": bool(all_baseline_complete),
            "u24_control": (None if not summaries.get("u24_control", {}).get("complete_30") else {
                "config": "u24_control",
                "oasr_wer_percent": summaries["u24_control"]["oasr_wer_percent"],
                "dev_screen_wer_percent": summaries["u24_control"]["dev_screen_wer_percent"],
                "raw_hf_wer_percent": summaries["u24_control"]["raw_hf_wer_percent"],
                "legacy_whisper_proxy_wer_percent": summaries["u24_control"]["legacy_whisper_proxy_wer_percent"],
                "blank_rate": summaries["u24_control"]["blank_rate"],
                "paced": summaries["u24_control"]["paced"],
                "alignment_clock": summaries["u24_control"]["alignment_clock"],
                "gate_eligible": summaries["u24_control"]["gate_eligible"],
                "latency": summaries["u24_control"]["latency"],
                "latency_reason": summaries["u24_control"]["latency_reason"],
                "note": ("U24 stock zero-pad aligned-running control re-baselined on dev_screen under "
                         "primary OASR; unpaced (not a wall-lag candidate); NOT locked eval; never used "
                         "for selection"),
            }),
            "rows_checkpoint": (str(Path(written_paths["ckpt_dir"]) / "baseline" / "rows.jsonl")
                                if written_paths and written_paths.get("ckpt_dir") else None),
        },
        "small_qa_candidate_selection": selection,
        "raw_best_step3_geometry": raw_best,
        "raw_step3_baseline": copy.deepcopy(raw_best),
        "phases": phases,
        "written_paths": to_jsonable(written_paths or {}),
        "error": error,
    }
    result["notes"] = [
        "Primary scorer is official OASR WER via experiments/wave17_eval_contract.py:oasr_wer "
        "(EnglishTextNormalizer + kaldialign merge_compounds=True), pooled micro; raw HF WER is "
        "secondary diagnostic only; legacy Whisper-proxy is separate and never mixed.",
        "Plan <=4.0% target is explicitly legacy Whisper-proxy / legacy HF-reference only unless an "
        "OASR threshold is independently frozen; it is not applied to OASR values here.",
        "RTS Q5/E7, Q6/E9 timing-fit verdict uses measured timing rows E=7 and E=9 only (no "
        "extrapolated fit) and is reported separately from small-Q/A candidate selection.",
        "dev_screen selection uses primary OASR WER plus Step-3 engineering feasibility; locked "
        "Libri90 + long27 + TV + CANARY_12 + u24_paced22 are untouched.",
        "Diagnostics not paced carry latency=null and a clear latency_reason; unpaced compute is "
        "not stream time. All lag alignment_clock='model_clock' and gate_eligible=false per contract.",
        "Per-(config, clip) checkpoints retain raw refs/hypotheses + OASR/raw-HF/legacy counts so "
        "official rescoring never needs another inference run.",
    ]
    return to_jsonable(result)


# ---------------------------------------------------------------------------
# checkpoint signatures + model evidence
# ---------------------------------------------------------------------------
def model_fingerprint(model_dir: str | Path) -> dict:
    paths = se.resolve_model_paths(model_dir)
    fp = {}
    for name in ("encoder", "decoder", "joiner", "tokens"):
        p = getattr(paths, name)
        if not p.exists():
            raise FileNotFoundError(f"model file not found: {p}")
        st = p.stat()
        fp[name] = {"path": str(p), "size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return fp


def model_file_evidence(model_dir: str | Path) -> dict:
    paths = se.resolve_model_paths(model_dir)
    out = {}
    for name in ("encoder", "decoder", "joiner", "tokens"):
        p = getattr(paths, name)
        st = p.stat()
        rec = {"path": str(p), "size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        if name == "encoder":
            rec["sha256"] = sha256_file(p)
            rec["weights_modified"] = False
            rec["frozen"] = True
        out[name] = rec
    return out


def split_digest(split_manifest: dict) -> str:
    return _sha256_json({"splits": split_manifest.get("splits"),
                         "split_book": split_manifest.get("split_book"),
                         "seed": split_manifest.get("seed")})[:16]


def timing_checkpoint_signature(*, model_dir, cache_root, split_manifest, args) -> dict:
    return json.loads(json.dumps(to_jsonable({
        "schema": SCHEMA_VERSION, "phase": "timing", "experiment_id": EXPERIMENT_ID,
        "model_fingerprint": model_fingerprint(model_dir),
        "e_values": list(TIMING_E), "warmups": TIMING_WARMUPS, "reps": TIMING_REPS,
        "session_core_q": TIMING_SESSION_Q, "W": BASELINE_W, "halo": CANDIDATE_HALO,
        "threads": REQUIRED_THREADS, "graph_opts": list(GRAPH_OPTS),
        "normalizer": NORMALIZER_KIND,
        "quiet_cpu_max": float(args.quiet_cpu_max), "quiet_timeout_s": float(args.quiet_timeout_s),
        "split_digest": split_digest(split_manifest),
    })))


def baseline_checkpoint_signature(*, model_dir, split_manifest, pacing_by_config) -> dict:
    return json.loads(json.dumps(to_jsonable({
        "schema": SCHEMA_VERSION, "phase": "baseline", "experiment_id": EXPERIMENT_ID,
        "model_fingerprint": model_fingerprint(model_dir),
        "threads": REQUIRED_THREADS, "graph_opts": list(GRAPH_OPTS),
        "normalizer": NORMALIZER_KIND, "L": BASELINE_L, "W": BASELINE_W,
        "rate": RATE, "feed_ms": FEED_MS,
        "configs": [{"name": CONFIGS[n].name, "role": CONFIGS[n].role,
                     "core_q": CONFIGS[n].core_q, "lookahead": CONFIGS[n].lookahead,
                     "halo": CONFIGS[n].halo,
                     "paced": bool(pacing_by_config.get(n, False))} for n in CONFIG_ORDER],
        "dev_screen_pairs": split_manifest["splits"]["dev_screen"],
        "split_digest": split_digest(split_manifest),
        "scorer_contract": {"primary": PRIMARY_SCORER, "raw_hf_secondary": True,
                            "legacy_whisper_proxy": True},
    })))


def make_checkpoint(ckpt_dir: str | Path, signature: dict):
    sig = json.loads(json.dumps(to_jsonable(signature), sort_keys=True))
    return paced.Checkpoint(Path(ckpt_dir), sig)


def expected_baseline_row_ids(dev_items: Sequence[dict]) -> list[str]:
    return [f"dev_screen:{it['key']}:{name}" for name in CONFIG_ORDER for it in dev_items]


# ---------------------------------------------------------------------------
# ORT phase runners (guarded by HeavyLock + preflight + single encoder session)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunPaths:
    out_json: Path
    split_json: Path
    ckpt_dir: Path
    cache_root: Path
    model_dir: Path
    write_cache: bool = False


def resolve_paths(args) -> RunPaths:
    def _abs(p):
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q)
    return RunPaths(
        out_json=_abs(args.out_json), split_json=_abs(args.split_json),
        ckpt_dir=_abs(args.ckpt_dir), cache_root=_abs(args.cache_dir),
        model_dir=_abs(args.model_dir), write_cache=bool(args.write_cache),
    )


def paths_dict(paths: RunPaths) -> dict:
    return {"out_json": str(paths.out_json), "split_json": str(paths.split_json),
            "ckpt_dir": str(paths.ckpt_dir), "cache_root": str(paths.cache_root),
            "model_dir": str(paths.model_dir)}


def cache_dir_for_q(cache_root: str | Path, q: int) -> Path:
    return Path(cache_root) / f"q{int(q)}"


def pacing_by_config(pace_diagnostics: bool) -> dict:
    return {n: bool(CONFIGS[n].role == "candidate"
                    or (CONFIGS[n].role == "diagnostic" and bool(pace_diagnostics)))
            for n in CONFIG_ORDER}


def encoder_cache_dirs(cache_root: str | Path) -> dict:
    return {n: str(cache_dir_for_q(cache_root, CONFIGS[n].core_q)) for n in CONFIG_ORDER}


def encoder_cache_info(cache_dir: str | Path | None, q: int, enc_path: str | Path) -> dict:
    out = {"cache_dir": (str(cache_dir) if cache_dir is not None else None),
           "cache_hit": False, "cache_path": None, "cache_bytes": None,
           "linpos_hit": False, "linpos_cache_path": None,
           "memory_only": cache_dir is None}
    if cache_dir is None:
        return out
    try:
        cache = se._cache_file(Path(cache_dir), int(q), Path(enc_path), GRAPH_OPTS)
        pos = cache.with_suffix(".linpos.npz")
        out["cache_path"] = str(cache)
        out["linpos_cache_path"] = str(pos)
        if cache.exists():
            out["cache_bytes"] = int(cache.stat().st_size)
            out["cache_hit"] = bool(cache.stat().st_size > 10_000_000)
        if pos.exists():
            out["linpos_hit"] = bool(pos.stat().st_size > 1_000_000)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _phase_disk_paths(paths: RunPaths) -> list[Path]:
    return [paths.cache_root, paths.out_json, paths.split_json, paths.ckpt_dir, WAVE17]


def check_paths_disk(paths: RunPaths, *, usage=shutil.disk_usage,
                     min_free_bytes: int = MIN_FREE_BYTES) -> list[dict]:
    return [disk_space_preflight(p, min_free_bytes=min_free_bytes, usage=usage)
            for p in _dedup_paths(_phase_disk_paths(paths))]


def run_timing_phase(*, paths: RunPaths, enc_path: Path, mel_long: np.ndarray,
                     pending_e: Sequence[int], ckpt, done: dict, args, lock, guard: EncoderSessionGuard,
                     build_session=se.build_encoder_session, make_encoder=se.StatefulParakeetEncoder,
                     ort_version_getter=_installed_ort_version, usage=shutil.disk_usage,
                     rss_fn=_default_rss_mb, peak_fn=_default_peak_rss_mb,
                     quiet_fn=None, measure_fn=measure_timing_curve) -> tuple[list[dict], dict]:
    """One HeavyLock-guarded ORT phase: small-E timing on a single persistent Q=5 session."""
    phase = "timing"
    ev = preflight_ort_phase(
        phase, threads=args.threads, ort_version_getter=ort_version_getter,
        disk_paths=_phase_disk_paths(paths), heavy_lock_held=True,
        lock_wait_s=getattr(lock, "wait_s", 0.0), usage=usage)
    cache_dir = cache_dir_for_q(paths.cache_root, TIMING_SESSION_Q) if paths.write_cache else None
    rows: list[dict] = []
    session = None
    t0 = time.perf_counter()
    with guard.acquire(phase):
        try:
            session = build_session(
                enc_path, lookahead_q=TIMING_SESSION_Q, threads=REQUIRED_THREADS,
                cache_dir=cache_dir, verbose=True, check=True, graph_opts=GRAPH_OPTS)
            encoder = make_encoder(
                session, core_q=TIMING_SESSION_Q, lookahead=0, left_cache=BASELINE_L,
                cache_window=BASELINE_W, mask_mode="chunk_full", hide_lookahead_keys=False,
                use_iobinding=True, conv_halo=CANDIDATE_HALO)
            quiet_cb = quiet_fn or (lambda: check_quiet_window(args.quiet_cpu_max, args.quiet_timeout_s))
            rows = measure_fn(encoder, mel_long, e_values=list(pending_e), quiet_fn=quiet_cb,
                              rss_fn=rss_fn, peak_fn=peak_fn)
            rows = [to_jsonable(r) for r in rows]
            for row in rows:
                ckpt.append(row)
                done[row["row_id"]] = row
            del encoder
        finally:
            if session is not None:
                del session
            gc.collect()
    ev.update({
        "cold_start_s": round(time.perf_counter() - t0, 3),
        "encoder_cache_dir": (str(cache_dir) if cache_dir is not None else None),
        "encoder_cache": encoder_cache_info(cache_dir, TIMING_SESSION_Q, enc_path),
        "rows_run": len(rows), "pending_E": [int(e) for e in pending_e],
        "measurement": "MEASURED",
    })
    return rows, ev


def run_baseline_q_phase(*, paths: RunPaths, q: int, pending: Sequence[tuple[GeometryConfig, dict]],
                         ckpt, done: dict, args, lock, guard: EncoderSessionGuard,
                         enc_path: Path,
                         build_session=se.build_encoder_session, make_encoder=se.StatefulParakeetEncoder,
                         tdt_decoder_factory=se.TDTDecoder, wn_getter=e1a.get_whisper_normalizer,
                         ort_version_getter=_installed_ort_version, usage=shutil.disk_usage,
                         clock_factory=None, paced_fn=evaluate_paced_item,
                         unpaced_fn=evaluate_unpaced_item) -> tuple[list[dict], dict]:
    """One HeavyLock-guarded ORT phase for one Q group (one encoder session at a time)."""
    phase = f"baseline_q{int(q)}"
    ev = preflight_ort_phase(
        phase, threads=args.threads, ort_version_getter=ort_version_getter,
        disk_paths=_phase_disk_paths(paths), heavy_lock_held=True,
        lock_wait_s=getattr(lock, "wait_s", 0.0), usage=usage)
    cache_dir = cache_dir_for_q(paths.cache_root, q) if paths.write_cache else None
    rows: list[dict] = []
    session = None
    tdt_decoder = None
    t0 = time.perf_counter()
    with guard.acquire(phase):
        try:
            session = build_session(
                enc_path, lookahead_q=int(q), threads=REQUIRED_THREADS, cache_dir=cache_dir,
                verbose=True, check=True, graph_opts=GRAPH_OPTS)
            tdt_decoder = tdt_decoder_factory(paths.model_dir, threads=REQUIRED_THREADS)
            wn = wn_getter()
            if wn is None:
                raise RuntimeError(
                    "Whisper EnglishTextNormalizer unavailable; cannot compute separately labeled "
                    "legacy Whisper-proxy WER (fail loudly)")
            for cfg, items in _group_pending_by_cfg(pending):
                encoder = make_encoder(
                    session, core_q=int(q), lookahead=int(cfg.lookahead), left_cache=BASELINE_L,
                    cache_window=BASELINE_W, mask_mode="chunk_full", hide_lookahead_keys=False,
                    use_iobinding=True, conv_halo=cfg.halo)
                paced = bool(getattr(args, "_pacing_by_config", {}).get(cfg.name, False))
                total = len(items)
                for i, item in enumerate(items, 1):
                    raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
                    if paced:
                        row = paced_fn(encoder, tdt_decoder, session, raw, item, cfg, wn,
                                       clock=(clock_factory() if clock_factory is not None else None))
                    else:
                        row = unpaced_fn(encoder, tdt_decoder, session, raw, item, cfg, wn,
                                         latency_reason=_latency_reason_for(cfg, False))
                    row = to_jsonable(row)
                    ckpt.append(row)
                    done[row["row_id"]] = row
                    rows.append(row)
                    lat = row.get("latency") or {}
                    print(f"[step3] {cfg.name} {i}/{total} {item['key']} "
                          f"OASR={row.get('oasr_wer_percent')} rawHF={row.get('raw_hf_wer_percent')} "
                          f"blank={row.get('blank_rate')} empty={row.get('empty')} loop={row.get('loop_4gram')} "
                          f"paced={row.get('paced')} lag50={lat.get('wall_lag_p50_s')} "
                          f"rtf={row.get('compute_rtf')}", flush=True)
                del encoder
            del tdt_decoder
            tdt_decoder = None
        finally:
            if tdt_decoder is not None:
                del tdt_decoder
            if session is not None:
                del session
            gc.collect()
    ev.update({
        "cold_start_s": round(time.perf_counter() - t0, 3),
        "encoder_cache_dir": (str(cache_dir) if cache_dir is not None else None),
        "encoder_cache": encoder_cache_info(cache_dir, int(q), enc_path),
        "rows_run": len(rows), "core_q": int(q),
        "configs": sorted({cfg.name for cfg, _ in pending}),
        "measurement": "MEASURED",
    })
    return rows, ev


def _group_pending_by_cfg(pending: Sequence[tuple[GeometryConfig, dict]]) -> list[tuple[GeometryConfig, list[dict]]]:
    grouped: dict[str, list[dict]] = {}
    for cfg, item in pending:
        grouped.setdefault(cfg.name, []).append(item)
    return [(CONFIGS[name], grouped[name]) for name in CONFIG_ORDER if name in grouped]


# ---------------------------------------------------------------------------
# environment inspection + dry-run/error result builders (no ORT, no lock)
# ---------------------------------------------------------------------------
def check_env_payload(paths: RunPaths, args) -> dict:
    mp = se.resolve_model_paths(paths.model_dir)
    enc_path = Path(mp.encoder)
    model_files = {}
    for name in ("encoder", "decoder", "joiner", "tokens"):
        p = getattr(mp, name)
        model_files[name] = {"path": str(p), "exists": bool(p.exists()),
                             "size_bytes": (int(p.stat().st_size) if p.exists() else None)}
    cache_hits = {}
    for q in sorted({CONFIGS[n].core_q for n in CONFIG_ORDER}):
        cache_hits[str(q)] = encoder_cache_info(cache_dir_for_q(paths.cache_root, q), q, enc_path)
    return {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION,
        "primary_scorer": PRIMARY_SCORER,
        "ort_version_installed": _metadata_ort_version(),
        "required_ort_version": REQUIRED_ORT_VERSION, "threads": REQUIRED_THREADS,
        "psutil_available": default_cpu_sampler() is not None,
        "whisper_normalizer_available": e1a.get_whisper_normalizer() is not None,
        "jiwer_version": jiwer_version(),
        "model_dir": str(paths.model_dir), "model_files": model_files,
        "cache_root": str(paths.cache_root), "cache_hits_by_q": cache_hits,
        "heavy_lock": str(HEAVY_LOCK), "heavy_lock_busy": HEAVY_LOCK.exists(),
        "split_json": str(paths.split_json), "split_json_exists": paths.split_json.exists(),
        "out_json": str(paths.out_json), "ckpt_dir": str(paths.ckpt_dir),
        "pacing_by_config_default": pacing_by_config(False),
        "timing_E": list(TIMING_E), "configs": {
            n: {"role": CONFIGS[n].role, "Q": CONFIGS[n].core_q, "A": CONFIGS[n].lookahead,
                "E": CONFIGS[n].E, "halo": CONFIGS[n].halo} for n in CONFIG_ORDER},
        "raw_hf_secondary": "jiwer.process_words / wer_default (diagnostic only)",
        "legacy_whisper_proxy": "EnglishTextNormalizer (separate; never mixed)",
    }


def _minimal_error_result(message: str, *, written_paths: Optional[dict] = None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "experiment_id": EXPERIMENT_ID,
        "timestamp_iso": utc_now_iso(), "measurement_label": "NOT_MEASURED",
        "complete": False, "gate_verdict": "BLOCKED", "error": str(message),
        "primary_scorer": PRIMARY_SCORER, "error_stage": "pre-split/pre-work",
        "written_paths": to_jsonable(written_paths or {}),
    }


def _load_ckpt_rows_if_any(ckpt) -> dict:
    if ckpt is None:
        return {}
    try:
        return ckpt.load_rows()
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Wave-17 Step 3: small-E timing + unmodified (Q,A) mean-halo dev_screen baseline "
                    "(OASR primary; paced 1x work-conserving stream clock)")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--split-json", default=str(DEFAULT_SPLIT_JSON),
                    help="reusable split manifest JSON (validated/reused; written if absent)")
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_ROOT),
                    help="root for per-Q patched graphs (<root>/q<Q>); used only with --write-cache")
    ap.add_argument("--write-cache", action="store_true",
                    help="serialize per-Q graphs (~0.6 GB each); default builds every graph in memory only")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--threads", type=int, default=REQUIRED_THREADS)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--quiet-cpu-max", type=float, default=TIMING_QUIET_CPU_MAX)
    ap.add_argument("--quiet-timeout-s", type=float, default=TIMING_QUIET_MAX_WAIT_S)
    ap.add_argument("--pace-diagnostics", action="store_true",
                    help="also pace diagnostic Q6/A4, Q6/A6, Q8/A6 on the 1x stream clock "
                         "(default: unpaced diagnostics with latency=null + reason)")
    ap.add_argument("--check-env", action="store_true",
                    help="print capability/cache/lock report only; no ORT session, no lock")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate/load split + write null schema/plan; no ORT session, no lock")
    return ap.parse_args(argv)


def _plan_payload(args, manifest: dict, expected_dev_keys: Sequence[str], pmap: dict) -> dict:
    timing_pending = [f"timing:E{E}" for E in TIMING_E]
    baseline_rows = len(CONFIG_ORDER) * len(expected_dev_keys)
    return {
        "timing_E": list(TIMING_E), "timing_rows": timing_pending,
        "baseline_configs": list(CONFIG_ORDER),
        "dev_screen_clips": len(expected_dev_keys), "dev_screen_keys": list(expected_dev_keys),
        "paced_configs": [n for n in CONFIG_ORDER if pmap[n]],
        "unpaced_configs": [n for n in CONFIG_ORDER if not pmap[n]],
        "planned_baseline_rows": baseline_rows, "planned_total_rows": len(TIMING_E) + baseline_rows,
        "split_seed": manifest.get("seed"), "split_json": manifest.get("loaded_from"),
        "note": "DRY-RUN / NOT_MEASURED: no ORT session, no HeavyLock, no inference; latency/compute null",
    }


def _print_summary(result: dict) -> None:
    timing = result.get("timing") or {}
    rts = result.get("rts_timing_verdict") or {}
    sel = result.get("small_qa_candidate_selection") or {}
    rb = result.get("raw_best_step3_geometry") or {}
    print(f"[wave17-step3] measurement_label={result.get('measurement_label')} "
          f"complete={result.get('complete')} error={result.get('error')}", flush=True)
    print(f"[wave17-step3] timing_complete={timing.get('complete')} "
          f"T(E)_p50_ms={ {e: (timing.get('by_E_ms') or {}).get(e, {}).get('p50') for e in map(str, TIMING_E)} }",
          flush=True)
    print(f"[wave17-step3] RTS timing-fit: q5_e7={((rts.get('q5_e7') or {}).get('verdict'))} "
          f"q6_e9={((rts.get('q6_e9') or {}).get('verdict'))} overall={rts.get('overall_verdict')}", flush=True)
    print(f"[wave17-step3] small-Q/A selection: selected={sel.get('selected')} "
          f"verdict={sel.get('verdict')} OASR={rb.get('raw_dev_screen_oasr_wer_percent')} "
          f"blank={rb.get('blank_rate')} cache_dir={rb.get('encoder_cache_dir')}", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        require_threads_2(args.threads)
        if not (args.quiet_cpu_max > 0 and math.isfinite(args.quiet_cpu_max)):
            raise ValueError("--quiet-cpu-max must be finite and > 0")
        if not (args.quiet_timeout_s >= 0 and math.isfinite(args.quiet_timeout_s)):
            raise ValueError("--quiet-timeout-s must be finite and >= 0")
        if args.lock_max_wait is not None and args.lock_max_wait < 0:
            raise ValueError("--lock-max-wait must be >= 0")
    except Exception as exc:  # noqa: BLE001
        print(f"[wave17-step3] argument error: {exc}", file=sys.stderr)
        return 2

    paths = resolve_paths(args)
    if args.check_env:
        print(json.dumps(to_jsonable(check_env_payload(paths, args)), indent=1))
        return 0

    try:
        inputs = collect_split_inputs(TMP)
        manifest = build_or_load_split_manifest(paths.split_json, inputs, seed=args.split_seed)
    except Exception as exc:  # noqa: BLE001
        message = f"split error: {type(exc).__name__}: {exc}"
        print(f"[wave17-step3] {message}", file=sys.stderr)
        _write_json_atomic(paths.out_json, _minimal_error_result(message, written_paths=paths_dict(paths)))
        return 2

    pmap = pacing_by_config(bool(args.pace_diagnostics))
    args._pacing_by_config = pmap
    cdirs = encoder_cache_dirs(paths.cache_root)
    dev_pairs = normalize_pairs(manifest["splits"]["dev_screen"])
    expected_dev_keys = [f"{s}:{i}" for s, i in dev_pairs]
    written = paths_dict(paths)

    if args.dry_run:
        result = assemble_result(
            split_manifest=manifest, timing_rows=[], baseline_rows=[], phase_evidence=[],
            runtime=None, pacing_by_config=pmap, encoder_cache_dir_by_config=cdirs,
            expected_dev_keys=expected_dev_keys, error=None, dry_run=True,
            written_paths=written, model_evidence=None, session_guard_stats=None)
        result["dry_run_plan"] = _plan_payload(args, manifest, expected_dev_keys, pmap)
        _write_json_atomic(paths.out_json, result)
        print(f"[wave17-step3] dry-run wrote {paths.out_json}; no ORT session and no heavy_eval.lock",
              flush=True)
        return 0

    phase_evidence: list[dict] = []
    guard = EncoderSessionGuard()
    runtime: dict = {"ort_version": None, "cpu": _cpu_name()}
    model_evidence = None
    enc_path = None
    items: list[dict] = []
    timing_ckpt = baseline_ckpt = None
    done_t: dict = {}
    done_b: dict = {}
    error: Optional[str] = None
    exit_code = 0
    try:
        items = load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen")
        loaded_keys = [str(it["key"]) for it in items]
        if loaded_keys != expected_dev_keys:
            raise SplitDisciplineError(
                f"loaded dev_screen keys do not match split book: {len(loaded_keys)} vs {len(expected_dev_keys)}")
        timing_sig = timing_checkpoint_signature(
            model_dir=paths.model_dir, cache_root=paths.cache_root,
            split_manifest=manifest, args=args)
        baseline_sig = baseline_checkpoint_signature(
            model_dir=paths.model_dir, split_manifest=manifest, pacing_by_config=pmap)
        timing_ckpt = make_checkpoint(paths.ckpt_dir / "timing", timing_sig)
        baseline_ckpt = make_checkpoint(paths.ckpt_dir / "baseline", baseline_sig)
        timing_ids = {f"timing:E{E}" for E in TIMING_E}
        expected_b_ids = set(expected_baseline_row_ids(items))
        done_t = {k: v for k, v in timing_ckpt.load_rows().items() if k in timing_ids}
        done_b = {k: v for k, v in baseline_ckpt.load_rows().items() if k in expected_b_ids}
        pending_e = [E for E in TIMING_E if f"timing:E{E}" not in done_t]
        pending_b = [(CONFIGS[n], it) for n in CONFIG_ORDER for it in items
                     if f"dev_screen:{it['key']}:{n}" not in done_b]
        if done_t or done_b:
            print(f"[wave17-step3] resume: timing {len(done_t)}/{len(TIMING_E)}, "
                  f"baseline {len(done_b)}/{len(expected_b_ids)} rows checkpointed", flush=True)

        if pending_e or pending_b:
            check_paths_disk(paths)  # upfront; every phase re-checks inside its lock
            model_evidence = model_file_evidence(paths.model_dir)
            enc_path = Path(se.resolve_model_paths(paths.model_dir).encoder)
        else:
            enc_path = None

        if pending_e:
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                mel_long = build_timing_mel(items[0]["raw_mel"])
                rows, ev = run_timing_phase(
                    paths=paths, enc_path=enc_path, mel_long=mel_long, pending_e=pending_e,
                    ckpt=timing_ckpt, done=done_t, args=args, lock=lock, guard=guard)
                runtime["ort_version"] = ev["ort_version"]
                phase_evidence.append(ev)
                print(f"[wave17-step3] timing phase done in {ev['cold_start_s']}s "
                      f"(lock wait {ev['lock_wait_s']}s) rows={ev['rows_run']}", flush=True)
        else:
            phase_evidence.append({"phase": "timing", "skipped": "all requested E rows already checkpointed (no ORT, no lock)"})

        by_q: dict[int, list[tuple[GeometryConfig, dict]]] = {}
        for cfg, it in pending_b:
            by_q.setdefault(int(cfg.core_q), []).append((cfg, it))
        for q in sorted(by_q):
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                rows, ev = run_baseline_q_phase(
                    paths=paths, q=q, pending=by_q[q], ckpt=baseline_ckpt, done=done_b,
                    args=args, lock=lock, guard=guard, enc_path=enc_path)
                runtime["ort_version"] = ev["ort_version"]
                phase_evidence.append(ev)
                print(f"[wave17-step3] baseline_q{q} done in {ev['cold_start_s']}s "
                      f"(lock wait {ev['lock_wait_s']}s) rows={ev['rows_run']} "
                      f"configs={ev['configs']}", flush=True)
        for q in sorted({CONFIGS[n].core_q for n in CONFIG_ORDER}):
            if q not in by_q:
                phase_evidence.append({
                    "phase": f"baseline_q{q}",
                    "skipped": "all rows for this Q already checkpointed (no ORT, no lock)"})
    except KeyboardInterrupt:
        error = "KeyboardInterrupt"
        exit_code = 130
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        exit_code = 2 if isinstance(exc, (DiskPreflightError, OrtVersionError, ThreadsAssertionError,
                                         SplitDisciplineError)) else 1

    done_t = {k: v for k, v in _load_ckpt_rows_if_any(timing_ckpt).items()
              if k in {f"timing:E{E}" for E in TIMING_E}}
    expected_b_ids = {f"dev_screen:{it['key']}:{n}" for n in CONFIG_ORDER for it in items}
    done_b = {k: v for k, v in _load_ckpt_rows_if_any(baseline_ckpt).items()
              if k in expected_b_ids}
    timing_rows = [done_t[f"timing:E{E}"] for E in TIMING_E if f"timing:E{E}" in done_t]
    baseline_rows = [done_b[f"dev_screen:{it['key']}:{n}"] for n in CONFIG_ORDER for it in items
                     if f"dev_screen:{it['key']}:{n}" in done_b]
    result = assemble_result(
        split_manifest=manifest, timing_rows=timing_rows, baseline_rows=baseline_rows,
        phase_evidence=phase_evidence, runtime=runtime, pacing_by_config=pmap,
        encoder_cache_dir_by_config=cdirs, expected_dev_keys=expected_dev_keys,
        error=error, dry_run=False, written_paths=written, model_evidence=model_evidence,
        session_guard_stats=guard.stats())
    if enc_path is not None and Path(enc_path).exists():
        cache_by_q = {}
        for q in sorted({CONFIGS[n].core_q for n in CONFIG_ORDER}):
            cache_by_q[str(int(q))] = encoder_cache_info(
                cache_dir_for_q(paths.cache_root, q) if paths.write_cache else None, q, enc_path)
        result["runtime"]["encoder_cache_by_q"] = cache_by_q
        rb = result.get("raw_best_step3_geometry")
        if isinstance(rb, dict):
            info = cache_by_q.get(str(int(rb["core_q"])), {})
            rb["encoder_cache_hit"] = bool(info.get("cache_hit") or info.get("memory_only"))
            rb["encoder_cache_path"] = info.get("cache_path")
            rb["encoder_memory_only"] = bool(info.get("memory_only"))
            rb["encoder_cache_dir"] = info.get("cache_dir")
            rb["linpos_cache_hit"] = bool(info.get("linpos_hit"))
            if isinstance(result.get("raw_step3_baseline"), dict):
                result["raw_step3_baseline"].update({
                    "encoder_cache_hit": rb["encoder_cache_hit"],
                    "encoder_cache_path": rb["encoder_cache_path"],
                    "encoder_cache_dir": rb["encoder_cache_dir"],
                    "encoder_memory_only": rb["encoder_memory_only"],
                    "linpos_cache_hit": rb["linpos_cache_hit"]})
    if not paths.write_cache:
        # Full checkpoint resumes may not reopen the source encoder; preserve the
        # explicit in-memory contract independently of cache-file inspection.
        for key in ("raw_best_step3_geometry", "raw_step3_baseline"):
            rb = result.get(key)
            if isinstance(rb, dict):
                rb.update({"encoder_cache_hit": True, "encoder_memory_only": True,
                           "encoder_cache_dir": None, "encoder_cache_path": None,
                           "linpos_cache_hit": False})
    _write_json_atomic(paths.out_json, result)
    _print_summary(result)
    print(f"[wave17-step3] wrote {paths.out_json} exit={exit_code}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


