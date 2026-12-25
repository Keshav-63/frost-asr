#!/usr/bin/env python3
"""Wave-17 Step 5 -- contiguous fused tail-refresh sliding prefix (RTS) scaffold.

Implements docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md §4
and docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md v2 Step 5.

Mechanism (contiguous, single layer-by-layer call per hop)
----------------------------------------------------------
Candidate geometries are ONLY Q5/E7 (Q=5, S=2 refresh rows, W=60 frames) and
Q6/E9 (Q=6, S=3 refresh rows, W=60 frames).  At hop t the frozen prefix anchor
is ``P = t*Q`` (frames before P are frozen K/V + conv state):

* ONE encoder call over the contiguous E = Q + S rows ``[P, P+Q+S)``:
  rows ``[P, P+S)`` are the old-tail refresh (the last S frames of the previous
  call, dropped from its KV cache and rebuilt from audio at every layer) and
  rows ``[P+S, P+Q+S)`` are the Q new frames.
* The graph call is the existing patched combined encoder graph (the exact
  cache from Step 3, ``lookahead_q=Q``): ``cache_len = past_len = min(P, W)``,
  past KV covers frames ``[P-past_len, P)`` only, conv state is the 4-frame
  left cache at P, relative positions are built for ``T_total = past_len + E``
  with ``M = T_total + E - 1`` used columns, attention mask is chunk_full
  (all-False with L = W, valid for ``nomask``), and per-layer DQL ranges are
  recomputed inside the call over the new window.  No sparse TDT-visited
  frame gathering exists: every refresh is a contiguous tail.
* Decoded rows: every non-tail call decodes the FIRST Q stable rows ``[0, Q)``
  = global frames ``[P, P+Q)``.  The S lookahead rows stay undecoded and mutable,
  so ``decoded_frontier == anchor == P+Q`` after the call.  A tail call decodes
  ALL remaining rows ``[0, window_rows)`` = global ``[P, T_expected)``, including
  when ``window_rows <= S``.  Thus refreshed old-tail rows are consumed on the
  next call and the TDT frame stream is exactly ``0 .. T_expected-1`` once.  This
  is stable-core decoding with mutable lookahead, NOT a TDT token-rewind mechanism.
* Cache update after a full call: new past = present KV columns ``[lo, hi)``
  with ``hi = past_len + Q`` (the last S present columns are *dropped* and
  rebuilt next call) and conv_state_next = Slice(conv_in, [Q:Q+4]) (conv
  state at the new anchor P+Q).  A tail call at finish decodes all remaining
  rows and deliberately clears / marks the cache non-resumable: stale tail
  state can never be presented as refreshed.
* The word-clock controller commits only closed words whose last token frame
  is before the frozen anchor (anchor_after); words touching the mutable last
  S frames stay preview and are committed on the next hop (or flushed at EOS).

Honest boundaries (fail loudly, never fake an encoder)
------------------------------------------------------
* Anchor grid: the frozen prefix anchor advances by exactly Q frames per hop
  (the static patched graph's conv_state_next slice is [Q:Q+4] and the KV keep
  slice is [.., past_len+Q)); decoder-driven sub-Q anchor advances would need a
  dynamic-slice graph (exp13 flexible conv slice) and its large serialization,
  so they are NOT supported here.  Word commitment is aligned to the frozen
  anchor instead: words crossing the S-frame mutable tail stay preview.
* No sparse TDT-visited frame refresh: only the contiguous E = Q + S window.
* Cache-only startup: the pre-built Step-3 patched graph must already exist on
  disk (GraphCacheMissingError otherwise); this script never serializes a model.
* Model-clock lag only: alignment_clock="model_clock", gate_eligible=false.

Controls (all mandatory in a real Step-5 run)
---------------------------------------------
(A) whole-window / full-refresh: ``compute_mode="full_refresh"`` rebuilds the
    whole prefix from scratch each call (cache_len=0, zero conv, sub_start=0,
    halo=0) and is asserted bit-exact against ``single_shot_encode`` in the
    graph-control phase; this arm is also the whole-prefix oracle (C).
(B) raw / no-refresh: same runner/geometry with S=0 (E=Q).
(C) whole-prefix oracle: the full-refresh whole-prefix arm; labelled control.
(D) state geometry/hash assertions + zero-stale-tail tests: pure audit helpers
    used by tests, and in the real graph-control phase: per-hop state hash
    audit plus a real-ORT perturbation run that poisons the dropped last-S
    present-KV columns and asserts identical feeds/outputs.
(E) no large encoder serialization: the script only uses a pre-existing Step-3
    cached patched graph via ``build_encoder_session`` (direct path); it never
    builds/serializes an encoder ONNX and fails loudly with
    ``GraphCacheMissingError`` at that exact boundary if the cache is absent.

Gates / discipline
------------------
* Step-1 4.5% replay unlock is ADVISORY ONLY (never a hard veto); 5.538%
  still has potential.  Recorded as such.
* Step-3 measured timing fit (``rts_timing_verdict`` q5_e7 / q6_e9 == "FIT"
  backed by measured p50 rows E=7 / E=9) enables each candidate; missing or
  contradictory timing fails closed, no extrapolated OLS fit is ever used.
* Dev-screen only selection uses the official ``wave17_eval_contract:oasr_wer``
  primary metric; raw HF / legacy scorer are never used for selection.
* A locked-eval fence requires frozen config + Step-3 fit + passing graph
  control + complete dev-screen evidence.  Locked evaluation is NEVER run by
  this scaffold's default path; ``--run-locked-eval`` is fenced and one-shot.

Pure ``--dry-run``, ``--check-env`` and the state-transition harness import no
ONNX Runtime, open no session, take no HeavyLock and run no inference.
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
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE17 = TMP / "wave17"
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402  (no ORT at import)
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402

HeavyLock = e1a.HeavyLock

# ---------------------------------------------------------------------------
# constants / configuration
# ---------------------------------------------------------------------------
EXPERIMENT_ID = "wave17_step5_rts"
SCHEMA_VERSION = "wave17.step5.v1_oasr"
DEFAULT_OUT = ROOT / "results" / "wave17_step5_rts.json"
DEFAULT_LOCKED_OUT = ROOT / "results" / "wave17_step5_rts_locked.json"
DEFAULT_STEP1_JSON = ROOT / "results" / "wave17_step1_exp11_replay.json"
DEFAULT_STEP3_JSON = ROOT / "results" / "wave17_step3_small_e_baseline.json"
DEFAULT_SPLIT_JSON = WAVE17 / "wave17_splits.json"
DEFAULT_CKPT_DIR = WAVE17 / "step5_ckpt"
DEFAULT_CACHE_ROOT = WAVE17 / "onnx_cache"  # same per-Q cache layout as Step 3
DEFAULT_MODEL_DIR = ROOT / "models-native" / "parakeet06b-v2"
DEFAULT_SPLIT_SEED = 20261225

REQUIRED_ORT_VERSION = "1.22.0"
REQUIRED_THREADS = 2
MIN_FREE_BYTES = 2 * 1024 ** 3  # >= 2 GiB disk floor for every ORT phase

# Must equal Step 3's GRAPH_OPTS so the cached patched encoder graph is reused bit-for-bit.
GRAPH_OPTS = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)

RTS_W_FRAMES = 60           # 4.8 s frozen-prefix KV window (audit W=60, sliding-prefix W_cap)
RTS_HALO = "mean"           # Step-3 candidate conv halo; whole-window controls use halo 0.0
RATE = 1.0
FEED_MS = 100.0
MEL_FRAME_S = paced.MEL_FRAME_S

HARD_COMPUTE_RTF = 0.20
HARD_WALL_LAG_MAX_S = 0.56
LOCKED_LIBRI90_OASR_WER_MAX_PERCENT = 4.0
STEP1_ADVISORY_UNLOCK_PERCENT = 4.5

PRIMARY_SCORER = eval_contract.OASR_SCORER_NAME
PRIMARY_SCORER_IMPLEMENTATION = (
    "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)")
PRIMARY_NORMALIZER_REVISION = eval_contract.OASR_NORMALIZER_REVISION
REQUIRED_ORT = REQUIRED_ORT_VERSION

ARM_RTS = "rts"
ARM_RAW = "raw_no_refresh"
ARM_ORACLE = "whole_prefix_oracle"
ARM_ORDER = (ARM_RTS, ARM_RAW, ARM_ORACLE)
ARM_ROLES = {
    ARM_RTS: "candidate",
    ARM_RAW: "control_raw_no_refresh",
    ARM_ORACLE: "control_whole_prefix_oracle",
}

GRAPH_CONTROL_CHECKS = (
    "whole_utterance_bit_exact",
    "per_hop_full_refresh_bit_exact",
    "state_geometry_assertions",
    "zero_stale_tail_perturbation",
    "single_fused_call_per_hop",
    "no_large_encoder_serialization",
)
GRAPH_CONTROL_TARGET_MEL_FRAMES = 8 * (RTS_W_FRAMES + 14) + 5  # crosses W with full+tail hops

MODEL_CLOCK_GATE_REASON = (
    "model_clock fallback: token event audio time uses the frozen TDT frame grid "
    "t_s=(frame+1)*0.08, not independent acoustic forced alignment; per the Wave-17 "
    "evaluation contract this is paced model-clock lag, not gate-eligible acoustic lag")
WORK_CONSERVING_LAG_DEF = (
    "sequential work-conserving 1x stream clock: A_k=max(D_k,C_{k-1}), C_k=A_k+work_k; "
    "feed boundaries include exact RTS hop windows (mel 8*(E+t*Q)); a committed token's "
    "visible time is the hop where the word clock commits its word (frozen anchor or EOS); "
    "lag = C_commit - stream_start - t_s with t_s=(frame+1)*0.08 (model clock)")

SUPPORTED_CANDIDATES_NOTE = "Q5/E7 and Q6/E9 ONLY (hypotheses subject to measured Step-3 timing)."


# ---------------------------------------------------------------------------
# errors: fail loudly at the exact boundary
# ---------------------------------------------------------------------------
class Step5Error(RuntimeError):
    """Base error for Wave-17 Step 5."""


class RTSBoundaryError(Step5Error):
    """An honest RTS boundary was reached; never silently fall back to a fake encoder."""


class GraphCacheMissingError(RTSBoundaryError):
    """The pre-built Step-3 patched graph cache is absent (no large serialization allowed)."""


class UnsupportedRTSGeometryError(Step5Error):
    pass


class StaleTailStateError(RTSBoundaryError):
    """Stale tail/conservation state attempted to be reused or presented as refreshed."""


class RTSStateAuditError(RTSBoundaryError):
    """Geometry/hash/cache index assertion failed."""


class GraphControlError(RTSBoundaryError):
    pass


class Step3GateError(RTSBoundaryError):
    pass


class Step3TimingGateError(RTSBoundaryError):
    pass


class LockedEvalFenceError(RTSBoundaryError):
    pass


class LockedEvalAlreadyRunError(RTSBoundaryError):
    pass


class DiskPreflightError5(Step5Error):
    pass


class OrtVersionError5(Step5Error):
    pass


class ThreadsAssertionError5(Step5Error):
    pass


# ---------------------------------------------------------------------------
# geometry + candidates (Q5/E7 and Q6/E9 ONLY)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RTSGeometry:
    """Hop geometry: Q core/new frames, S contiguous old-tail refresh rows, W KV window."""

    core_q: int
    refresh: int
    window: Optional[int] = RTS_W_FRAMES
    name: str = ""

    def __post_init__(self) -> None:
        q = int(self.core_q)
        s = int(self.refresh)
        if q < 4:
            raise UnsupportedRTSGeometryError(
                f"core_q={q} unsupported: the static conv_state_next slice is [Q:Q+4] and "
                "Q>=4 is required for a valid 4-frame cache")
        if s < 0:
            raise UnsupportedRTSGeometryError(f"refresh={s} must be >= 0")
        if s >= q:
            raise UnsupportedRTSGeometryError(
                f"refresh={s} must be < core_q={q}: the decode/freeze rule needs the anchor "
                "to advance strictly past the mutable tail each hop")
        if self.window is not None:
            w = int(self.window)
            if w < 1:
                raise UnsupportedRTSGeometryError(f"window W={self.window} must be >= 1 or None")
            if w < q + s:
                raise UnsupportedRTSGeometryError(
                    f"window W={w} must be >= E={q + s} (otherwise relpos T_total < E)")

    @property
    def E(self) -> int:
        return int(self.core_q) + int(self.refresh)

    @property
    def hop_s(self) -> float:
        return int(self.core_q) * se.FRAME_S

    @property
    def refresh_s(self) -> float:
        return int(self.refresh) * se.FRAME_S

    @property
    def window_s(self) -> Optional[float]:
        return None if self.window is None else int(self.window) * se.FRAME_S

    @property
    def t_total_max(self) -> Optional[int]:
        return None if self.window is None else int(self.window) + self.E

    def as_dict(self) -> dict:
        return {
            "name": self.name, "core_q": int(self.core_q), "refresh": int(self.refresh),
            "E": self.E, "window": (None if self.window is None else int(self.window)),
            "hop_s": round(self.hop_s, 4), "refresh_s": round(self.refresh_s, 4),
            "window_s": (None if self.window_s is None else round(self.window_s, 4)),
            "conv_halo": RTS_HALO, "single_fused_call_per_hop": True,
        }


@dataclass(frozen=True)
class RTSCandidate:
    name: str
    step3_key: str
    geometry: RTSGeometry
    raw_geometry: RTSGeometry
    conv_halo: str = RTS_HALO
    role: str = "candidate"
    notes: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name, "step3_key": self.step3_key, "role": self.role,
            "geometry": self.geometry.as_dict(), "raw_geometry": self.raw_geometry.as_dict(),
            "conv_halo": self.conv_halo, "notes": self.notes,
        }


RTS_CONFIGS: dict[str, RTSCandidate] = {
    "rts_q5_e7": RTSCandidate(
        name="rts_q5_e7", step3_key="q5_e7",
        geometry=RTSGeometry(5, 2, RTS_W_FRAMES, name="rts_q5_e7"),
        raw_geometry=RTSGeometry(5, 0, RTS_W_FRAMES, name="rts_q5_e7_raw_no_refresh"),
        notes="Q=5 (0.40 s hop), S=2 old-tail refresh frames, E=7, W=60 (4.8 s frozen KV window)"),
    "rts_q6_e9": RTSCandidate(
        name="rts_q6_e9", step3_key="q6_e9",
        geometry=RTSGeometry(6, 3, RTS_W_FRAMES, name="rts_q6_e9"),
        raw_geometry=RTSGeometry(6, 0, RTS_W_FRAMES, name="rts_q6_e9_raw_no_refresh"),
        notes="Q=6 (0.48 s hop), S=3 old-tail refresh frames, E=9, W=60 (4.8 s frozen KV window)"),
}
RTS_CONFIG_ORDER = ("rts_q5_e7", "rts_q6_e9")
STEP3_KEY_TO_CONFIG = {c.step3_key: n for n, c in RTS_CONFIGS.items()}
ARM_LABELS = {ARM_RTS: "candidate_rts", ARM_RAW: "control_raw_no_refresh",
              ARM_ORACLE: "control_whole_prefix_oracle_full_refresh"}


def geometry_for_arm(cfg: RTSCandidate, arm: str) -> RTSGeometry:
    if arm == ARM_RAW:
        return cfg.raw_geometry
    if arm in (ARM_RTS, ARM_ORACLE):
        return cfg.geometry
    raise ValueError(f"unknown RTS arm {arm!r}")


def compute_mode_for_arm(arm: str) -> str:
    if arm == ARM_ORACLE:
        return "full_refresh"
    if arm in (ARM_RTS, ARM_RAW):
        return "frozen_prefix"
    raise ValueError(f"unknown RTS arm {arm!r}")


# ---------------------------------------------------------------------------
# small pure helpers: JSON, hashing, stats, collapse, join stats
# ---------------------------------------------------------------------------
def _canonical_json(obj) -> str:
    return json.dumps(s3.to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(obj) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def loop_4gram(text: str) -> bool:
    """4-gram repetition detector (same rule as mtkv_proto._count_loop_4gram)."""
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


def collapse_fields(text: str) -> dict:
    empty = len((text or "").strip()) == 0
    loop = loop_4gram(text)
    reasons = []
    if empty:
        reasons.append("empty")
    if loop:
        reasons.append("loop_4gram")
    return {"empty": bool(empty), "loop_4gram": bool(loop),
            "collapsed": bool(reasons), "collapse_reasons": reasons}


def linear_percentile(values: Sequence[float], q: float) -> Optional[float]:
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not xs:
        return None
    if not 0.0 <= float(q) <= 1.0:
        raise ValueError(f"q must be in [0,1], got {q}")
    pos = float(q) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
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
        "p50": round(float(linear_percentile(xs, 0.5)), digits),
        "p95": round(float(linear_percentile(xs, 0.95)), digits),
        "min": round(float(min(xs)), digits),
        "max": round(float(max(xs)), digits),
    }


def pieces_to_text(pieces: Sequence[str]) -> str:
    return "".join(str(p) for p in pieces).replace("\u2581", " ").strip()


class JoinStatsRecorder:
    """Read-only TDT join stats over logits already computed (no extra ORT call)."""

    def __init__(self) -> None:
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
# state-transition harness: pure plans (no encoder, no ORT)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RTSPlanState:
    anchor: int = 0
    past_len: int = 0
    decoded_frontier: int = 0
    n_calls: int = 0
    finished: bool = False
    resumable: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RTSCallPlan:
    hop: int
    compute_mode: str                 # "frozen_prefix" | "full_refresh"
    is_first: bool
    is_tail: bool
    anchor_before: int
    anchor_after: int
    past_len_before: int
    past_len_after: int
    decoded_frontier_before: int
    decoded_frontier_after: int
    core_q: int
    refresh: int
    E_geom: int
    window_start: int
    window_end: int
    window_rows: int
    decode_rel_start: int
    decode_rel_end: int
    decode_global_start: int
    decode_global_end: int
    refresh_global_start: int
    refresh_global_end: int
    refresh_kind: str                 # "none" | "initial_context" | "old_tail_refresh"
    new_global_start: int
    new_global_end: int
    graph_E: int
    graph_T_total: int
    graph_cache_len: int
    relpos_T_total: int
    relpos_E: int
    relpos_T_rel: int
    relpos_cols_needed: int
    mel_start: int
    mel_end: int
    sub_start: int
    tail_n_mel: Optional[int]
    keep_lo: Optional[int]
    keep_hi: Optional[int]
    next_past_len: int
    dropped_tail_rows: int
    cleared_cache_rows: int
    resumable_after: bool
    finished_after: bool

    def as_dict(self) -> dict:
        return asdict(self)


def _expected_past_len(geom: RTSGeometry, anchor: int) -> int:
    a = int(anchor)
    return a if geom.window is None else min(a, int(geom.window))


def validate_plan_state(geom: RTSGeometry, state: RTSPlanState, *,
                        compute_mode: str = "frozen_prefix") -> None:
    if state.anchor < 0 or state.decoded_frontier < 0 or state.past_len < 0 or state.n_calls < 0:
        raise RTSStateAuditError(f"negative RTS state field: {state}")
    if state.finished:
        if state.resumable:
            raise StaleTailStateError("finished RTS state must be non-resumable")
        return
    exp_past = 0 if compute_mode == "full_refresh" else _expected_past_len(geom, state.anchor)
    if state.past_len != exp_past:
        raise RTSStateAuditError(
            f"past_len={state.past_len} != expected {exp_past} "
            f"(anchor={state.anchor}, W={geom.window}, mode={compute_mode})")
    # Non-tail calls decode only stable core rows [P,P+Q), never the mutable
    # S-row lookahead.  Consequently the decode frontier is exactly the anchor.
    exp_frontier = int(state.anchor)
    if state.decoded_frontier != exp_frontier:
        raise RTSStateAuditError(
            f"decoded_frontier={state.decoded_frontier} != anchor/expected {exp_frontier} "
            f"(anchor={state.anchor}, S={geom.refresh}, n_calls={state.n_calls})")
    if state.n_calls == 0 and state.anchor != 0:
        raise RTSStateAuditError(f"n_calls=0 requires anchor=0, got {state.anchor}")


def extra_feed_frames(geom: RTSGeometry, total_mel: int) -> list[int]:
    """Exact hop-window end-mel boundaries 8*(E + t*Q) that fit in 1..total_mel."""
    total = int(total_mel)
    if total <= 0:
        return []
    first = se.SUBSAMPLE * geom.E
    stride = se.SUBSAMPLE * int(geom.core_q)
    return list(range(first, total + 1, stride)) if first <= total else []


def kv_keep_bounds(past_len: int, core_q: int, E: int, window: Optional[int]) -> dict:
    """Bounds of the next frozen prefix inside present KV ``[past_len + E]``.

    ``hi = past_len + Q`` keeps the old past plus the first Q call rows; the last
    ``E - Q`` present columns (the refresh tail / lookahead) are dropped and never
    re-fed.  With a bounded window the oldest rows are trimmed from the left.
    """
    past, q, e = int(past_len), int(core_q), int(E)
    if past < 0 or q < 1 or e < q:
        raise RTSStateAuditError(f"invalid keep bounds inputs past={past} Q={q} E={e}")
    total = past + e
    hi = past + q
    if window is None:
        keep = hi
    else:
        w = int(window)
        if w < 1:
            raise RTSStateAuditError(f"invalid window W={window}")
        keep = min(hi, w)
    lo = hi - keep
    if not (0 <= lo <= hi <= total) or keep < 1:
        raise RTSStateAuditError(f"invalid KV keep slice lo={lo} hi={hi} keep={keep} total={total}")
    return {"lo": int(lo), "hi": int(hi), "keep": int(keep),
            "dropped_tail_rows": int(total - hi), "dropped_oldest_rows": int(lo),
            "present_total_rows": int(total)}


def _make_common_plan_fields(geom: RTSGeometry, state: RTSPlanState, *, is_tail: bool,
                             compute_mode: str, n_mel_window_end: Optional[int]) -> dict:
    q, s, e = int(geom.core_q), int(geom.refresh), geom.E
    P = int(state.anchor)
    first = state.n_calls == 0
    window_end = int((n_mel_window_end + se.SUBSAMPLE - 1) // se.SUBSAMPLE) if is_tail else P + e
    window_rows = window_end - P
    # Stable-core schedule: non-tail calls expose only the first Q rows.  The
    # final tail drains every undecoded row, including a short old-tail-only
    # window (window_rows <= S); no mutable lookahead is decoded early.
    dec_rel_start = 0
    dec_rel_end = window_rows if is_tail else q
    dec_g_start = P
    dec_g_end = window_end if is_tail else P + q
    if dec_g_start != state.decoded_frontier:
        raise RTSStateAuditError(
            f"decode start {dec_g_start} != decoded frontier {state.decoded_frontier}")
    if dec_g_end <= dec_g_start:
        raise RTSStateAuditError(f"empty decode rows [{dec_g_start}, {dec_g_end})")
    if compute_mode == "frozen_prefix":
        past_before = int(state.past_len)
        graph_E = window_rows
        graph_cache = past_before
    elif compute_mode == "full_refresh":
        past_before = 0
        graph_E = window_end
        graph_cache = 0
    else:
        raise ValueError(f"unknown compute_mode {compute_mode!r}")
    graph_T = graph_cache + graph_E
    if is_tail:
        mel_start = 0 if compute_mode == "full_refresh" or P == 0 else se.SUBSAMPLE * P - se.SUBSAMPLE
        mel_end = int(n_mel_window_end)
        sub_start = 0 if compute_mode == "full_refresh" or P == 0 else 1
    else:
        mel_start = 0 if (compute_mode == "full_refresh" or P == 0) else se.SUBSAMPLE * P - se.SUBSAMPLE
        mel_end = se.SUBSAMPLE * window_end
        sub_start = 0 if (compute_mode == "full_refresh" or P == 0) else 1
    window_mel = mel_end - mel_start
    if window_mel <= 0:
        raise RTSStateAuditError(f"empty mel window [{mel_start}, {mel_end})")
    derived_E = int(math.ceil(window_mel / float(se.SUBSAMPLE))) - sub_start
    if derived_E != graph_E:
        raise RTSStateAuditError(
            f"audio window implies graph E={derived_E} but plan graph_E={graph_E} "
            f"(mel=[{mel_start},{mel_end}), sub_start={sub_start}, mode={compute_mode})")
    relpos_T = graph_T
    relpos_E = graph_E
    # A short first tail can contain fewer than S rows.  Clip only the metadata
    # span to the actual window; the graph/cache schedule itself is unchanged.
    refresh_end = min(P + s, window_end) if s > 0 else P
    if compute_mode == "full_refresh":
        refresh_kind = "full_prefix_rebuild"
        r_start, r_end = P, refresh_end
    elif s > 0:
        refresh_kind = "initial_context" if first else "old_tail_refresh"
        r_start, r_end = P, refresh_end
    else:
        refresh_kind = "none"
        r_start, r_end = P, P
    if r_end > window_end:
        raise RTSStateAuditError(f"refresh span [{r_start},{r_end}) exceeds window end {window_end}")
    return {
        "hop": int(state.n_calls),
        "compute_mode": compute_mode, "is_first": bool(first), "is_tail": bool(is_tail),
        "anchor_before": P, "past_len_before": past_before,
        "decoded_frontier_before": int(state.decoded_frontier),
        "core_q": q, "refresh": s, "E_geom": e,
        "window_start": P, "window_end": window_end, "window_rows": int(window_rows),
        "decode_rel_start": int(dec_rel_start), "decode_rel_end": int(dec_rel_end),
        "decode_global_start": int(dec_g_start), "decode_global_end": int(dec_g_end),
        "refresh_global_start": int(r_start), "refresh_global_end": int(r_end),
        "refresh_kind": refresh_kind,
        "new_global_start": int(r_end), "new_global_end": int(window_end),
        "graph_E": int(graph_E), "graph_T_total": int(graph_T), "graph_cache_len": int(graph_cache),
        "relpos_T_total": int(relpos_T), "relpos_E": int(relpos_E),
        "relpos_T_rel": int(2 * relpos_T - 1),
        "relpos_cols_needed": int(se.needed_relpos_cols(relpos_T, relpos_E)),
        "mel_start": int(mel_start), "mel_end": int(mel_end), "sub_start": int(sub_start),
        "tail_n_mel": (int(n_mel_window_end) if is_tail else None),
    }


def make_full_plan(geom: RTSGeometry, state: RTSPlanState, *, compute_mode: str = "frozen_prefix") -> RTSCallPlan:
    q, s, e = int(geom.core_q), int(geom.refresh), geom.E
    common = _make_common_plan_fields(geom, state, is_tail=False, compute_mode=compute_mode,
                                      n_mel_window_end=None)
    if common["window_rows"] != e:
        raise RTSStateAuditError(f"full call window_rows={common['window_rows']} != E={e}")
    # hop index = number of completed non-tail calls
    anchor_after = state.anchor + q
    if not state.finished:
        validate_plan_state(geom, state, compute_mode=compute_mode)
    if compute_mode == "frozen_prefix":
        kb = kv_keep_bounds(state.past_len, q, e, geom.window)
        exp_next = _expected_past_len(geom, anchor_after)
        if kb["keep"] != exp_next:
            raise RTSStateAuditError(f"next past_len {kb['keep']} != min(anchor_after,W)={exp_next}")
        keep_lo, keep_hi, next_past = kb["lo"], kb["hi"], kb["keep"]
        dropped_tail = kb["dropped_tail_rows"]
        if dropped_tail != s:
            raise RTSStateAuditError(f"dropped tail rows {dropped_tail} != S={s}")
        cleared = 0
    else:
        keep_lo = keep_hi = None
        next_past = 0
        dropped_tail = 0
        cleared = 0
    common.update({
        "hop": int(state.n_calls),
        "anchor_after": int(anchor_after), "past_len_after": int(next_past),
        "decoded_frontier_after": int(anchor_after),
        "keep_lo": keep_lo, "keep_hi": keep_hi, "next_past_len": int(next_past),
        "dropped_tail_rows": int(dropped_tail), "cleared_cache_rows": int(cleared),
        "resumable_after": True, "finished_after": False,
    })
    return RTSCallPlan(**common)


def make_tail_plan(geom: RTSGeometry, state: RTSPlanState, n_mel: int, *,
                   compute_mode: str = "frozen_prefix") -> RTSCallPlan:
    n_mel = int(n_mel)
    if n_mel < 0:
        raise ValueError("n_mel must be >= 0")
    T_expected = int((n_mel + se.SUBSAMPLE - 1) // se.SUBSAMPLE)
    if T_expected <= state.decoded_frontier:
        raise RTSStateAuditError(
            f"tail call requested with nothing left: T_expected={T_expected} <= "
            f"decoded_frontier={state.decoded_frontier}")
    if state.finished or not state.resumable:
        raise StaleTailStateError("tail call requested on a finished/non-resumable RTS state")
    validate_plan_state(geom, state, compute_mode=compute_mode)
    common = _make_common_plan_fields(geom, state, is_tail=True, compute_mode=compute_mode,
                                      n_mel_window_end=n_mel)
    if common["window_end"] != T_expected:
        raise RTSStateAuditError(f"tail window end {common['window_end']} != T_expected={T_expected}")
    # window_rows <= S is valid: those mutable old-tail rows were deliberately
    # left undecoded by the preceding stable-core call and are all drained now.
    common.update({
        "hop": int(state.n_calls),
        "anchor_after": int(T_expected), "past_len_after": 0,
        "decoded_frontier_after": int(T_expected),
        "keep_lo": None, "keep_hi": None, "next_past_len": 0,
        "dropped_tail_rows": 0, "cleared_cache_rows": int(state.past_len),
        "resumable_after": False, "finished_after": True,
    })
    return RTSCallPlan(**common)


def try_plan_next(geom: RTSGeometry, state: RTSPlanState, n_mel: int, *,
                  audio_closed: bool = False, compute_mode: str = "frozen_prefix") -> Optional[RTSCallPlan]:
    """Return the next call plan (full call if its window is ready, else tail at close)."""
    if state.finished:
        if state.resumable:
            raise StaleTailStateError("finished RTS state cannot be marked resumable")
        return None
    if not state.resumable:
        raise StaleTailStateError("RTS state is non-resumable; reset() before another call")
    n_mel = int(n_mel)
    if n_mel >= se.SUBSAMPLE * (state.anchor + geom.E):
        return make_full_plan(geom, state, compute_mode=compute_mode)
    if not audio_closed:
        return None
    T_expected = int((n_mel + se.SUBSAMPLE - 1) // se.SUBSAMPLE)
    if T_expected <= state.decoded_frontier:
        return None
    return make_tail_plan(geom, state, n_mel, compute_mode=compute_mode)


def advance_state(geom: RTSGeometry, state: RTSPlanState, plan: RTSCallPlan) -> RTSPlanState:
    if plan.anchor_before != state.anchor or plan.past_len_before != state.past_len:
        raise RTSStateAuditError("plan does not belong to this RTS state")
    if plan.decoded_frontier_before != state.decoded_frontier:
        raise RTSStateAuditError("plan decoded frontier mismatch")
    new = RTSPlanState(
        anchor=int(plan.anchor_after), past_len=int(plan.past_len_after),
        decoded_frontier=int(plan.decoded_frontier_after), n_calls=int(state.n_calls) + 1,
        finished=bool(plan.finished_after), resumable=bool(plan.resumable_after),
    )
    if not new.finished:
        validate_plan_state(geom, new, compute_mode=plan.compute_mode)
    else:
        if new.resumable:
            raise StaleTailStateError("finished state cannot stay resumable")
    return new


def validate_plan(plan: RTSCallPlan, geom: RTSGeometry, state: Optional[RTSPlanState] = None) -> None:
    """Assert every geometry invariant of a plan (contiguity, cache indices, relpos, mel)."""
    q, s, e = int(geom.core_q), int(geom.refresh), geom.E
    if plan.core_q != q or plan.refresh != s or plan.E_geom != e:
        raise RTSStateAuditError("plan geometry does not match RTSGeometry")
    if plan.window_start != plan.anchor_before:
        raise RTSStateAuditError("window start must equal the frozen anchor")
    if state is not None:
        validate_plan_state(geom, state, compute_mode=plan.compute_mode)
        if plan.anchor_before != state.anchor or plan.decoded_frontier_before != state.decoded_frontier:
            raise RTSStateAuditError("plan/state mismatch")
        if not plan.is_first and plan.anchor_before <= 0:
            raise RTSStateAuditError("non-first plan with anchor<=0")
    if plan.is_tail:
        if plan.window_rows != plan.window_end - plan.anchor_before or plan.window_rows <= 0:
            raise RTSStateAuditError("tail window rows invalid")
        if plan.anchor_after != plan.window_end or plan.decoded_frontier_after != plan.window_end:
            raise RTSStateAuditError("tail plan must finish at window_end")
        if plan.resumable_after or not plan.finished_after or plan.past_len_after != 0:
            raise StaleTailStateError("tail plan must clear/mark cache non-resumable")
    else:
        if plan.window_rows != e or plan.window_end != plan.anchor_before + e:
            raise RTSStateAuditError("full plan window rows must equal E")
        if plan.anchor_after != plan.anchor_before + q:
            raise RTSStateAuditError("full plan anchor must advance by Q")
        if plan.decoded_frontier_after != plan.anchor_after:
            raise RTSStateAuditError("non-tail decoded frontier must equal the advanced anchor P+Q")
        if plan.finished_after or not plan.resumable_after:
            raise RTSStateAuditError("full plan must remain active/resumable")
    exp_dec_end = plan.window_rows if plan.is_tail else q
    if plan.decode_rel_start != 0 or plan.decode_rel_end != exp_dec_end:
        raise RTSStateAuditError(
            "decode rows must be stable core [0,Q) non-tail and all remaining [0,window_rows) on tail")
    if plan.decode_global_start != plan.anchor_before:
        raise RTSStateAuditError("decode global start must equal anchor P")
    exp_dec_global_end = plan.window_end if plan.is_tail else plan.anchor_after
    if plan.decode_global_end != exp_dec_global_end or plan.decode_global_end <= plan.decode_global_start:
        raise RTSStateAuditError("decode global end mismatch/empty")
    if plan.decode_global_start != plan.decoded_frontier_before:
        raise RTSStateAuditError("decode rows must start at the decoded frontier (no gaps/dupes)")
    # No arbitrary sparse visited frames: refresh and new spans are contiguous and cover the window.
    if s > 0:
        exp_refresh_end = min(plan.anchor_before + s, plan.window_end)
        if plan.refresh_global_start != plan.anchor_before or plan.refresh_global_end != exp_refresh_end:
            raise RTSStateAuditError("refresh span must be contiguous [anchor,min(anchor+S,window_end))")
        if plan.new_global_start != plan.refresh_global_end or plan.new_global_end != plan.window_end:
            raise RTSStateAuditError("new frames span must be contiguous [refresh_end, window_end)")
    else:
        if plan.refresh_global_start != plan.refresh_global_end or plan.new_global_start != plan.anchor_before:
            raise RTSStateAuditError("S=0 raw geometry cannot declare a refresh span")
    if plan.compute_mode == "full_refresh":
        if plan.refresh_kind != "full_prefix_rebuild":
            raise RTSStateAuditError("full_refresh plans must carry refresh_kind='full_prefix_rebuild'")
    else:
        exp_kind = "none" if s == 0 else ("initial_context" if plan.is_first else "old_tail_refresh")
        if plan.refresh_kind != exp_kind:
            raise RTSStateAuditError(f"refresh_kind={plan.refresh_kind!r} expected {exp_kind!r}")
    if plan.compute_mode == "frozen_prefix":
        if plan.graph_cache_len != plan.past_len_before:
            raise RTSStateAuditError("graph cache_len must equal past_len_before")
        if plan.graph_E != plan.window_rows or plan.graph_T_total != plan.past_len_before + plan.window_rows:
            raise RTSStateAuditError("frozen-prefix graph E/T_total mismatch")
        if not plan.is_tail:
            kb = kv_keep_bounds(plan.past_len_before, q, plan.graph_E, geom.window)
            if (plan.keep_lo, plan.keep_hi, plan.next_past_len) != (kb["lo"], kb["hi"], kb["keep"]):
                raise RTSStateAuditError("keep bounds mismatch")
            if plan.dropped_tail_rows != kb["dropped_tail_rows"] or plan.dropped_tail_rows != s:
                raise RTSStateAuditError("dropped tail rows must equal the contiguous refresh count S")
            if plan.next_past_len != plan.past_len_after:
                raise RTSStateAuditError("past_len_after mismatch")
        else:
            if plan.keep_lo is not None or plan.keep_hi is not None or plan.cleared_cache_rows != plan.past_len_before:
                raise RTSStateAuditError("tail plan cache clearing mismatch")
    elif plan.compute_mode == "full_refresh":
        if plan.graph_cache_len != 0 or plan.graph_E != plan.window_end or plan.graph_T_total != plan.window_end:
            raise RTSStateAuditError("full-refresh call must encode the whole prefix from cache_len=0")
        if plan.keep_lo is not None or plan.keep_hi is not None or plan.past_len_before != 0 or plan.past_len_after != 0:
            raise RTSStateAuditError("full-refresh plan cannot carry cache bounds")
    else:
        raise RTSStateAuditError(f"unknown compute_mode {plan.compute_mode!r}")
    exp_sub = 0 if (plan.compute_mode == "full_refresh" or plan.anchor_before == 0) else 1
    exp_mel_start = 0 if (plan.compute_mode == "full_refresh" or plan.anchor_before == 0) else se.SUBSAMPLE * plan.anchor_before - se.SUBSAMPLE
    if plan.sub_start != exp_sub or plan.mel_start != exp_mel_start:
        raise RTSStateAuditError("sub_start/mel_start mismatch")
    if plan.is_tail:
        if plan.tail_n_mel is None or plan.mel_end != plan.tail_n_mel:
            raise RTSStateAuditError("tail mel_end must equal n_mel")
    else:
        if plan.mel_end != se.SUBSAMPLE * plan.window_end or plan.tail_n_mel is not None:
            raise RTSStateAuditError("full call mel_end must equal 8*window_end")
    exp_ge = int(math.ceil((plan.mel_end - plan.mel_start) / float(se.SUBSAMPLE))) - plan.sub_start
    if exp_ge != plan.graph_E:
        raise RTSStateAuditError(f"mel window yields E={exp_ge} but graph_E={plan.graph_E}")
    if plan.relpos_T_total != plan.graph_T_total or plan.relpos_E != plan.graph_E:
        raise RTSStateAuditError("relpos geometry mismatch")
    if plan.relpos_T_rel != 2 * plan.relpos_T_total - 1:
        raise RTSStateAuditError("relpos T_rel mismatch")
    if plan.relpos_cols_needed != se.needed_relpos_cols(plan.relpos_T_total, plan.relpos_E):
        raise RTSStateAuditError("relpos used columns mismatch")


def simulate_rts_transitions(geom: RTSGeometry, total_mel: int, *, feed_step_mel: int = 10,
                             compute_mode: str = "frozen_prefix") -> dict:
    """Detailed pure state-transition harness over a paced-style feed schedule.

    Uses the same endpoint union as paced.run_paced_utterance (10-mel regular feeds
    + exact hop boundaries from extra_feed_frames) and advances plans with no encoder.
    """
    total = int(total_mel)
    if total < 0:
        raise ValueError("total_mel must be >= 0")
    step = max(1, int(feed_step_mel))
    endpoints = set(range(step, total, step))
    if total:
        endpoints.add(total)
    endpoints.update(extra_feed_frames(geom, total))
    state = RTSPlanState()
    plans: list[RTSCallPlan] = []
    feed_events: list[dict] = []
    n_mel_now = 0
    for end in sorted(e for e in endpoints if 0 < e <= total):
        n_mel_now = int(end)
        fired = []
        while True:
            plan = try_plan_next(geom, state, n_mel_now, audio_closed=False, compute_mode=compute_mode)
            if plan is None:
                break
            if plan.is_tail:
                raise RTSStateAuditError("tail plan fired before audio close")
            validate_plan(plan, geom, state)
            state = advance_state(geom, state, plan)
            plans.append(plan)
            fired.append(plan.hop)
        feed_events.append({"frame_end": int(end), "hops_fired": fired,
                            "anchor": state.anchor, "past_len": state.past_len,
                            "decoded_frontier": state.decoded_frontier})
    # audio closes: finish drains any full call that became ready with the last feed, then one tail call
    while True:
        plan = try_plan_next(geom, state, n_mel_now, audio_closed=True, compute_mode=compute_mode)
        if plan is None:
            break
        validate_plan(plan, geom, state)
        state = advance_state(geom, state, plan)
        plans.append(plan)
        if plan.is_tail:
            break
    T_expected = int((n_mel_now + se.SUBSAMPLE - 1) // se.SUBSAMPLE) if n_mel_now > 0 else 0
    if state.decoded_frontier != T_expected:
        raise RTSStateAuditError(
            f"simulation decoded frontier {state.decoded_frontier} != T_expected {T_expected}")
    if not state.finished:
        # Only an empty utterance or an exact S=0 boundary can finish without a
        # tail call.  S>0 always leaves mutable lookahead for the tail to drain.
        state = RTSPlanState(anchor=state.anchor, past_len=state.past_len,
                             decoded_frontier=state.decoded_frontier, n_calls=state.n_calls,
                             finished=True, resumable=False)
    return {"geometry": geom.as_dict(), "total_mel": total, "T_expected": T_expected,
            "feed_events": feed_events, "plans": plans, "final_state": state,
            "n_full_calls": sum(1 for p in plans if not p.is_tail),
            "n_tail_calls": sum(1 for p in plans if p.is_tail),
            "n_hops": len(plans)}


# ---------------------------------------------------------------------------
# cache rewind helpers, state digests, transition audit (control D)
# ---------------------------------------------------------------------------
def _array_digest_update(h, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr)
    h.update(f"|shape={a.shape}|dtype={a.dtype.str}|".encode("ascii"))
    h.update(a.tobytes(order="C"))


def state_digest(*, anchor: int, past_len: int, conv_state: dict, past_key: dict,
                 past_value: dict, decoded_frontier: Optional[int] = None,
                 n_calls: Optional[int] = None) -> str:
    h = hashlib.sha256()
    header = {"anchor": int(anchor), "past_len": int(past_len),
              "decoded_frontier": (None if decoded_frontier is None else int(decoded_frontier)),
              "n_calls": (None if n_calls is None else int(n_calls))}
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    for k in range(se.NL):
        _array_digest_update(h, conv_state[f"conv_state_{k}"])
        _array_digest_update(h, past_key[f"past_key_{k}"])
        _array_digest_update(h, past_value[f"past_value_{k}"])
    return h.hexdigest()


def empty_kv_state() -> tuple[dict, dict]:
    pk = {f"past_key_{k}": np.zeros((1, 8, 128, 0), dtype=np.float32) for k in range(se.NL)}
    pv = {f"past_value_{k}": np.zeros((1, 8, 0, 128), dtype=np.float32) for k in range(se.NL)}
    return pk, pv


def zero_conv_state() -> dict:
    return {f"conv_state_{k}": np.zeros((1, se.ENC_DIM, 4), dtype=np.float32) for k in range(se.NL)}


def validate_past_state(conv_state: dict, past_key: dict, past_value: dict, *, past_len: int,
                        anchor: int, window: Optional[int]) -> dict:
    exp_past = _expected_past_len_by_window(anchor, window)
    if int(past_len) != exp_past:
        raise StaleTailStateError(
            f"past_len={past_len} != expected {exp_past} (anchor={anchor}, W={window}); "
            "stale or extra tail rows must never be carried as the frozen prefix")
    if len(conv_state) != se.NL or len(past_key) != se.NL or len(past_value) != se.NL:
        raise RTSStateAuditError("state dicts must contain exactly 24 layers")
    for k in range(se.NL):
        c = conv_state[f"conv_state_{k}"]
        pk = past_key[f"past_key_{k}"]
        pv = past_value[f"past_value_{k}"]
        if tuple(c.shape) != (1, se.ENC_DIM, 4):
            raise RTSStateAuditError(f"conv_state_{k} shape {c.shape} != (1,1024,4)")
        if tuple(pk.shape) != (1, 8, 128, int(past_len)):
            raise RTSStateAuditError(f"past_key_{k} shape {pk.shape} != (1,8,128,{past_len})")
        if tuple(pv.shape) != (1, 8, int(past_len), 128):
            raise RTSStateAuditError(f"past_value_{k} shape {pv.shape} != (1,8,{past_len},128)")
    return {"anchor": int(anchor), "past_len": int(past_len),
            "global_start": int(anchor) - int(past_len), "global_end": int(anchor),
            "shape_ok": True}


def _expected_past_len_by_window(anchor: int, window: Optional[int]) -> int:
    a = int(anchor)
    return a if window is None else min(a, int(window))


def extract_next_past(present_key: dict, present_value: dict, *, past_len: int, core_q: int,
                      E: int, window: Optional[int]) -> tuple[dict, dict, dict]:
    """Slice new frozen-prefix KV from present outputs; never keeps the trailing S rows."""
    kb = kv_keep_bounds(past_len, core_q, E, window)
    lo, hi, keep = kb["lo"], kb["hi"], kb["keep"]
    total = int(past_len) + int(E)
    new_k, new_v = {}, {}
    for k in range(se.NL):
        pk = present_key[f"present_key_{k}"]
        pv = present_value[f"present_value_{k}"]
        if tuple(pk.shape) != (1, 8, 128, total):
            raise RTSStateAuditError(f"present_key_{k} shape {pk.shape} != (1,8,128,{total})")
        if tuple(pv.shape) != (1, 8, total, 128):
            raise RTSStateAuditError(f"present_value_{k} shape {pv.shape} != (1,8,{total},128)")
        new_k[f"past_key_{k}"] = np.array(pk[:, :, :, lo:hi], dtype=np.float32, order="C", copy=True)
        new_v[f"past_value_{k}"] = np.array(pv[:, :, lo:hi, :], dtype=np.float32, order="C", copy=True)
        if new_k[f"past_key_{k}"].shape != (1, 8, 128, keep) or new_v[f"past_value_{k}"].shape != (1, 8, keep, 128):
            raise RTSStateAuditError(f"next past shape mismatch at layer {k}")
    return new_k, new_v, kb


def audit_transition(geom: RTSGeometry, before: RTSPlanState, plan: RTSCallPlan,
                     after: RTSPlanState, *, outputs: dict,
                     past_key_after: Optional[dict] = None,
                     past_value_after: Optional[dict] = None,
                     conv_state_after: Optional[dict] = None) -> dict:
    """Audit one completed call: shapes, keep slice, conv slice, zero stale-tail columns.

    ``outputs`` must contain present_key_k / present_value_k / conv_state_next_k / outputs.
    """
    validate_plan(plan, geom, before)
    exp_after = advance_state(geom, before, plan)
    if (after.anchor, after.past_len, after.decoded_frontier, after.n_calls, after.finished,
            after.resumable) != (exp_after.anchor, exp_after.past_len, exp_after.decoded_frontier,
                                 exp_after.n_calls, exp_after.finished, exp_after.resumable):
        raise RTSStateAuditError("after-state does not match plan transition")
    E = int(plan.graph_E)
    T_total = int(plan.graph_T_total)
    out = outputs["outputs"]
    if tuple(out.shape) != (1, se.ENC_DIM, E):
        raise RTSStateAuditError(f"graph outputs shape {out.shape} != (1,1024,{E})")
    if "encoded_lengths" in outputs and int(np.asarray(outputs["encoded_lengths"]).reshape(-1)[0]) != E:
        raise RTSStateAuditError("encoded_lengths mismatch")
    if plan.compute_mode == "full_refresh":
        return {"mode": "full_refresh", "graph_E": E, "graph_T_total": T_total, "cache_used": False}
    if plan.is_tail:
        if past_key_after is not None and any(int(v.shape[-1]) != 0 for v in past_key_after.values()):
            raise StaleTailStateError("tail call left non-empty KV state that could be mistaken as refreshed")
        return {"mode": "frozen_prefix_tail", "graph_E": E, "graph_T_total": T_total,
                "cleared_cache_rows": int(plan.past_len_before), "resumable": False}
    # frozen prefix full call
    pk_present = {k: outputs[f"present_key_{k}"] for k in range(se.NL)}
    pv_present = {k: outputs[f"present_value_{k}"] for k in range(se.NL)}
    exp_k, exp_v, kb = extract_next_past(
        {f"present_key_{k}": pk_present[k] for k in range(se.NL)},
        {f"present_value_{k}": pv_present[k] for k in range(se.NL)},
        past_len=plan.past_len_before, core_q=geom.core_q, E=plan.graph_E, window=geom.window)
    if past_key_after is None or past_value_after is None or conv_state_after is None:
        raise RTSStateAuditError("audit_transition needs after-state KV/conv for full calls")
    for k in range(se.NL):
        if not np.array_equal(np.ascontiguousarray(past_key_after[f"past_key_{k}"]), exp_k[f"past_key_{k}"]):
            raise StaleTailStateError(
                f"layer {k} past_key_after is not exactly present_key[:, :, :, {kb['lo']}:{kb['hi']}] "
                "(stale tail or wrong cache indices)")
        if not np.array_equal(np.ascontiguousarray(past_value_after[f"past_value_{k}"]), exp_v[f"past_value_{k}"]):
            raise StaleTailStateError(f"layer {k} past_value_after is not exactly the kept slice")
        csn = outputs[f"conv_state_next_{k}"]
        if tuple(csn.shape) != (1, se.ENC_DIM, 4):
            raise RTSStateAuditError(f"conv_state_next_{k} shape {csn.shape} != (1,1024,4)")
        if not np.array_equal(np.ascontiguousarray(conv_state_after[f"conv_state_{k}"]),
                              np.ascontiguousarray(csn)):
            raise RTSStateAuditError(f"layer {k} conv_state_after != conv_state_next")
    return {"mode": "frozen_prefix_full", "graph_E": E, "graph_T_total": T_total,
            "keep_lo": int(kb["lo"]), "keep_hi": int(kb["hi"]), "keep": int(kb["keep"]),
            "dropped_tail_rows": int(kb["dropped_tail_rows"]),
            "dropped_oldest_rows": int(kb["dropped_oldest_rows"]),
            "next_past_global_start": int(after.anchor - after.past_len),
            "next_past_global_end": int(after.anchor), "shape_ok": True}


# ---------------------------------------------------------------------------
# word-clock commit controller (append-only committed prefix, preview tail)
# ---------------------------------------------------------------------------
@dataclass
class CommitWord:
    index: int
    tokens: list = field(default_factory=list)
    closed: bool = False
    text: str = ""

    @property
    def first_frame(self) -> int:
        return int(self.tokens[0]["frame"]) if self.tokens else -1

    @property
    def last_frame(self) -> int:
        return int(self.tokens[-1]["frame"]) if self.tokens else -1


class WordClockCommitController:
    """Commit closed words wholly inside the frozen prefix; keep the rest preview.

    A word is eligible iff it is closed (the next '▁' token started a new word, or
    EOS) and its last token frame is ``< stable_frontier_frames`` (the anchor after
    the call, i.e. the first frame of the mutable S-frame tail).  Committed words
    are append-only and contiguous; later eligible words wait behind an earlier
    preview word.  Preview tokens are never part of committed text / scored output.
    """

    def __init__(self) -> None:
        self.words: list[CommitWord] = []
        self.current: Optional[CommitWord] = None
        self.committed_word_count = 0
        self.committed_token_count = 0
        self.commit_events: list[dict] = []
        self.preview_snapshots: list[dict] = []
        self.eos_flushed = False

    def reset(self) -> None:
        self.__init__()

    def _start_word(self, piece: str, token: dict) -> None:
        w = CommitWord(index=len(self.words))
        self.words.append(w)
        self.current = w
        self._append_token(w, piece, token)

    @staticmethod
    def _append_token(w: CommitWord, piece: str, token: dict) -> None:
        w.tokens.append(token)
        w.text = "".join(str(t["piece"]) for t in w.tokens)

    def update(self, tokens: Sequence[dict], *, stable_frontier_frames: int, hop: Optional[int] = None,
               eos: bool = False) -> list[dict]:
        """Ingest newly decoded tokens and return newly committed token records."""
        if self.eos_flushed:
            raise RuntimeError("word clock already flushed at EOS")
        for tok in tokens:
            piece = str(tok["piece"])
            if piece.startswith("\u2581") or self.current is None or self.current.closed:
                if self.current is not None:
                    self.current.closed = True
                self._start_word(piece, tok)
            else:
                self._append_token(self.current, piece, tok)
        if eos:
            if self.current is not None:
                self.current.closed = True
            self.eos_flushed = True
        newly_committed: list[dict] = []
        frontier = int(stable_frontier_frames)
        while self.committed_word_count < len(self.words):
            w = self.words[self.committed_word_count]
            eligible = bool(eos) or (w.closed and w.last_frame < frontier)
            if not eligible:
                break
            for tok in w.tokens:
                newly_committed.append(tok)
            self.committed_token_count += len(w.tokens)
            self.commit_events.append({
                "word_index": int(w.index), "hop": hop, "stable_frontier_frames": frontier,
                "eos": bool(eos), "first_frame": w.first_frame, "last_frame": w.last_frame,
                "text": w.text, "n_tokens": len(w.tokens),
            })
            self.committed_word_count += 1
        preview_words = self.words[self.committed_word_count:]
        self.preview_snapshots.append({
            "hop": hop, "stable_frontier_frames": frontier, "eos": bool(eos),
            "committed_words": int(self.committed_word_count),
            "preview_words": len(preview_words),
            "preview_text": pieces_to_text([str(t["piece"]) for w in preview_words for t in w.tokens]),
            "committed_text": self.committed_text,
        })
        return newly_committed

    def flush_eos(self, *, stable_frontier_frames: int, hop: Optional[int] = None) -> list[dict]:
        return self.update([], stable_frontier_frames=stable_frontier_frames, hop=hop, eos=True)

    @property
    def committed_tokens(self) -> list[dict]:
        return [t for w in self.words[:self.committed_word_count] for t in w.tokens]

    @property
    def committed_pieces(self) -> list[str]:
        return [str(t["piece"]) for t in self.committed_tokens]

    @property
    def committed_text(self) -> str:
        return pieces_to_text(self.committed_pieces)

    @property
    def preview_tokens(self) -> list[dict]:
        return [t for w in self.words[self.committed_word_count:] for t in w.tokens]

    @property
    def preview_text(self) -> str:
        return pieces_to_text([str(t["piece"]) for t in self.preview_tokens])

    @property
    def preview_words(self) -> int:
        return len(self.words) - self.committed_word_count

    @property
    def committed_words(self) -> int:
        return int(self.committed_word_count)

    def summary(self) -> dict:
        return {
            "policy": "closed words with last_token_frame < frozen_anchor commit; earlier words preview; EOS flushes all",
            "n_words": len(self.words), "committed_words": int(self.committed_word_count),
            "preview_words": int(self.preview_words), "committed_tokens": int(self.committed_token_count),
            "commit_events": list(self.commit_events),
            "preview_snapshots": list(self.preview_snapshots),
            "append_only_committed_prefix": True,
        }


# ---------------------------------------------------------------------------
# RTS chunk record + encoder runner (single fused 24-layer call per hop)
# ---------------------------------------------------------------------------
@dataclass
class RTSChunkResult:
    chunk: int
    hop: int
    compute_mode: str
    is_first: bool
    is_tail: bool
    anchor_before: int
    anchor_after: int
    past_len_before: int
    past_len_after: int
    decoded_frontier_before: int
    decoded_frontier_after: int
    E_call: int
    T_new: int
    T_total: int
    core: int
    decode_global_start: int
    decode_global_end: int
    frames: np.ndarray
    window_start_mel: int
    window_end_mel: int
    window_mel: int
    sub_start: int
    audio_ready_s: float
    enc_s: float
    halo_scale: float
    relpos_T_total: int
    relpos_cols_needed: int
    keep_lo: Optional[int]
    keep_hi: Optional[int]
    dropped_tail_rows: int
    plan: dict
    state_digest_after: Optional[str]
    graph_call_index: int

    @property
    def window_start(self) -> int:
        return int(self.plan["window_start"])

    @property
    def window_end(self) -> int:
        return int(self.plan["window_end"])

    @property
    def window_rows(self) -> int:
        return int(self.plan["window_rows"])

    def to_compact(self) -> dict:
        return {
            "chunk": int(self.chunk), "hop": int(self.hop), "compute_mode": self.compute_mode,
            "is_first": bool(self.is_first), "is_tail": bool(self.is_tail),
            "anchor_before": int(self.anchor_before), "anchor_after": int(self.anchor_after),
            "past_len_before": int(self.past_len_before), "past_len_after": int(self.past_len_after),
            "decoded_frontier_before": int(self.decoded_frontier_before),
            "decoded_frontier_after": int(self.decoded_frontier_after),
            "E_call": int(self.E_call), "T_new": int(self.T_new), "T_total": int(self.T_total),
            "core": int(self.core), "decode_global_start": int(self.decode_global_start),
            "decode_global_end": int(self.decode_global_end),
            "window_start_mel": int(self.window_start_mel), "window_end_mel": int(self.window_end_mel),
            "window_mel": int(self.window_mel), "sub_start": int(self.sub_start),
            "audio_ready_s": round(float(self.audio_ready_s), 6),
            "enc_s": round(float(self.enc_s), 6), "halo_scale": float(self.halo_scale),
            "relpos_T_total": int(self.relpos_T_total),
            "relpos_cols_needed": int(self.relpos_cols_needed),
            "keep_lo": self.keep_lo, "keep_hi": self.keep_hi,
            "dropped_tail_rows": int(self.dropped_tail_rows),
            "state_digest_after": self.state_digest_after,
            "graph_call_index": int(self.graph_call_index), "plan": self.plan,
        }


def _infer_ort_session(obj) -> bool:
    try:
        import onnxruntime as ort  # local import only; no ORT at module import
        return isinstance(obj, ort.InferenceSession)
    except Exception:  # noqa: BLE001
        return False


class RTSEncoder:
    """Contiguous fused tail-refresh runner over the existing patched encoder graph.

    One ORT session, one graph call per hop, no separate refresh call.  Feeds and
    stable-core decode match ``StatefulParakeetEncoder._run_chunk`` for
    ``core_q=Q, lookahead=S, L=W, cache_window=W, mask_mode='chunk_full'``:
    non-tail calls return the FIRST Q rows ``[0,Q)`` and leave all S lookahead
    rows undecoded/mutable.  The single RTS finish tail returns all remaining
    rows ``[0,window_rows)`` (which may exceed Q, and may be <=S).  Full-refresh
    uses the same global spans ``[P,P+Q)`` and ``[P,T_expected)`` over whole-prefix
    outputs.  No TDT token rewind is implemented or implied.
    """

    def __init__(self, session, geom: RTSGeometry, *, conv_halo: str = RTS_HALO,
                 compute_mode: str = "frozen_prefix", relpos_single_max: bool = True,
                 use_iobinding: bool = True, state_audit: str = "cheap",
                 timer: Callable[[], float] = time.perf_counter,
                 post_output_hook: Optional[Callable] = None,
                 reference_hook: Optional[Callable] = None):
        if compute_mode not in ("frozen_prefix", "full_refresh"):
            raise ValueError(f"unknown compute_mode {compute_mode!r}")
        if state_audit not in ("off", "cheap", "hash"):
            raise ValueError(f"state_audit must be off|cheap|hash, got {state_audit!r}")
        self.session = session
        self.geom = geom
        self.compute_mode = compute_mode
        self.conv_halo = se.normalize_halo_mode(conv_halo)
        self.state_audit = state_audit
        self.timer = timer
        self.post_output_hook = post_output_hook
        self.reference_hook = reference_hook
        self.in_names = [i.name for i in session.get_inputs()]
        self.out_names = [o.name for o in session.get_outputs()]
        self.use_linpos = "linear_pos_0" in self.in_names
        self._has_halo_graph = "halo_scale" in self.in_names
        expected_in = 77 + (se.NL if self.use_linpos else 0) + (1 if self._has_halo_graph else 0)
        if len(self.in_names) != expected_in or len(self.out_names) != 74:
            raise RTSBoundaryError(
                f"session is not the patched combined encoder graph (got {len(self.in_names)} in / "
                f"{len(self.out_names)} out, expected {expected_in} / 74)")
        for nm in ("audio_signal", "length", "sub_start", "attn_mask", "cache_len", "outputs",
                   "encoded_lengths"):
            if nm not in self.in_names and nm not in self.out_names:
                raise RTSBoundaryError(f"session graph is missing required tensor {nm!r}")
        if self.use_linpos:
            missing = [f"linear_pos_{k}" for k in range(se.NL) if f"linear_pos_{k}" not in self.in_names]
            if missing:
                raise RTSBoundaryError(f"session graph is missing linear_pos inputs: {missing[:3]}")
        if self.conv_halo != "none" and not self._has_halo_graph and compute_mode == "frozen_prefix":
            raise ValueError(
                f"conv_halo={self.conv_halo!r} requires an encoder session built with the "
                "'conv_halo' graph option (halo_scale input)")
        self.graph_opts = tuple(getattr(session, "_frost_graph_opts", ()) or ())
        built_q = getattr(session, "_frost_core_q", None)
        if built_q is not None and int(built_q) != int(geom.core_q):
            raise ValueError(
                f"encoder session was built for lookahead_q/core_q={built_q}; RTS needs core_q="
                f"{geom.core_q} (the conv_state_next slice is [Q:Q+4])")
        self.pre_nomask = "pre_nomask" in self.graph_opts
        self.has_nomask = "nomask" in self.graph_opts
        self.left_cache = (None if geom.window is None else int(geom.window))
        self.cache_window = (None if geom.window is None else int(geom.window))
        self.core_q = int(geom.core_q)
        self.refresh = int(geom.refresh)
        self.linpos_cache = None
        self.linpos_pretransposed = False
        self._relpos_trim_enabled = False
        self._relpos_trimmer = None
        self._relpos_single_max = bool(relpos_single_max)
        self._relpos_slice_tmax: Optional[int] = None
        self._relpos_slice_cache = None
        if self.use_linpos:
            cache = getattr(session, "_frost_linpos_cache", None)
            if cache is None or not hasattr(cache, "get_with_timing"):
                raise RuntimeError(
                    "encoder session was built with the linear_pos cache graph option but carries no "
                    "LinPosCache; build it with build_encoder_session(...) and use the cached graph")
            self.linpos_cache = cache
            lp_info = next((i for i in session.get_inputs() if i.name == "linear_pos_0"), None)
            self.linpos_pretransposed = bool(lp_info is not None and len(lp_info.shape) == 4)
            cache_pt = bool(getattr(cache, "pretranspose", False))
            if cache_pt != self.linpos_pretransposed:
                raise RuntimeError(
                    "encoder graph / LinPosCache layout mismatch: graph linear_pos inputs are "
                    f"{'4-D linpos_pt' if self.linpos_pretransposed else '3-D linpos_cache'} but "
                    f"LinPosCache pretranspose={cache_pt}")
            # Never pin every warm-up T_total: keep LRU bounded (single-max holds P_Tmax by reference).
            if hasattr(cache, "set_pin_policy"):
                cache.set_pin_policy(None, None)
            self._relpos_trim_enabled = bool(self.linpos_pretransposed)
            self._relpos_trimmer = se.LinPosTrimmer() if self._relpos_trim_enabled else None
            if self._relpos_single_max:
                if not self.linpos_pretransposed:
                    raise ValueError("relpos_single_max=True requires linpos_cache+linpos_pt")
                if geom.window is None:
                    raise ValueError("relpos_single_max=True requires a bounded RTS window W")
                self._relpos_slice_tmax = int(geom.window) + geom.E
                if self._relpos_slice_tmax < se.MIN_BIT_EXACT_T_TOTAL:
                    raise ValueError(
                        f"relpos_single_max T_max={self._relpos_slice_tmax} below bit-exact floor "
                        f"{se.MIN_BIT_EXACT_T_TOTAL}")
        elif self._relpos_single_max:
            # no linpos graph: flag is inert but must not mislead
            self._relpos_single_max = False
        if compute_mode == "full_refresh":
            use_iobinding = False
        self.use_iobinding = bool(use_iobinding)
        self.io_max_keys = 2
        self._io_enabled = False
        self._io_slots: "OrderedDict[tuple, list]" = OrderedDict()
        self._io_flip = 0
        self._io_stats = {"builds": 0, "evictions": 0, "calls": 0, "plain_calls": 0, "fallback": 0}
        self._io_fallback_reason: Optional[str] = None
        if self.use_iobinding and _infer_ort_session(session):
            self._io_enabled = True
        self.reset()

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        self._conv_state = zero_conv_state()
        self._past_key, self._past_value = empty_kv_state()
        self._mel = np.zeros((se.N_MELS, 0), dtype=np.float32)
        self.n_mel = 0
        self._anchor = 0
        self._past_len = 0
        self._decoded_frontier = 0
        self._n_calls = 0
        self._finished = False
        self._resumable = True
        self._audio_closed = False
        self._chunk_index = 0
        self._graph_calls = 0
        self._separate_refresh_calls = 0
        self.chunks: list[RTSChunkResult] = []
        self.hop_records: list[dict] = []
        self._digest_history: list[dict] = []
        self._last_call_info: Optional[dict] = None
        # _relpos_slice_cache / _relpos_trimmer intentionally persist across utterances

    def plan_state(self) -> RTSPlanState:
        return RTSPlanState(anchor=int(self._anchor), past_len=int(self._past_len),
                            decoded_frontier=int(self._decoded_frontier), n_calls=int(self._n_calls),
                            finished=bool(self._finished), resumable=bool(self._resumable))

    def state_summary(self, *, include_digest: bool = True) -> dict:
        st = self.plan_state()
        out = st.as_dict()
        out.update({
            "n_mel": int(self.n_mel), "T_expected": int((self.n_mel + se.SUBSAMPLE - 1) // se.SUBSAMPLE),
            "compute_mode": self.compute_mode, "geometry": self.geom.as_dict(),
            "graph_calls": int(self._graph_calls), "separate_refresh_calls": int(self._separate_refresh_calls),
            "n_chunks": len(self.chunks), "past_global_start": int(self._anchor - self._past_len),
            "past_global_end": int(self._anchor),
            "past_key_width": (int(self._past_key["past_key_0"].shape[-1]) if self._past_key else None),
        })
        if include_digest and self.compute_mode == "frozen_prefix":
            out["state_digest"] = state_digest(
                anchor=self._anchor, past_len=self._past_len, conv_state=self._conv_state,
                past_key=self._past_key, past_value=self._past_value,
                decoded_frontier=self._decoded_frontier, n_calls=self._n_calls)
        return out

    def _state_digest_now(self) -> str:
        return state_digest(anchor=self._anchor, past_len=self._past_len, conv_state=self._conv_state,
                            past_key=self._past_key, past_value=self._past_value,
                            decoded_frontier=self._decoded_frontier, n_calls=self._n_calls)

    # -- relpos feeds (matches StatefulParakeetEncoder / single_shot_encode) --
    def _relpos_feeds(self, T_total: int, E: int, *, whole_window: bool = False) -> tuple[dict, float]:
        feeds: dict = {}
        if self.linpos_cache is None:
            return feeds, 0.0
        T_total, E = int(T_total), int(E)
        T_rel = 2 * T_total - 1
        want = (1, 8, 128, T_rel) if self.linpos_pretransposed else (1, T_rel, 1024)
        trimmer = self._relpos_trimmer if self._relpos_trim_enabled else None
        lpo = None
        prefix_s = 0.0
        if whole_window:
            lpo, ds = self.linpos_cache.get_with_timing(T_total)
            prefix_s += float(ds)
            trimmer = None
        elif (self._relpos_single_max and self._relpos_slice_tmax is not None
              and se.MIN_BIT_EXACT_T_TOTAL <= T_total <= self._relpos_slice_tmax):
            if self._relpos_slice_cache is None:
                pmax, ds = self.linpos_cache.get_with_timing(self._relpos_slice_tmax)
                prefix_s += float(ds)
                self._relpos_slice_cache = se.RelPosSliceCache(pmax, max_entries=4)
            sliced, direct = self._relpos_slice_cache.get_with_status(E, T_total)
            if not direct:
                lpo = sliced
                want = (1, 8, 128, T_total + E - 1)
                trimmer = None
        if lpo is None:
            lpo, ds = self.linpos_cache.get_with_timing(T_total)
            prefix_s += float(ds)
        for k in range(se.NL):
            arr = lpo[k]
            if tuple(arr.shape) != want:
                raise RuntimeError(
                    f"linear_pos layout mismatch at layer {k}: got {arr.shape}, expected {want} "
                    f"(T_total={T_total}, linpos_pt={self.linpos_pretransposed})")
            if trimmer is not None:
                arr = trimmer.trim_array(arr, T_total, E)
            feeds[f"linear_pos_{k}"] = arr
        return feeds, prefix_s

    # -- whole-window (offline / full-refresh control) feeds ------------------
    def _build_whole_window_feeds(self, mel_prefix: np.ndarray, *, halo_scale: float = 0.0) -> tuple[dict, int, float]:
        mel = np.ascontiguousarray(np.asarray(mel_prefix, dtype=np.float32))
        if mel.ndim != 2 or mel.shape[0] != se.N_MELS or mel.shape[1] < 1:
            raise ValueError(f"mel_prefix must be [128, n>=1], got {mel.shape}")
        T_mel = int(mel.shape[1])
        E = int(math.ceil(T_mel / float(se.SUBSAMPLE)))
        audio = np.ascontiguousarray(mel[None].astype(np.float32))
        if self.pre_nomask and T_mel != int(audio.shape[2]):
            raise RuntimeError("pre_nomask graph requires length == audio width")
        feeds = {
            "audio_signal": audio,
            "length": np.array([T_mel], dtype=np.int64),
            "sub_start": np.array([0], dtype=np.int64),
            "attn_mask": np.zeros((1, 1, E, E), dtype=np.bool_),
            "cache_len": np.array(0, dtype=np.int64),
        }
        if self._has_halo_graph:
            feeds["halo_scale"] = np.array(float(halo_scale), dtype=np.float32)
        zeros_conv = zero_conv_state()
        pk, pv = empty_kv_state()
        feeds.update(zeros_conv)
        feeds.update(pk)
        feeds.update(pv)
        lp, prefix_s = self._relpos_feeds(E, E, whole_window=True)
        feeds.update(lp)
        return feeds, E, prefix_s

    def whole_window_call(self, mel_prefix: np.ndarray, *, halo_scale: float = 0.0):
        """Single-shot-style whole-prefix call: returns (outputs_dict, E, feeds)."""
        feeds, E, prefix_s = self._build_whole_window_feeds(mel_prefix, halo_scale=halo_scale)
        t0 = self.timer()
        d = self._run_graph_plain(feeds)
        self._last_whole_window_s = self.timer() - t0 + prefix_s
        return d, E, feeds

    def _run_graph_plain(self, feeds: dict) -> dict:
        outs = self.session.run(None, feeds)
        if isinstance(outs, dict):
            d = dict(outs)
        else:
            if len(outs) != len(self.out_names):
                raise RTSBoundaryError(f"session returned {len(outs)} outputs, expected {len(self.out_names)}")
            d = dict(zip(self.out_names, outs))
        return d

    # -- frozen-prefix feeds --------------------------------------------------
    def _halo_scale_for_plan(self, plan: RTSCallPlan) -> float:
        if not self._has_halo_graph:
            return 0.0
        mode = self.conv_halo
        if mode == "mean":
            return 1.0
        if mode == "mean_tailgate":
            return 0.0 if plan.is_tail else 1.0
        return 0.0

    def _build_frozen_feeds(self, plan: RTSCallPlan) -> tuple[dict, float]:
        if self.compute_mode != "frozen_prefix":
            raise RTSBoundaryError("frozen feeds requested on a full_refresh encoder")
        lo = int(plan.mel_start)
        hi = int(plan.mel_end)
        if lo < 0 or hi > self.n_mel or hi <= lo:
            raise RTSBoundaryError(
                f"mel window [{lo},{hi}) outside buffered mel [0,{self.n_mel})")
        window = np.ascontiguousarray(self._mel[:, lo:hi])
        audio = np.ascontiguousarray(window[None].astype(np.float32))
        E = int(plan.graph_E)
        past_len = int(plan.past_len_before)
        T_total = int(plan.graph_T_total)
        mask = se.make_attn_mask(E, past_len, self.left_cache, "chunk_full")
        if self.has_nomask and bool(mask.any()):
            raise RTSBoundaryError(
                "nomask graph received a non-trivial attn_mask (L=W bounds must imply all-False)")
        length_arr = np.array([window.shape[1]], dtype=np.int64)
        if self.pre_nomask and int(length_arr[0]) != int(audio.shape[2]):
            raise RuntimeError("pre_nomask graph requires length == audio width")
        feeds = {
            "audio_signal": audio,
            "length": length_arr,
            "sub_start": np.array([int(plan.sub_start)], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),
        }
        if self._has_halo_graph:
            feeds["halo_scale"] = np.array(self._halo_scale_for_plan(plan), dtype=np.float32)
        feeds.update(self._conv_state)
        feeds.update(self._past_key)
        feeds.update(self._past_value)
        lp, prefix_s = self._relpos_feeds(T_total, E, whole_window=False)
        feeds.update(lp)
        return feeds, prefix_s

    # -- IOBinding (real ORT frozen-prefix path; mirrors StatefulParakeetEncoder) --
    def _io_output_spec(self, name: str, E: int, T_total: int):
        if name == "outputs":
            return [1, se.ENC_DIM, int(E)]
        if name == "encoded_lengths":
            return [1]
        if name.startswith("conv_state_next_"):
            return [1, se.ENC_DIM, max(0, min(4, int(E) + 4 - int(self.core_q)))]
        if name.startswith("present_key_"):
            return [1, 8, 128, int(T_total)]
        if name.startswith("present_value_"):
            return [1, 8, int(T_total), 128]
        raise ValueError(f"unexpected encoder output {name!r}")

    def _io_make_slot(self, E: int, T_total: int, ort):
        dt_map = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}
        dt_by_name = {o.name: dt_map[o.type] for o in self.session.get_outputs()}
        io = self.session.io_binding()
        ovals = OrderedDict()
        for nm in self.out_names:
            shape = self._io_output_spec(nm, E, T_total)
            ov = ort.OrtValue.ortvalue_from_shape_and_type(shape, dt_by_name[nm])
            io.bind_ortvalue_output(nm, ov)
            ovals[nm] = ov
        return {"io": io, "ovals": ovals}

    def _io_get_slot(self, E: int, T_total: int, ort):
        key = (int(E), int(T_total))
        slots = self._io_slots.get(key)
        if slots is None:
            slots = [self._io_make_slot(E, T_total, ort), self._io_make_slot(E, T_total, ort)]
            self._io_slots[key] = slots
            self._io_stats["builds"] += 2
            while len(self._io_slots) > self.io_max_keys:
                self._io_slots.popitem(last=False)
                self._io_stats["evictions"] += 1
        else:
            self._io_slots.move_to_end(key)
        return slots

    def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
        import onnxruntime as ort
        slots = self._io_get_slot(E, T_total, ort)
        slot = slots[self._io_flip & 1]
        self._io_flip ^= 1
        io = slot["io"]
        try:
            io.clear_binding_inputs()
        except Exception:  # noqa: BLE001
            io = self.session.io_binding()
            for nm, ov in slot["ovals"].items():
                io.bind_ortvalue_output(nm, ov)
            slot["io"] = io
        for nm, arr in feeds.items():
            io.bind_cpu_input(nm, arr)
        self.session.run_with_iobinding(io)
        self._io_stats["calls"] += 1
        return {nm: ov.numpy() for nm, ov in slot["ovals"].items()}

    def _run_graph(self, feeds: dict, E: int, T_total: int, *, allow_iobinding: bool) -> dict:
        if self._io_enabled and allow_iobinding and int(E) >= int(self.core_q):
            try:
                return self._io_run(feeds, E, T_total)
            except Exception as exc:  # noqa: BLE001 - safe fallback to plain run
                self._io_enabled = False
                self._io_stats["fallback"] += 1
                self._io_fallback_reason = f"{type(exc).__name__}: {exc}"
                self._io_slots.clear()
                d = self._run_graph_plain(feeds)
                self._io_stats["plain_calls"] += 1
                return d
        d = self._run_graph_plain(feeds)
        self._io_stats["plain_calls"] += 1
        return d

    # -- one plan execution ---------------------------------------------------
    def _execute_plan(self, plan: RTSCallPlan) -> RTSChunkResult:
        before = self.plan_state()
        validate_plan(plan, self.geom, before)
        if plan.is_tail and before.finished:
            raise StaleTailStateError("tail plan on finished state")
        digest_before = self._state_digest_now() if (self.state_audit == "hash" and self.compute_mode == "frozen_prefix") else None
        t0 = self.timer()
        prefix_s = 0.0
        if self.compute_mode == "frozen_prefix":
            feeds, prefix_s = self._build_frozen_feeds(plan)
            d = self._run_graph(feeds, plan.graph_E, plan.graph_T_total, allow_iobinding=True)
        else:
            mel_prefix = np.ascontiguousarray(self._mel[:, :int(plan.mel_end)])
            d, E_whole, feeds = self.whole_window_call(mel_prefix, halo_scale=0.0)
            if int(E_whole) != int(plan.graph_E):
                raise RTSStateAuditError(f"whole-window E {E_whole} != plan graph_E {plan.graph_E}")
        enc_s = self.timer() - t0
        self._graph_calls += 1
        graph_call_index = self._graph_calls
        feed_digest = None
        if self.state_audit == "hash":
            h = hashlib.sha256()
            for key in sorted(feeds.keys()):
                _array_digest_update(h, np.asarray(feeds[key]))
            feed_digest = h.hexdigest()
        if self.reference_hook is not None:
            self.reference_hook(plan, d, feeds)
        if self.post_output_hook is not None:
            self.post_output_hook(d, plan)
        out = d["outputs"]
        if tuple(out.shape) != (1, se.ENC_DIM, int(plan.graph_E)):
            raise RTSStateAuditError(
                f"encoder outputs shape {out.shape} != (1,{se.ENC_DIM},{plan.graph_E})")
        enc_len = int(np.asarray(d["encoded_lengths"]).reshape(-1)[0])
        if enc_len != int(plan.graph_E):
            raise RTSStateAuditError(f"encoded_lengths {enc_len} != graph_E {plan.graph_E}")
        if self.compute_mode == "frozen_prefix":
            out_ds, out_de = int(plan.decode_rel_start), int(plan.decode_rel_end)
        else:
            out_ds, out_de = int(plan.decode_global_start), int(plan.decode_global_end)
        frames = np.ascontiguousarray(out[0, :, out_ds:out_de].T, dtype=np.float32)
        exp_rows = int(plan.decode_global_end - plan.decode_global_start)
        if frames.shape != (exp_rows, se.ENC_DIM):
            raise RTSStateAuditError(f"decoded frames shape {frames.shape} != ({exp_rows},1024)")
        after = advance_state(self.geom, before, plan)
        digest_after = None
        if self.compute_mode == "frozen_prefix":
            if plan.is_tail:
                if self.state_audit != "off":
                    audit_transition(self.geom, before, plan, after, outputs=d)
                self._past_key, self._past_value = empty_kv_state()
                self._conv_state = zero_conv_state()
                self._anchor = int(after.anchor)
                self._past_len = 0
                self._decoded_frontier = int(after.decoded_frontier)
                self._n_calls = int(after.n_calls)
                self._finished = True
                self._resumable = False
                if self.state_audit == "hash":
                    digest_after = self._state_digest_now()
            else:
                present_k = {f"present_key_{k}": d[f"present_key_{k}"] for k in range(se.NL)}
                present_v = {f"present_value_{k}": d[f"present_value_{k}"] for k in range(se.NL)}
                new_k, new_v, kb = extract_next_past(
                    present_k, present_v, past_len=plan.past_len_before, core_q=self.core_q,
                    E=plan.graph_E, window=self.geom.window)
                conv_next = {}
                for k in range(se.NL):
                    csn = d[f"conv_state_next_{k}"]
                    if tuple(csn.shape) != (1, se.ENC_DIM, 4):
                        raise RTSStateAuditError(f"conv_state_next_{k} shape {csn.shape} != (1,1024,4)")
                    conv_next[f"conv_state_{k}"] = np.array(csn, dtype=np.float32, order="C", copy=True)
                if self.state_audit != "off":
                    audit_transition(self.geom, before, plan, after, outputs=d,
                                     past_key_after=new_k, past_value_after=new_v,
                                     conv_state_after=conv_next)
                if int(kb["keep"]) != int(after.past_len):
                    raise RTSStateAuditError("keep does not equal next past_len")
                self._past_key, self._past_value = new_k, new_v
                self._conv_state = conv_next
                self._anchor = int(after.anchor)
                self._past_len = int(after.past_len)
                self._decoded_frontier = int(after.decoded_frontier)
                self._n_calls = int(after.n_calls)
                self._finished = False
                self._resumable = True
                if self.state_audit == "hash":
                    digest_after = self._state_digest_now()
        else:
            # full_refresh: no KV/conv reuse; cache stays empty/zero and is never claimed refreshed
            self._anchor = int(after.anchor)
            self._past_len = 0
            self._decoded_frontier = int(after.decoded_frontier)
            self._n_calls = int(after.n_calls)
            self._finished = bool(after.finished)
            self._resumable = bool(after.resumable)
            if self._finished and not self._resumable:
                self._past_key, self._past_value = empty_kv_state()
                self._conv_state = zero_conv_state()
        audio_ready_s = ((int(plan.mel_end) - 1) * se.MEL_HOP + 256) / float(se.SAMPLE_RATE)
        rec = RTSChunkResult(
            chunk=int(self._chunk_index), hop=int(plan.hop), compute_mode=self.compute_mode,
            is_first=bool(plan.is_first), is_tail=bool(plan.is_tail),
            anchor_before=int(plan.anchor_before), anchor_after=int(plan.anchor_after),
            past_len_before=int(plan.past_len_before), past_len_after=int(plan.past_len_after),
            decoded_frontier_before=int(plan.decoded_frontier_before),
            decoded_frontier_after=int(plan.decoded_frontier_after),
            E_call=int(plan.graph_E), T_new=int(plan.graph_E), T_total=int(plan.graph_T_total),
            core=int(frames.shape[0]), decode_global_start=int(plan.decode_global_start),
            decode_global_end=int(plan.decode_global_end), frames=frames,
            window_start_mel=int(plan.mel_start), window_end_mel=int(plan.mel_end),
            window_mel=int(plan.mel_end - plan.mel_start), sub_start=int(plan.sub_start),
            audio_ready_s=float(audio_ready_s), enc_s=float(enc_s),
            halo_scale=float(np.asarray(feeds.get("halo_scale", 0.0)).reshape(-1)[0]) if "halo_scale" in feeds else 0.0,
            relpos_T_total=int(plan.relpos_T_total), relpos_cols_needed=int(plan.relpos_cols_needed),
            keep_lo=plan.keep_lo, keep_hi=plan.keep_hi, dropped_tail_rows=int(plan.dropped_tail_rows),
            plan=plan.as_dict(), state_digest_after=digest_after, graph_call_index=int(graph_call_index),
        )
        self._chunk_index += 1
        self.chunks.append(rec)
        rec_hop = {"chunk": int(rec.chunk), "hop": int(rec.hop), "graph_call_index": int(graph_call_index),
                   "E_call": int(rec.E_call), "T_total": int(rec.T_total),
                   "state_digest_before": digest_before, "state_digest_after": digest_after,
                   "feed_digest": feed_digest, "frames_digest": hashlib.sha256(frames.tobytes()).hexdigest(),
                   "enc_s": round(float(enc_s), 6), "linpos_prefix_s": round(float(prefix_s), 6)}
        self.hop_records.append(rec_hop)
        self._last_call_info = {"plan": rec.plan, "after": after.as_dict(),
                                "digest_before": digest_before, "digest_after": digest_after,
                                "feed_digest": feed_digest, "frames_digest": rec_hop["frames_digest"]}
        return rec

    # -- driving API ----------------------------------------------------------
    def feed_mel(self, mel_new: np.ndarray) -> list[RTSChunkResult]:
        if self._finished:
            raise RuntimeError("RTS utterance is finished; call reset() before feeding more mel")
        mel = np.asarray(mel_new, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != se.N_MELS:
            raise ValueError(f"mel_new must be [128, n], got {mel.shape}")
        if mel.shape[1]:
            self._mel = (np.ascontiguousarray(mel) if self._mel.size == 0
                         else np.ascontiguousarray(np.concatenate([self._mel, mel], axis=1)))
            self.n_mel += int(mel.shape[1])
        out: list[RTSChunkResult] = []
        while True:
            plan = try_plan_next(self.geom, self.plan_state(), self.n_mel, audio_closed=False,
                                 compute_mode=self.compute_mode)
            if plan is None:
                break
            if plan.is_tail:
                raise RTSStateAuditError("tail plan fired before audio close")
            out.append(self._execute_plan(plan))
        return out

    def finish(self) -> list[RTSChunkResult]:
        if self._finished:
            return []
        self._audio_closed = True
        out: list[RTSChunkResult] = []
        while True:
            plan = try_plan_next(self.geom, self.plan_state(), self.n_mel, audio_closed=True,
                                 compute_mode=self.compute_mode)
            if plan is None:
                break
            out.append(self._execute_plan(plan))
            if plan.is_tail:
                break
        if not self._finished:
            # Empty audio or an exact S=0 boundary can reach T_expected without
            # a tail.  S>0 instead drains its mutable lookahead in a tail call.
            self._finished = True
            self._resumable = False
        return out

    def plan_next(self, *, audio_closed: bool = False) -> Optional[RTSCallPlan]:
        """Plan the next call; raises StaleTailStateError once finished/non-resumable."""
        if self._finished or not self._resumable:
            raise StaleTailStateError(
                "RTS state is finished/non-resumable after the tail (or finish); call reset()")
        return try_plan_next(self.geom, self.plan_state(), self.n_mel, audio_closed=audio_closed,
                             compute_mode=self.compute_mode)


# ---------------------------------------------------------------------------
# paced raw-mel adapter + per-clip evaluation (actual total RTF / paced lag)
# ---------------------------------------------------------------------------
class RTSPacedAdapter:
    """Cached raw mel -> aligned RunningNormalizer -> RTS engine -> TDT -> word-clock.

    Implements ``paced.run_paced_utterance``'s adapter contract.  Every hop runs the
    RTS engine (one fused graph call) inside ``feed``; decoder, front-end normalizer,
    and word-clock controller are all timed inside the paced work interval, so the
    timeline's ``compute_rtf`` includes the full pipeline.
    """

    def __init__(self, engine: RTSEncoder, tdt_decoder, cfg: RTSCandidate, arm: str,
                 raw_mel: np.ndarray, *, timer: Callable[[], float] = time.perf_counter):
        if arm not in ARM_ORDER:
            raise ValueError(f"unknown RTS arm {arm!r}")
        geom = geometry_for_arm(cfg, arm)
        if engine.geom != geom:
            raise ValueError(f"engine geometry {engine.geom.as_dict()} != arm geometry {geom.as_dict()}")
        if engine.compute_mode != compute_mode_for_arm(arm):
            raise ValueError(f"engine compute_mode {engine.compute_mode!r} != arm mode "
                             f"{compute_mode_for_arm(arm)!r}")
        self.engine = engine
        self.tdt_decoder = tdt_decoder
        self.cfg = cfg
        self.arm = arm
        self.geom = geom
        self.raw_mel = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
        self.timer = timer
        self.timeline = None
        self.norm = None
        self.tdt = None
        self.join_recorder = None
        self.controller = None
        self.chunks: list[RTSChunkResult] = []
        self.hop_rows: list[dict] = []
        self.hop_seq = 0
        self.frontend_s = 0.0
        self.enc_s = 0.0
        self.dec_s = 0.0
        self.controller_s = 0.0
        self._pending_frontend_s = 0.0

    def reset(self, timeline) -> None:
        self.timeline = timeline
        self.engine.reset()
        self.norm = se.RunningNormalizer()
        self.norm.set_encoder_geometry(int(self.geom.core_q), int(self.geom.refresh))
        self.tdt = se.IncrementalTDT(self.tdt_decoder, collect_join_stats=True)
        self.join_recorder = JoinStatsRecorder()
        self.join_recorder.install(self.tdt)
        self.controller = WordClockCommitController()
        self.chunks = []
        self.hop_rows = []
        self.hop_seq = 0
        self.frontend_s = 0.0
        self.enc_s = 0.0
        self.dec_s = 0.0
        self.controller_s = 0.0
        self._pending_frontend_s = 0.0

    def extra_feed_frames(self, total: int) -> list[int]:
        return extra_feed_frames(self.geom, total)

    def _consume(self, chunks: Sequence[RTSChunkResult], *, enc_outer_s: float, fe_s: float) -> None:
        fe_left = float(fe_s)
        for i, ch in enumerate(chunks):
            assert isinstance(ch, RTSChunkResult)
            enc_chunk_s = float(enc_outer_s) if i == 0 else 0.0
            enc_wall_abs = float(self.timeline.clock.now())
            t0 = self.timer()
            recs = self.tdt.feed(ch.frames)
            dec_s = float(self.timer() - t0)
            t0 = self.timer()
            committed = self.controller.update(recs, stable_frontier_frames=int(ch.anchor_after),
                                               hop=self.hop_seq, eos=False)
            ctl_s = float(self.timer() - t0)
            fe_attr = fe_left if i == 0 else 0.0
            fe_left -= fe_attr
            self.frontend_s += fe_attr
            self.enc_s += enc_chunk_s
            self.dec_s += dec_s
            self.controller_s += ctl_s
            self.chunks.append(ch)
            self.hop_rows.append({
                "hop": int(self.hop_seq), "chunk": int(ch.chunk), "arm": self.arm,
                "config": self.cfg.name, "compute_mode": ch.compute_mode,
                "anchor_before": int(ch.anchor_before), "anchor_after": int(ch.anchor_after),
                "past_len_before": int(ch.past_len_before), "past_len_after": int(ch.past_len_after),
                "decoded_frontier_before": int(ch.decoded_frontier_before),
                "decoded_frontier_after": int(ch.decoded_frontier_after),
                "decode_global_start": int(ch.decode_global_start),
                "decode_global_end": int(ch.decode_global_end),
                "E_call": int(ch.E_call), "T_total": int(ch.T_total), "core": int(ch.core),
                "is_first": bool(ch.is_first), "is_tail": bool(ch.is_tail),
                "refresh_rows": int(self.geom.refresh), "dropped_tail_rows": int(ch.dropped_tail_rows),
                "graph_calls": 1, "separate_refresh_calls": 0,
                "enc_s": round(enc_chunk_s, 6), "dec_s": round(dec_s, 6),
                "controller_s": round(ctl_s, 6), "frontend_s": round(fe_attr, 6),
                "n_tokens_decoded": len(recs), "n_tokens_committed": len(committed),
                "preview_words": int(self.controller.preview_words),
                "preview_text": self.controller.preview_text,
                "state_digest_after": ch.state_digest_after,
            })
            meta = {
                "chunk": int(ch.chunk), "kind": f"rts_{self.arm}",
                "core": int(ch.core), "T_new": int(ch.T_new), "emitted_before": int(ch.anchor_before),
                "emitted_after": int(ch.anchor_after), "audio_ready_s": float(ch.audio_ready_s),
                "enc_s": float(enc_chunk_s), "dec_s": float(dec_s + ctl_s),
                "tokens": [dict(t) for t in committed],
            }
            self.timeline.record_mtkv_tick(meta, stream="committed", enc_done_wall_s=enc_wall_abs - float(self.timeline.start_abs))
            self.hop_seq += 1

    def feed(self, raw_new: np.ndarray) -> None:
        raw = np.asarray(raw_new, dtype=np.float32)
        t0 = self.timer()
        normed = np.asarray(self.norm.update(raw), dtype=np.float32)
        fe_s = float(self.timer() - t0)
        if normed.shape[1] == 0:
            self.frontend_s += fe_s
            return
        t0 = self.timer()
        chunks = self.engine.feed_mel(normed)
        enc_outer_s = float(self.timer() - t0)
        self._consume(chunks, enc_outer_s=enc_outer_s, fe_s=fe_s)

    def finish(self) -> None:
        t0 = self.timer()
        tail_norm = np.asarray(self.norm.flush(), dtype=np.float32)
        fe_s = float(self.timer() - t0)
        chunks: list[RTSChunkResult] = []
        enc_outer_s = 0.0
        if tail_norm.shape[1]:
            t0 = self.timer()
            chunks.extend(self.engine.feed_mel(tail_norm))
            enc_outer_s += float(self.timer() - t0)
        t0 = self.timer()
        chunks.extend(self.engine.finish())
        enc_outer_s += float(self.timer() - t0)
        self._consume(chunks, enc_outer_s=enc_outer_s, fe_s=fe_s)
        # EOS flush: all remaining preview words become committed (appended at finish wall time)
        t0 = self.timer()
        frontier = int(self.engine.state_summary(include_digest=False)["decoded_frontier"])
        flushed = self.controller.flush_eos(stable_frontier_frames=frontier, hop=self.hop_seq)
        ctl_s = float(self.timer() - t0)
        self.controller_s += ctl_s
        if flushed:
            meta = {
                "chunk": int(self.chunk_index_next()), "kind": "rts_eos_flush",
                "core": 0, "T_new": 0, "emitted_before": frontier, "emitted_after": frontier,
                "audio_ready_s": None, "enc_s": 0.0, "dec_s": ctl_s,
                "tokens": [dict(t) for t in flushed],
            }
            enc_wall_abs = float(self.timeline.clock.now())
            self.timeline.record_mtkv_tick(meta, stream="committed",
                                           enc_done_wall_s=enc_wall_abs - float(self.timeline.start_abs))
        self.hop_rows.append({
            "hop": int(self.hop_seq), "chunk": -1, "arm": self.arm, "config": self.cfg.name,
            "kind": "eos_flush", "controller_s": round(ctl_s, 6),
            "n_tokens_committed": len(flushed), "preview_words_after": 0,
            "committed_text_after": self.controller.committed_text,
        })

    def chunk_index_next(self) -> int:
        return len(self.chunks) + sum(1 for h in self.hop_rows if h.get("kind") == "eos_flush")


def emitting_frame_recall(trace: Sequence[dict], teacher_frames: Sequence[int],
                          teacher_tokens: Optional[Sequence[int]] = None) -> dict:
    teacher = np.asarray(teacher_frames, dtype=np.int64).reshape(-1)
    hyp_frames = np.asarray([int(r["frame"]) for r in trace], dtype=np.int64)
    hyp_tokens = np.asarray([int(r["token"]) for r in trace], dtype=np.int64)
    teacher_set = set(int(x) for x in teacher)
    matches = sum(int(f) in teacher_set for f in hyp_frames)
    token_matches = 0
    if teacher_tokens is not None:
        tok_by_frame = {int(f): int(y) for f, y in
                        zip(teacher, np.asarray(teacher_tokens).reshape(-1))}
        token_matches = sum(tok_by_frame.get(int(f)) == int(y) for f, y in zip(hyp_frames, hyp_tokens))
    return {
        "teacher_emitting_frames": len(teacher_set), "hyp_emitting_frames": int(len(hyp_frames)),
        "matched_frames": int(matches), "matched_frame_tokens": int(token_matches),
        "recall": (matches / len(teacher_set)) if teacher_set else None,
        "token_recall": (token_matches / len(teacher_set)) if teacher_set else None,
    }


def _oasr_row(ref: str, hyp: str) -> dict:
    per = eval_contract.oasr_wer_per_utterance(str(ref), str(hyp))
    out = dict(per)
    out.update({
        "scorer": eval_contract.OASR_SCORER_NAME,
        "implementation": PRIMARY_SCORER_IMPLEMENTATION,
        "normalizer_revision": eval_contract.OASR_NORMALIZER_REVISION,
        "wer_percent": (100.0 * float(per["wer"]) if per.get("wer") is not None else None),
    })
    return out


def _trace_compact(trace: Sequence[dict]) -> list[dict]:
    return [{"index": int(t.get("index", i)), "frame": int(t["frame"]), "token": int(t["token"]),
             "piece": str(t["piece"]), "t_s": float(t.get("t_s", (int(t["frame"]) + 1) * se.FRAME_S))}
            for i, t in enumerate(trace)]


def compute_offline_reference(session, tdt_decoder, norm_mel: np.ndarray, ref: str) -> dict:
    """Stock offline reference: single_shot_encode(whole mel) + batch greedy TDT."""
    norm = np.ascontiguousarray(np.asarray(norm_mel, dtype=np.float32))
    frames = se.single_shot_encode(session, norm)
    text, joins, trace = se.batch_tdt(tdt_decoder, frames, return_trace=True)
    return {
        "text": str(text), "ref": str(ref), "n_encoder_frames": int(len(frames)),
        "n_joins": int(joins), "n_tokens": len(trace),
        "token_ids": [int(r["token"]) for r in trace],
        "emitting_frames": [int(r["frame"]) for r in trace],
        "emitting_tokens": [int(r["token"]) for r in trace],
        "trace": _trace_compact(trace),
        "oasr": _oasr_row(ref, text),
        "teacher_kind": ("single_shot_offline_encoder_same_aligned_running_mel_whole_file_"
                         "zero_pad_halo0"),
    }


def evaluate_clip_arm(engine: RTSEncoder, tdt_decoder, cfg: RTSCandidate, raw_mel: np.ndarray,
                      item: dict, arm: str, *, dataset: str = "dev_screen", clock=None,
                      timer: Callable[[], float] = time.perf_counter,
                      compute_teacher: bool = True) -> dict:
    """Paced 1x work-conserving run for one (clip, config, arm) + official OASR row."""
    if arm not in ARM_ORDER:
        raise ValueError(f"unknown arm {arm!r}")
    geom = engine.geom
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    adapter = RTSPacedAdapter(engine, tdt_decoder, cfg, arm, raw, timer=timer)
    row_id = f"{dataset}:{item['key']}:{cfg.name}:{arm}"
    trow = paced.run_paced_utterance(
        adapter, raw, key=str(item["key"]), dataset=str(dataset),
        config=f"{cfg.name}:{arm}", rate=RATE, feed_ms=FEED_MS,
        clock=clock if clock is not None else paced.MonotonicClock(),
        measurement_label="MEASURED", late_tolerance_ms=1.0,
        source_dur_s=float(item.get("dur_s") or 0.0), row_id=row_id)
    tdt = adapter.tdt
    controller = adapter.controller
    text = tdt.text
    if text != trow["committed_text"]:
        raise RuntimeError(
            f"{row_id}: adapter text {text!r} != timeline committed text {trow['committed_text']!r}")
    if pieces_to_text(controller.committed_pieces) != text:
        raise RuntimeError(f"{row_id}: word-clock committed text != append-only TDT text")
    ref = str(item.get("ref") or "")
    oasr = _oasr_row(ref, text)
    coll = collapse_fields(text)
    trace = _trace_compact(tdt.trace)
    # offline reference teacher (excluded from streaming RTF; labelled separately)
    offline = None
    emit = {"teacher_emitting_frames": 0, "hyp_emitting_frames": len(trace), "matched_frames": 0,
            "matched_frame_tokens": 0, "recall": None, "token_recall": None}
    if compute_teacher:
        norm_offline = s3.e2e.normalized_running_mel(raw, int(geom.core_q), int(geom.refresh))
        offline = compute_offline_reference(engine.session, tdt_decoder, norm_offline, ref)
        emit = emitting_frame_recall(trace, offline["emitting_frames"], offline["emitting_tokens"])
    audio_s = round(float(raw.shape[1]) * MEL_FRAME_S, 4)
    token_lags = [round(float(t["lag_s"]), 6) for t in trow["committed_tokens"]]
    lag_stats = numeric_stats(token_lags, digits=6)
    latency = {
        "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
        "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "lag_definition": WORK_CONSERVING_LAG_DEF,
        "wall_lag_p50_s": lag_stats["p50"], "wall_lag_p95_s": lag_stats["p95"],
        "wall_lag_max_s": lag_stats["max"], "model_clock_lag_s": lag_stats,
        "ttft_s": trow["TTFT_wall_s"], "eos_finalize_s": trow["eos_finalize_s"],
        "late_feed_count": int(trow["late_feed_count"]),
        "max_feed_lateness_s": round(float(trow["max_feed_lateness_s"]), 6),
        "fell_behind_audio": bool(trow["fell_behind_audio"]),
        "n_tokens": len(token_lags), "token_lags_s": token_lags,
        "n_feed_events": len(trow["feeds"]),
    }
    hops = adapter.hop_rows
    hop_enc = [float(h.get("enc_s") or 0.0) for h in hops if "enc_s" in h]
    hop_enc_ms = [round(1000.0 * v, 4) for v in hop_enc]
    enc_call_stats = numeric_stats(hop_enc_ms, digits=3)
    compute_s = float(trow["compute_s"])
    enc_s = float(adapter.enc_s)
    dec_s = float(adapter.dec_s)
    frontend_s = float(adapter.frontend_s)
    controller_s = float(adapter.controller_s)
    other_s = max(0.0, compute_s - (enc_s + dec_s + frontend_s + controller_s))
    n_graph_calls = int(engine._graph_calls)
    n_hops = len(adapter.chunks)
    row = {
        "row_id": row_id, "dataset": str(dataset), "key": str(item["key"]),
        "set": item.get("set"), "idx": item.get("idx"), "group": item.get("group"),
        "config": cfg.name, "arm": arm, "role": ARM_ROLES[arm], "arm_label": ARM_LABELS[arm],
        "runtime_eligible": bool(arm == ARM_RTS),
        "control_only": bool(arm != ARM_RTS),
        "geometry": geom.as_dict(), "conv_halo": engine.conv_halo,
        "compute_mode": engine.compute_mode,
        "ref": ref, "hypothesis": str(text), "committed_text": str(text),
        "committed_ids": [int(t["token"]) for t in tdt.trace],
        "committed_pieces": [str(t["piece"]) for t in tdt.trace],
        "trace": trace, "n_committed_tokens": len(trace),
        "oasr": oasr, "oasr_wer_percent": oasr["wer_percent"],
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "audio_s": audio_s, "raw_mel_frames": int(raw.shape[1]),
        "source_dur_s": round(float(item.get("dur_s") or 0.0), 4),
        "T_expected": int((raw.shape[1] + se.SUBSAMPLE - 1) // se.SUBSAMPLE),
        "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
        "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "stream_time_measured": True, "latency": latency, "latency_reason": None,
        "compute_s": round(compute_s, 6), "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
        "frontend_s": round(frontend_s, 6), "controller_s": round(controller_s, 6),
        "other_python_s": round(other_s, 6),
        "compute_rtf": round(compute_s / audio_s, 6) if audio_s > 0 else None,
        "enc_rtf": round(enc_s / audio_s, 6) if audio_s > 0 else None,
        "dec_rtf": round(dec_s / audio_s, 6) if audio_s > 0 else None,
        "frontend_rtf": round(frontend_s / audio_s, 6) if audio_s > 0 else None,
        "controller_rtf": round(controller_s / audio_s, 6) if audio_s > 0 else None,
        "other_python_rtf": round(other_s / audio_s, 6) if audio_s > 0 else None,
        "e2e_rtf": round(float(trow["e2e_rtf"]), 6), "wall_s": round(float(trow["wall_s"]), 6),
        "compute_time_kind": "WORK_CONSERVING_1X_STREAM_CLOCK_COMPUTE_WORK",
        "compute_rtf_includes": ["frontend_normalizer", "single_fused_encoder_call_including_tail_refresh",
                                 "tdt_decoder", "word_clock_controller", "python_adapter_overhead"],
        "n_hops": n_hops, "n_full_hops": sum(1 for c in adapter.chunks if not c.is_tail),
        "n_tail_hops": sum(1 for c in adapter.chunks if c.is_tail),
        "n_graph_calls": n_graph_calls, "separate_refresh_calls": int(engine._separate_refresh_calls),
        "refresh_rows_per_hop": int(geom.refresh),
        "fused_single_call": bool(n_hops > 0 and n_graph_calls == n_hops and engine._separate_refresh_calls == 0),
        "graph_calls_per_hop_exact_one": bool(n_graph_calls == n_hops),
        "hops": hops, "hop_enc_ms_list": hop_enc_ms, "enc_call_ms_stats": enc_call_stats,
        "n_joins": int(adapter.join_recorder.n_joins),
        "n_blank_joins": int(adapter.join_recorder.n_blank),
        "blank_rate": adapter.join_recorder.blank_rate,
        "duration_hist": [int(x) for x in adapter.join_recorder.duration_hist],
        "duration_hist_normalized": adapter.join_recorder.duration_hist_normalized(),
        "empty": bool(coll["empty"]), "loop_4gram": bool(coll["loop_4gram"]),
        "collapsed": bool(coll["collapsed"]), "collapse_reasons": list(coll["collapse_reasons"]),
        "emitting_frame": emit, "emitting_frame_recall": emit["recall"],
        "emitting_frame_token_recall": emit["token_recall"],
        "offline_reference": offline,
        "commit_clock": controller.summary(),
        "iobinding": dict(engine._io_stats),
        "teacher_compute_excluded_from_runtime_rtf": True,
        "measurement_label": "MEASURED",
    }
    return row


# ---------------------------------------------------------------------------
# artifact loading + Step-1 advisory gate + Step-3 measured timing gate
# ---------------------------------------------------------------------------
def load_json_artifact(path: str | Path) -> tuple[Optional[dict], dict]:
    p = Path(path)
    meta = {"path": str(p), "exists": bool(p.exists()), "sha256": None, "size_bytes": None,
            "error": None, "loaded": False}
    if not p.exists():
        meta["error"] = "file not found"
        return None, meta
    try:
        raw = p.read_bytes()
        meta["sha256"] = sha256_bytes(raw)
        meta["size_bytes"] = len(raw)
        payload = json.loads(raw.decode("utf-8"))
        meta["loaded"] = True
        return payload, meta
    except Exception as exc:  # noqa: BLE001
        meta["error"] = f"{type(exc).__name__}: {exc}"
        return None, meta


def evaluate_step1_advisory(step1_payload: Optional[dict], *, source_meta: Optional[dict] = None) -> dict:
    """Step-1 4.5% replay unlock is ADVISORY ONLY and is never a hard veto.

    User directive: 5.538% still has potential; RTS proceeds subject to measured
    Step-3 timing fit + graph control + dev-screen gates.
    """
    out = {
        "policy": "ADVISORY_NOT_HARD_VETO", "advisory_only": True, "hard_veto": False,
        "blocks_rts": False, "advisory_threshold_percent": STEP1_ADVISORY_UNLOCK_PERCENT,
        "metric": eval_contract.OASR_SCORER_NAME,
        "source": source_meta,
        "note": ("Step-1 <=4.5% replay unlock is ADVISORY, not a hard veto: 5.538% still has "
                 "potential.  RTS is gated by measured Step-3 timing, graph controls and "
                 "dev_screen evidence, never vetoed by this advisory number."),
    }
    if not isinstance(step1_payload, dict):
        out.update({"available": False, "step1_mid_hr_subset_oasr_wer_percent": None,
                    "step1_all_configs_oasr_wer_percent": None, "meets_advisory_4_5": None,
                    "reason": "Step-1 replay artifact unavailable; advisory only, no veto"})
        return out
    rb = step1_payload.get("rebaseline") or {}
    mid = rb.get("step1_mid_hr_subset") or {}
    allc = rb.get("all_configs") or {}
    wer = mid.get("oasr_final_committed_wer_percent")
    wer_all = allc.get("oasr_final_committed_wer_percent")
    meets = None
    if wer is not None:
        meets = bool(float(wer) <= float(STEP1_ADVISORY_UNLOCK_PERCENT))
    out.update({
        "available": True,
        "step1_mid_hr_subset_oasr_wer_percent": wer,
        "step1_all_configs_oasr_wer_percent": wer_all,
        "meets_advisory_4_5": meets,
        "step1_measurement_label": step1_payload.get("measurement_label"),
        "step1_experiment_id": step1_payload.get("experiment_id"),
        "reason": ("advisory only; Step-1 OASR final committed WER recorded but never vetoes RTS"),
    })
    return out


def _recompute_timing_fit(q: int, p50_ms: float, p95_ms: Optional[float], overhead_rtf: float) -> dict:
    hop_s = int(q) * se.FRAME_S
    enc50 = (float(p50_ms) / 1000.0) / hop_s
    enc95 = ((float(p95_ms) / 1000.0) / hop_s) if p95_ms is not None else None
    proj50 = enc50 + float(overhead_rtf)
    proj95 = (enc95 + float(overhead_rtf)) if enc95 is not None else None
    lag_lb = hop_s + float(p50_ms) / 1000.0 + float(overhead_rtf) * hop_s
    rtf_fit = bool(proj50 <= HARD_COMPUTE_RTF)
    lag_fit = bool(lag_lb <= HARD_WALL_LAG_MAX_S)
    verdict = ("FIT" if (rtf_fit and lag_fit) else
               ("RTF_FIT_LAG_FAIL" if rtf_fit else "FAIL"))
    return {"hop_s": round(hop_s, 4), "encoder_rtf_p50": round(enc50, 6),
            "encoder_rtf_p95": (round(enc95, 6) if enc95 is not None else None),
            "projected_compute_rtf_p50": round(proj50, 6),
            "projected_compute_rtf_p95": (round(proj95, 6) if proj95 is not None else None),
            "lag_lower_bound_s_p50": round(lag_lb, 6), "rtf_fit": rtf_fit, "lag_fit": lag_fit,
            "verdict": verdict}


def evaluate_step3_gate(step3_payload: Optional[dict], *, source_meta: Optional[dict] = None) -> dict:
    """Enable a candidate ONLY on a measured Step-3 FIT for its exact (Q, E); fail closed."""
    candidates = {}
    for name in RTS_CONFIG_ORDER:
        cfg = RTS_CONFIGS[name]
        candidates[name] = {
            "config": name, "step3_key": cfg.step3_key, "Q": int(cfg.geometry.core_q),
            "E": cfg.geometry.E, "enabled": False, "reasons": [],
            "measured_T_ms_p50": None, "measured_T_ms_p95": None, "measured_n": 0,
            "step3_verdict": None, "verdict_consistent": None, "recomputed_fit": None,
        }
    out = {
        "policy": "MEASURED_STEP3_TIMING_ONLY_NO_EXTRAPOLATION", "available": False,
        "candidates": candidates, "overall_verdict": "UNMEASURED", "blocks_candidates": True,
        "source": source_meta, "timing_complete": False, "step3_measurement_label": None,
        "required_ort_version": REQUIRED_ORT_VERSION,
    }
    if not isinstance(step3_payload, dict):
        for rec in candidates.values():
            rec["reasons"].append("Step-3 result artifact unavailable; candidates fail closed")
        return out
    timing = step3_payload.get("timing") or {}
    by_e = timing.get("by_E_ms") or {}
    verdicts = step3_payload.get("rts_timing_verdict") or {}
    overhead = verdicts.get("overhead_rtf")
    overhead_ok = overhead is not None and math.isfinite(float(overhead))
    complete = bool(timing.get("complete"))
    meas_ok = str(step3_payload.get("measurement_label")) == "MEASURED"
    out.update({"available": True, "timing_complete": complete,
                "step3_measurement_label": step3_payload.get("measurement_label"),
                "step3_timestamp_iso": step3_payload.get("timestamp_iso"),
                "step3_experiment_id": step3_payload.get("experiment_id"),
                "overhead_rtf": overhead,
                "overhead_rtf_source": verdicts.get("overhead_rtf_source"),
                "overhead_rtf_ok": bool(overhead_ok)})
    for name in RTS_CONFIG_ORDER:
        cfg = RTS_CONFIGS[name]
        rec = candidates[name]
        q, e = int(cfg.geometry.core_q), cfg.geometry.E
        row = by_e.get(str(e)) or {}
        p50, p95, n = row.get("p50"), row.get("p95"), int(row.get("n") or 0)
        measured = bool(p50 is not None and math.isfinite(float(p50)) and n >= 1)
        rec.update({"measured_T_ms_p50": p50, "measured_T_ms_p95": p95, "measured_n": n})
        v = verdicts.get(cfg.step3_key) or {}
        v_verdict = v.get("verdict")
        rec["step3_verdict"] = v_verdict
        reasons = rec["reasons"]
        if not meas_ok:
            reasons.append("Step-3 measurement_label is not MEASURED")
        if not complete:
            reasons.append("Step-3 timing.complete is not true")
        if not measured:
            reasons.append(f"measured Step-3 timing row E={e} is missing (no extrapolated fit allowed)")
        if not overhead_ok:
            reasons.append("Step-3 rts_timing_verdict.overhead_rtf missing/non-finite")
        if v_verdict is None:
            reasons.append("Step-3 rts_timing_verdict for this candidate is missing (fail closed)")
        consistent = None
        if measured and overhead_ok:
            recomp = _recompute_timing_fit(q, float(p50), p95, float(overhead))
            rec["recomputed_fit"] = recomp
            if v_verdict is not None:
                v_p50 = v.get("measured_T_ms_p50")
                consistent = bool(
                    v_verdict == recomp["verdict"] and v_p50 is not None
                    and abs(float(v_p50) - float(p50)) <= 1e-6)
                rec["verdict_consistent"] = consistent
                if not consistent:
                    reasons.append(
                        f"Step-3 verdict {v_verdict!r} inconsistent with measured p50={p50} "
                        f"(recomputed {recomp['verdict']!r}); fail closed")
        if v_verdict is not None and v_verdict != "FIT":
            reasons.append(f"Step-3 timing-fit verdict is {v_verdict!r}, not FIT")
        enabled = bool(meas_ok and complete and measured and overhead_ok and v_verdict == "FIT"
                       and consistent is True)
        rec["enabled"] = enabled
        if enabled:
            reasons.append(f"enabled: measured Step-3 timing FIT for E={e} (T p50={p50} ms)")
        elif not reasons:
            reasons.append("disabled: fail closed")
    enabled_names = [n for n in RTS_CONFIG_ORDER if candidates[n]["enabled"]]
    if not meas_ok or not complete:
        overall = "UNMEASURED"
    elif len(enabled_names) == 2:
        overall = "BOTH_ENABLED"
    elif enabled_names == ["rts_q5_e7"]:
        overall = "Q5_E7_ENABLED_ONLY"
    elif enabled_names == ["rts_q6_e9"]:
        overall = "Q6_E9_ENABLED_ONLY"
    else:
        overall = "NONE_ENABLED"
    out.update({"overall_verdict": overall, "blocks_candidates": len(enabled_names) == 0,
                "enabled_candidates": enabled_names})
    return out


def step3_gate_digest(step3_gate: dict) -> str:
    payload = {
        "policy": step3_gate.get("policy"), "overall_verdict": step3_gate.get("overall_verdict"),
        "timing_complete": step3_gate.get("timing_complete"),
        "overhead_rtf": step3_gate.get("overhead_rtf"),
        "source_sha256": (step3_gate.get("source") or {}).get("sha256"),
        "candidates": {
            k: {"enabled": bool(v.get("enabled")), "Q": v.get("Q"), "E": v.get("E"),
                "measured_T_ms_p50": v.get("measured_T_ms_p50"),
                "measured_T_ms_p95": v.get("measured_T_ms_p95"),
                "step3_verdict": v.get("step3_verdict"),
                "verdict_consistent": v.get("verdict_consistent")}
            for k, v in sorted((step3_gate.get("candidates") or {}).items())
        },
    }
    return sha256_json(payload)


# ---------------------------------------------------------------------------
# graph cache reuse / no large encoder serialization (control E)
# ---------------------------------------------------------------------------
def cache_dir_for_q(cache_root: str | Path, q: int) -> Path:
    return Path(cache_root) / f"q{int(q)}"


def require_cached_graph(enc_path: str | Path, cache_dir: str | Path, q: int, *,
                         graph_opts: Sequence[str] = GRAPH_OPTS, min_cache_bytes: int = 10_000_000,
                         min_linpos_bytes: int = 1_000_000) -> dict:
    """Require a pre-existing Step-3 patched-graph cache; NEVER build/serialize a large ONNX."""
    cdir = Path(cache_dir)
    cpath = se._cache_file(cdir, int(q), Path(enc_path), tuple(graph_opts))
    ppath = cpath.with_suffix(".linpos.npz")
    needs_linpos = "linpos_cache" in tuple(graph_opts)
    cache_ok = bool(cpath.exists() and cpath.stat().st_size >= int(min_cache_bytes))
    linpos_ok = bool(ppath.exists() and ppath.stat().st_size >= int(min_linpos_bytes)) if needs_linpos else True
    info = {
        "cache_dir": str(cdir), "cache_path": str(cpath), "cache_hit": cache_ok,
        "cache_bytes": (int(cpath.stat().st_size) if cpath.exists() else None),
        "linpos_cache_path": str(ppath), "linpos_hit": bool(linpos_ok and ppath.exists()),
        "linpos_bytes": (int(ppath.stat().st_size) if ppath.exists() else None),
        "graph_opts": list(graph_opts), "q": int(q),
        "large_encoder_serialization_allowed": False,
    }
    if not cache_ok or not linpos_ok:
        raise GraphCacheMissingError(
            "RTS boundary: no large encoder serialization is allowed. Pre-existing Step-3 cached "
            f"patched graph for Q={int(q)} is missing at {cpath} (cache_ok={cache_ok}, "
            f"linpos_ok={linpos_ok}, companion={ppath}). Run the Step-3 graph-control/timing "
            "phase first so the cache exists, then re-run Step 5. Step 5 will not build or "
            "serialize the ~650 MB encoder ONNX itself.")
    return info


def _snapshot_cache_dir(cache_dir: Path) -> dict:
    files = {}
    try:
        for p in sorted(Path(cache_dir).glob("*.onnx*")):
            st = p.stat()
            files[p.name] = [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        pass
    return files


# ---------------------------------------------------------------------------
# per-arm summary, controls, dev-screen selection, frozen config, fence
# ---------------------------------------------------------------------------
def _pool_oasr_counts(rows: Sequence[dict], *, key: str = "oasr") -> dict:
    totals = {k: 0 for k in ("S", "D", "I", "H", "N", "edits")}
    n_rows_with = 0
    for r in rows:
        o = r.get(key)
        if not isinstance(o, dict):
            continue
        n_rows_with += 1
        for k in totals:
            if k in o and o[k] is not None:
                totals[k] += int(o[k])
    edits = int(totals["S"] + totals["D"] + totals["I"])
    totals["edits"] = edits
    n = int(totals["N"])
    return {**totals, "n_rows_with_scores": n_rows_with,
            "pooled_wer": (edits / n) if n else None,
            "pooled_wer_percent": (100.0 * edits / n) if n else None}


def official_oasr_crosscheck(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    """Official wave17_eval_contract:oasr_wer with manifest crosscheck (pooled micro)."""
    if not refs:
        return {"available": False, "reason": "no references"}
    res = eval_contract.oasr_wer(list(refs), list(hyps), crosscheck=True)
    return {
        "available": True, "scorer": res["scorer"], "implementation": res["implementation"],
        "normalizer_revision": res["normalizer_revision"],
        "pooled_wer": res["pooled_wer"], "pooled_wer_percent": res["pooled_wer_percent"],
        "S": int(res["S"]), "D": int(res["D"]), "I": int(res["I"]), "H": int(res["H"]),
        "N": int(res["N"]), "edits": int(res["edits"]), "n_utts": int(res["n_utts"]),
        "align_manifests_crosscheck": res.get("align_manifests_crosscheck"),
        "crosscheck_match": bool((res.get("align_manifests_crosscheck") or {}).get("match", False)),
    }


def summarize_arm_rows(rows: Sequence[dict], *, arm: str, config_name: str,
                       expected_keys: Optional[Sequence[str]] = None) -> dict:
    rows = [r for r in rows if r.get("arm") == arm and r.get("config") == config_name]
    rows_sorted = sorted(rows, key=lambda r: str(r.get("key")))
    keys = [str(r.get("key")) for r in rows_sorted]
    exp_n = len(expected_keys) if expected_keys is not None else None
    exp_set = set(str(k) for k in expected_keys) if expected_keys is not None else None
    keys_ok = (exp_set is None) or (set(keys) == exp_set and len(keys) == len(exp_set))
    complete = bool(rows_sorted) and keys_ok and len(set(keys)) == len(keys) and (exp_n is None or len(rows_sorted) == exp_n)
    all_paced = all(bool(r.get("paced")) and r.get("alignment_clock") == "model_clock"
                    and bool(r.get("stream_time_measured")) for r in rows_sorted) and bool(rows_sorted)
    oasr_pool = _pool_oasr_counts(rows_sorted, key="oasr")
    refs = [str(r.get("ref") or "") for r in rows_sorted]
    hyps = [str(r.get("hypothesis") or r.get("committed_text") or "") for r in rows_sorted]
    official = None
    if rows_sorted and oasr_pool["N"] > 0:
        official = official_oasr_crosscheck(refs, hyps)
        match = bool(
            official["S"] == oasr_pool["S"] and official["D"] == oasr_pool["D"]
            and official["I"] == oasr_pool["I"] and official["H"] == oasr_pool["H"]
            and official["N"] == oasr_pool["N"] and official["edits"] == oasr_pool["edits"]
            and official["crosscheck_match"])
        official["row_counts_match_official_crosscheck"] = match
        if not match:
            raise Step5Error(
                f"official OASR crosscheck mismatch for {config_name}:{arm}: rows {oasr_pool} vs {official}")
    off_rows = [r["offline_reference"]["oasr"] for r in rows_sorted
                if isinstance(r.get("offline_reference"), dict) and isinstance(r["offline_reference"].get("oasr"), dict)]
    offline = None
    if off_rows:
        tmp_rows = [{"oasr": o} for o in off_rows]
        offline = _pool_oasr_counts(tmp_rows, key="oasr")
    audio = sum(float(r.get("audio_s") or 0.0) for r in rows_sorted)
    comp_s = sum(float(r.get("compute_s") or 0.0) for r in rows_sorted)
    enc_s = sum(float(r.get("enc_s") or 0.0) for r in rows_sorted)
    dec_s = sum(float(r.get("dec_s") or 0.0) for r in rows_sorted)
    fe_s = sum(float(r.get("frontend_s") or 0.0) for r in rows_sorted)
    ctl_s = sum(float(r.get("controller_s") or 0.0) for r in rows_sorted)
    other_s = sum(float(r.get("other_python_s") or 0.0) for r in rows_sorted)
    lat_rows = [r.get("latency") or {} for r in rows_sorted if r.get("paced")]
    lags = [float(x) for lr in lat_rows for x in (lr.get("token_lags_s") or [])]
    lag_stats = numeric_stats(lags, digits=6)
    per_row_rtf = [float(r["compute_rtf"]) for r in rows_sorted if r.get("compute_rtf") is not None]
    per_row_p50 = [float((r.get("latency") or {}).get("wall_lag_p50_s")) for r in rows_sorted
                   if (r.get("latency") or {}).get("wall_lag_p50_s") is not None]
    per_row_p95 = [float((r.get("latency") or {}).get("wall_lag_p95_s")) for r in rows_sorted
                   if (r.get("latency") or {}).get("wall_lag_p95_s") is not None]
    hop_ms = [float(x) for r in rows_sorted for x in (r.get("hop_enc_ms_list") or [])]
    ttfts = [float(lr.get("ttft_s")) for lr in lat_rows if lr.get("ttft_s") is not None]
    n_joins = sum(int(r.get("n_joins") or 0) for r in rows_sorted)
    n_blank = sum(int(r.get("n_blank_joins") or 0) for r in rows_sorted)
    hist = [0] * int(se.N_DUR)
    for r in rows_sorted:
        h = r.get("duration_hist") or []
        for i in range(min(len(h), len(hist))):
            hist[i] += int(h[i])
    emit_fields = [r.get("emitting_frame") or {} for r in rows_sorted]
    t_emit = sum(int(e.get("teacher_emitting_frames") or 0) for e in emit_fields)
    m_frames = sum(int(e.get("matched_frames") or 0) for e in emit_fields)
    m_tokens = sum(int(e.get("matched_frame_tokens") or 0) for e in emit_fields)
    h_emit = sum(int(e.get("hyp_emitting_frames") or 0) for e in emit_fields)
    n_hops = sum(int(r.get("n_hops") or 0) for r in rows_sorted)
    n_graph = sum(int(r.get("n_graph_calls") or 0) for r in rows_sorted)
    sep_refresh = sum(int(r.get("separate_refresh_calls") or 0) for r in rows_sorted)
    return {
        "arm": arm, "role": ARM_ROLES[arm], "config": config_name,
        "runtime_eligible": bool(arm == ARM_RTS), "control_only": bool(arm != ARM_RTS),
        "n_rows": len(rows_sorted), "n_expected": exp_n, "keys_complete": bool(keys_ok),
        "complete": bool(complete), "all_paced": bool(all_paced),
        "row_ids": [str(r.get("row_id")) for r in rows_sorted],
        "keys": keys,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "oasr_wer_percent": oasr_pool["pooled_wer_percent"],
        "oasr": oasr_pool, "official_scoring": official,
        "offline_reference": offline,
        "audio_s": round(audio, 4),
        "compute_s": round(comp_s, 6), "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
        "frontend_s": round(fe_s, 6), "controller_s": round(ctl_s, 6), "other_python_s": round(other_s, 6),
        "compute_rtf": round(comp_s / audio, 6) if audio > 0 else None,
        "enc_rtf": round(enc_s / audio, 6) if audio > 0 else None,
        "dec_rtf": round(dec_s / audio, 6) if audio > 0 else None,
        "frontend_rtf": round(fe_s / audio, 6) if audio > 0 else None,
        "controller_rtf": round(ctl_s / audio, 6) if audio > 0 else None,
        "other_python_rtf": round(other_s / audio, 6) if audio > 0 else None,
        "compute_rtf_stats": numeric_stats(per_row_rtf, digits=6),
        "enc_call_ms_stats": numeric_stats(hop_ms, digits=3),
        "wall_lag_p50_s": lag_stats["p50"], "wall_lag_p95_s": lag_stats["p95"],
        "wall_lag_max_s": lag_stats["max"], "wall_lag_n_tokens": int(len(lags)),
        "wall_lag_per_row_p50_stats": numeric_stats(per_row_p50, digits=6),
        "wall_lag_per_row_p95_stats": numeric_stats(per_row_p95, digits=6),
        "ttft_s_stats": numeric_stats(ttfts, digits=6),
        "late_feed_count": sum(int(lr.get("late_feed_count") or 0) for lr in lat_rows),
        "max_feed_lateness_s": (max((float(lr.get("max_feed_lateness_s") or 0.0) for lr in lat_rows),
                                    default=None) if lat_rows else None),
        "fell_behind_audio_rows": sum(1 for lr in lat_rows if lr.get("fell_behind_audio")),
        "n_hops_total": int(n_hops), "n_graph_calls_total": int(n_graph),
        "separate_refresh_calls_total": int(sep_refresh),
        "fused_single_call_all_rows": bool(rows_sorted and all(bool(r.get("fused_single_call")) for r in rows_sorted)
                                           and sep_refresh == 0 and n_graph == n_hops),
        "refresh_rows_per_hop_values": sorted({int(r.get("refresh_rows_per_hop") or 0) for r in rows_sorted}),
        "empty_count": sum(1 for r in rows_sorted if r.get("empty")),
        "loop_4gram_count": sum(1 for r in rows_sorted if r.get("loop_4gram")),
        "collapsed_count": sum(1 for r in rows_sorted if r.get("collapsed")),
        "n_joins": int(n_joins), "n_blank_joins": int(n_blank),
        "blank_rate": round(n_blank / n_joins, 6) if n_joins else None,
        "duration_hist": hist,
        "duration_hist_normalized": ([round(c / n_joins, 6) for c in hist] if n_joins else None),
        "emitting_frame": {"teacher_emitting_frames": int(t_emit), "hyp_emitting_frames": int(h_emit),
                           "matched_frames": int(m_frames), "matched_frame_tokens": int(m_tokens),
                           "emitting_frame_recall": (round(m_frames / t_emit, 6) if t_emit else None),
                           "emitting_frame_token_recall": (round(m_tokens / t_emit, 6) if t_emit else None)},
        "alignment_clock": "model_clock", "paced": True, "gate_eligible": False,
        "stream_time_measured": True, "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "lag_definition": WORK_CONSERVING_LAG_DEF,
        "compute_rtf_includes": ["frontend_normalizer", "single_fused_encoder_call_including_tail_refresh",
                                 "tdt_decoder", "word_clock_controller", "python_adapter_overhead"],
        "measurement_label": "MEASURED",
    }


def build_config_summary(cfg: RTSCandidate, rows: Sequence[dict],
                         expected_keys: Sequence[str]) -> dict:
    arms = {arm: summarize_arm_rows(rows, arm=arm, config_name=cfg.name, expected_keys=expected_keys)
            for arm in ARM_ORDER}
    rts, raw, oracle = arms[ARM_RTS], arms[ARM_RAW], arms[ARM_ORACLE]
    def _delta(a, b):
        return (round(float(a) - float(b), 6) if a is not None and b is not None else None)
    offline_wer = (oracle.get("offline_reference") or {}).get("pooled_wer_percent")
    return {
        "config": cfg.name, "step3_key": cfg.step3_key, "role": cfg.role,
        "geometry": cfg.geometry.as_dict(), "raw_geometry": cfg.raw_geometry.as_dict(),
        "conv_halo": cfg.conv_halo, "arms": arms,
        "deltas_pp": {
            "rts_minus_raw_no_refresh_pp": _delta(rts["oasr_wer_percent"], raw["oasr_wer_percent"]),
            "rts_minus_whole_prefix_oracle_pp": _delta(rts["oasr_wer_percent"], oracle["oasr_wer_percent"]),
            "raw_minus_whole_prefix_oracle_pp": _delta(raw["oasr_wer_percent"], oracle["oasr_wer_percent"]),
            "oracle_minus_offline_reference_pp": _delta(oracle["oasr_wer_percent"], offline_wer),
        },
        "offline_reference_oasr_wer_percent": offline_wer,
    }


def select_dev_screen_candidate(config_summaries: dict, step3_gate: dict, *,
                                expected_n: int = 30) -> dict:
    """Dev-screen-only deterministic selection (primary official OASR WER; RTS arm only)."""
    results = {}
    for name in RTS_CONFIG_ORDER:
        cs = (config_summaries or {}).get(name) or {}
        arms = cs.get("arms") or {}
        rts = arms.get(ARM_RTS) or {}
        raw = arms.get(ARM_RAW) or {}
        oracle = arms.get(ARM_ORACLE) or {}
        step3_ok = bool((((step3_gate or {}).get("candidates") or {}).get(name) or {}).get("enabled"))
        rts_wer = rts.get("oasr_wer_percent")
        raw_wer = raw.get("oasr_wer_percent")
        oracle_wer = oracle.get("oasr_wer_percent")
        checks = {
            "step3_timing_fit_enabled": step3_ok,
            "rts_complete_dev_screen": bool(rts.get("complete")) and int(rts.get("n_rows") or 0) == int(expected_n),
            "rts_all_paced": bool(rts.get("all_paced")),
            "rts_no_empty": int(rts.get("empty_count") or 0) == 0 if rts else False,
            "rts_no_loop_4gram": int(rts.get("loop_4gram_count") or 0) == 0 if rts else False,
            "rts_no_collapse": int(rts.get("collapsed_count") or 0) == 0 if rts else False,
            "rts_compute_rtf_le_0_20": (rts.get("compute_rtf") is not None
                                        and float(rts["compute_rtf"]) <= HARD_COMPUTE_RTF),
            "rts_wall_lag_p50_le_0_56": (rts.get("wall_lag_p50_s") is not None
                                         and float(rts["wall_lag_p50_s"]) <= HARD_WALL_LAG_MAX_S),
            "rts_beats_raw_no_refresh": (rts_wer is not None and raw_wer is not None
                                         and bool(raw.get("complete"))
                                         and float(rts_wer) < float(raw_wer)),
            "controls_raw_and_oracle_complete": bool(raw.get("complete")) and bool(oracle.get("complete")),
            "official_oasr_crosscheck_ok": bool(
                (rts.get("official_scoring") or {}).get("row_counts_match_official_crosscheck"))
                and bool((raw.get("official_scoring") or {}).get("row_counts_match_official_crosscheck"))
                and bool((oracle.get("official_scoring") or {}).get("row_counts_match_official_crosscheck")),
        }
        reasons = [f"failed: {k}" for k, ok in checks.items() if not ok]
        passed = all(checks.values())
        results[name] = {
            "config": name, "passed": bool(passed), "checks": checks, "reasons": reasons,
            "rts_oasr_wer_percent": rts_wer, "raw_no_refresh_oasr_wer_percent": raw_wer,
            "whole_prefix_oracle_oasr_wer_percent": oracle_wer,
            "rts_compute_rtf": rts.get("compute_rtf"),
            "rts_wall_lag_p50_s": rts.get("wall_lag_p50_s"),
            "rts_wall_lag_p95_s": rts.get("wall_lag_p95_s"),
        }
    passing = [n for n in RTS_CONFIG_ORDER if results[n]["passed"]]
    def _key(n):
        r = results[n]
        return (float(r["rts_oasr_wer_percent"]), float(r["rts_compute_rtf"]),
                float(r["rts_wall_lag_p95_s"] if r["rts_wall_lag_p95_s"] is not None else 1e9), n)
    selected = min(passing, key=_key) if passing else None
    return {
        "selected": selected,
        "verdict": f"SELECTED:{selected}" if selected else "NO_CANDIDATE_PASSES_DEV_SCREEN",
        "candidates": results,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "selection_scope": "dev_screen_only",
        "candidate_arm": ARM_RTS,
        "control_arms_never_selected": [ARM_RAW, ARM_ORACLE],
        "selection_rule": (
            "Among Step-3-FIT candidates whose RTS arm is complete 30/30 on dev_screen, all paced, "
            "empty=0, loop_4gram=0, collapsed=0, total compute_rtf<=0.20 (incl. frontend/normalizer, "
            "single fused encoder call with refresh, TDT decoder, word-clock controller, Python), "
            "paced work-conserving wall_lag_p50<=0.56s, official OASR WER strictly better than the "
            "paired raw/no-refresh control, and raw+oracle control arms complete: pick the lowest "
            "official OASR WER (tie-break compute_rtf, wall_lag_p95, name)."),
        "advisory_step1_is_not_a_veto": True,
        "locked_eval_used_for_selection": False,
    }


def freeze_candidate_config(*, selected_name: str, config_summaries: dict, selection: dict,
                            step3_gate: dict, graph_control: dict, script_sha: str,
                            frozen_at_utc: Optional[str] = None) -> dict:
    if selected_name not in RTS_CONFIGS:
        raise ValueError(f"cannot freeze unknown config {selected_name!r}")
    cfg = RTS_CONFIGS[selected_name]
    cs = config_summaries[selected_name]
    rts = cs["arms"][ARM_RTS]
    raw = cs["arms"][ARM_RAW]
    oracle = cs["arms"][ARM_ORACLE]
    evidence = {
        "n_clips": int(rts.get("n_rows") or 0), "complete": bool(rts.get("complete")),
        "all_paced": bool(rts.get("all_paced")),
        "oasr_wer_percent": rts.get("oasr_wer_percent"),
        "raw_no_refresh_oasr_wer_percent": raw.get("oasr_wer_percent"),
        "whole_prefix_oracle_oasr_wer_percent": oracle.get("oasr_wer_percent"),
        "offline_reference_oasr_wer_percent": cs.get("offline_reference_oasr_wer_percent"),
        "delta_vs_raw_no_refresh_pp": cs["deltas_pp"]["rts_minus_raw_no_refresh_pp"],
        "delta_vs_whole_prefix_oracle_pp": cs["deltas_pp"]["rts_minus_whole_prefix_oracle_pp"],
        "compute_rtf": rts.get("compute_rtf"), "enc_rtf": rts.get("enc_rtf"),
        "dec_rtf": rts.get("dec_rtf"), "frontend_rtf": rts.get("frontend_rtf"),
        "controller_rtf": rts.get("controller_rtf"),
        "wall_lag_p50_s": rts.get("wall_lag_p50_s"), "wall_lag_p95_s": rts.get("wall_lag_p95_s"),
        "late_feed_count": rts.get("late_feed_count"),
        "empty_count": rts.get("empty_count"), "loop_4gram_count": rts.get("loop_4gram_count"),
        "collapsed_count": rts.get("collapsed_count"),
        "blank_rate": rts.get("blank_rate"),
        "row_ids": list(rts.get("row_ids") or []),
        "row_ids_sha256": sha256_json(list(rts.get("row_ids") or [])),
    }
    payload = {
        "schema_version": "wave17.step5.frozen_config.v1",
        "experiment_id": EXPERIMENT_ID,
        "selected_config": selected_name, "selected_arm": ARM_RTS, "step3_key": cfg.step3_key,
        "geometry": cfg.geometry.as_dict(), "raw_geometry": cfg.raw_geometry.as_dict(),
        "conv_halo": cfg.conv_halo,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "normalizer_revision": PRIMARY_NORMALIZER_REVISION,
        "script_sha256": str(script_sha),
        "step3_gate_digest": step3_gate_digest(step3_gate),
        "graph_control_digest": graph_control.get("digest"),
        "graph_control_passed": bool(graph_control.get("passed")),
        "dev_screen_selection_digest": sha256_json(selection),
        "dev_screen_evidence": evidence,
        "frozen_at_utc": frozen_at_utc or s3.utc_now_iso(),
        "selection_scope": "dev_screen_only",
        "locked_eval_used_for_selection": False,
    }
    frozen = dict(payload)
    frozen["frozen_config_sha256"] = sha256_json(payload)
    return frozen


def verify_frozen_config(frozen: Optional[dict]) -> dict:
    reasons = []
    if not isinstance(frozen, dict):
        return {"ok": False, "reasons": ["frozen_config missing"]}
    got = frozen.get("frozen_config_sha256")
    payload = {k: v for k, v in frozen.items() if k != "frozen_config_sha256"}
    exp = sha256_json(payload)
    if not got or got != exp:
        reasons.append("frozen_config_sha256 mismatch (frozen config was mutated or corrupted)")
    name = frozen.get("selected_config")
    if name not in RTS_CONFIGS:
        reasons.append(f"selected_config {name!r} is not an RTS candidate")
    else:
        cfg = RTS_CONFIGS[name]
        if frozen.get("step3_key") != cfg.step3_key:
            reasons.append("frozen step3_key mismatch")
        if frozen.get("selected_arm") != ARM_RTS:
            reasons.append("frozen selected_arm must be 'rts'")
        if frozen.get("geometry") != cfg.geometry.as_dict():
            reasons.append("frozen geometry differs from RTS_CONFIGS (must be Q5/E7 or Q6/E9 with W=60)")
        if frozen.get("conv_halo") != cfg.conv_halo:
            reasons.append("frozen conv_halo differs from candidate halo")
    if frozen.get("schema_version") != "wave17.step5.frozen_config.v1":
        reasons.append("unexpected frozen config schema_version")
    if frozen.get("primary_scorer") != eval_contract.OASR_SCORER_NAME:
        reasons.append("frozen primary scorer is not official OASR")
    if not frozen.get("script_sha256"):
        reasons.append("frozen script_sha256 missing")
    if not frozen.get("step3_gate_digest") or not frozen.get("graph_control_digest"):
        reasons.append("frozen config missing Step-3 gate or graph-control digest")
    ev = frozen.get("dev_screen_evidence") or {}
    if int(ev.get("n_clips") or 0) != 30:
        reasons.append("frozen dev_screen evidence n_clips != 30")
    if ev.get("complete") is not True or ev.get("all_paced") is not True:
        reasons.append("frozen dev_screen evidence incomplete or unpaced")
    return {"ok": len(reasons) == 0, "reasons": reasons,
            "frozen_config_sha256": got, "selected_config": name}


def evaluate_locked_eval_fence(*, frozen_config: Optional[dict], step3_gate: Optional[dict],
                               graph_control: Optional[dict], dev_screen_selection: Optional[dict],
                               current_script_sha256: Optional[str] = None,
                               step1_advisory: Optional[dict] = None) -> dict:
    """Locked-eval fence: frozen config + Step-3 fit + graph control + dev-screen evidence.

    Step-1 4.5% is explicitly advisory and never part of the veto.
    """
    reqs: dict = {}
    all_reasons: list[str] = []
    fv = verify_frozen_config(frozen_config)
    r1 = list(fv["reasons"])
    if not isinstance(graph_control, dict):
        r1.append("graph_control evidence missing")
    else:
        if graph_control.get("passed") is not True:
            r1.append("graph_control.passed is not true")
        if frozen_config is not None and frozen_config.get("graph_control_digest") != graph_control.get("digest"):
            r1.append("frozen graph_control_digest does not match current graph_control digest")
    if step3_gate is None:
        r1.append("step3_gate missing")
    elif frozen_config is not None and frozen_config.get("step3_gate_digest") != step3_gate_digest(step3_gate):
        r1.append("frozen step3_gate_digest does not match current Step-3 gate")
    if current_script_sha256 is not None and frozen_config is not None:
        if frozen_config.get("script_sha256") != str(current_script_sha256):
            r1.append("frozen script_sha256 does not match current experiments/wave17_step5_rts.py")
    reqs["frozen_config"] = {"ok": len(r1) == 0, "reasons": r1,
                             "frozen_config_sha256": fv.get("frozen_config_sha256")}
    all_reasons.extend(r1)

    r2 = []
    selected_name = (frozen_config or {}).get("selected_config") if isinstance(frozen_config, dict) else None
    if selected_name not in RTS_CONFIGS:
        r2.append("no frozen selected config to verify against Step-3 gate")
        cand = {}
    else:
        cand = ((step3_gate or {}).get("candidates") or {}).get(selected_name) or {}
        if cand.get("enabled") is not True:
            r2.append(f"Step-3 timing gate does not enable {selected_name}: {cand.get('reasons')}")
        if (step3_gate or {}).get("policy") != "MEASURED_STEP3_TIMING_ONLY_NO_EXTRAPOLATION":
            r2.append("Step-3 gate policy label mismatch")
        if (step3_gate or {}).get("timing_complete") is not True:
            r2.append("Step-3 timing.complete is not true")
    reqs["step3_timing_fit"] = {"ok": len(r2) == 0, "reasons": r2, "candidate": cand}
    all_reasons.extend(r2)

    r3 = []
    gc = graph_control if isinstance(graph_control, dict) else {}
    for key in ("passed", "bit_exact_all_hops", "whole_utterance_bit_exact",
                "state_geometry_assertions_passed", "state_hash_chain_passed",
                "zero_stale_tail_passed", "single_call_fused_passed",
                "no_large_serialization_passed"):
        if gc.get(key) is not True:
            r3.append(f"graph_control.{key} is not true")
    if int(gc.get("n_configs_checked") or 0) < 1:
        r3.append("graph_control checked no configs")
    reqs["graph_control"] = {"ok": len(r3) == 0, "reasons": r3,
                             "digest": gc.get("digest"), "configs_checked": gc.get("configs_checked")}
    all_reasons.extend(r3)

    r4 = []
    sel = dev_screen_selection if isinstance(dev_screen_selection, dict) else {}
    if not sel:
        r4.append("dev_screen selection/evidence missing")
    else:
        if sel.get("selected") != selected_name:
            r4.append(f"dev_screen selected {sel.get('selected')!r} != frozen {selected_name!r}")
        if sel.get("selection_scope") != "dev_screen_only":
            r4.append("dev_screen selection scope mismatch")
        if sel.get("primary_scorer") != eval_contract.OASR_SCORER_NAME:
            r4.append("dev_screen selection did not use official OASR")
        cand_sel = (sel.get("candidates") or {}).get(selected_name) if selected_name else None
        if not isinstance(cand_sel, dict) or cand_sel.get("passed") is not True:
            r4.append(f"dev_screen selection candidate {selected_name!r} did not pass all checks")
        else:
            for k, ok in (cand_sel.get("checks") or {}).items():
                if ok is not True:
                    r4.append(f"dev_screen check {k} failed")
        if selected_name in RTS_CONFIG_ORDER and isinstance(frozen_config, dict):
            ev = frozen_config.get("dev_screen_evidence") or {}
            if int(ev.get("n_clips") or 0) != 30 or ev.get("complete") is not True:
                r4.append("frozen dev_screen evidence is not complete 30/30")
            if ev.get("oasr_wer_percent") is None:
                r4.append("frozen dev_screen evidence has no OASR WER")
            if ev.get("delta_vs_raw_no_refresh_pp") is None or float(ev["delta_vs_raw_no_refresh_pp"]) >= 0.0:
                r4.append("frozen dev_screen evidence does not show RTS beating raw/no-refresh")
            if ev.get("compute_rtf") is None or float(ev["compute_rtf"]) > HARD_COMPUTE_RTF:
                r4.append("frozen dev_screen compute_rtf is missing or > 0.20")
            if ev.get("wall_lag_p50_s") is None or float(ev["wall_lag_p50_s"]) > HARD_WALL_LAG_MAX_S:
                r4.append("frozen dev_screen wall_lag_p50_s is missing or > 0.56")
            if int(ev.get("empty_count") if ev.get("empty_count") is not None else -1) != 0:
                r4.append("frozen dev_screen empty_count != 0")
            if int(ev.get("loop_4gram_count") if ev.get("loop_4gram_count") is not None else -1) != 0:
                r4.append("frozen dev_screen loop_4gram_count != 0")
    reqs["dev_screen_evidence"] = {"ok": len(r4) == 0, "reasons": r4,
                                   "selected": sel.get("selected"),
                                   "selection_digest": (sha256_json(sel) if sel else None)}
    all_reasons.extend(r4)

    reqs["step1_advisory_4_5_not_a_veto"] = {
        "ok": True, "hard_veto": False, "policy": "ADVISORY_NOT_HARD_VETO",
        "step1_mid_hr_subset_oasr_wer_percent": (step1_advisory or {}).get(
            "step1_mid_hr_subset_oasr_wer_percent"),
        "note": "advisory only; 5.538% still has potential and never closes the fence",
    }
    open_ = all(bool(reqs[k]["ok"]) for k in ("frozen_config", "step3_timing_fit",
                                              "graph_control", "dev_screen_evidence"))
    return {
        "fence": "locked_eval", "open": bool(open_), "locked_eval_allowed": bool(open_),
        "locked_eval_run": False, "requirements": reqs, "reasons": list(all_reasons),
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "step1_advisory_is_never_a_veto": True,
    }


def assert_locked_eval_allowed(fence: dict) -> None:
    if not isinstance(fence, dict) or fence.get("open") is not True:
        reasons = (fence or {}).get("reasons") or ["fence not open"]
        raise LockedEvalFenceError("locked-eval fence is CLOSED: " + "; ".join(str(r) for r in reasons))


def locked_eval_once_path(once_dir: str | Path) -> Path:
    return Path(once_dir) / "locked_eval_once.json"


def locked_eval_once_begin(once_dir: str | Path, frozen_config_sha256: str) -> Path:
    """Atomic one-shot guard: raises LockedEvalAlreadyRunError if a run was ever started."""
    d = Path(once_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = locked_eval_once_path(d)
    payload = json.dumps({"status": "started", "frozen_config_sha256": str(frozen_config_sha256),
                          "started_utc": s3.utc_now_iso()}, indent=1, sort_keys=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise LockedEvalAlreadyRunError(
            f"locked evaluation was already started/completed (marker {path}); it may run ONCE") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(payload)
    return path


def locked_eval_once_complete(path: str | Path, *, result_path: str | Path, verdict: str) -> dict:
    p = Path(path)
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur.update({"status": "complete", "completed_utc": s3.utc_now_iso(),
                "result_path": str(result_path), "verdict": verdict})
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    return cur


# ---------------------------------------------------------------------------
# graph-control block assembly + dev-screen result assembly
# ---------------------------------------------------------------------------
def assemble_graph_control_block(rows: Sequence[dict], configs_checked: Sequence[str]) -> dict:
    by_check: dict = {c: [] for c in GRAPH_CONTROL_CHECKS}
    for r in rows:
        chk = str(r.get("check"))
        if chk in by_check:
            by_check[chk].append(r)
    checks = {}
    for chk in GRAPH_CONTROL_CHECKS:
        crs = sorted(by_check[chk], key=lambda r: str(r.get("config")))
        checks[chk] = {
            "passed": bool(crs) and all(bool(r.get("passed")) for r in crs),
            "n_rows": len(crs),
            "configs": [str(r.get("config")) for r in crs],
            "rows": [{"config": r.get("config"), "passed": bool(r.get("passed")),
                      "details": r.get("details")} for r in crs],
        }
    def _detail_all(chk: str, key: str):
        return [((r.get("details") or {}).get(key)) for r in by_check[chk]]
    whole_ok = checks["whole_utterance_bit_exact"]["passed"] and all(
        v is not None and float(v) == 0.0 for v in _detail_all("whole_utterance_bit_exact", "max_abs_diff"))
    per_hop_vals = _detail_all("per_hop_full_refresh_bit_exact", "max_abs_diff")
    bit_exact_hops = checks["per_hop_full_refresh_bit_exact"]["passed"] and bool(per_hop_vals) and all(
        v is not None and float(v) == 0.0 for v in per_hop_vals) and all(
        int((r.get("details") or {}).get("n_hops_checked") or 0) >= 1
        for r in by_check["per_hop_full_refresh_bit_exact"])
    zero_stale_ok = checks["zero_stale_tail_perturbation"]["passed"] and all(
        int((r.get("details") or {}).get("tampered_full_hops") or 0) >= 1
        and (r.get("details") or {}).get("feeds_identical") is True
        and (r.get("details") or {}).get("frames_identical") is True
        and (r.get("details") or {}).get("state_identical") is True
        for r in by_check["zero_stale_tail_perturbation"])
    single_call_ok = checks["single_fused_call_per_hop"]["passed"] and all(
        (r.get("details") or {}).get("graph_calls_equal_hops") is True
        and (r.get("details") or {}).get("separate_refresh_calls") == 0
        for r in by_check["single_fused_call_per_hop"])
    noser_ok = checks["no_large_encoder_serialization"]["passed"] and all(
        (r.get("details") or {}).get("cache_hit") is True
        and (r.get("details") or {}).get("large_encoder_serialization_calls") == 0
        and (r.get("details") or {}).get("cache_unchanged") is True
        for r in by_check["no_large_encoder_serialization"])
    state_ok = checks["state_geometry_assertions"]["passed"] and bool(by_check["state_geometry_assertions"]) and all(
        int((r.get("details") or {}).get("n_hops_audited") or 0) >= 1
        and int((r.get("details") or {}).get("n_hops_audited") or 0) == int((r.get("details") or {}).get("n_state_digests") or -1)
        and (r.get("details") or {}).get("decoded_frames_contiguous") is True
        and (r.get("details") or {}).get("window_cap_reached") is True
        and (r.get("details") or {}).get("tail_cleared_non_resumable") is True
        for r in by_check["state_geometry_assertions"])
    passed = bool(
        configs_checked and all(checks[c]["passed"] for c in GRAPH_CONTROL_CHECKS)
        and whole_ok and bit_exact_hops and zero_stale_ok and single_call_ok and noser_ok and state_ok)
    payload = {
        "phase": "graph_control", "passed": bool(passed), "configs_checked": list(configs_checked),
        "n_configs_checked": len(configs_checked),
        "checks": checks,
        "whole_utterance_bit_exact": bool(whole_ok),
        "bit_exact_all_hops": bool(bit_exact_hops),
        "state_geometry_assertions_passed": bool(state_ok),
        "state_hash_chain_passed": bool(state_ok),
        "zero_stale_tail_passed": bool(zero_stale_ok),
        "single_call_fused_passed": bool(single_call_ok),
        "no_large_serialization_passed": bool(noser_ok),
    }
    payload["digest"] = sha256_json(payload)
    return payload


def build_controls_block(config_summaries: dict, graph_control: dict) -> dict:
    per_cfg_A = {}
    per_cfg_B = {}
    per_cfg_C = {}
    for name in RTS_CONFIG_ORDER:
        cs = (config_summaries or {}).get(name)
        if not cs:
            continue
        arms = cs["arms"]
        rts, raw, oracle = arms[ARM_RTS], arms[ARM_RAW], arms[ARM_ORACLE]
        per_cfg_A[name] = {
            "oracle_full_refresh_oasr_wer_percent": oracle["oasr_wer_percent"],
            "offline_reference_oasr_wer_percent": cs.get("offline_reference_oasr_wer_percent"),
            "delta_pp": cs["deltas_pp"]["oracle_minus_offline_reference_pp"],
            "oracle_compute_rtf": oracle["compute_rtf"],
        }
        per_cfg_B[name] = {
            "raw_no_refresh_oasr_wer_percent": raw["oasr_wer_percent"],
            "rts_minus_raw_no_refresh_pp": cs["deltas_pp"]["rts_minus_raw_no_refresh_pp"],
            "raw_compute_rtf": raw["compute_rtf"], "raw_wall_lag_p50_s": raw["wall_lag_p50_s"],
            "raw_empty_count": raw["empty_count"], "raw_loop_4gram_count": raw["loop_4gram_count"],
        }
        per_cfg_C[name] = {
            "whole_prefix_oracle_oasr_wer_percent": oracle["oasr_wer_percent"],
            "rts_oasr_wer_percent": rts["oasr_wer_percent"],
            "rts_minus_oracle_pp": cs["deltas_pp"]["rts_minus_whole_prefix_oracle_pp"],
            "oracle_compute_rtf": oracle["compute_rtf"],
            "oracle_wall_lag_p50_s": oracle["wall_lag_p50_s"],
            "oracle_control_only": True,
        }
    return {
        "A_whole_window_full_refresh_reproduces_stock_offline_reference": {
            "description": ("whole-prefix full-refresh mode rebuilds cache_len=0/zero conv/sub_start=0/"
                            "halo=0 each hop; graph-control asserts bit-exact equality with "
                            "se.single_shot_encode per call and whole-utterance; oracle arm vs offline ref"),
            "graph_control_bit_exact_all_hops": bool(graph_control.get("bit_exact_all_hops")),
            "graph_control_whole_utterance_bit_exact": bool(graph_control.get("whole_utterance_bit_exact")),
            "per_config": per_cfg_A,
        },
        "B_raw_no_refresh_baseline": {
            "description": "same RTS runner with S=0 (E=Q): no old-tail refresh, silent refutation control",
            "per_config": per_cfg_B,
        },
        "C_whole_prefix_oracle": {
            "description": "whole-prefix full re-encode per hop (oracle control, never runtime-eligible)",
            "per_config": per_cfg_C,
        },
        "D_cache_rewind_hash_state_geometry_zero_stale_tail": {
            "description": ("pure state-transition/hash audit helpers + real graph-control per-hop hash chain "
                            "and dropped-tail-present-KV perturbation test"),
            "graph_control_state_geometry_passed": bool(graph_control.get("state_geometry_assertions_passed")),
            "graph_control_state_hash_chain_passed": bool(graph_control.get("state_hash_chain_passed")),
            "graph_control_zero_stale_tail_passed": bool(graph_control.get("zero_stale_tail_passed")),
            "graph_control_digest": graph_control.get("digest"),
        },
        "E_no_large_encoder_serialization": {
            "description": ("pre-existing Step-3 cached patched graph reused via build_encoder_session; "
                            "GraphCacheMissingError raised at the boundary if absent; no encoder ONNX build/write"),
            "graph_control_no_large_serialization_passed": bool(graph_control.get("no_large_serialization_passed")),
            "serialize_calls_allowed": 0,
        },
    }


def build_graph_control_from_rows(rows: Sequence[dict], configs_checked: Sequence[str]) -> dict:
    return assemble_graph_control_block(rows, configs_checked)


def assemble_dev_screen_block(all_rows: Sequence[dict], *, expected_keys: Sequence[str],
                              enabled_configs: Sequence[str],
                              graph_control: Optional[dict] = None) -> dict:
    configs = {}
    for name in RTS_CONFIG_ORDER:
        rows = [r for r in all_rows if r.get("config") == name]
        if not rows and name not in enabled_configs:
            continue
        configs[name] = build_config_summary(RTS_CONFIGS[name], rows, expected_keys)
    return {
        "dataset": "dev_screen", "n_clips": len(expected_keys), "expected_keys": list(expected_keys),
        "composition": {"test-clean": sum(1 for k in expected_keys if k.startswith("test-clean:")),
                        "test-other": sum(1 for k in expected_keys if k.startswith("test-other:"))},
        "configs": configs,
        "graph_control_digest": (graph_control or {}).get("digest"),
        "all_configs_complete": bool(configs) and all(
            cs["arms"][ARM_RTS]["complete"] and cs["arms"][ARM_RAW]["complete"]
            and cs["arms"][ARM_ORACLE]["complete"] for cs in configs.values()),
    }


# ---------------------------------------------------------------------------
# ORT phase plumbing (HeavyLock + ORT 1.22 + threads=2 + one session)
# ---------------------------------------------------------------------------
def _path_lister(paths) -> list[Path]:
    return [paths.cache_root, paths.out_json, paths.split_json, paths.ckpt_dir, WAVE17]


def _build_session_from_cache(enc_path: Path, paths, q: int, *, build_session=se.build_encoder_session):
    cdir = cache_dir_for_q(paths.cache_root, q)
    info = require_cached_graph(enc_path, cdir, q)
    session = build_session(enc_path, lookahead_q=int(q), threads=REQUIRED_THREADS, cache_dir=cdir,
                            verbose=True, check=True, graph_opts=GRAPH_OPTS)
    return session, info


def _ensure_heavy_lock_held(lock) -> None:
    held = bool(lock is not None and (getattr(lock, "_acq", False) or getattr(lock, "_acquired", False)))
    if not held:
        raise RTSBoundaryError("HeavyLock must be held for every ORT phase")


def run_graph_control_phase(*, paths, enc_path: Path, configs: Sequence[RTSCandidate], control_raw_mel: np.ndarray,
                            ckpt, done: dict, args, lock, guard,
                            build_session=se.build_encoder_session, tdt_factory=se.TDTDecoder,
                            ort_version_getter=s3._installed_ort_version) -> tuple[list[dict], list[dict]]:
    """Real ORT control phase: (A) whole-window parity, (D) state hash + zero-stale-tail."""
    _ensure_heavy_lock_held(lock)
    rows_out: list[dict] = []
    evs: list[dict] = []
    by_q: dict[int, list[RTSCandidate]] = {}
    for cfg in configs:
        pending_checks = [c for c in GRAPH_CONTROL_CHECKS
                          if f"graph_control:{cfg.name}:{c}" not in done]
        if pending_checks:
            by_q.setdefault(int(cfg.geometry.core_q), []).append(cfg)
    for q, cfgs in by_q.items():
        phase = f"graph_control_q{int(q)}"
        ev = s3.preflight_ort_phase(
            phase, threads=args.threads, ort_version_getter=ort_version_getter,
            disk_paths=_path_lister(paths), heavy_lock_held=True,
            lock_wait_s=getattr(lock, "wait_s", 0.0))
        t0 = time.perf_counter()
        config_infos: list[dict] = []
        rows_phase = 0
        with guard.acquire(phase):
            session = None
            tdt_decoder = None
            try:
                cdir = cache_dir_for_q(paths.cache_root, q)
                cache_before = _snapshot_cache_dir(cdir)
                session, cache_info = _build_session_from_cache(enc_path, paths, q, build_session=build_session)
                tdt_decoder = tdt_factory(paths.model_dir, threads=REQUIRED_THREADS)
                for cfg in cfgs:
                    rows_cfg, info_cfg = _run_graph_control_for_config(
                        session, tdt_decoder, cfg, control_raw_mel, cache_info,
                        cache_before=cache_before)
                    config_infos.append(info_cfg)
                    for row in rows_cfg:
                        if row["row_id"] in done:
                            continue
                        ckpt.append(row)
                        done[row["row_id"]] = row
                        rows_out.append(row)
                        rows_phase += 1
                cache_after = _snapshot_cache_dir(cdir)
                if cache_after != cache_before:
                    raise GraphControlError(
                        f"cache directory changed during graph control (large serialization forbidden): {cdir}")
            finally:
                if tdt_decoder is not None:
                    del tdt_decoder
                if session is not None:
                    del session
                import gc
                gc.collect()
        ev.update({"cold_start_s": round(time.perf_counter() - t0, 3),
                   "configs": [c.name for c in cfgs], "rows_run": rows_phase,
                   "config_infos": config_infos, "measurement": "MEASURED"})
        evs.append(ev)
    # detect any failed row for immediate loud failure
    failed = [r for r in done.values() if str(r.get("row_id", "")).startswith("graph_control:")
              and r.get("check") in GRAPH_CONTROL_CHECKS and r.get("passed") is not True]
    if failed:
        raise GraphControlError(
            "graph control failed: " + ", ".join(str(r.get("row_id")) for r in failed[:8]))
    return rows_out, evs


def _run_graph_control_for_config(session, tdt_decoder, cfg: RTSCandidate,
                                  control_raw_mel: np.ndarray, cache_info: dict,
                                  *, cache_before: Optional[dict] = None):
    geom = cfg.geometry
    raw = np.ascontiguousarray(np.asarray(control_raw_mel, dtype=np.float32))
    norm_mel = s3.e2e.normalized_running_mel(raw, int(geom.core_q), int(geom.refresh))
    rep = int(math.ceil(GRAPH_CONTROL_TARGET_MEL_FRAMES / float(max(1, norm_mel.shape[1])))) + 1
    control_mel = np.ascontiguousarray(np.tile(norm_mel, (1, rep))[:, :GRAPH_CONTROL_TARGET_MEL_FRAMES])
    rows: list[dict] = []
    info: dict = {"config": cfg.name, "geometry": geom.as_dict(), "control_mel_frames": int(control_mel.shape[1]),
                  "control_T_expected": int((control_mel.shape[1] + se.SUBSAMPLE - 1) // se.SUBSAMPLE),
                  "cache_info": cache_info}

    def _row(check: str, passed: bool, details: dict) -> dict:
        return {
            "row_id": f"graph_control:{cfg.name}:{check}", "phase": "graph_control",
            "config": cfg.name, "check": check, "passed": bool(passed), "details": details,
            "measurement_label": "MEASURED", "timestamp_iso": s3.utc_now_iso(),
        }

    # --- checks 1+2: whole-window / full-refresh parity vs stock single_shot_encode
    full_engine = RTSEncoder(session, geom, conv_halo=cfg.conv_halo, compute_mode="full_refresh",
                             use_iobinding=False, state_audit="cheap")
    d_ref, E_ref, _ = full_engine.whole_window_call(control_mel, halo_scale=0.0)
    out_ref = np.ascontiguousarray(d_ref["outputs"][0].T, dtype=np.float32)
    out_ss = se.single_shot_encode(session, control_mel)
    shapes_equal = out_ref.shape == out_ss.shape
    max_abs = float(np.max(np.abs(out_ref - out_ss))) if shapes_equal else float("inf")
    text_ref, joins_ref, trace_ref = se.batch_tdt(tdt_decoder, out_ref, return_trace=True)
    text_ss, joins_ss, trace_ss = se.batch_tdt(tdt_decoder, out_ss, return_trace=True)
    tokens_equal = ([int(t["token"]) for t in trace_ref] == [int(t["token"]) for t in trace_ss]
                    and [int(t["frame"]) for t in trace_ref] == [int(t["frame"]) for t in trace_ss])
    whole_passed = bool(shapes_equal and max_abs == 0.0 and tokens_equal and text_ref == text_ss)
    rows.append(_row("whole_utterance_bit_exact", whole_passed, {
        "E_whole": int(E_ref), "shapes_equal": bool(shapes_equal), "max_abs_diff": max_abs,
        "tokens_equal": bool(tokens_equal), "text_equal": bool(text_ref == text_ss),
        "reference_api": "se.single_shot_encode + se.batch_tdt", "n_tokens": len(trace_ref),
    }))
    per_hop_records: list[dict] = []

    def _ref_hook(plan, d, feeds):
        prefix_mel = np.ascontiguousarray(control_mel[:, :int(plan.mel_end)])
        ref_out = se.single_shot_encode(session, prefix_mel)
        got = np.ascontiguousarray(d["outputs"][0].T, dtype=np.float32)
        shp = got.shape == ref_out.shape
        ma = float(np.max(np.abs(got - ref_out))) if shp else float("inf")
        per_hop_records.append({"hop": int(plan.hop), "is_tail": bool(plan.is_tail),
                                "mel_end": int(plan.mel_end), "E_whole": int(plan.graph_E),
                                "shapes_equal": bool(shp), "max_abs_diff": ma})

    full_check_engine = RTSEncoder(session, geom, conv_halo=cfg.conv_halo, compute_mode="full_refresh",
                                   use_iobinding=False, state_audit="cheap", reference_hook=_ref_hook)
    full_check_engine.feed_mel(control_mel)
    full_check_engine.finish()
    max_hop_abs = max((r["max_abs_diff"] for r in per_hop_records), default=None)
    hop_passed = bool(per_hop_records and all(r["shapes_equal"] and r["max_abs_diff"] == 0.0 for r in per_hop_records)
                      and len(full_check_engine.chunks) == len(per_hop_records))
    rows.append(_row("per_hop_full_refresh_bit_exact", hop_passed, {
        "n_hops_checked": len(per_hop_records), "max_abs_diff": max_hop_abs,
        "hops": per_hop_records, "reference_api": "se.single_shot_encode(prefix) per hop",
    }))

    # --- check 3: state geometry/hash assertions on frozen-prefix RTS run
    rts_engine = RTSEncoder(session, geom, conv_halo=cfg.conv_halo, compute_mode="frozen_prefix",
                            use_iobinding=False, state_audit="hash")
    rts_engine.feed_mel(control_mel)
    rts_engine.finish()
    chunks = list(rts_engine.chunks)
    frames_cat = np.concatenate([c.frames for c in chunks], axis=0) if chunks else np.zeros((0, se.ENC_DIM), np.float32)
    T_exp = int((control_mel.shape[1] + se.SUBSAMPLE - 1) // se.SUBSAMPLE)
    decode_spans = [(int(c.decode_global_start), int(c.decode_global_end)) for c in chunks]
    decoded_rows = [i for a, b in decode_spans for i in range(a, b)]
    contig = bool(frames_cat.shape == (T_exp, se.ENC_DIM) and decoded_rows == list(range(T_exp))) and all(
        int(chunks[i].decoded_frontier_after) == int(chunks[i + 1].decoded_frontier_before)
        for i in range(len(chunks) - 1)) and (not chunks or (chunks[0].decoded_frontier_before == 0
                                                              and chunks[-1].decoded_frontier_after == T_exp))
    full_hops = [c for c in chunks if not c.is_tail]
    tail_hops = [c for c in chunks if c.is_tail]
    stable_core_ok = all(
        int(c.core) == int(geom.core_q)
        and (int(c.decode_global_start), int(c.decode_global_end)) == (int(c.anchor_before), int(c.anchor_after))
        and int(c.decoded_frontier_after) == int(c.anchor_after)
        and int(c.plan["decode_rel_start"]) == 0 and int(c.plan["decode_rel_end"]) == int(geom.core_q)
        for c in full_hops)
    tail_all_remaining_ok = all(
        (int(c.decode_global_start), int(c.decode_global_end)) == (int(c.anchor_before), T_exp)
        and int(c.core) == int(c.window_rows)
        and int(c.plan["decode_rel_start"]) == 0 and int(c.plan["decode_rel_end"]) == int(c.window_rows)
        and int(c.decoded_frontier_after) == T_exp
        for c in tail_hops)
    window_cap_reached = any(int(c.past_len_after) == int(geom.window) for c in full_hops)
    steady_ok = all(int(c.past_len_before) == min(int(c.anchor_before), int(geom.window))
                    and int(c.T_total) == int(c.past_len_before) + int(c.E_call)
                    and int(c.relpos_T_total) == int(c.T_total)
                    for c in full_hops)
    dropped_ok = all(int(c.dropped_tail_rows) == int(geom.refresh) for c in full_hops)
    digests = [c.state_digest_after for c in chunks if c.state_digest_after]
    state_final = rts_engine.state_summary(include_digest=True)
    tail_cleared = (not tail_hops) or (state_final["past_key_width"] == 0 and state_final["resumable"] is False)
    geom_passed = bool(chunks and contig and stable_core_ok and tail_all_remaining_ok and window_cap_reached
                       and steady_ok and dropped_ok and tail_cleared and len(digests) == len(chunks))
    rows.append(_row("state_geometry_assertions", geom_passed, {
        "n_hops_audited": len(chunks), "n_state_digests": len(digests),
        "n_full_hops": len(full_hops), "n_tail_hops": len(tail_hops),
        "decoded_frames_contiguous": bool(contig), "stable_core_decode_ok": bool(stable_core_ok),
        "tail_decodes_all_remaining_ok": bool(tail_all_remaining_ok),
        "decode_spans": [list(x) for x in decode_spans],
        "window_cap_reached": bool(window_cap_reached),
        "steady_past_len_and_t_total_ok": bool(steady_ok), "dropped_tail_rows_ok": bool(dropped_ok),
        "tail_cleared_non_resumable": bool(tail_cleared),
        "final_state": state_final, "digest_chain": digests,
        "hops": [c.to_compact() for c in chunks],
    }))

    # --- check 4: zero stale-tail perturbation (poison dropped last-S present columns)
    tamper_state = {"count": 0, "poisoned_cols": int(geom.refresh)}

    def _poison_hook(d, plan):
        hi = int(plan.past_len_before) + int(plan.core_q)
        cols = int(d["present_key_0"].shape[-1])
        if cols > hi and not plan.is_tail:
            poison = np.float32(1.0e6)
            for k in range(se.NL):
                d[f"present_key_{k}"][:, :, :, hi:] = poison + np.float32(k)
                d[f"present_value_{k}"][:, :, hi:, :] = poison + np.float32(100 + k)
            tamper_state["count"] += 1

    tampered_engine = RTSEncoder(session, geom, conv_halo=cfg.conv_halo, compute_mode="frozen_prefix",
                                 use_iobinding=False, state_audit="hash", post_output_hook=_poison_hook)
    tampered_engine.feed_mel(control_mel)
    tampered_engine.finish()
    tchunks = list(tampered_engine.chunks)
    normal_hops = rts_engine.hop_records
    tamper_hops = tampered_engine.hop_records
    feeds_identical = bool(len(normal_hops) == len(tamper_hops) and all(
        a.get("feed_digest") == b.get("feed_digest") for a, b in zip(normal_hops, tamper_hops)))
    tamper_frames_cat = (np.concatenate([c.frames for c in tchunks], axis=0) if tchunks
                         else np.zeros((0, se.ENC_DIM), np.float32))
    frames_identical = bool(len(chunks) == len(tchunks) and frames_cat.shape == tamper_frames_cat.shape
                            and np.array_equal(frames_cat, tamper_frames_cat))
    state_identical = bool(rts_engine.state_summary(include_digest=True)["state_digest"]
                           == tampered_engine.state_summary(include_digest=True)["state_digest"])
    tamp_passed = bool(tamper_state["count"] >= max(1, len(full_hops)) and feeds_identical
                       and frames_identical and state_identical)
    rows.append(_row("zero_stale_tail_perturbation", tamp_passed, {
        "tampered_full_hops": int(tamper_state["count"]), "poisoned_columns_per_hop": int(geom.refresh),
        "feeds_identical": bool(feeds_identical), "frames_identical": bool(frames_identical),
        "state_identical": bool(state_identical),
        "normal_feed_digests": [h.get("feed_digest") for h in normal_hops],
        "tampered_feed_digests": [h.get("feed_digest") for h in tamper_hops],
        "perturbation": "overwrite dropped present_key/value columns [past_len+Q : past_len+E) with 1e6+k",
        "note": "dropped tail columns are sliced away and never re-fed; outputs identical under corruption",
    }))

    # --- check 5: single fused call per hop
    single_ok = bool(len(chunks) > 0 and rts_engine._graph_calls == len(chunks)
                     and rts_engine._separate_refresh_calls == 0
                     and all(int(c.E_call) == int(geom.E) for c in full_hops))
    rows.append(_row("single_fused_call_per_hop", single_ok, {
        "n_hops": len(chunks), "graph_calls": int(rts_engine._graph_calls),
        "separate_refresh_calls": int(rts_engine._separate_refresh_calls),
        "graph_calls_equal_hops": bool(rts_engine._graph_calls == len(chunks)),
        "full_hop_E_list": sorted({int(c.E_call) for c in full_hops}),
        "expected_E": int(geom.E), "refresh_rows_per_hop": int(geom.refresh),
    }))

    # --- check 6: no large encoder serialization (cache reuse only)
    cdir = Path(cache_info["cache_dir"])
    before = cache_before if cache_before is not None else _snapshot_cache_dir(cdir)
    after = _snapshot_cache_dir(cdir)
    noser_passed = bool(cache_info.get("cache_hit") is True and before == after)
    rows.append(_row("no_large_encoder_serialization", noser_passed, {
        "cache_hit": bool(cache_info.get("cache_hit")), "cache_dir": str(cdir),
        "cache_path": cache_info.get("cache_path"), "cache_bytes": cache_info.get("cache_bytes"),
        "linpos_hit": bool(cache_info.get("linpos_hit")),
        "linpos_bytes": cache_info.get("linpos_bytes"),
        "cache_unchanged": bool(before == after),
        "large_encoder_serialization_calls": 0, "serialized_encoder_bytes": 0,
        "note": "build_encoder_session with direct_path cache hit; no build_patched_encoder_bytes / ONNX write",
    }))
    return rows, info


# ---------------------------------------------------------------------------
# dev-screen phase checkpoint/signature/runner
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Step5Paths:
    out_json: Path
    locked_out_json: Path
    step1_json: Path
    step3_json: Path
    split_json: Path
    ckpt_dir: Path
    cache_root: Path
    model_dir: Path


def resolve_paths(args) -> Step5Paths:
    def _abs(p):
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q)
    return Step5Paths(
        out_json=_abs(args.out_json), locked_out_json=_abs(args.locked_out_json),
        step1_json=_abs(args.step1_json), step3_json=_abs(args.step3_json),
        split_json=_abs(args.split_json), ckpt_dir=_abs(args.ckpt_dir),
        cache_root=_abs(args.cache_dir), model_dir=_abs(args.model_dir),
    )


def paths_dict(paths: Step5Paths) -> dict:
    return {k: str(v) for k, v in asdict(paths).items()}


def dev_screen_row_ids(items: Sequence[dict], enabled_configs: Sequence[str]) -> list[str]:
    return [f"dev_screen:{it['key']}:{cfg}:{arm}"
            for cfg in enabled_configs for arm in ARM_ORDER for it in items]


def graph_control_row_ids(configs: Sequence[str]) -> list[str]:
    return [f"graph_control:{cfg}:{chk}" for cfg in configs for chk in GRAPH_CONTROL_CHECKS]


def graph_control_checkpoint_signature(*, model_dir, manifest, configs, control_clip_key, script_sha) -> dict:
    return json.loads(json.dumps(s3.to_jsonable({
        "schema": SCHEMA_VERSION, "phase": "graph_control", "experiment_id": EXPERIMENT_ID,
        "model_fingerprint": s3.model_fingerprint(model_dir),
        "graph_opts": list(GRAPH_OPTS), "threads": REQUIRED_THREADS,
        "configs": {n: RTS_CONFIGS[n].as_dict() for n in configs},
        "control_clip_key": str(control_clip_key),
        "control_target_mel_frames": int(GRAPH_CONTROL_TARGET_MEL_FRAMES),
        "split_digest": s3.split_digest(manifest), "script_sha256": str(script_sha),
    })))


def dev_screen_checkpoint_signature(*, model_dir, manifest, enabled_configs, step3_gate) -> dict:
    return json.loads(json.dumps(s3.to_jsonable({
        "schema": SCHEMA_VERSION, "phase": "dev_screen", "experiment_id": EXPERIMENT_ID,
        "model_fingerprint": s3.model_fingerprint(model_dir),
        "graph_opts": list(GRAPH_OPTS), "threads": REQUIRED_THREADS,
        "rate": RATE, "feed_ms": FEED_MS, "normalizer": "running_aligned_to_encoder_Q_S",
        "candidate_derived": "rts_candidate_configs",
        "candidates": {n: RTS_CONFIGS[n].as_dict() for n in enabled_configs},
        "arms": list(ARM_ORDER), "arm_roles": dict(ARM_ROLES),
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "normalizer_revision": PRIMARY_NORMALIZER_REVISION,
        "dev_screen_pairs": manifest["splits"]["dev_screen"],
        "split_digest": s3.split_digest(manifest),
        "step3_gate_digest": step3_gate_digest(step3_gate),
    })))


def run_dev_screen_phase(*, paths: Step5Paths, enc_path: Path, enabled_configs: Sequence[str],
                         pending: Sequence[tuple[str, str, dict]], ckpt, done: dict, args, lock, guard,
                         build_session=se.build_encoder_session, tdt_factory=se.TDTDecoder,
                         clock_factory=None, timer: Callable[[], float] = time.perf_counter,
                         evaluate_fn: Callable = evaluate_clip_arm) -> tuple[list[dict], list[dict]]:
    """ORT dev-screen phase grouped by config/Q; one encoder session at a time."""
    _ensure_heavy_lock_held(lock)
    grouped: dict[str, list[tuple[str, dict]]] = {}
    for cfg_name, arm, item in pending:
        grouped.setdefault(str(cfg_name), []).append((str(arm), item))
    rows_out: list[dict] = []
    evidences: list[dict] = []
    for cfg_name in RTS_CONFIG_ORDER:
        if cfg_name not in grouped:
            continue
        cfg = RTS_CONFIGS[cfg_name]
        q = int(cfg.geometry.core_q)
        phase = f"dev_screen_{cfg_name}"
        ev = s3.preflight_ort_phase(
            phase, threads=args.threads, ort_version_getter=s3._installed_ort_version,
            disk_paths=_path_lister(paths), heavy_lock_held=True,
            lock_wait_s=getattr(lock, "wait_s", 0.0))
        t0 = time.perf_counter()
        with guard.acquire(phase):
            session = None
            tdt_decoder = None
            try:
                session, cache_info = _build_session_from_cache(enc_path, paths, q, build_session=build_session)
                tdt_decoder = tdt_factory(paths.model_dir, threads=REQUIRED_THREADS)
                engines = {
                    ARM_RTS: RTSEncoder(session, cfg.geometry, conv_halo=cfg.conv_halo,
                                        compute_mode="frozen_prefix", state_audit="cheap"),
                    ARM_RAW: RTSEncoder(session, cfg.raw_geometry, conv_halo=cfg.conv_halo,
                                        compute_mode="frozen_prefix", state_audit="cheap"),
                    ARM_ORACLE: RTSEncoder(session, cfg.geometry, conv_halo=cfg.conv_halo,
                                           compute_mode="full_refresh", use_iobinding=False,
                                           state_audit="cheap"),
                }
                todo = sorted(grouped[cfg_name], key=lambda pair: (ARM_ORDER.index(pair[0]), str(pair[1]["key"])))
                for i, (arm, item) in enumerate(todo, 1):
                    row_id = f"dev_screen:{item['key']}:{cfg_name}:{arm}"
                    if row_id in done:
                        continue
                    raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
                    row = evaluate_fn(engines[arm], tdt_decoder, cfg, raw, item, arm,
                                      dataset="dev_screen",
                                      clock=(clock_factory() if clock_factory is not None else None),
                                      timer=timer)
                    if row.get("row_id") != row_id:
                        raise RuntimeError(f"evaluated row_id {row.get('row_id')!r} != {row_id!r}")
                    ckpt.append(row)
                    done[row_id] = row
                    rows_out.append(row)
                    lat = row.get("latency") or {}
                    print(f"[step5:{cfg_name}:{arm}] {i}/{len(todo)} {item['key']} "
                          f"OASR={row.get('oasr_wer_percent'):.4f} lag50={lat.get('wall_lag_p50_s')} "
                          f"rtf={row.get('compute_rtf')} empty={row.get('empty')} "
                          f"loop={row.get('loop_4gram')}", flush=True)
                del engines
            finally:
                if tdt_decoder is not None:
                    del tdt_decoder
                if session is not None:
                    del session
                import gc
                gc.collect()
        ev.update({"cold_start_s": round(time.perf_counter() - t0, 3),
                   "config": cfg_name, "rows_run": len(rows_out), "measurement": "MEASURED"})
        evidences.append(ev)
    return rows_out, evidences


# ---------------------------------------------------------------------------
# locked evaluation (fenced, one-shot; never called by dev-screen run)
# ---------------------------------------------------------------------------
LOCKED_DATASETS = ("canaries", "libri90", "long27", "tv")


def load_locked_items(*, loader=None) -> list[tuple[str, dict]]:
    loader = loader or e1a.load_dataset_items
    work: list[tuple[str, dict]] = []
    for ds in LOCKED_DATASETS:
        items = loader(ROOT, TMP, ds, keys=None, limit=None)
        for it in items:
            rec = dict(it)
            rec["dataset"] = ds
            work.append((ds, rec))
    return work


def locked_row_ids(work: Sequence[tuple[str, dict]], cfg_name: str) -> list[str]:
    return [f"locked:{ds}:{it['key']}:{cfg_name}:{ARM_RTS}" for ds, it in work]


def locked_checkpoint_signature(*, model_dir, frozen_config: dict, work: Sequence[tuple[str, dict]]) -> dict:
    return json.loads(json.dumps(s3.to_jsonable({
        "schema": SCHEMA_VERSION, "phase": "locked_eval", "experiment_id": EXPERIMENT_ID,
        "model_fingerprint": s3.model_fingerprint(model_dir),
        "graph_opts": list(GRAPH_OPTS), "threads": REQUIRED_THREADS, "rate": RATE, "feed_ms": FEED_MS,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "frozen_config_sha256": frozen_config["frozen_config_sha256"],
        "selected_config": frozen_config["selected_config"], "arm": ARM_RTS,
        "row_ids": locked_row_ids(work, frozen_config["selected_config"]),
    })))


def run_locked_eval_phase(*, paths: Step5Paths, enc_path: Path, frozen_config: dict,
                          work: Sequence[tuple[str, dict]], pending: Sequence[tuple[str, dict]],
                          ckpt, done: dict, args, lock, guard,
                          build_session=se.build_encoder_session, tdt_factory=se.TDTDecoder,
                          timer: Callable[[], float] = time.perf_counter) -> tuple[list[dict], dict]:
    _ensure_heavy_lock_held(lock)
    name = frozen_config["selected_config"]
    cfg = RTS_CONFIGS[name]
    q = int(cfg.geometry.core_q)
    phase = f"locked_eval_{name}"
    ev = s3.preflight_ort_phase(
        phase, threads=args.threads, ort_version_getter=s3._installed_ort_version,
        disk_paths=_path_lister(paths), heavy_lock_held=True, lock_wait_s=getattr(lock, "wait_s", 0.0))
    rows_out: list[dict] = []
    t0 = time.perf_counter()
    with guard.acquire(phase):
        session = None
        tdt_decoder = None
        try:
            session, cache_info = _build_session_from_cache(enc_path, paths, q, build_session=build_session)
            tdt_decoder = tdt_factory(paths.model_dir, threads=REQUIRED_THREADS)
            engine = RTSEncoder(session, cfg.geometry, conv_halo=cfg.conv_halo,
                                compute_mode="frozen_prefix", state_audit="cheap")
            for i, (ds, item) in enumerate(pending, 1):
                row_id = f"locked:{ds}:{item['key']}:{name}:{ARM_RTS}"
                if row_id in done:
                    continue
                raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
                row = evaluate_clip_arm(engine, tdt_decoder, cfg, raw, item, ARM_RTS,
                                        dataset=ds, clock=None, timer=timer)
                if row.get("row_id") != row_id:
                    raise RuntimeError(f"locked row_id {row.get('row_id')!r} != {row_id!r}")
                ckpt.append(row)
                done[row_id] = row
                rows_out.append(row)
                print(f"[step5:locked:{ds}] {i}/{len(pending)} {item['key']} "
                      f"OASR={row.get('oasr_wer_percent'):.4f} rtf={row.get('compute_rtf')}", flush=True)
            del engine
        finally:
            if tdt_decoder is not None:
                del tdt_decoder
            if session is not None:
                del session
            import gc
            gc.collect()
    ev.update({"cold_start_s": round(time.perf_counter() - t0, 3), "config": name,
               "rows_run": len(rows_out), "measurement": "MEASURED"})
    return rows_out, ev


def assemble_locked_summary(rows: Sequence[dict], *, dataset_keys: dict, u24_libri90_keys: Sequence[str],
                            frozen_config: dict) -> dict:
    name = frozen_config["selected_config"]
    summaries = {}
    for ds in LOCKED_DATASETS:
        ds_rows = [r for r in rows if r.get("dataset") == ds]
        summaries[ds] = summarize_arm_rows(ds_rows, arm=ARM_RTS, config_name=name,
                                           expected_keys=dataset_keys.get(ds))
    u24_keys = set(str(k) for k in u24_libri90_keys)
    u24_rows = [r for r in rows if r.get("dataset") == "canaries"
                or (r.get("dataset") == "libri90" and str(r.get("key")) in u24_keys)]
    u24 = summarize_arm_rows(u24_rows, arm=ARM_RTS, config_name=name, expected_keys=None)
    u24["n_expected"] = 22
    u24["complete"] = bool(len(u24_rows) == 22 and u24["all_paced"])
    overall = summarize_arm_rows(rows, arm=ARM_RTS, config_name=name, expected_keys=None)
    overall["n_expected"] = None
    overall["complete"] = bool(rows) and all(summaries[ds]["complete"] for ds in LOCKED_DATASETS)
    libri = summaries["libri90"]
    canaries = summaries["canaries"]
    all_empty = sum(int(summaries[d]["empty_count"]) for d in LOCKED_DATASETS)
    all_loop = sum(int(summaries[d]["loop_4gram_count"]) for d in LOCKED_DATASETS)
    all_collapsed = sum(int(summaries[d]["collapsed_count"]) for d in LOCKED_DATASETS)
    gates = {
        "all_locked_sets_complete": bool(overall["complete"]),
        "libri90_oasr_wer_le_4_0_percent": bool(
            libri["complete"] and libri["oasr_wer_percent"] is not None
            and float(libri["oasr_wer_percent"]) <= LOCKED_LIBRI90_OASR_WER_MAX_PERCENT),
        "libri90_compute_rtf_le_0_20": bool(
            libri["complete"] and libri["compute_rtf"] is not None
            and float(libri["compute_rtf"]) <= HARD_COMPUTE_RTF),
        "libri90_wall_lag_p50_le_0_56": bool(
            libri["complete"] and libri["wall_lag_p50_s"] is not None
            and float(libri["wall_lag_p50_s"]) <= HARD_WALL_LAG_MAX_S),
        "zero_collapses_all_locked_sets": bool(all_empty == 0 and all_loop == 0 and all_collapsed == 0),
        "canaries_zero_collapses": bool(canaries["empty_count"] == 0 and canaries["loop_4gram_count"] == 0
                                        and canaries["collapsed_count"] == 0),
        "single_fused_call_all_rows": bool(overall["fused_single_call_all_rows"]),
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"
    return {
        "verdict": verdict, "gates": gates, "selected_config": name,
        "selected_arm": ARM_RTS, "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "frozen_config_sha256": frozen_config["frozen_config_sha256"],
        "thresholds": {"libri90_oasr_wer_max_percent": LOCKED_LIBRI90_OASR_WER_MAX_PERCENT,
                       "compute_rtf_max": HARD_COMPUTE_RTF, "wall_lag_p50_max_s": HARD_WALL_LAG_MAX_S,
                       "collapses_max": 0},
        "datasets": summaries, "overall": overall, "u24_paced22": u24,
        "u24_paced22_definition": "CANARY_12 (12) + first 10 Libri90 clips (10), subset of locked rows; no extra inference",
        "alignment_clock": "model_clock", "gate_eligible": False,
        "gate_eligible_reason": MODEL_CLOCK_GATE_REASON,
        "measurement_label": "MEASURED",
        "locked_eval_run": True,
        "single_locked_eval_run_once": True,
    }


# ---------------------------------------------------------------------------
# result assembly + dry-run / check-env payloads
# ---------------------------------------------------------------------------
def _expected_dev_keys(manifest: dict) -> list[str]:
    return [f"{s}:{i}" for s, i in s3.normalize_pairs(manifest["splits"]["dev_screen"])]


def _runtime_block(runtime: Optional[dict], *, dry_run: bool, guard_stats: Optional[dict],
                   phases: Sequence[dict], model_evidence: Optional[dict]) -> dict:
    guarded = dict(guard_stats or {})
    phases_j = [s3.to_jsonable(p) for p in phases]
    ran = [p for p in phases_j if not p.get("skipped")]
    return {
        "ort_version": (runtime or {}).get("ort_version"),
        "required_ort_version": REQUIRED_ORT_VERSION,
        "ort_version_asserted": (bool(ran) and all(p.get("ort_version_asserted") is True for p in ran)),
        "threads": REQUIRED_THREADS,
        "threads_asserted": (bool(ran) and all(p.get("threads_asserted") is True for p in ran)),
        "ep": ("NOT_RUN_NO_ORT" if dry_run else "CPUExecutionProvider"),
        "cpu": (runtime or {}).get("cpu") or s3._cpu_name(),
        "heavy_lock_path": str(HEAVY_LOCK),
        "heavy_lock_asserted_for_all_ort_phases": (bool(ran) and all(p.get("heavy_lock_held") is True for p in ran)),
        "one_encoder_session_asserted": bool(int(guarded.get("max_concurrent_encoder_sessions", 0) or 0) <= 1),
        "max_concurrent_encoder_sessions": int(guarded.get("max_concurrent_encoder_sessions", 0) or 0),
        "encoder_sessions_acquired": int(guarded.get("total_encoder_sessions_acquired", 0) or 0),
        "session_guard": guarded,
        "phases": phases_j,
        "model": model_evidence or {
            "encoder_weights": "unmodified frozen encoder.int8.onnx (same single model; no teacher/sidecar)",
            "weights_modified": False, "evidence": None,
        },
        "single_model_no_teacher_no_sidecar": True,
    }


def assemble_result(*, split_manifest: dict, step1_advisory: dict, step3_gate: dict,
                    graph_control: Optional[dict], graph_control_rows: Sequence[dict],
                    dev_rows: Sequence[dict], enabled_configs: Sequence[str],
                    phase_evidence: Sequence[dict], runtime: Optional[dict], error: Optional[str],
                    dry_run: bool, written_paths: Optional[dict], session_guard_stats: Optional[dict],
                    script_sha: str, frozen_at_utc: Optional[str] = None,
                    locked_summary: Optional[dict] = None, state_harness: Optional[dict] = None) -> dict:
    dev_keys = _expected_dev_keys(split_manifest)
    gc_block = graph_control
    if gc_block is None and graph_control_rows:
        gc_block = build_graph_control_from_rows(graph_control_rows, enabled_configs)
    gc_block = gc_block or {
        "phase": "graph_control", "passed": False, "configs_checked": [],
        "n_configs_checked": 0, "checks": {}, "whole_utterance_bit_exact": False,
        "bit_exact_all_hops": False, "state_geometry_assertions_passed": False,
        "state_hash_chain_passed": False, "zero_stale_tail_passed": False,
        "single_call_fused_passed": False, "no_large_serialization_passed": False,
        "digest": None, "note": "not run",
    }
    dev_block = assemble_dev_screen_block(dev_rows, expected_keys=dev_keys,
                                          enabled_configs=enabled_configs, graph_control=gc_block)
    selection = select_dev_screen_candidate(dev_block["configs"], step3_gate, expected_n=len(dev_keys))
    controls = build_controls_block(dev_block["configs"], gc_block)
    frozen = None
    if selection.get("selected") and not dry_run and error is None:
        frozen = freeze_candidate_config(
            selected_name=selection["selected"], config_summaries=dev_block["configs"],
            selection=selection, step3_gate=step3_gate, graph_control=gc_block,
            script_sha=script_sha, frozen_at_utc=frozen_at_utc)
    fence = evaluate_locked_eval_fence(
        frozen_config=frozen, step3_gate=step3_gate, graph_control=gc_block,
        dev_screen_selection=selection, current_script_sha256=script_sha,
        step1_advisory=step1_advisory)
    configs_done = all(
        dev_block["configs"].get(n, {}).get("arms", {}).get(a, {}).get("complete") is True
        for n in enabled_configs for a in ARM_ORDER) if enabled_configs else False
    complete = bool(not dry_run and error is None and gc_block["passed"] and configs_done
                    and bool(enabled_configs))
    measurement_label = "NOT_MEASURED" if (dry_run or locked_summary is None and error is not None
                                           and not dev_rows) else "MEASURED"
    if locked_summary is not None:
        measurement_label = "MEASURED"
    step3_block = dict(step3_gate)
    step3_block["gate_digest"] = step3_gate_digest(step3_gate)
    result = {
        "schema_version": SCHEMA_VERSION, "experiment_id": EXPERIMENT_ID,
        "timestamp_iso": s3.utc_now_iso(), "measurement_label": measurement_label,
        "complete": bool(complete), "error": error, "dry_run": bool(dry_run),
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "scorer": eval_contract.OASR_SCORER_NAME,
        "scorer_implementation": PRIMARY_SCORER_IMPLEMENTATION,
        "normalizer_revision": PRIMARY_NORMALIZER_REVISION,
        "plan": {
            "mechanism": "contiguous fused tail-refresh sliding prefix (RTS)",
            "sources": ["docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md §4",
                        "docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md v2 Step 5"],
            "supported_candidates": list(RTS_CONFIG_ORDER),
            "candidate_note": SUPPORTED_CANDIDATES_NOTE,
            "candidate_geometries": {n: RTS_CONFIGS[n].as_dict() for n in RTS_CONFIG_ORDER},
            "arms": {a: {"role": ARM_ROLES[a], "label": ARM_LABELS[a]} for a in ARM_ORDER},
            "refresh_is_contiguous_tail_only": True,
            "sparse_visited_frame_refresh_supported": False,
            "single_fused_24layer_call_per_hop": True,
            "decode_schedule": "stable_core_first_Q_non_tail_all_remaining_tail",
            "non_tail_decode_global": "[P,P+Q)",
            "tail_decode_global": "[P,T_expected)",
            "tdt_token_rewind": False,
        },
        "thresholds": {
            "hard_compute_rtf": HARD_COMPUTE_RTF, "hard_wall_lag_p50_max_s": HARD_WALL_LAG_MAX_S,
            "locked_libri90_oasr_wer_max_percent": LOCKED_LIBRI90_OASR_WER_MAX_PERCENT,
            "step1_advisory_unlock_percent": STEP1_ADVISORY_UNLOCK_PERCENT,
            "step1_advisory_is_never_a_hard_veto": True,
            "selection_metric": eval_contract.OASR_SCORER_NAME,
            "refresh_candidates_required": "measured Step-3 timing FIT for E=7 / E=9 only; no extrapolation",
        },
        "field_definitions": {
            "compute_rtf": ("paced work-conserving compute_s / audio_s; compute_s includes frontend "
                            "normalizer, single fused encoder call (incl. tail refresh), TDT decoder, "
                            "word-clock controller and python adapter overhead; sleeps excluded"),
            "wall_lag_p50_s / wall_lag_p95_s": ("paced 1x work-conserving stream-clock committed-token lag "
                                                 "under alignment_clock=model_clock; word committed by word clock"),
            "alignment_clock": "model_clock: t_s=(frame+1)*0.08; never acoustic forced alignment",
            "gate_eligible": "false for all model_clock rows per Wave-17 evaluation contract",
            "oasr_wer_percent": "official wave17_eval_contract:oasr_wer pooled micro percent (PRIMARY)",
        },
        "config": {
            "window_W_frames": RTS_W_FRAMES, "conv_halo_candidates": RTS_HALO,
            "whole_window_control_halo": "none (halo_scale=0.0, stock offline single_shot_encode)",
            "graph_opts": list(GRAPH_OPTS), "rate": RATE, "feed_ms": FEED_MS,
            "normalizer": "RunningNormalizer aligned to encoder geometry (Q, S) for RTS/raw, (Q,S) for oracle",
            "threads": REQUIRED_THREADS, "required_ort_version": REQUIRED_ORT_VERSION,
            "one_encoder_session": True, "same_frozen_weights": True, "teacher_at_runtime": False,
            "sidecar": False, "locked_eval_used_for_tuning": False,
            "no_large_encoder_serialization": True,
        },
        "splits": split_manifest.get("splits"), "split_book": split_manifest.get("split_book"),
        "split_discipline": {
            "seed": split_manifest.get("seed"), "source": split_manifest.get("source"),
            "split_counts": split_manifest.get("split_counts"),
            "disjoint": True, "disjoint_checks": split_manifest.get("disjoint_checks"),
            "dev_screen_composition": split_manifest.get("dev_screen_composition"),
            "dev_screen_is_only_selection_set": True,
            "locked_eval_used_for_tuning": False,
            "split_json": split_manifest.get("loaded_from"),
        },
        "locked_eval": {
            "run": bool(locked_summary is not None),
            "tuned_on": False,
            "manifest": split_manifest.get("locked_eval"),
            "note": ("dev_screen-only run: locked Libri90/long27/TV/CANARY_12/u24_paced22 are never run "
                     "or loaded for inference here; locked_eval_fence guards the separate one-shot run."),
        },
        "step1_advisory": step1_advisory,
        "step3_gate": step3_block,
        "graph_control": gc_block,
        "dev_screen": dev_block,
        "dev_screen_selection": selection,
        "controls": controls,
        "frozen_config": frozen,
        "locked_eval_fence": fence,
        "locked_eval_summary": locked_summary,
        "state_transition_harness": state_harness,
        "runtime": _runtime_block(runtime, dry_run=dry_run, guard_stats=session_guard_stats,
                                  phases=phase_evidence, model_evidence=None),
        "phases": [s3.to_jsonable(p) for p in phase_evidence],
        "written_paths": s3.to_jsonable(written_paths or {}),
        "notes": [
            "RTS is Q5/E7 and Q6/E9 only, subject to measured Step-3 timing (no extrapolated fit).",
            "Step-1 4.5% replay unlock is ADVISORY ONLY, never a hard veto; 5.538% still has potential.",
            "Only one encoder session and the same frozen encoder+decoder+joiner weights are used; no teacher/sidecar at runtime.",
            "Tail refresh is a short contiguous old tail rebuilt inside ONE 24-layer layer-by-layer call per hop; sparse TDT-visited frames are never fed through DWConv.",
            "Decoder schedule is stable-core only: non-tail [P,P+Q), tail [P,T_expected); mutable lookahead is never decoded early and no TDT token rewind is used.",
            "Full-refresh/oracle control rebuilds the whole prefix from cache_len=0 and is asserted bit-exact vs single_shot_encode in graph control.",
            "dev_screen selection uses official wave17_eval_contract:oasr_wer; locked evaluation is fenced and not run by default.",
            "All lag rows are model-clock paced work-conserving lags and gate_eligible=false per Wave-17 contract.",
        ],
    }
    return s3.to_jsonable(result)


def build_dry_run_state_harness(total_mel: int = 803) -> dict:
    """Pure detailed state-transition dry run for candidates + raw controls (no ORT)."""
    out = {}
    for name in RTS_CONFIG_ORDER:
        cfg = RTS_CONFIGS[name]
        for label, geom, mode in (("rts", cfg.geometry, "frozen_prefix"),
                                  ("raw_no_refresh", cfg.raw_geometry, "frozen_prefix"),
                                  ("whole_prefix_oracle_full_refresh", cfg.geometry, "full_refresh")):
            sim = simulate_rts_transitions(geom, total_mel, compute_mode=mode)
            out[f"{name}:{label}"] = {
                "geometry": geom.as_dict(), "compute_mode": mode, "total_mel": int(total_mel),
                "T_expected": int(sim["T_expected"]), "n_hops": int(sim["n_hops"]),
                "n_full_calls": int(sim["n_full_calls"]), "n_tail_calls": int(sim["n_tail_calls"]),
                "final_state": sim["final_state"].as_dict(),
                "feed_endpoints": list(extra_feed_frames(geom, total_mel)),
                "hops": [{
                    "hop": int(p.hop), "is_first": p.is_first, "is_tail": p.is_tail,
                    "anchor_before": p.anchor_before, "anchor_after": p.anchor_after,
                    "past_global": [int(p.anchor_before - p.past_len_before), int(p.anchor_before)],
                    "refresh_global": [p.refresh_global_start, p.refresh_global_end],
                    "refresh_kind": p.refresh_kind,
                    "new_global": [p.new_global_start, p.new_global_end],
                    "decode_global": [p.decode_global_start, p.decode_global_end],
                    "E_call": p.graph_E, "T_total": p.graph_T_total,
                    "relpos_T_total": p.relpos_T_total, "relpos_cols_needed": p.relpos_cols_needed,
                    "mel_window": [p.mel_start, p.mel_end], "sub_start": p.sub_start,
                    "keep": ([p.keep_lo, p.keep_hi] if p.keep_lo is not None else None),
                    "next_past_len": p.next_past_len, "dropped_tail_rows": p.dropped_tail_rows,
                    "resumable_after": p.resumable_after, "finished_after": p.finished_after,
                } for p in sim["plans"]],
            }
    return out


def dry_run_plan_payload(*, manifest: dict, enabled_configs: Sequence[str], step3_gate: dict,
                         step1_advisory: dict) -> dict:
    dev_keys = _expected_dev_keys(manifest)
    total_mel = 803  # crosses W=60 and ends with a remainder so every arm has a tail call
    harness = build_dry_run_state_harness(total_mel)
    planned_rows = {
        "graph_control_rows": len(graph_control_row_ids(enabled_configs)),
        "dev_screen_arms_per_config": list(ARM_ORDER),
        "dev_screen_rows_per_config": len(ARM_ORDER) * len(dev_keys),
        "planned_dev_screen_rows": len(enabled_configs) * len(ARM_ORDER) * len(dev_keys),
        "planned_locked_eval_rows_if_fenced_and_requested": len(LOCKED_DATASETS) * 0,
    }
    return {
        "dry_run": True, "measurement_label": "NOT_MEASURED",
        "note": ("DRY-RUN / NOT_MEASURED: pure state-transition harness only; no ORT session, no "
                 "HeavyLock, no inference, no locked eval."),
        "enabled_candidates": list(enabled_configs),
        "step3_overall_verdict": step3_gate.get("overall_verdict"),
        "step1_advisory_hard_veto": False,
        "dev_screen_keys": dev_keys,
        "planned_rows": planned_rows,
        "state_harness_synthetic_total_mel": int(total_mel),
        "state_harness": harness,
    }


def check_env_payload(paths: Step5Paths, args) -> dict:
    mp = se.resolve_model_paths(paths.model_dir)
    model_files = {}
    for nm in ("encoder", "decoder", "joiner", "tokens"):
        p = getattr(mp, nm)
        model_files[nm] = {"path": str(p), "exists": bool(p.exists()),
                           "size_bytes": (int(p.stat().st_size) if p.exists() else None)}
    cache_info = {}
    if Path(mp.encoder).exists():
        for name in RTS_CONFIG_ORDER:
            q = int(RTS_CONFIGS[name].geometry.core_q)
            cdir = cache_dir_for_q(paths.cache_root, q)
            info = s3.encoder_cache_info(cdir, q, Path(mp.encoder))
            info["require_cached_graph_ok"] = False
            try:
                require_cached_graph(Path(mp.encoder), cdir, q)
                info["require_cached_graph_ok"] = True
            except GraphCacheMissingError as exc:
                info["require_cached_graph_error"] = str(exc)[:300]
            cache_info[name] = info
    artifacts = {}
    for key, p in (("step1", paths.step1_json), ("step3", paths.step3_json),
                   ("split", paths.split_json), ("out", paths.out_json)):
        artifacts[key] = {"path": str(p), "exists": bool(p.exists()),
                          "size_bytes": (int(p.stat().st_size) if p.exists() else None)}
    return {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION,
        "primary_scorer": eval_contract.OASR_SCORER_NAME,
        "ort_version_installed": s3._metadata_ort_version(),
        "required_ort_version": REQUIRED_ORT_VERSION, "threads": REQUIRED_THREADS,
        "model_dir": str(paths.model_dir), "model_files": model_files,
        "cache_root": str(paths.cache_root), "cache_by_candidate": cache_info,
        "artifacts": artifacts, "heavy_lock": str(HEAVY_LOCK),
        "heavy_lock_busy": HEAVY_LOCK.exists(),
        "candidates": {n: RTS_CONFIGS[n].as_dict() for n in RTS_CONFIG_ORDER},
        "arms": {a: {"role": ARM_ROLES[a]} for a in ARM_ORDER},
        "supports": {"dry_run": True, "graph_control_only": True, "run_locked_eval": "fenced_one_shot"},
    }


def _minimal_result(error: str, *, written_paths: Optional[dict] = None, phase: str = "pre-work") -> dict:
    return s3.to_jsonable({
        "schema_version": SCHEMA_VERSION, "experiment_id": EXPERIMENT_ID,
        "timestamp_iso": s3.utc_now_iso(), "measurement_label": "NOT_MEASURED",
        "complete": False, "gate_verdict": "BLOCKED", "error": str(error), "error_phase": phase,
        "written_paths": written_paths or {},
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Wave-17 Step 5: contiguous fused tail-refresh sliding prefix (RTS) scaffold "
                    "(Q5/E7, Q6/E9; dev_screen-only official OASR selection; fenced locked eval)")
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--locked-out-json", default=str(DEFAULT_LOCKED_OUT))
    ap.add_argument("--step1-json", default=str(DEFAULT_STEP1_JSON))
    ap.add_argument("--step3-json", default=str(DEFAULT_STEP3_JSON))
    ap.add_argument("--split-json", default=str(DEFAULT_SPLIT_JSON))
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_ROOT),
                    help="root of per-Q Step-3 patched-graph caches (<root>/q<Q>); never serialized here")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--threads", type=int, default=REQUIRED_THREADS)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--check-env", action="store_true",
                    help="print environment/cache/artifact report; no ORT, no lock")
    ap.add_argument("--dry-run", action="store_true",
                    help="pure state-transition harness + NOT_MEASURED schema; no ORT, no lock")
    ap.add_argument("--graph-control-only", action="store_true",
                    help="run only the HeavyLock-guarded graph-control phase (controls A/D/E)")
    ap.add_argument("--allow-borderline-timing", action="store_true",
                    help="allow dev/graph research on borderline Step-3 timing; never relaxes locked-eval gates")
    ap.add_argument("--run-locked-eval", action="store_true",
                    help="fenced one-shot locked evaluation (requires open fence + frozen config)")
    ap.add_argument("--frozen-config", default=None, help="frozen config JSON for --run-locked-eval")
    ap.add_argument("--dev-result-json", default=None,
                    help="dev_screen result JSON containing frozen config/evidence (default: --out-json)")
    return ap.parse_args(argv)


def _print_summary(result: dict) -> None:
    sel = result.get("dev_screen_selection") or {}
    fence = result.get("locked_eval_fence") or {}
    gc = result.get("graph_control") or {}
    print(f"[wave17-step5] label={result.get('measurement_label')} complete={result.get('complete')} "
          f"error={result.get('error')}", flush=True)
    print(f"[wave17-step5] step3_gate={((result.get('step3_gate') or {}).get('overall_verdict'))} "
          f"step1_advisory_hard_veto={((result.get('step1_advisory') or {}).get('hard_veto'))}", flush=True)
    print(f"[wave17-step5] graph_control_passed={gc.get('passed')} "
          f"bit_exact={gc.get('bit_exact_all_hops')} zero_stale_tail={gc.get('zero_stale_tail_passed')}", flush=True)
    print(f"[wave17-step5] dev_screen_selection={sel.get('verdict')} "
          f"frozen_config={bool(result.get('frozen_config'))} locked_eval_fence_open={fence.get('open')} "
          f"locked_eval_run={((result.get('locked_eval') or {}).get('run'))}", flush=True)


def _enabled_configs(step3_gate: dict, *, allow_borderline: bool = False) -> list[str]:
    if allow_borderline:
        return list(RTS_CONFIG_ORDER)
    return [n for n in RTS_CONFIG_ORDER if ((step3_gate.get("candidates") or {}).get(n) or {}).get("enabled")]


def _load_ckpt(directory: Path, signature: dict):
    sig = json.loads(json.dumps(s3.to_jsonable(signature), sort_keys=True))
    return paced.Checkpoint(Path(directory), sig)


def _load_locked_eval_main(args, paths: Step5Paths, manifest: dict, step1_advisory: dict,
                           step3_gate: dict) -> int:
    frozen_path = Path(args.frozen_config) if args.frozen_config else None
    if frozen_path is None:
        raise LockedEvalFenceError("--run-locked-eval requires --frozen-config <frozen_config.json>")
    frozen_doc = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen = frozen_doc.get("frozen_config", frozen_doc) if isinstance(frozen_doc, dict) else None
    dev_result_path = Path(args.dev_result_json) if args.dev_result_json else paths.out_json
    dev_result = json.loads(dev_result_path.read_text(encoding="utf-8")) if dev_result_path.exists() else {}
    result_frozen = dev_result.get("frozen_config")
    if not isinstance(result_frozen, dict) or (result_frozen or {}).get("frozen_config_sha256") != (frozen or {}).get("frozen_config_sha256"):
        raise LockedEvalFenceError("frozen config does not match the frozen_config frozen in the dev_screen result")
    fence = evaluate_locked_eval_fence(
        frozen_config=frozen, step3_gate=step3_gate, graph_control=dev_result.get("graph_control"),
        dev_screen_selection=dev_result.get("dev_screen_selection"),
        current_script_sha256=script_sha256(), step1_advisory=step1_advisory)
    assert_locked_eval_allowed(fence)
    name = frozen["selected_config"]
    once_dir = paths.ckpt_dir / "locked_eval_once"
    marker = locked_eval_once_begin(once_dir, frozen["frozen_config_sha256"])
    work = load_locked_items()
    dataset_keys = {ds: [str(it["key"]) for d, it in work if d == ds] for ds in LOCKED_DATASETS}
    libri_keys = dataset_keys["libri90"]
    sig = locked_checkpoint_signature(model_dir=paths.model_dir, frozen_config=frozen, work=work)
    ckpt = _load_ckpt(paths.ckpt_dir / "locked_eval", sig)
    all_ids = set(locked_row_ids(work, name))
    done = {k: v for k, v in ckpt.load_rows().items() if k in all_ids}
    pending = [(ds, it) for ds, it in work if f"locked:{ds}:{it['key']}:{name}:{ARM_RTS}" not in done]
    phases: list[dict] = []
    guard = s3.EncoderSessionGuard()
    runtime: dict = {"ort_version": None, "cpu": s3._cpu_name()}
    try:
        enc_path = Path(se.resolve_model_paths(paths.model_dir).encoder)
        if pending:
            for p in _path_lister(paths):
                s3.disk_space_preflight(p, min_free_bytes=MIN_FREE_BYTES)
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                _rows, ev = run_locked_eval_phase(
                    paths=paths, enc_path=enc_path, frozen_config=frozen, work=work, pending=pending,
                    ckpt=ckpt, done=done, args=args, lock=lock, guard=guard)
                runtime["ort_version"] = ev.get("ort_version")
                phases.append(ev)
        rows = [done[k] for k in locked_row_ids(work, name) if k in done]
        summary = assemble_locked_summary(rows, dataset_keys=dataset_keys,
                                          u24_libri90_keys=libri_keys[:10], frozen_config=frozen)
        summary["locked_eval_fence"] = fence
        summary["n_rows_checkpointed"] = len(rows)
        summary["runtime"] = _runtime_block(runtime, dry_run=False, guard_stats=guard.stats(),
                                            phases=phases, model_evidence=None)
        summary["script_sha256"] = script_sha256()
        summary["written_paths"] = paths_dict(paths)
        out_path = paths.locked_out_json
        s3._write_json_atomic(out_path, s3.to_jsonable(summary))
        locked_eval_once_complete(marker, result_path=out_path, verdict=summary["verdict"])
        print(f"[wave17-step5] LOCKED EVAL verdict={summary['verdict']} rows={len(rows)} "
              f"gates={summary['gates']} wrote {out_path}", flush=True)
        return 0 if summary["verdict"] == "PASS" else 1
    except Exception as exc:  # marker intentionally remains "started" (run ONCE discipline)
        print(f"[wave17-step5] locked eval failed after one-shot marker: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return 2


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        s3.require_threads_2(args.threads)
        if args.lock_max_wait is not None and args.lock_max_wait < 0:
            raise ValueError("--lock-max-wait must be >= 0")
    except Exception as exc:  # noqa: BLE001
        print(f"[wave17-step5] argument error: {exc}", file=sys.stderr)
        return 2
    paths = resolve_paths(args)
    if args.check_env:
        print(json.dumps(s3.to_jsonable(check_env_payload(paths, args)), indent=1))
        return 0
    try:
        inputs = s3.collect_split_inputs(TMP)
        manifest = s3.build_or_load_split_manifest(paths.split_json, inputs, seed=args.split_seed)
    except Exception as exc:  # noqa: BLE001
        msg = f"split error: {type(exc).__name__}: {exc}"
        print(f"[wave17-step5] {msg}", file=sys.stderr)
        s3._write_json_atomic(paths.out_json, _minimal_result(msg, written_paths=paths_dict(paths),
                                                              phase="split"))
        return 2
    step1_payload, step1_meta = load_json_artifact(paths.step1_json)
    step3_payload, step3_meta = load_json_artifact(paths.step3_json)
    step1_advisory = evaluate_step1_advisory(step1_payload, source_meta=step1_meta)
    step3_gate = evaluate_step3_gate(step3_payload, source_meta=step3_meta)
    script_sha = script_sha256()
    enabled = _enabled_configs(step3_gate, allow_borderline=bool(args.allow_borderline_timing))
    written = paths_dict(paths)
    if args.dry_run:
        plan = dry_run_plan_payload(manifest=manifest, enabled_configs=enabled,
                                    step3_gate=step3_gate, step1_advisory=step1_advisory)
        result = assemble_result(
            split_manifest=manifest, step1_advisory=step1_advisory, step3_gate=step3_gate,
            graph_control=None, graph_control_rows=[], dev_rows=[], enabled_configs=enabled,
            phase_evidence=[], runtime=None, error=None, dry_run=True, written_paths=written,
            session_guard_stats=None, script_sha=script_sha)
        result["dry_run_plan"] = s3.to_jsonable(plan)
        s3._write_json_atomic(paths.out_json, result)
        _print_summary(result)
        print(f"[wave17-step5] dry-run wrote {paths.out_json}; no ORT session and no HeavyLock", flush=True)
        return 0
    if args.run_locked_eval:
        try:
            return _load_locked_eval_main(args, paths, manifest, step1_advisory, step3_gate)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            print(f"[wave17-step5] locked-eval fence/error: {exc}", file=sys.stderr, flush=True)
            return 3
    # -------- real dev-screen path (HeavyLock-guarded ORT phases only) --------
    phase_evidence: list[dict] = []
    guard = s3.EncoderSessionGuard()
    runtime: dict = {"ort_version": None, "cpu": s3._cpu_name()}
    error: Optional[str] = None
    exit_code = 0
    gc_rows_all: list[dict] = []
    dev_rows_all: list[dict] = []
    gc_block: Optional[dict] = None
    frozen_at_utc: Optional[str] = None
    try:
        if not enabled:
            raise Step3TimingGateError(
                "no RTS candidate is enabled by measured Step-3 timing (need q5_e7 and/or q6_e9 "
                "verdict FIT from measured E=7/E=9 rows in " + str(paths.step3_json) + "); fail closed")
        dev_pairs = s3.normalize_pairs(manifest["splits"]["dev_screen"])
        expected_keys = [f"{s}:{i}" for s, i in dev_pairs]
        items = s3.load_pair_items(dev_pairs, role="dev_screen")
        if [str(it["key"]) for it in items] != expected_keys:
            raise s3.SplitDisciplineError("loaded dev_screen keys do not match split manifest order")
        enc_path = Path(se.resolve_model_paths(paths.model_dir).encoder)
        # fail loudly before any lock/ORT if a required cached graph is absent (no serialization)
        for name in enabled:
            require_cached_graph(enc_path, cache_dir_for_q(paths.cache_root, RTS_CONFIGS[name].geometry.core_q),
                                 RTS_CONFIGS[name].geometry.core_q)
        # --- graph control checkpoint + pending rows
        gc_sig = graph_control_checkpoint_signature(
            model_dir=paths.model_dir, manifest=manifest, configs=enabled,
            control_clip_key=str(items[0]["key"]), script_sha=script_sha)
        gc_ckpt = _load_ckpt(paths.ckpt_dir / "graph_control", gc_sig)
        gc_ids = set(graph_control_row_ids(enabled))
        gc_done = {k: v for k, v in gc_ckpt.load_rows().items() if k in gc_ids}
        pending_gc = [rid for rid in graph_control_row_ids(enabled) if rid not in gc_done]
        if pending_gc:
            for p in _path_lister(paths):
                s3.disk_space_preflight(p, min_free_bytes=MIN_FREE_BYTES)
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                _r, evs = run_graph_control_phase(
                    paths=paths, enc_path=enc_path, configs=[RTS_CONFIGS[n] for n in enabled],
                    control_raw_mel=np.ascontiguousarray(np.asarray(items[0]["raw_mel"], dtype=np.float32)),
                    ckpt=gc_ckpt, done=gc_done, args=args, lock=lock, guard=guard)
                for ev in evs:
                    runtime["ort_version"] = ev.get("ort_version", runtime["ort_version"])
                    phase_evidence.append(ev)
        else:
            phase_evidence.append({"phase": "graph_control", "skipped": "all graph-control rows checkpointed"})
        gc_rows = [gc_done[k] for k in graph_control_row_ids(enabled) if k in gc_done]
        gc_rows_all = gc_rows
        gc_block = build_graph_control_from_rows(gc_rows, enabled)
        if not gc_block["passed"]:
            raise GraphControlError(
                "graph-control phase did not pass all checks: " +
                ", ".join(c for c in GRAPH_CONTROL_CHECKS if not gc_block["checks"].get(c, {}).get("passed")))
        if args.graph_control_only:
            result = assemble_result(
                split_manifest=manifest, step1_advisory=step1_advisory, step3_gate=step3_gate,
                graph_control=gc_block, graph_control_rows=gc_rows, dev_rows=[], enabled_configs=enabled,
                phase_evidence=phase_evidence, runtime=runtime, error=None, dry_run=False,
                written_paths=written, session_guard_stats=guard.stats(), script_sha=script_sha)
            s3._write_json_atomic(paths.out_json, result)
            _print_summary(result)
            print(f"[wave17-step5] graph-control-only wrote {paths.out_json}", flush=True)
            return 0
        # --- dev-screen phase checkpoint + pending rows
        dev_sig = dev_screen_checkpoint_signature(
            model_dir=paths.model_dir, manifest=manifest, enabled_configs=enabled, step3_gate=step3_gate)
        dev_ckpt = _load_ckpt(paths.ckpt_dir / "dev_screen", dev_sig)
        dev_ids = set(dev_screen_row_ids(items, enabled))
        dev_done = {k: v for k, v in dev_ckpt.load_rows().items() if k in dev_ids}
        pending_dev: list[tuple[str, str, dict]] = []
        for name in enabled:
            for arm in ARM_ORDER:
                for it in items:
                    rid = f"dev_screen:{it['key']}:{name}:{arm}"
                    if rid not in dev_done:
                        pending_dev.append((name, arm, it))
        if pending_dev:
            for p in _path_lister(paths):
                s3.disk_space_preflight(p, min_free_bytes=MIN_FREE_BYTES)
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                _r, evs = run_dev_screen_phase(
                    paths=paths, enc_path=enc_path, enabled_configs=enabled, pending=pending_dev,
                    ckpt=dev_ckpt, done=dev_done, args=args, lock=lock, guard=guard)
                for ev in evs:
                    runtime["ort_version"] = ev.get("ort_version", runtime["ort_version"])
                    phase_evidence.append(ev)
        else:
            phase_evidence.append({"phase": "dev_screen", "skipped": "all dev_screen rows checkpointed"})
        dev_rows_all = [dev_done[k] for k in dev_screen_row_ids(items, enabled) if k in dev_done]
        result = assemble_result(
            split_manifest=manifest, step1_advisory=step1_advisory, step3_gate=step3_gate,
            graph_control=gc_block, graph_control_rows=gc_rows, dev_rows=dev_rows_all,
            enabled_configs=enabled, phase_evidence=phase_evidence, runtime=runtime, error=None,
            dry_run=False, written_paths=written, session_guard_stats=guard.stats(),
            script_sha=script_sha, frozen_at_utc=frozen_at_utc)
        s3._write_json_atomic(paths.out_json, result)
        _print_summary(result)
        print(f"[wave17-step5] wrote {paths.out_json}", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        exit_code = 2 if isinstance(exc, (Step5Error, s3.SplitDisciplineError, s3.Step3Error)) else 1
        result = assemble_result(
            split_manifest=manifest, step1_advisory=step1_advisory, step3_gate=step3_gate,
            graph_control=gc_block, graph_control_rows=gc_rows_all, dev_rows=dev_rows_all,
            enabled_configs=enabled, phase_evidence=phase_evidence, runtime=runtime, error=error,
            dry_run=False, written_paths=written, session_guard_stats=guard.stats(),
            script_sha=script_sha, frozen_at_utc=frozen_at_utc)
        s3._write_json_atomic(paths.out_json, result)
        _print_summary(result)
        print(f"[wave17-step5] wrote {paths.out_json} exit={exit_code}", flush=True)
        return exit_code


if __name__ == "__main__":
    sys.exit(main())



