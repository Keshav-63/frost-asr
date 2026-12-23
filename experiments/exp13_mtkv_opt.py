#!/usr/bin/env python3
"""Exp 1.3 / M2-S3: paced MT-KV, probe-speed arms, and saved-trace LA sweep.

Three real arms share the existing :class:`MTKVPacedAdapter` protocol:

``baseline``
    Stock Q_tick=4 MT-KV.  This is the driver for the missing paced five-clock
    metrics on canaries + Libri90(limit 10).
``vad``
    Stock Q_tick=4 commits/probes, but probes are skipped after >0.32 s of
    contiguous low energy.  This module intentionally uses an explicit frozen
    noise-floor log-mel energy gate (no Silero download or hidden fallback).
    Commits and EOS are never gated.
``q8_reuse``
    Q_tick=8 with ephemeral probe-prefix KV/conv-state reuse.  A flexible conv
    state slice input lets the *same* encoder session use state offset Q=16 on
    commits and offset E on ephemeral probes.  Only the new eight-row tail is
    encoded on continuation probes.  The commit path remains the stock U24 Q16
    path and is checked bit-exactly against U24 on every evaluated row.

Incremental previews are not claimed to equal a fresh full-E probe: previously
encoded prefix rows are frozen while new future rows arrive.  They are ephemeral
and are always discarded before commit.  Q8's stock schedule has four warmup
probes (14/22/30/38) and one steady probe (32), so prefix reuse occurs only in
warmup; reducing steady probe count is a separate part of the Q8 speedup.

The real driver measures ``compute_rtf`` (pacing sleep and U24 verification are
excluded) against the recorded 0.45436 single-max baseline.  No real execution
occurs at import, in ``--dry-run``, or in ``--la-sweep-only`` mode.

Saved-trace replay reads ``rows.jsonl`` from the Wave-15 single-max checkpoint
without modifying it and sweeps k={1,2,3}, holdback={0,1,2}, max_rewrites={1,2,3}.
Retractions count old visible words beyond the token-LCP that disappear or are
replaced.  Flicker is word edit distance between consecutive visible snapshots,
pooled per 100 final-spine words.  Strict LA/spine conflicts are retained as
first-class failure metrics.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import platform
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
DEFAULT_TRACE_CKPT = TMP / "wave15" / "mtkv_libri90_smax_ckpt"

from frost.stream import stateful_encoder as se  # noqa: E402  (no ORT at import)
from frost.stream.local_agreement import (  # noqa: E402
    LocalAgreementPolicy,
    SpineConflictError,
    pieces_to_text,
)
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402

SINGLE_MAX_BASELINE_RTF = 0.45436
RTF_SPEED_GATE = 0.35
ARMS = ("baseline", "vad", "q8_reuse")
LA_KS = (1, 2, 3)
LA_HOLDBACKS = (0, 1, 2)
LA_MAX_REWRITES = (1, 2, 3)
FLEX_STATE_START = "convsub/state_starts"
FLEX_STATE_END = "convsub/state_ends"


# ---------------------------------------------------------------------------
# Explicit energy/VAD gate (pure, causal, no model/download)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnergyGateConfig:
    calibration_s: float = 0.32
    min_low_s: float = 0.32
    speech_margin_db: float = 6.0
    frame_s: float = 0.01

    def __post_init__(self):
        for name in ("calibration_s", "min_low_s", "speech_margin_db", "frame_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >=0")
        if self.calibration_s <= 0.0 or self.min_low_s <= 0.0 or self.frame_s <= 0.0:
            raise ValueError("calibration_s/min_low_s/frame_s must be >0")


class EnergyProbeGate:
    """Frozen-first-0.32 s noise-floor gate over raw log-mel power.

    Frame power is ``mean(exp(log_mel))`` and frame dB is ``10*log10(power)``.
    The noise floor is the 20th percentile of the first 32 frames.  Later frames
    below ``noise_floor + 6 dB`` accrue low-energy time.  Calibration frames
    themselves never trigger a skip, and the strict rule is ``low_s > 0.32``.
    """

    label = "energy_logmel_frozen_noise_p20_first_0.32s_plus_6dB"

    def __init__(self, config: EnergyGateConfig = EnergyGateConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self._calibration: list[float] = []
        self._calibration_n = max(1, int(round(self.config.calibration_s / self.config.frame_s)))
        self.noise_floor_db: Optional[float] = None
        self.low_s = 0.0
        self.frames_seen = 0

    @property
    def calibrated(self) -> bool:
        return self.noise_floor_db is not None

    @property
    def should_skip_probe(self) -> bool:
        return bool(self.calibrated and self.low_s > self.config.min_low_s + 1e-12)

    def update(self, raw_log_mel: np.ndarray) -> dict:
        raw = np.asarray(raw_log_mel, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
            raise ValueError(f"raw_log_mel must be [128,n], got {raw.shape}")
        # Avoid overflow for synthetic inputs while retaining ordinary log-mel range.
        power = np.exp(np.clip(raw.astype(np.float64), -80.0, 20.0))
        frame_db = 10.0 * np.log10(np.maximum(np.mean(power, axis=0), 1e-12))
        for value in frame_db:
            value = float(value)
            self.frames_seen += 1
            if not self.calibrated:
                self._calibration.append(value)
                if len(self._calibration) >= self._calibration_n:
                    self.noise_floor_db = float(np.percentile(self._calibration, 20.0))
                # Conservative startup: no low-time accumulation during calibration.
                self.low_s = 0.0
                continue
            is_low = value < self.noise_floor_db + self.config.speech_margin_db
            self.low_s = self.low_s + self.config.frame_s if is_low else 0.0
        return {
            "frames": int(raw.shape[1]), "low_s": float(self.low_s),
            "noise_floor_db": self.noise_floor_db, "skip": self.should_skip_probe,
            "backend": self.label,
        }


# ---------------------------------------------------------------------------
# Q8 probe geometry and bounded full-prefix KV helpers (pure)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProbeCallGeometry:
    spine_s: int
    tick_E: int
    call_start_s: int
    encoded_rows: int
    reused_rows: int

    @property
    def incremental(self) -> bool:
        return self.reused_rows > 0


def probe_call_geometry(
    spine_s: int,
    tick_E: int,
    previous_spine_s: Optional[int],
    previous_tick_E: Optional[int],
    *,
    q_tick: int = 8,
) -> ProbeCallGeometry:
    """Reuse only an immediately preceding Q_tick extension on the same fork.

    A skipped/non-Q8 extension deliberately falls back to a fresh full-E probe;
    there is no fabricated KV bridge across missing rows or a spine commit.
    """
    s, e, q = int(spine_s), int(tick_E), int(q_tick)
    if s < 0 or e < 1 or q < 1:
        raise ValueError("spine_s>=0, tick_E>=1 and q_tick>=1 are required")
    contiguous = (
        previous_spine_s is not None and int(previous_spine_s) == s and
        previous_tick_E is not None and 0 < int(previous_tick_E) < e and
        e - int(previous_tick_E) == q
    )
    reused = int(previous_tick_E) if contiguous else 0
    return ProbeCallGeometry(s, e, s + reused, e - reused, reused)


def retained_prefix_bounds(past_len: int, encoded_rows: int, cache_window: Optional[int]) -> tuple[int, int, int]:
    """Return (lo, hi, keep) for full ephemeral present-KV prefix retention."""
    past, rows = int(past_len), int(encoded_rows)
    if past < 0 or rows < 1:
        raise ValueError("past_len must be >=0 and encoded_rows >=1")
    total = past + rows
    keep = total if cache_window is None else min(total, int(cache_window))
    if keep < 1:
        raise ValueError("cache_window must be positive or None")
    return total - keep, total, keep


def state_slice_feeds(core_rows: int) -> dict:
    rows = int(core_rows)
    if rows < 1:
        raise ValueError("core_rows must be >=1")
    return {
        FLEX_STATE_START: np.asarray([rows], dtype=np.int64),
        FLEX_STATE_END: np.asarray([rows + 4], dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# Flexible conv-state encoder: one session, Q16 commits / E-row probe forks
# ---------------------------------------------------------------------------
class _HiddenFlexInputSession:
    """Constructor view hiding the two extra inputs from the stock shape guard."""

    def __init__(self, session):
        self._session = session

    def get_inputs(self):
        return [x for x in self._session.get_inputs() if x.name not in (FLEX_STATE_START, FLEX_STATE_END)]

    def __getattr__(self, name):
        return getattr(self._session, name)


class _StateFeedSession:
    """Run-time proxy adding dynamic Slice feeds on the plain-session path."""

    def __init__(self, session, owner):
        self._session = session
        self._owner = owner

    def run(self, output_names, feeds):
        out = self._session.run(output_names, self._owner._with_state_feeds(feeds))
        result = dict(zip(self._owner.out_names, out))
        self._owner._last_full_run = result
        return out

    def __getattr__(self, name):
        return getattr(self._session, name)


class FlexibleStateMTKVEncoder(mtkv.MTKVEncoder):
    """MTKVEncoder with runtime-selectable conv-state output position.

    The graph is the stock patched graph except that the two shared Slice offset
    initializers become int64[1] inputs.  Normal calls feed Q=16 and are exactly
    the stock path.  ``run_probe_tail_captured`` feeds E and then retains all E
    rows of present KV on the ephemeral fork, instead of the stock core-only KV.
    """

    def __init__(self, session, *args, **kwargs):
        self._state_slice_rows: Optional[int] = None
        self._tail_capture = False
        self._last_full_run = None
        actual = session
        super().__init__(_HiddenFlexInputSession(actual), *args, **kwargs)
        self.session = actual
        # The hidden-input proxy is only needed during construction.  Restore the
        # real ORT session and stock IOBinding fast path for measured speed.
        if self.use_iobinding:
            try:
                import onnxruntime as ort
                self._io_enabled = isinstance(actual, ort.InferenceSession)
            except Exception:  # noqa: BLE001 - fake sessions in pure tests
                self._io_enabled = False

    def _with_state_feeds(self, feeds: dict) -> dict:
        out = dict(feeds)
        rows = self.core_q if self._state_slice_rows is None else self._state_slice_rows
        out.update(state_slice_feeds(rows))
        return out

    def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
        result = super()._io_run(self._with_state_feeds(feeds), E, T_total)
        self._last_full_run = result
        return result

    def _run_chunk(self, T_expected: Optional[int]):
        actual = self.session
        self._last_full_run = None
        self.session = _StateFeedSession(actual, self)
        try:
            return super()._run_chunk(T_expected)
        finally:
            self.session = actual

    def run_tick_captured(self, T_expected: Optional[int] = None):
        chunk, full = super().run_tick_captured(T_expected)
        if not self._tail_capture:
            self._last_full_run = None  # do not retain a full extra KV generation on commits
        return chunk, full

    def _retain_full_probe_prefix(self, chunk, outputs: dict) -> None:
        if outputs is None:
            raise RuntimeError("flexible probe did not capture present KV outputs")
        past = int(chunk.cache_len_before)
        rows = int(chunk.T_new)
        total = int(chunk.T_total)
        lo, hi, keep = retained_prefix_bounds(past, rows, self.cache_window)
        if hi != total:
            raise AssertionError("full-prefix high bound must equal T_total")
        for k in range(se.NL):
            pk = outputs[f"present_key_{k}"]
            pv = outputs[f"present_value_{k}"]
            if pk.shape != (1, 8, 128, total) or pv.shape != (1, 8, total, 128):
                raise RuntimeError(f"flexible probe KV shape mismatch at layer {k}: {pk.shape}/{pv.shape}")
            self._past_key[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
            self._past_value[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
            conv = self._conv_state[f"conv_state_{k}"]
            if conv.shape != (1, se.ENC_DIM, 4):
                raise RuntimeError("dynamic conv-state Slice did not produce [1,1024,4]")
        self.cache_len = int(chunk.emitted_before) + rows
        self.past_len = int(keep)
        chunk.cache_len_after = int(keep)
        # Base _run_chunk dropped mel through its stock core.  Advance the
        # ephemeral scheduling cursor through all E rows and preserve one 8-mel
        # left cache for the next Q8 tail.
        new_start = se.SUBSAMPLE * self.cache_len - se.SUBSAMPLE
        drop = new_start - int(self._mel_start)
        if drop < 0 or drop > self._mel.shape[1]:
            raise RuntimeError(f"invalid full-prefix mel advance drop={drop}")
        if drop:
            self._mel = np.ascontiguousarray(self._mel[:, drop:])
            self._mel_start = int(new_start)
        if self._mel.shape[1] < se.SUBSAMPLE:
            raise RuntimeError("full-prefix probe retained less than the required 8-mel left cache")
        self._cache8 = np.ascontiguousarray(self._mel[:, :se.SUBSAMPLE].copy())

    def run_probe_tail_captured(self, T_expected: Optional[int], state_rows: int):
        """Run one fresh full-E or incremental Q8 call and retain all new KV."""
        self._state_slice_rows = int(state_rows)
        self._tail_capture = True
        try:
            chunk, full = super().run_tick_captured(T_expected)
            if int(chunk.T_new) != int(state_rows):
                raise RuntimeError(f"probe state_rows={state_rows} but T_new={chunk.T_new}")
            self._retain_full_probe_prefix(chunk, self._last_full_run)
            return chunk, full
        finally:
            self._last_full_run = None
            self._state_slice_rows = None
            self._tail_capture = False


class IncrementalSpineMTKVEngine(mtkv.MTKVEngine):
    """Q8 MT-KV engine with ephemeral incremental probe-prefix reuse."""

    def __init__(self, encoder: FlexibleStateMTKVEncoder, tdt_decoder, **kwargs):
        if not isinstance(encoder, FlexibleStateMTKVEncoder):
            raise TypeError("q8_reuse requires FlexibleStateMTKVEncoder")
        if int(kwargs.get("q_tick", 8)) != 8:
            raise ValueError("IncrementalSpineMTKVEngine is scoped to q_tick=8")
        kwargs["q_tick"] = 8
        super().__init__(encoder, tdt_decoder, **kwargs)

    def reset(self) -> None:
        super().reset()
        self._reuse_spine_s: Optional[int] = None
        self._reuse_tick_E: Optional[int] = None
        self._reuse_state = None
        self._reuse_frames = None

    def _commit_tick(self, s: int, E: int, abs_end: int) -> dict:
        # Probes restore the clean spine after every call; this reset only drops
        # ephemeral references and cannot influence the Q16 commit.
        self._reuse_spine_s = self._reuse_tick_E = None
        self._reuse_state = self._reuse_frames = None
        chunk = super()._commit_tick(s, E, abs_end)
        self._reuse_spine_s = self._reuse_tick_E = None
        self._reuse_state = self._reuse_frames = None
        return chunk

    def _probe_tick(self, s: int, E: int, kind: str, halo_scale: float = 1.0) -> dict:
        wall0 = time.perf_counter()
        s, E = int(s), int(E)
        geometry = probe_call_geometry(s, E, self._reuse_spine_s, self._reuse_tick_E, q_tick=8)
        abs_end = se.SUBSAMPLE * (s + E)
        rows_emit = E - int(self.a_min)
        if rows_emit <= 0:
            raise RuntimeError(f"probe E={E} emits no rows")
        mel_start = se.SUBSAMPLE * geometry.call_start_s - se.SUBSAMPLE
        mel, preview_n, blend_used = self._mel_window_for_tick(
            geometry.call_start_s, geometry.encoded_rows, abs_end)
        if geometry.incremental:
            state = mtkv.copy_enc_state(self._reuse_state, deep=False)
            state["mel"] = np.ascontiguousarray(mel, dtype=np.float32)
            state["mel_start"] = int(mel_start)
            state["n_mel"] = int(abs_end)
            state["cache_len"] = int(geometry.call_start_s)
            state["past_len"] = int(self._reuse_state["past_len"])
            state["finished"] = False
            self.enc.restore_state(state)
        else:
            self._fork_encoder(mel, mel_start, abs_end, s)
        self.enc.conv_halo = se.normalize_halo_mode("mean" if halo_scale >= 0.5 else "none")
        self.enc.set_chunk_halo_policy(None)
        try:
            T_exp = (s + E) if geometry.encoded_rows < int(self.enc.core_q) else None
            chunk, encoded = self.enc.run_probe_tail_captured(T_exp, geometry.encoded_rows)
            probe_state = mtkv.copy_enc_state(self.enc.snapshot_state(), deep=False)
        finally:
            self._restore_spine_encoder()
        if int(chunk.T_new) != geometry.encoded_rows or int(chunk.emitted_before) != geometry.call_start_s:
            raise RuntimeError("incremental probe geometry mismatch")
        if geometry.incremental:
            prefix_frames = np.ascontiguousarray(np.concatenate([self._reuse_frames, encoded], axis=0))
        else:
            prefix_frames = np.ascontiguousarray(encoded)
        if prefix_frames.shape != (E, se.ENC_DIM):
            raise RuntimeError(f"incremental prefix frames {prefix_frames.shape} != {(E, se.ENC_DIM)}")
        self._restore_spine_tdt()
        decode0 = time.perf_counter()
        records = self.tdt.feed(np.ascontiguousarray(prefix_frames[:rows_emit]))
        dec_s = time.perf_counter() - decode0
        self._restore_spine_tdt()
        tokens = []
        for record in records:
            frame = int(record["frame"])
            horizon = (s + E - 1) - frame
            if horizon < self.a_min:
                raise RuntimeError("incremental probe token violates a_min")
            tokens.append({
                "frame": frame, "local_j": frame - s, "horizon": int(horizon),
                "token": int(record["token"]), "piece": str(record["piece"]),
                "t_s": float(record["t_s"]),
            })
        snapshot = se.TDTDecoder.pieces_to_text(
            list(self.committed_pieces) + [token["piece"] for token in tokens])
        tick = {
            "kind": str(kind), "spine_s": s, "tick_E": E,
            "halo_scale": float(halo_scale), "rows_emitted": int(rows_emit),
            "preview_frames": int(preview_n), "preview_blend": bool(blend_used),
            "enc_s": round(float(chunk.enc_s), 6), "dec_s": round(float(dec_s), 6),
            "wall_ms": round((time.perf_counter() - wall0) * 1000.0, 3),
            "n_tokens": len(tokens), "tokens": tokens, "display_text_snapshot": snapshot,
            "encoded_rows": int(geometry.encoded_rows), "reused_rows": int(geometry.reused_rows),
            "call_start_s": int(geometry.call_start_s),
            "probe_math": "incremental_frozen_prefix_kv",
            "full_window_probe_parity": "NOT_CLAIMED",
        }
        self.ticks.append(tick)
        self._reuse_spine_s, self._reuse_tick_E = s, E
        self._reuse_state, self._reuse_frames = probe_state, prefix_frames
        return tick


# ---------------------------------------------------------------------------
# VAD-gated paced adapter: commits are copied verbatim from stock adapter logic
# ---------------------------------------------------------------------------
class VADGatedMTKVPacedAdapter(paced.MTKVPacedAdapter):
    def __init__(self, engine, gate_config: EnergyGateConfig = EnergyGateConfig()):
        super().__init__(engine)
        self.gate = EnergyProbeGate(gate_config)
        self.skips: list[dict] = []

    def reset(self, timeline) -> None:
        super().reset(timeline)
        self.gate.reset()
        self.skips = []

    def feed(self, raw_new: np.ndarray) -> None:
        gate_record = self.gate.update(raw_new)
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
                self.timeline.record_mtkv_tick(
                    tick, stream="committed", enc_done_wall_s=self._last_enc_wall(before))
                self._new_plan()
            elif self.gate.should_skip_probe:
                skip = {
                    "kind": "energy_skipped_probe", "spine_s": int(s), "tick_E": int(E),
                    "abs_end_mel": int(abs_end), "low_s": float(self.gate.low_s),
                    "noise_floor_db": self.gate.noise_floor_db, "backend": self.gate.label,
                    **gate_record,
                }
                self.skips.append(skip)
                if self.timeline.feeds:
                    self.timeline.feeds[-1].setdefault("energy_skipped_probes", []).append(skip)
                self._plan_pos += 1
            else:
                tick = self.engine._probe_tick(s, E, kind, 1.0)
                self.timeline.record_mtkv_tick(
                    tick, stream="provisional", enc_done_wall_s=self._last_enc_wall(before))
                self._plan_pos += 1


# ---------------------------------------------------------------------------
# Saved MT-KV trace replay and flicker/retraction metrics (pure)
# ---------------------------------------------------------------------------
def load_saved_trace_rows(ckpt_dir: Path) -> tuple[dict, list[dict]]:
    """Read-only loader; malformed non-tail rows are errors, not silent data loss."""
    root = Path(ckpt_dir)
    signature = json.loads((root / "run_signature.json").read_text(encoding="utf-8"))
    rows_path = root / "rows.jsonl"
    rows = []
    with rows_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError(f"malformed non-tail trace row {index + 1} in {rows_path}")
            continue
        rows.append(row)
    keys = [str(row.get("key")) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate keys in saved MT-KV trace")
    return signature, rows


def ordered_trace_events(row: dict) -> list[dict]:
    """Merge probes immediately before the commit/EOS chunk at the same spine."""
    ticks = list(row.get("ticks") or [])
    chunks = list(row.get("chunks") or [])
    events = []
    cursor = 0
    for chunk in chunks:
        spine = int(chunk.get("emitted_before", chunk.get("spine_s_before", 0)))
        while cursor < len(ticks) and int(ticks[cursor].get("spine_s", -1)) == spine:
            events.append(ticks[cursor])
            cursor += 1
        events.append(chunk)
    events.extend(ticks[cursor:])
    if len(events) != len(ticks) + len(chunks):
        raise AssertionError("trace event merge lost an event")
    # Every probe must belong to one chronological spine basis.
    covered = [id(event) for event in events]
    if len(set(covered)) != len(covered):
        raise AssertionError("trace event merge duplicated an event")
    return events


def _token_identities(tokens) -> tuple:
    return tuple((int(token.token), str(token.piece)) for token in tokens)


def _word_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(
                previous[j] + 1, current[j - 1] + 1,
                previous[j - 1] + int(left != right),
            ))
        previous = current
    return previous[-1]


def _visible_text(tokens) -> str:
    return pieces_to_text(token.piece for token in tokens)


def replay_la_row(row: dict, *, k: int, holdback: int, max_rewrites: int) -> dict:
    policy = LocalAgreementPolicy(
        k=int(k), holdback_tokens=int(holdback), max_rewrites=int(max_rewrites),
        min_stable_ticks=2, rewrite_window_ticks=8, max_window_rewrites=4,
        utterance_id=str(row.get("key", "")),
    )
    retractions = 0
    flicker_edits = 0
    visible_revisions = 0
    conflict = None
    processed = 0
    events = ordered_trace_events(row)
    for tick, event in enumerate(events):
        old_visible = policy.committed_tokens + policy.preview_tokens
        try:
            snapshot = policy.update(event, tick=tick)
        except SpineConflictError as exc:
            conflict = {"event_index": int(tick), "kind": str(event.get("kind")), "error": str(exc)}
            break
        new_visible = snapshot["committed_tokens"] + snapshot["preview_tokens"]
        old_ids, new_ids = _token_identities(old_visible), _token_identities(new_visible)
        if old_ids != new_ids:
            visible_revisions += 1
            common = 0
            while common < min(len(old_ids), len(new_ids)) and old_ids[common] == new_ids[common]:
                common += 1
            old_tail_text = _visible_text(old_visible[common:])
            retractions += len(old_tail_text.lower().split())
            flicker_edits += _word_edit_distance(
                _visible_text(old_visible).lower().split(),
                _visible_text(new_visible).lower().split(),
            )
        processed += 1
    reference_words = len(str(row.get("ref") or "").lower().split())
    spine_words = len(str(row.get("committed_text") or "").lower().split())
    return {
        "key": str(row.get("key", "")), "reference_words": int(reference_words),
        "spine_words": int(spine_words), "events_total": len(events),
        "events_processed": int(processed), "completed": conflict is None,
        "spine_conflict": conflict, "retraction_words": int(retractions),
        "flicker_edits": int(flicker_edits), "visible_revisions": int(visible_revisions),
        "la_counters": dict(policy.counters), "final_committed_text": policy.committed_text,
        "final_visible_text": policy.text,
        "final_commit_matches_spine": bool(policy.committed_text == str(row.get("committed_text") or "")),
    }


def la_grid() -> list[dict]:
    return [
        {"k": k, "holdback": holdback, "max_rewrites": max_rewrites,
         "config_id": f"LA{k}_HB{holdback}_MR{max_rewrites}"}
        for k in LA_KS for holdback in LA_HOLDBACKS for max_rewrites in LA_MAX_REWRITES
    ]


def _summarize_la_rows(config: dict, rows: Sequence[dict]) -> dict:
    reference_words = sum(int(row["reference_words"]) for row in rows)
    spine_words = sum(int(row["spine_words"]) for row in rows)
    events = sum(int(row["events_processed"]) for row in rows)
    retractions = sum(int(row["retraction_words"]) for row in rows)
    flicker = sum(int(row["flicker_edits"]) for row in rows)
    counters = {
        key: sum(int(row["la_counters"].get(key, 0)) for row in rows)
        for key in ("rewrites", "suppressed_rewrites", "agreement_failures",
                    "agreement_commits", "spine_commits", "committed_tokens")
    }
    return {
        **config, "n_rows": len(rows), "completed_rows": sum(bool(row["completed"]) for row in rows),
        "spine_conflict_rows": sum(not bool(row["completed"]) for row in rows),
        "final_commit_matches_spine_rows": sum(bool(row["final_commit_matches_spine"]) for row in rows),
        "events_processed": int(events), "reference_words": int(reference_words),
        "spine_words": int(spine_words), "retraction_words": int(retractions),
        "retraction_per_1000_ref_words": (1000.0 * retractions / reference_words) if reference_words else None,
        "flicker_edits": int(flicker),
        "flicker_edits_per_100_spine_words": (100.0 * flicker / spine_words) if spine_words else None,
        "visible_revisions": sum(int(row["visible_revisions"]) for row in rows),
        "rewrite_batches_per_1000_events": (1000.0 * counters["rewrites"] / events) if events else None,
        "suppressed_rewrites_per_1000_events": (
            1000.0 * counters["suppressed_rewrites"] / events) if events else None,
        "la_counters": counters,
    }


def sweep_saved_traces(ckpt_dir: Path) -> dict:
    signature, rows = load_saved_trace_rows(Path(ckpt_dir))
    if not rows:
        raise ValueError("saved MT-KV checkpoint contains no rows")
    configurations = []
    for config in la_grid():
        replayed = [replay_la_row(row, k=config["k"], holdback=config["holdback"],
                                  max_rewrites=config["max_rewrites"]) for row in rows]
        summary = _summarize_la_rows(config, replayed)
        summary["utterances"] = replayed
        configurations.append(summary)
    eligible = [c for c in configurations if c["spine_conflict_rows"] == 0]
    best = min(
        eligible or configurations,
        key=lambda c: (c["spine_conflict_rows"], c["flicker_edits"], c["retraction_words"],
                       c["la_counters"]["suppressed_rewrites"], c["config_id"]),
    )
    return {
        "experiment_id": "wave16_exp13_mtkv_local_agreement_replay",
        "measurement_label": "REPLAY_SAVED_TRACES_NO_ORT",
        "source": {
            "ckpt_dir": str(Path(ckpt_dir).resolve()), "read_only": True,
            "run_signature": signature, "n_rows": len(rows),
            "n_probe_ticks": sum(len(row.get("ticks") or []) for row in rows),
            "n_spine_chunks": sum(len(row.get("chunks") or []) for row in rows),
        },
        "policy_fixed": {"min_stable_ticks": 2, "rewrite_window_ticks": 8, "max_window_rewrites": 4},
        "metric_definitions": {
            "retraction": "old visible whitespace words beyond token-LCP removed/replaced; pooled per 1000 reference words",
            "flicker": "word edit distance between successive visible snapshots, including appends; pooled per 100 final-spine words",
            "conflict": "strict LocalAgreementPolicy SpineConflictError; replay stops at that event for the row/config",
        },
        "best_zero_conflict_by_flicker": best["config_id"] if eligible else None,
        "configurations": configurations,
    }


# ---------------------------------------------------------------------------
# Flexible graph build (real path only; no production ONNX is edited)
# ---------------------------------------------------------------------------
def make_conv_state_slice_dynamic(model):
    """Replace the two conv-state Slice initializers with graph inputs in memory."""
    from onnx import TensorProto, helper

    graph = model.graph
    initializers = list(graph.initializer)
    found = {name: sum(tensor.name == name for tensor in initializers)
             for name in (FLEX_STATE_START, FLEX_STATE_END)}
    if found != {FLEX_STATE_START: 1, FLEX_STATE_END: 1}:
        raise RuntimeError(f"expected stock conv-state Slice initializers, got {found}")
    kept = [tensor for tensor in initializers if tensor.name not in found]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    if any(value.name in found for value in graph.input):
        raise RuntimeError("flexible conv-state graph is already dynamic")
    graph.input.append(helper.make_tensor_value_info(FLEX_STATE_START, TensorProto.INT64, [1]))
    graph.input.append(helper.make_tensor_value_info(FLEX_STATE_END, TensorProto.INT64, [1]))
    consumers = [node.name for node in graph.node
                 if FLEX_STATE_START in node.input or FLEX_STATE_END in node.input]
    if len(consumers) != se.NL:
        raise RuntimeError(f"expected {se.NL} dynamic conv-state Slice nodes, got {len(consumers)}")
    return model


def build_flexible_encoder_session(args):
    """Build/cache the experimental flexible graph and attach the stock LinPos cache."""
    graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
    encoder_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
    cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
    model, extras = se._build_patched_encoder_bundle(
        encoder_path, lookahead_q=16, cache_dir=cache_dir, verbose=True, check=True,
        graph_opts=graph_opts, direct_path=True,
    )
    flexible_path = None
    if isinstance(model, Path):
        flexible_path = model.with_name(model.stem + "_exp13_flexconv" + model.suffix)
    if flexible_path is not None and flexible_path.exists() and flexible_path.stat().st_size > 10_000_000:
        session_model = flexible_path
    else:
        import onnx
        proto = onnx.load(str(model), load_external_data=False) if isinstance(model, Path) \
            else onnx.load_model_from_string(model)
        make_conv_state_slice_dynamic(proto)
        if flexible_path is not None:
            temporary = flexible_path.with_name(flexible_path.name + f".tmp{os.getpid()}")
            temporary.write_bytes(proto.SerializeToString())
            os.replace(temporary, flexible_path)
            session_model = flexible_path
        else:
            session_model = proto.SerializeToString()
        del proto
        gc.collect()
    session = se.create_ort_session(
        str(session_model) if isinstance(session_model, Path) else session_model,
        threads=int(args.threads),
    )
    cache = None
    if extras.get("linpos_params") is not None:
        buffer, params = extras["linpos_params"]
        extras["linpos_params"] = None
        try:
            prefix_model = se._build_linpos_prefix_model(buffer, params, pretranspose=True)
            prefix_bytes = prefix_model.SerializeToString()
            del prefix_model, buffer, params
            cache = se.LinPosCache(prefix_bytes, threads=int(args.threads), pin_base=40, pin_mod=16,
                                   pretranspose=True)
            del prefix_bytes
        finally:
            extras["linpos_params"] = None
            gc.collect()
    session._frost_core_q = 16
    session._frost_graph_opts = tuple(graph_opts)
    session._frost_linpos_cache = cache
    return session


def run_flexible_u24_baseline(session, tdt_decoder, raw_mel: np.ndarray, *, keep_frames: bool = True) -> dict:
    """Stock U24 algorithm using FlexibleStateMTKVEncoder's default Q16 feeds."""
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(16, 24)
    body = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    normalized = body if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([body, tail], axis=1))
    encoder = FlexibleStateMTKVEncoder(
        session, core_q=16, lookahead=24, left_cache=128, cache_window=128,
        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
        conv_halo="none", relpos_single_max=False,
    )
    encoder.conv_halo = "none"
    encoder.set_chunk_halo_policy(None)
    tdt = se.IncrementalTDT(tdt_decoder)
    chunks = list(encoder.feed_mel(normalized)) + list(encoder.finish())
    ids, pieces, chunk_rows = [], [], []
    for chunk in chunks:
        decode0 = time.perf_counter()
        records = tdt.feed(chunk.frames)
        dec_s = time.perf_counter() - decode0
        tokens = [{"frame": int(r["frame"]), "token": int(r["token"]),
                   "piece": str(r["piece"]), "t_s": float(r["t_s"])} for r in records]
        ids.extend(token["token"] for token in tokens)
        pieces.extend(token["piece"] for token in tokens)
        chunk_rows.append({
            "chunk": int(chunk.chunk), "emitted_before": int(chunk.emitted_before),
            "emitted_after": int(chunk.emitted_after), "T_new": int(chunk.T_new),
            "core": int(chunk.core), "T_total": int(chunk.T_total),
            "past_len": int(chunk.cache_len_before), "halo_scale": float(chunk.conv_halo_scale),
            "n_tokens": len(tokens), "tokens": tokens, "enc_s": round(float(chunk.enc_s), 6),
            "dec_s": round(float(dec_s), 6),
            "frames": np.asarray(chunk.frames, dtype=np.float32).copy() if keep_frames else None,
        })
    return {
        "committed_text": se.TDTDecoder.pieces_to_text(pieces), "committed_ids": ids,
        "committed_pieces": pieces, "chunks": chunk_rows,
        "norm_mel_frames": int(normalized.shape[1]),
    }


# ---------------------------------------------------------------------------
# Real arm driver and RTF/parity aggregation (never called by pure modes)
# ---------------------------------------------------------------------------
def build_arm_adapter(arm: str, args):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    start = time.perf_counter()
    if arm in ("baseline", "vad"):
        runtime_args = SimpleNamespace(
            core_q=16, lookahead=24, threads=int(args.threads), model_dir=args.model_dir,
            cache_dir=args.cache_dir, relpos_single_max=bool(args.relpos_single_max),
        )
        session, encoder, decoder, _ = mtkv.build_runtime(runtime_args)
        engine = mtkv.MTKVEngine(
            encoder, decoder, q_tick=4, preview_mode=str(args.preview_mode), keep_commit_frames=True)
        adapter = paced.MTKVPacedAdapter(engine) if arm == "baseline" else VADGatedMTKVPacedAdapter(
            engine, EnergyGateConfig(speech_margin_db=float(args.energy_margin_db)))
    else:
        session = build_flexible_encoder_session(args)
        encoder = FlexibleStateMTKVEncoder(
            session, core_q=16, lookahead=24, left_cache=128, cache_window=128,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
            conv_halo="none", relpos_single_max=bool(args.relpos_single_max),
        )
        decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
        engine = IncrementalSpineMTKVEngine(
            encoder, decoder, preview_mode=str(args.preview_mode), keep_commit_frames=True)
        adapter = paced.MTKVPacedAdapter(engine)
    runtime = {
        "threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
        "ort_version": mtkv._ort_version(), "ep": "CPUExecutionProvider",
        "cold_start_s": round(time.perf_counter() - start, 6),
        "arm": arm, "single_encoder_session": True,
    }
    return adapter, session, decoder, runtime


def _speed_diagnostics(adapter) -> dict:
    ticks = []
    for tick in adapter.engine.ticks:
        ticks.append({key: value for key, value in tick.items()
                      if key in ("kind", "spine_s", "tick_E", "enc_s", "dec_s", "wall_ms",
                                 "n_tokens", "encoded_rows", "reused_rows", "call_start_s",
                                 "probe_math", "full_window_probe_parity")})
    return {
        "probe_ticks": ticks,
        "energy_skipped_probes": list(getattr(adapter, "skips", [])),
        "energy_backend": getattr(getattr(adapter, "gate", None), "label", None),
    }


def run_arm(arm: str, work, args, *, lock_wait_s: float = 0.0) -> dict:
    out_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    signature = {
        "experiment_id": f"wave16_exp13_mtkv_opt_{arm}", "schema_version": 1,
        "row_ids": [f"{dataset}:{item['key']}" for dataset, item in work],
        "threads": int(args.threads), "preview_mode": str(args.preview_mode),
        "relpos_single_max": bool(args.relpos_single_max), "rate": float(args.rate),
        "feed_ms": float(args.feed_ms), "energy_margin_db": float(args.energy_margin_db),
    }
    checkpoint = None
    done = {}
    if out_dir is not None:
        checkpoint = paced.Checkpoint(out_dir / arm, signature)
        done = checkpoint.load_rows()
    pending = [(dataset, item) for dataset, item in work
               if f"{dataset}:{item['key']}" not in done]
    adapter = session = decoder = None
    runtime = {"threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
               "ort_version": None, "ep": "CPUExecutionProvider", "arm": arm}
    if pending:
        adapter, session, decoder, built = build_arm_adapter(arm, args)
        runtime.update(built)
    run_rows = 0
    for index, (dataset, item) in enumerate(work):
        row_id = f"{dataset}:{item['key']}"
        if row_id in done:
            continue
        raw = np.asarray(item["raw_mel"], dtype=np.float32)
        row = paced.run_paced_utterance(
            adapter, raw, key=str(item["key"]), dataset=dataset, config="mtkv",
            rate=float(args.rate), feed_ms=float(args.feed_ms), measurement_label="MEASURED",
            late_tolerance_ms=float(args.late_tolerance_ms),
            source_dur_s=float(item["dur_s"]) if item.get("dur_s") is not None else None,
            row_id=row_id,
        )
        if arm == "q8_reuse":
            baseline = run_flexible_u24_baseline(session, decoder, raw, keep_frames=True)
        else:
            baseline = mtkv.run_u24_baseline(session, decoder, raw, core_q=16, lookahead=24, keep_frames=True)
        parity_row = {
            "committed_ids": [int(token["token"]) for token in row["committed_tokens"]],
            "chunks": adapter.engine.chunks,
        }
        parity = mtkv.compare_parity(parity_row, baseline, atol=0.0)
        parity["u24_committed_text"] = baseline["committed_text"]
        row["parity"] = parity
        row["commit_exact_vs_u24"] = bool(parity["exact"])
        row["speed_diagnostics"] = _speed_diagnostics(adapter)
        done[row_id] = row
        run_rows += 1
        if checkpoint is not None:
            checkpoint.append(row)
        print(f"[exp13:{arm}] {index + 1}/{len(work)} {row_id}: "
              f"compute_rtf={row['compute_rtf']} parity={parity['exact']}", flush=True)
    del adapter, session, decoder
    gc.collect()
    rows = [done[f"{dataset}:{item['key']}"] for dataset, item in work]
    result = paced.aggregate_rows(
        rows, args, runtime=runtime, lock_wait_s=lock_wait_s,
        measurement_label="MEASURED", planned_n=len(work),
        extra_notes=f"Exp1.3 arm={arm}; run_rows={run_rows}; resumed_rows={len(rows)-run_rows}",
    )
    result["experiment_id"] = f"wave16_exp13_mtkv_opt_{arm}"
    result["track"] = "M2-S3"
    result["config"].update({
        "arm": arm, "q_tick": 8 if arm == "q8_reuse" else 4,
        "energy_gate": EnergyProbeGate.label if arm == "vad" else None,
        "incremental_probe_prefix_reuse": arm == "q8_reuse",
        "commit_parity": "bit_exact_vs_U24_all_rows_atol_0",
    })
    parity_rows = [row.get("parity") for row in rows if isinstance(row.get("parity"), dict)]
    parity_exact = (all(bool(parity["exact"]) for parity in parity_rows)
                    if len(parity_rows) == len(rows) and rows else None)
    result["accuracy"]["commit_exact_vs_u24"] = parity_exact
    compute_rtf = result["compute"].get("compute_rtf")
    result["compute"].update({
        "single_max_baseline_rtf": SINGLE_MAX_BASELINE_RTF,
        "compute_rtf_delta_vs_single_max": (
            compute_rtf - SINGLE_MAX_BASELINE_RTF if compute_rtf is not None else None),
        "speedup_vs_single_max_x": (
            SINGLE_MAX_BASELINE_RTF / compute_rtf if compute_rtf is not None and compute_rtf > 0 else None),
        "speed_rtf_gate_le_0_35": (compute_rtf <= RTF_SPEED_GATE if compute_rtf is not None else None),
        "verification_u24_rtf_excluded": True,
    })
    speed_rows = [row.get("speed_diagnostics") or {} for row in rows]
    probe_ticks = [tick for diagnostics in speed_rows for tick in diagnostics.get("probe_ticks", [])]
    skips = [skip for diagnostics in speed_rows for skip in diagnostics.get("energy_skipped_probes", [])]
    result["diagnostics"].update({
        "parity_rows": len(parity_rows), "run_rows": run_rows,
        "resumed_rows": len(rows) - run_rows,
        "energy_skipped_probe_count": len(skips),
        "incremental_probe_count": sum(int(tick.get("reused_rows", 0)) > 0 for tick in probe_ticks),
        "encoded_probe_rows": sum(int(tick.get("encoded_rows", tick.get("tick_E", 0))) for tick in probe_ticks),
        "reused_probe_rows": sum(int(tick.get("reused_rows", 0)) for tick in probe_ticks),
        "incremental_probe_full_E_parity": "NOT_CLAIMED" if arm == "q8_reuse" else "NOT_APPLICABLE",
        "rtf_definition": "paced compute_rtf; sleep and separate U24 parity verification excluded",
    })
    result["gate_verdict"] = "FAIL" if parity_exact is False else "DIAGNOSTIC"
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--datasets", default="canaries,libri90")
    ap.add_argument("--keys", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--libri90-limit", type=int, default=10)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--feed-ms", type=float, default=100.0)
    ap.add_argument("--late-tolerance-ms", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=str(TMP / "wave12" / "rewind_onnx_cache"))
    ap.add_argument("--preview-mode", choices=("auto", "frozen", "blend"), default="auto")
    ap.add_argument("--relpos-single-max", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--energy-margin-db", type=float, default=6.0)
    ap.add_argument("--out-json", default="results/wave16_exp13_mtkv_opt.json")
    ap.add_argument("--ckpt-dir", default="results/wave16_exp13_mtkv_opt_ckpt")
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--la-sweep-only", action="store_true")
    ap.add_argument("--trace-ckpt", default=str(DEFAULT_TRACE_CKPT))
    ap.add_argument("--la-out-json", default=str(TMP / "wave16" / "exp13_la_sweep.json"))
    # Fields consumed by paced.load_work_items/aggregate_rows.
    ap.set_defaults(config="mtkv", simulate=False)
    return ap.parse_args(argv)


def _absolute(path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _la_main(args) -> int:
    result = sweep_saved_traces(Path(args.trace_ckpt))
    out = _absolute(args.la_out_json)
    _write_json(out, result)
    print(f"[exp13:la] rows={result['source']['n_rows']} probes={result['source']['n_probe_ticks']} "
          f"configs={len(result['configurations'])} best={result['best_zero_conflict_by_flicker']} out={out}")
    for config in result["configurations"]:
        print(f"  {config['config_id']}: retraction/1000={config['retraction_per_1000_ref_words']:.6f} "
              f"flicker/100w={config['flicker_edits_per_100_spine_words']:.6f} "
              f"conflicts={config['spine_conflict_rows']} suppressed={config['la_counters']['suppressed_rewrites']}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.la_sweep_only:
        return _la_main(args)
    try:
        arms = tuple(value.strip() for value in args.arms.split(",") if value.strip())
        if not arms or any(arm not in ARMS for arm in arms):
            raise ValueError(f"--arms must be a nonempty subset of {ARMS}")
        if args.threads < 1 or args.rate <= 0.0 or not math.isfinite(args.rate):
            raise ValueError("threads>=1 and finite rate>0 required")
        work = paced.load_work_items(args)
        if not work:
            raise ValueError("no utterances selected")
        out_path = _absolute(args.out_json)
        preflight = [paced.disk_space_preflight(out_path)]
        if args.dry_run:
            result = {
                "experiment_id": "wave16_exp13_mtkv_opt", "measurement_label": "NOT_MEASURED",
                "arms": {arm: {"gate_verdict": "DIAGNOSTIC", "latency_s": {
                    "ttft_p50": None, "mutable_lag_p50": None, "mutable_lag_p95": None,
                    "spine_lag_p50": None}, "compute": {"compute_rtf": None}} for arm in arms},
                "planned_rows_per_arm": len(work), "single_max_baseline_rtf": SINGLE_MAX_BASELINE_RTF,
                "disk_preflight": preflight, "notes": "dry-run: no ORT/model inference and no heavy lock",
            }
            _write_json(out_path, result)
            print(f"[exp13] dry-run arms={arms} rows/arm={len(work)} out={out_path}")
            return 0
        results = {}
        with mtkv.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            for arm in arms:
                results[arm] = run_arm(arm, work, args, lock_wait_s=float(lock.wait_s))
        payload = {
            "experiment_id": "wave16_exp13_mtkv_opt", "track": "M2-S3",
            "measurement_label": "MEASURED", "arms": results,
            "single_max_baseline_rtf": SINGLE_MAX_BASELINE_RTF,
            "disk_preflight": preflight,
        }
        _write_json(out_path, payload)
        print(f"[exp13] wrote {out_path}")
        return 0
    except Exception:  # noqa: BLE001 - CLI boundary
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
