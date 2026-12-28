"""Display-only lookahead speculation with exact stable-decoder isolation."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class PreviewBatch:
    tokens: list[dict]
    decode_s: float


def _recorder_snapshot(recorder) -> Optional[dict]:
    if recorder is None:
        return None
    return {
        "n_joins": int(recorder.n_joins),
        "n_blank": int(recorder.n_blank),
        "duration_hist": copy.deepcopy(recorder.duration_hist),
    }


def _recorder_restore(recorder, state: Optional[dict]) -> None:
    if recorder is None or state is None:
        return
    recorder.n_joins = state["n_joins"]
    recorder.n_blank = state["n_blank"]
    recorder.duration_hist = state["duration_hist"]


def speculate_lookahead(tdt, frames: np.ndarray, *, chunk_index: int, emitted_before: int,
                        timer: Callable[[], float] = time.perf_counter,
                        join_recorder=None) -> PreviewBatch:
    """Decode lookahead rows, then restore every stable TDT/join-stat field."""
    arr = np.ascontiguousarray(np.asarray(frames, dtype=np.float32))
    if arr.ndim != 2:
        raise ValueError(f"lookahead frames must be rank-2, got {arr.shape}")
    if len(arr) == 0:
        return PreviewBatch(tokens=[], decode_s=0.0)
    tdt_state = tdt.snapshot_state()
    recorder_state = _recorder_snapshot(join_recorder)
    t0 = float(timer())
    try:
        records = tdt.feed(arr)
    finally:
        tdt.restore_state(tdt_state)
        _recorder_restore(join_recorder, recorder_state)
    decode_s = float(timer()) - t0
    tokens = []
    for rec in records:
        token = dict(rec)
        local_j = int(token["frame"]) - int(emitted_before)
        token.update({
            "chunk_index": int(chunk_index),
            "local_j": int(local_j),
            "horizon": int(len(arr) - 1 - local_j),
            "frame": int(token["frame"]),
            "token": int(token["token"]),
            "piece": str(token["piece"]),
            "t_s": float(token.get("t_s", (int(token["frame"]) + 1) * 0.08)),
        })
        tokens.append(token)
    return PreviewBatch(tokens=tokens, decode_s=decode_s)


def build_preview_event(segment_id: str, revision: int, tokens: Sequence[dict], *,
                        encoder_start: int, encoder_end: int,
                        next_core_start: int, next_core_end: int,
                        event_wall_s: float) -> dict:
    """Build a raw, explicitly revisable preview event using actual completion time."""
    event_tokens = []
    for source in tokens:
        token = copy.deepcopy(dict(source))
        token["lag_s"] = float(event_wall_s) - float(token["t_s"])
        event_tokens.append(token)
    text = "".join(str(t["piece"]) for t in event_tokens).replace("▁", " ").strip()
    return {
        "event_type": "preview_updated", "segment_id": str(segment_id),
        "revision": int(revision), "revisable": True, "text": text,
        "tokens": event_tokens, "encoder_start": int(encoder_start),
        "encoder_end": int(encoder_end), "next_core_start": int(next_core_start),
        "next_core_end": int(next_core_end), "event_wall_s": float(event_wall_s),
        "alignment_clock": "model_clock", "gate_eligible": False,
    }


def _lcs_length(a: Sequence[int], b: Sequence[int]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def preview_survival(events: Sequence[dict], committed_trace: Sequence[dict]) -> dict:
    """Pooled LCS survival for preview tokens at horizons >=0..5."""
    by_horizon = {}
    for horizon in range(6):
        matched = n = 0
        for event in events:
            lo, hi = int(event["next_core_start"]), int(event["next_core_end"])
            committed = [int(t["token"]) for t in committed_trace
                         if lo <= int(t["frame"]) < hi]
            preview = [int(t["token"]) for t in event.get("tokens", [])
                       if int(t.get("horizon", 0)) >= horizon]
            n += len(preview)
            if preview:
                matched += _lcs_length(preview, committed)
        by_horizon[str(horizon)] = {
            "matched": int(matched), "n": int(n),
            "survival": (matched / n if n else None),
        }
    pooled = dict(by_horizon["0"])
    return {"by_horizon": by_horizon, "pooled": pooled}


def final_identity(row: dict, baseline_row: dict) -> dict:
    """Require final text, committed token IDs, and frame sequence to match exactly."""
    def fields(payload):
        trace = payload.get("trace") or []
        text = payload.get("hypothesis")
        if text is None:
            text = payload.get("committed_text") or ""
        ids = payload.get("committed_ids")
        if ids is None:
            ids = [t["token"] for t in trace]
        return str(text), [int(x) for x in ids], [int(t["frame"]) for t in trace]

    text, ids, frames = fields(row)
    base_text, base_ids, base_frames = fields(baseline_row)
    result = {
        "text": text == base_text,
        "token_ids": ids == base_ids,
        "frames": frames == base_frames,
    }
    result["passed"] = all(result.values())
    return result
