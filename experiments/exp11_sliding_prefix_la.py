#!/usr/bin/env python3
"""Exp 1.1 / M2-S1: zero-pad-free sliding-prefix decoding with LocalAgreement.

Every model pass is the stock offline whole-prefix path::

    raw log-mel[left_anchor:prefix_end]
      -> per-prefix utterance normalization
      -> single_shot_encode(cache_len=0, no chunk caches)
      -> batch_tdt(return_trace=True)

``prefix_end = now_s - h_right * 0.08``.  The final clock tick is
``utterance_end + h_right * 0.08``, so every horizon produces a transcript covering the
whole utterance and is scored against the full utterance reference.  No audio or encoder
keys are padded to a chunk/lookahead shape.  The final clock tick is decode-only; it does
not claim that audio exists beyond the utterance.

The active buffer is capped by moving ``left_anchor_s`` to a committed *word start*.  The
chosen boundary is the first eligible committed boundary at or after the nominal cap edge;
this never exceeds the requested cap when a boundary is available and always retains at
least 1.6 s of active audio.  If LA has not committed an eligible boundary, the anchor is
left unchanged (the pass is marked ``cap_blocked`` rather than cutting a word).

LocalAgreement observes the complete token stream: immutable LA tokens before the active
buffer plus the newly decoded active-buffer tail.  At EOS the final observation is also
presented as an authoritative spine delta, flushing the LA holdback.  A strict LA/spine
conflict is recorded, never silently un-committed.

Real execution requires ``--paced`` (the default) for gate-eligible lag measurements.  It
uses absolute monotonic deadlines and HeavyLock, raw-mel loaders from exp1a, per-row
checkpoint/resume, a hard >=1 GiB disk preflight, and writes
``results/wave16_exp11_sliding_prefix.json``.  ``--dry-run`` writes a NOT_MEASURED schema
without ORT, inference, or the heavy lock.  ``--no-paced`` is a compute/WER diagnostic and
cannot PASS because wall-clock lag is intentionally null.

Example (from the repo root)::

  python experiments/exp11_sliding_prefix_la.py `
    --datasets libri90,long27,tv `
    --w-caps 3.2,4.8,6.4 --hops 0.24,0.32,0.48 `
    --h-rights 0,2,4,6,8,12 --la-k 2,3 --holdbacks 0,1 `
    --out-json results/wave16_exp11_sliding_prefix.json `
    --ckpt-dir results/wave16_exp11_sliding_prefix_ckpt

Small gate-first run::

  python experiments/exp11_sliding_prefix_la.py --libri90-limit 10 `
    --w-caps 4.8 --hops 0.32 --h-rights 4 --la-k 2 --holdbacks 0
"""
from __future__ import annotations

import argparse
import contextlib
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
from typing import Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"

from frost.stream import stateful_encoder as se  # noqa: E402  (does not import ORT)
from frost.stream.local_agreement import (  # noqa: E402
    LocalAgreementPolicy,
    SpineConflictError,
    pieces_to_text,
)
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402

FRAME_S = 0.08
MEL_FRAME_S = 0.01
MEL_PER_ENC_FRAME = 8
W_CAPS = (3.2, 4.8, 6.4)
HOPS = (0.24, 0.32, 0.48)
H_RIGHTS = (0, 2, 4, 6, 8, 12)
LA_KS = (2, 3)
HOLDBACKS = (0, 1)
MIN_LEFT_CONTEXT_S = 1.6
MIN_FREE_BYTES = 1024**3
DEFAULT_OUT = "results/wave16_exp11_sliding_prefix.json"
DEFAULT_CKPT = "results/wave16_exp11_sliding_prefix_ckpt"


# ---------------------------------------------------------------------------
# Pure scheduling, buffer-cap, and token helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SweepConfig:
    w_cap_s: float
    hop_s: float
    h_right: int
    la_k: int
    holdback: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_cap_s) or self.w_cap_s <= MIN_LEFT_CONTEXT_S:
            raise ValueError(f"w_cap_s must be finite and > {MIN_LEFT_CONTEXT_S}")
        if not math.isfinite(self.hop_s) or not 0.0 < self.hop_s <= 2.0:
            raise ValueError("hop_s must be finite and in (0, 2]")
        if int(self.h_right) != self.h_right or self.h_right < 0:
            raise ValueError("h_right must be a nonnegative integer")
        if int(self.la_k) != self.la_k or self.la_k < 1:
            raise ValueError("la_k must be >= 1")
        if int(self.holdback) != self.holdback or self.holdback < 0:
            raise ValueError("holdback must be >= 0")

    @property
    def config_id(self) -> str:
        return (f"W{self.w_cap_s:g}_hop{self.hop_s:g}_h{int(self.h_right)}_"
                f"LA{int(self.la_k)}HB{int(self.holdback)}")

    def as_dict(self) -> dict:
        return {
            "config_id": self.config_id, "w_cap_s": float(self.w_cap_s),
            "hop_s": float(self.hop_s), "h_right": int(self.h_right),
            "la_k": int(self.la_k), "holdback": int(self.holdback),
            "min_left_context_s": MIN_LEFT_CONTEXT_S,
        }


PRIMARY_CONFIG = SweepConfig(4.8, 0.32, 4, 2, 0)


def adaptive_hop_s(hop_s: float, last_pass_s: float) -> float:
    """Plan rule: min(max(base hop, 1.15 * last whole-pass time), 2.0)."""
    hop = float(hop_s)
    elapsed = float(last_pass_s)
    if not math.isfinite(hop) or hop <= 0.0:
        raise ValueError("hop_s must be finite and > 0")
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError("last_pass_s must be finite and >= 0")
    return float(min(max(hop, elapsed * 1.15), 2.0))


def nominal_tick_times(duration_s: float, hop_s: float, h_right: int) -> list[float]:
    """Nominal hops plus the exact horizon-adjusted EOS tick (never an empty schedule)."""
    duration = float(duration_s)
    hop = float(hop_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be finite and > 0")
    adaptive_hop_s(hop, 0.0)  # shared validation
    if int(h_right) != h_right or h_right < 0:
        raise ValueError("h_right must be a nonnegative integer")
    final_now = duration + int(h_right) * FRAME_S
    out: list[float] = []
    now = min(hop, final_now)
    while True:
        out.append(round(now, 9))
        if now >= final_now - 1e-9:
            break
        now = min(final_now, now + hop)
    return out


def choose_left_anchor(
    current_anchor_s: float,
    prefix_end_s: float,
    committed_words: Sequence[dict],
    w_cap_s: float,
    *,
    min_left_context_s: float = MIN_LEFT_CONTEXT_S,
) -> float:
    """Return a monotone committed-word-start anchor satisfying cap/context when possible.

    Candidates are ``boundary_s`` values strictly to the right of the current anchor, no
    earlier than ``prefix_end - W_cap``, and no later than ``prefix_end - min_left_context``.
    The earliest candidate is selected.  With no eligible candidate the current anchor is
    retained; cutting inside a word or violating left context is forbidden.
    """
    current = float(current_anchor_s)
    end = float(prefix_end_s)
    cap = float(w_cap_s)
    left = float(min_left_context_s)
    if not all(math.isfinite(x) for x in (current, end, cap, left)):
        raise ValueError("anchor inputs must be finite")
    if current < 0.0 or end < current or cap <= left or left < 0.0:
        raise ValueError("require 0 <= anchor <= prefix_end and W_cap > left_context >= 0")
    # Do not slide merely because a committed boundary exists: the cap must actually be hit.
    if end - current <= cap + 1e-9:
        return current
    target = max(current, end - cap)
    latest = end - left
    candidates = []
    for word in committed_words:
        value = word.get("boundary_s", word.get("start_s"))
        if value is None:
            continue
        boundary = float(value)
        if math.isfinite(boundary) and current + 1e-9 < boundary <= latest + 1e-9:
            if boundary + 1e-9 >= target:
                candidates.append(boundary)
    return min(candidates) if candidates else current


def prefix_slice_bounds(now_s: float, h_right: int, raw_mel_frames: int,
                        left_anchor_s: float = 0.0) -> tuple[int, int]:
    """Integer raw-mel [start, end) bounds; no right extension or padding beyond real audio."""
    total = int(raw_mel_frames)
    if total < 0:
        raise ValueError("raw_mel_frames must be >= 0")
    if not math.isfinite(float(now_s)) or now_s < 0.0:
        raise ValueError("now_s must be finite and >= 0")
    if int(h_right) != h_right or h_right < 0:
        raise ValueError("h_right must be a nonnegative integer")
    if not math.isfinite(float(left_anchor_s)) or left_anchor_s < 0.0:
        raise ValueError("left_anchor_s must be finite and >= 0")
    now_mel = int(round(float(now_s) / MEL_FRAME_S))
    end = min(total, max(0, now_mel - int(h_right) * MEL_PER_ENC_FRAME))
    anchor_frame = int(round(float(left_anchor_s) / FRAME_S))
    start = min(end, max(0, anchor_frame * MEL_PER_ENC_FRAME))
    return start, end


def localize_trace(trace: Sequence[dict], left_anchor_s: float) -> list[dict]:
    """Map batch-TDT local encoder frames to absolute utterance frames/timestamps."""
    anchor_frame = int(round(float(left_anchor_s) / FRAME_S))
    out = []
    for source in trace:
        local_frame = int(source["frame"])
        global_frame = anchor_frame + local_frame
        out.append({
            "index": int(source.get("index", len(out))), "token": int(source["token"]),
            "piece": str(source["piece"]), "local_j": local_frame,
            "frame": global_frame, "t_s": (global_frame + 1) * FRAME_S,
        })
    return out


def policy_token_dicts(tokens: Sequence) -> list[dict]:
    """LocalAgreement SpeculativeToken -> structure/timing-compatible dictionaries."""
    out = []
    for i, token in enumerate(tokens):
        if isinstance(token, dict):
            piece = str(token.get("piece", token.get("text", "")))
            frame = int(token.get("frame", -1))
            token_id = int(token.get("token", token.get("token_id", -1)))
            t_s = token.get("t_s")
        else:
            piece = str(token.piece)
            frame = int(token.frame)
            token_id = int(token.token)
            t_s = getattr(token, "t_s", None)
        out.append({
            "index": i, "token": token_id, "piece": piece, "frame": frame,
            "t_s": float(t_s) if t_s is not None else (frame + 1) * FRAME_S,
        })
    return out


def word_records(tokens: Sequence) -> list[dict]:
    """Group SentencePiece tokens, adding a safe word-start buffer boundary."""
    from frost.view.structure import group_token_words

    words = group_token_words(policy_token_dicts(tokens))
    for word in words:
        start = word.get("start_s")
        word["boundary_s"] = max(0.0, float(start) - FRAME_S) if start is not None else None
    return words


def visible_word_diff(old_tokens: Sequence, new_tokens: Sequence) -> tuple[int, list[dict], list[dict]]:
    """LCP diff in token space, returned as common-token count and old/new word tails."""
    old = policy_token_dicts(old_tokens)
    new = policy_token_dicts(new_tokens)
    old_ids = [(t["token"], t["piece"]) for t in old]
    new_ids = [(t["token"], t["piece"]) for t in new]
    common = 0
    while common < min(len(old_ids), len(new_ids)) and old_ids[common] == new_ids[common]:
        common += 1
    return common, word_records(old[common:]), word_records(new[common:])


# ---------------------------------------------------------------------------
# Whole-prefix runtime and one-utterance replay
# ---------------------------------------------------------------------------
@dataclass
class PrefixDecode:
    text: str
    trace: list[dict]
    enc_s: float = 0.0
    dec_s: float = 0.0


class OfflinePrefixRunner:
    """Stock single-shot encoder + batch TDT; constructed only inside HeavyLock."""

    def __init__(self, encoder_session, tdt_decoder):
        self.encoder_session = encoder_session
        self.tdt_decoder = tdt_decoder

    def __call__(self, raw_mel: np.ndarray, start: int, end: int) -> PrefixDecode:
        active = np.ascontiguousarray(raw_mel[:, start:end], dtype=np.float32)
        if active.ndim != 2 or active.shape[0] != se.N_MELS or active.shape[1] < 1:
            raise ValueError(f"active raw mel must be [128,>=1], got {active.shape}")
        # Prefix-local population normalization uses no future samples or running chunk state.
        norm = se.normalize_utterance_raw(active)
        t0 = time.perf_counter()
        frames = se.single_shot_encode(self.encoder_session, norm)
        t1 = time.perf_counter()
        text, _joins, trace = se.batch_tdt(self.tdt_decoder, frames, return_trace=True)
        t2 = time.perf_counter()
        return PrefixDecode(text=text, trace=trace, enc_s=t1 - t0, dec_s=t2 - t1)


def _record_visible_events(
    snapshot: dict,
    old_visible: Sequence,
    old_committed: Sequence,
    *,
    wall_s: float,
    rate: float,
    record_lags: bool,
    interim_events: list[dict],
    commit_events: list[dict],
) -> int:
    """Record new/changed interim and committed words; return retracted old word count."""
    _common, removed, added = visible_word_diff(old_visible, snapshot["committed_tokens"] + snapshot["preview_tokens"])
    for word in added:
        end_s = word.get("end_s")
        interim_events.append({
            "word": word["text"], "end_s": end_s, "wall_s": float(wall_s),
            "lag_s": (float(wall_s) - float(end_s) / rate) if record_lags and end_s is not None else None,
        })
    _ccommon, _cremoved, cadded = visible_word_diff(old_committed, snapshot["committed_tokens"])
    for word in cadded:
        end_s = word.get("end_s")
        commit_events.append({
            "word": word["text"], "end_s": end_s, "wall_s": float(wall_s),
            "lag_s": (float(wall_s) - float(end_s) / rate) if record_lags and end_s is not None else None,
        })
    return len(removed)


def run_utterance(
    config: SweepConfig,
    item: dict,
    runner: Callable[[np.ndarray, int, int], PrefixDecode],
    *,
    dataset: str = "libri90",
    clock=None,
    is_paced: bool = True,
    rate: float = 1.0,
    wn=None,
    min_stable_ticks: int = 2,
) -> dict:
    """Run/replay one (sweep config, utterance) without any module-level ORT dependency."""
    raw = np.ascontiguousarray(np.asarray(item.get("raw_mel"), dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS or raw.shape[1] < 1:
        raise ValueError(f"raw_mel must be [128,>=1], got {raw.shape}")
    if item.get("is_normalized"):
        raise ValueError("Exp 1.1 requires raw_mel; pre-normalized sample282-style inputs are forbidden")
    rate = float(rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("rate must be finite and > 0")
    clock = clock or paced.MonotonicClock()
    key = str(item["key"])
    ref = str(item.get("ref") or "")
    row_id = f"{config.config_id}:{dataset}:{key}"
    audio_s = float(raw.shape[1]) * MEL_FRAME_S
    final_now = audio_s + int(config.h_right) * FRAME_S
    policy = LocalAgreementPolicy(
        k=int(config.la_k), holdback_tokens=int(config.holdback),
        min_stable_ticks=int(min_stable_ticks), utterance_id=row_id,
    )
    left_anchor_s = 0.0
    now_s = min(float(config.hop_s), final_now)
    tick = 0
    start_abs = float(clock.now())
    compute_s = 0.0
    enc_s_total = 0.0
    dec_s_total = 0.0
    ticks: list[dict] = []
    interim_events: list[dict] = []
    commit_events: list[dict] = []
    retractions = 0
    final_observation: list[dict] = []
    final_decode_text = ""
    final_bounds = (0, 0)
    cap_blocked_count = 0
    anchor_shift_count = 0

    while True:
        target_abs = start_abs + now_s / rate
        if is_paced:
            clock.sleep(max(0.0, target_abs - float(clock.now())))
        actual_abs = float(clock.now())
        lateness = max(0.0, actual_abs - target_abs) if is_paced else 0.0

        pass0 = float(clock.now())
        committed_before = policy.committed_tokens
        visible_before = policy.committed_tokens + policy.preview_tokens
        # Commitments from earlier ticks alone determine the next legal word boundary.
        provisional_end = min(audio_s, max(0.0, now_s - int(config.h_right) * FRAME_S))
        new_anchor = choose_left_anchor(
            left_anchor_s, provisional_end, word_records(committed_before), config.w_cap_s)
        if new_anchor > left_anchor_s + 1e-9:
            anchor_shift_count += 1
        left_anchor_s = new_anchor
        start, end = prefix_slice_bounds(now_s, config.h_right, raw.shape[1], left_anchor_s)
        if end > start:
            decoded = runner(raw, start, end)
        else:
            # Early h>0 ticks can have no real right-horizon audio.  Do not invoke ORT on T=0.
            decoded = PrefixDecode("", [])
        active_tokens = localize_trace(decoded.trace, left_anchor_s)
        # Preserve already committed words left of the active window; the anchor is a word start,
        # so tokens ending at/before it belong to carry and all later tokens are re-decoded.
        carry = [t for t in policy_token_dicts(committed_before)
                 if float(t["t_s"]) <= left_anchor_s + 1e-9]
        observation = carry + active_tokens
        snapshot = policy.observe_provisional(observation, tick=tick)
        pass1 = float(clock.now())
        pass_s = pass1 - pass0
        compute_s += pass_s
        enc_s_total += float(decoded.enc_s)
        dec_s_total += float(decoded.dec_s)
        wall_s = pass1 - start_abs
        retractions += _record_visible_events(
            snapshot, visible_before, committed_before, wall_s=wall_s, rate=rate,
            record_lags=is_paced, interim_events=interim_events, commit_events=commit_events)
        width_s = max(0.0, (end - start) * MEL_FRAME_S)
        cap_blocked = width_s > config.w_cap_s + 1e-6
        cap_blocked_count += int(cap_blocked)
        ticks.append({
            "tick": tick, "now_s": round(now_s, 9),
            "prefix_end_s": round(end * MEL_FRAME_S, 9),
            "left_anchor_s": round(left_anchor_s, 9), "raw_start": start, "raw_end": end,
            "active_width_s": round(width_s, 9), "cap_blocked": cap_blocked,
            "lateness_s": round(lateness, 9), "pass_s": round(pass_s, 9),
            "enc_s": round(float(decoded.enc_s), 9), "dec_s": round(float(decoded.dec_s), 9),
            "n_active_tokens": len(active_tokens), "n_carry_tokens": len(carry),
            "new_committed": int(snapshot["new_committed"]),
            "rewritten": bool(snapshot["rewritten"]),
            "suppressed_rewrite": bool(snapshot["suppressed_rewrite"]),
            "agreement_failure": bool(snapshot["agreement_failure"]),
            "active_text": decoded.text, "observation_text": pieces_to_text(t["piece"] for t in observation),
        })
        final_observation = observation
        final_decode_text = ticks[-1]["observation_text"]
        final_bounds = (start, end)
        if now_s >= final_now - 1e-9:
            break
        next_hop = adaptive_hop_s(config.hop_s, pass_s)
        now_s = min(final_now, now_s + next_hop)
        tick += 1

    # EOS is authoritative finalization of the same last prefix, not another model pass.
    eos_conflict = False
    eos_error = None
    committed_before = policy.committed_tokens
    visible_before = policy.committed_tokens + policy.preview_tokens
    try:
        eos_snapshot = policy.commit_spine(final_observation, tick=tick + 1)
    except SpineConflictError as exc:
        eos_conflict = True
        eos_error = str(exc)
        eos_snapshot = None
    end_abs = float(clock.now())
    if eos_snapshot is not None:
        retractions += _record_visible_events(
            eos_snapshot, visible_before, committed_before, wall_s=end_abs - start_abs,
            rate=rate, record_lags=is_paced, interim_events=interim_events, commit_events=commit_events)
    commit_text = policy.committed_text
    final_wer = e1a.wer_counts(ref, final_decode_text, wn)
    commit_wer = e1a.wer_counts(ref, commit_text, wn)
    ref_words = int(final_wer["words"])
    rss_mb = mtkv._rss_mb()
    return {
        "row_id": row_id, "config_id": config.config_id, "config": config.as_dict(),
        "dataset": dataset, "key": key, "ref": ref, "dur_s": round(audio_s, 9),
        "source_dur_s": item.get("dur_s"), "paced": bool(is_paced), "rate": rate,
        "clock": getattr(clock, "label", type(clock).__name__),
        "start_monotonic_s": start_abs, "end_monotonic_s": end_abs,
        "wall_s": round(end_abs - start_abs, 9), "compute_s": round(compute_s, 9),
        "enc_s": round(enc_s_total, 9), "dec_s": round(dec_s_total, 9),
        "rtf": round(compute_s / audio_s, 9),
        "e2e_rtf": round((end_abs - start_abs) / audio_s, 9),
        "final_prefix_bounds": list(final_bounds), "final_text": final_decode_text,
        "commit_text": commit_text, "final_wer": final_wer, "commit_wer": commit_wer,
        "n_ticks": len(ticks), "ticks": ticks,
        "anchor_shift_count": anchor_shift_count, "cap_blocked_count": cap_blocked_count,
        "eos_conflict": eos_conflict, "eos_error": eos_error,
        "la_counters": policy.counters, "retraction_words": retractions,
        "retraction_per_1000": (1000.0 * retractions / ref_words) if ref_words else None,
        "ttft_s": (interim_events[0]["wall_s"] if is_paced and interim_events else None),
        "commit_ttft_s": (commit_events[0]["wall_s"] if is_paced and commit_events else None),
        "interim_events": interim_events, "commit_events": commit_events,
        "rss_mb": rss_mb, "peak_rss_mb": mtkv._peak_rss_mb(),
    }


# ---------------------------------------------------------------------------
# Aggregation and PASS/KILL gates
# ---------------------------------------------------------------------------
def _pooled_wer(rows: Sequence[dict], field: str) -> Optional[float]:
    edits = sum(int((r.get(field) or {}).get("edits", 0)) for r in rows)
    penalty = sum(int((r.get(field) or {}).get("penalty", 0)) for r in rows)
    words = sum(int((r.get(field) or {}).get("words", 0)) for r in rows)
    return round(100.0 * (edits + penalty) / words, 6) if words else None


def _event_lags(rows: Sequence[dict], field: str) -> list[float]:
    return [float(event["lag_s"]) for row in rows for event in row.get(field, [])
            if event.get("lag_s") is not None and math.isfinite(float(event["lag_s"]))]


def evaluate_gate(summary: dict, *, require_paced: bool = True) -> dict:
    """Exp 1.1 gates; KILL has precedence, missing evidence is never PASS."""
    h4 = int(summary.get("h_right", -1)) == 4
    wer = summary.get("wer_percent")
    interim = summary.get("interim_lag_p50_s")
    rtf = summary.get("rtf")
    commit = summary.get("commit_wer_percent")
    paced_ok = bool(summary.get("paced", False)) or not require_paced
    kill_wer = bool(h4 and wer is not None and float(wer) > 10.0)
    kill_rtf = bool(h4 and rtf is not None and float(rtf) > 0.75)
    complete = bool(h4 and paced_ok and all(v is not None for v in (wer, interim, rtf, commit)))
    pass_criteria = {
        "h4_wer_le_7_5": bool(h4 and wer is not None and float(wer) <= 7.5),
        "interim_lag_p50_le_0_65": bool(h4 and interim is not None and float(interim) <= 0.65),
        "rtf_le_0_55": bool(h4 and rtf is not None and float(rtf) <= 0.55),
        "commit_wer_le_2_65": bool(h4 and commit is not None and float(commit) <= 2.65),
    }
    kill_criteria = {"h4_wer_gt_10": kill_wer, "rtf_gt_0_75": kill_rtf}
    if kill_wer or kill_rtf:
        verdict = "KILL"
    elif complete and all(pass_criteria.values()):
        verdict = "PASS"
    elif not complete:
        verdict = "DIAGNOSTIC"
    else:
        verdict = "FAIL"
    return {
        "gate_verdict": verdict, "pass_criteria": pass_criteria,
        "kill_criteria": kill_criteria, "complete_h4_evidence": complete,
        "thresholds": {"h4_wer_pass_max": 7.5, "interim_lag_p50_max_s": 0.65,
                       "rtf_pass_max": 0.55, "commit_wer_max": 2.65,
                       "h4_wer_kill_exclusive": 10.0, "rtf_kill_exclusive": 0.75},
    }


def summarize_config(config: SweepConfig, rows: Sequence[dict], *, require_paced: bool = True) -> dict:
    rows = list(rows)
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    compute_s = sum(float(r.get("compute_s") or 0.0) for r in rows)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    interim_stats = paced.time_stats(_event_lags(rows, "interim_events"))
    commit_stats = paced.time_stats(_event_lags(rows, "commit_events"))
    ttft_stats = paced.time_stats([float(r["ttft_s"]) for r in rows if r.get("ttft_s") is not None])
    commit_ttft_stats = paced.time_stats([float(r["commit_ttft_s"]) for r in rows if r.get("commit_ttft_s") is not None])
    ref_words = sum(int((r.get("final_wer") or {}).get("words", 0)) for r in rows)
    retractions = sum(int(r.get("retraction_words") or 0) for r in rows)
    paced_rows = [r for r in rows if r.get("paced")]
    summary = {
        **config.as_dict(), "n_rows": len(rows), "audio_s": round(audio_s, 9),
        "paced": bool(rows and len(paced_rows) == len(rows)),
        "wer_percent": _pooled_wer(rows, "final_wer"),
        "commit_wer_percent": _pooled_wer(rows, "commit_wer"),
        "interim_lag_p50_s": interim_stats["p50"], "interim_lag_p95_s": interim_stats["p95"],
        "commit_lag_p50_s": commit_stats["p50"], "commit_lag_p95_s": commit_stats["p95"],
        "ttft_p50_s": ttft_stats["p50"], "ttft_p95_s": ttft_stats["p95"],
        "commit_ttft_p50_s": commit_ttft_stats["p50"],
        "rtf": round(compute_s / audio_s, 9) if audio_s > 0.0 else None,
        "e2e_rtf": round(wall_s / audio_s, 9) if audio_s > 0.0 else None,
        "enc_rtf": round(sum(float(r.get("enc_s") or 0.0) for r in rows) / audio_s, 9) if audio_s else None,
        "dec_rtf": round(sum(float(r.get("dec_s") or 0.0) for r in rows) / audio_s, 9) if audio_s else None,
        "retraction_per_1000": round(1000.0 * retractions / ref_words, 9) if ref_words else None,
        "retraction_words": retractions, "reference_words": ref_words,
        "steady_rss_mb": (round(float(np.mean([float(r["rss_mb"]) for r in rows if r.get("rss_mb") is not None])), 3)
                          if any(r.get("rss_mb") is not None for r in rows) else None),
        "peak_rss_mb": max((float(r["peak_rss_mb"]) for r in rows if r.get("peak_rss_mb") is not None), default=None),
        "interim_lag_stats": interim_stats, "commit_lag_stats": commit_stats,
        "anchor_shift_count": sum(int(r.get("anchor_shift_count") or 0) for r in rows),
        "cap_blocked_count": sum(int(r.get("cap_blocked_count") or 0) for r in rows),
        "eos_conflict_count": sum(bool(r.get("eos_conflict")) for r in rows),
        "agreement_failure_count": sum(int((r.get("la_counters") or {}).get("agreement_failures", 0)) for r in rows),
        "max_tick_lateness_s": max((float(t.get("lateness_s") or 0.0) for r in rows for t in r.get("ticks", [])), default=0.0),
    }
    summary.update(evaluate_gate(summary, require_paced=require_paced))
    # Explicit plan-field aliases make downstream wave16 summary extraction unambiguous.
    summary["h4_wer"] = summary["wer_percent"] if config.h_right == 4 else None
    summary["commit_WER"] = summary["commit_wer_percent"]
    summary["interim_lag_p50"] = summary["interim_lag_p50_s"]
    return summary


def make_configs(w_caps: Sequence[float], hops: Sequence[float], h_rights: Sequence[int],
                 la_ks: Sequence[int], holdbacks: Sequence[int]) -> list[SweepConfig]:
    return [SweepConfig(float(w), float(hop), int(h), int(k), int(hb))
            for w in w_caps for hop in hops for h in h_rights for k in la_ks for hb in holdbacks]


def result_schema(rows: Sequence[dict], configs: Sequence[SweepConfig], args, runtime: dict,
                  *, measurement_label: str, planned_rows: int, preflight: Sequence[dict],
                  lock_wait_s: float = 0.0, notes: str = "") -> dict:
    rows = sorted(list(rows), key=lambda r: str(r.get("row_id", "")))
    by_id = {config.config_id: [] for config in configs}
    for row in rows:
        by_id.setdefault(str(row["config_id"]), []).append(row)
    config_summaries = [summarize_config(config, by_id.get(config.config_id, [])) for config in configs]
    requested_gate = str(getattr(args, "gate_config", "auto"))
    gate_summary = None
    if requested_gate != "auto":
        gate_summary = next((s for s in config_summaries if s["config_id"] == requested_gate), None)
        if gate_summary is None:
            raise ValueError(f"--gate-config {requested_gate!r} is not in this run")
    else:
        gate_summary = next((s for s in config_summaries if s["config_id"] == PRIMARY_CONFIG.config_id), None)
        if gate_summary is None:
            h4 = [s for s in config_summaries if s["h_right"] == 4]
            if len(h4) == 1:
                gate_summary = h4[0]
    if gate_summary is None:
        gate_summary = {
            "config_id": None, "h4_wer": None, "commit_WER": None, "interim_lag_p50": None,
            "interim_lag_p50_s": None, "interim_lag_p95_s": None,
            "commit_lag_p50_s": None, "commit_lag_p95_s": None, "rtf": None,
            "ttft_p50_s": None, "commit_ttft_p50_s": None, "retraction_per_1000": None,
            "steady_rss_mb": None, "peak_rss_mb": None, "gate_verdict": "DIAGNOSTIC",
            "pass_criteria": {}, "kill_criteria": {}, "complete_h4_evidence": False,
        }
    gi = mtkv.git_info(ROOT)
    unique_utts = {(str(r.get("dataset")), str(r.get("key"))) for r in rows}
    return {
        "experiment_id": "wave16_exp11_sliding_prefix_la", "track": "M2-S1",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_sha": gi["git_sha"], "git_dirty": gi["git_dirty"],
        "measurement_label": measurement_label,
        "runtime": {**runtime, "contention_flag": bool(lock_wait_s > 1.0)},
        "config": {
            "encoder_path": "stock single_shot_encode; cache_len=0; no chunk/KV/conv caches",
            "decoder_path": "stock batch_tdt whole-prefix greedy",
            "normalizer": "prefix-local utterance population normalization over raw mels only",
            "zero_padded_audio_frames": 0, "zero_padded_attention_keys": 0,
            "w_caps": [c for c in dict.fromkeys(float(x.w_cap_s) for x in configs)],
            "hops": [c for c in dict.fromkeys(float(x.hop_s) for x in configs)],
            "h_rights": [c for c in dict.fromkeys(int(x.h_right) for x in configs)],
            "la_k": [c for c in dict.fromkeys(int(x.la_k) for x in configs)],
            "holdbacks": [c for c in dict.fromkeys(int(x.holdback) for x in configs)],
            "paced": bool(args.paced), "rate": float(args.rate),
            "adaptive_overload_guard": "next_hop=min(max(hop_s,last_pass_s*1.15),2.0)",
            "anchor_policy": "first committed word start >= nominal cap edge; >=1.6s context; otherwise retain anchor",
            "gate_config": gate_summary.get("config_id"),
        },
        "dataset": {"name": str(args.datasets), "n_utts": len(unique_utts), "n_config_rows": len(rows),
                    "audio_s_per_config": round(sum(float(r.get("dur_s") or 0.0) for r in rows
                                                    if r.get("config_id") == (configs[0].config_id if configs else None)), 6),
                    "scorer": "whisper_proxy"},
        "accuracy": {
            "h4_wer": gate_summary.get("h4_wer"), "commit_WER": gate_summary.get("commit_WER"),
            "by_config": {s["config_id"]: {"wer_percent": s["wer_percent"],
                                            "commit_wer_percent": s["commit_wer_percent"]} for s in config_summaries},
            "eos_conflict_count": sum(int(s["eos_conflict_count"]) for s in config_summaries),
        },
        "latency_s": {
            "interim_lag_p50": gate_summary.get("interim_lag_p50_s"),
            "interim_lag_p95": gate_summary.get("interim_lag_p95_s"),
            "commit_lag_p50": gate_summary.get("commit_lag_p50_s"),
            "commit_lag_p95": gate_summary.get("commit_lag_p95_s"),
            "ttft_p50": gate_summary.get("ttft_p50_s"),
            "commit_ttft_p50": gate_summary.get("commit_ttft_p50_s"),
        },
        "compute": {
            "rtf": gate_summary.get("rtf"), "steady_rss_mb": gate_summary.get("steady_rss_mb"),
            "peak_rss_mb": gate_summary.get("peak_rss_mb"),
        },
        "retraction_per_1000": gate_summary.get("retraction_per_1000"),
        "gate_verdict": gate_summary["gate_verdict"],
        "pass_criteria": gate_summary.get("pass_criteria", {}),
        "kill_criteria": gate_summary.get("kill_criteria", {}),
        "configurations": config_summaries,
        "diagnostics": {
            "planned_config_rows": int(planned_rows), "lock_wait_s": float(lock_wait_s),
            "disk_preflight": list(preflight),
            "lag_definition": "paced visible wall_s - absolute word final-token end_s/rate",
            "ttft_definition": "first visible interim word wall time; model/reset build excluded",
            "rtf_definition": "sum(whole-prefix encode+decode+LA pass wall)/raw-mel audio_s; pacing sleep excluded",
            "retraction_definition": "old visible words beyond token-LCP removed/replaced per 1000 reference words",
            "wer_h_definition": "final tick now=utterance_end+h*0.08; real prefix ends at utterance_end; full reference",
            "normalization_definition": "each real active raw-mel prefix independently utterance-normalized; no future stats",
            "eos_definition": "final observation flushed through commit_spine; strict conflicts retained and counted",
            "percentile_definition": "linear/type-7 over pooled word events; TTFT per utterance",
        },
        "notes": notes,
        "utterances": rows,
    }


# ---------------------------------------------------------------------------
# CLI: datasets, preflight, HeavyLock, checkpoint/resume, mandatory JSON
# ---------------------------------------------------------------------------
def _absolute(value: Optional[str]) -> Optional[Path]:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _csv(text: str, cast) -> list:
    out = [cast(x.strip()) for x in str(text).split(",") if x.strip()]
    if not out:
        raise ValueError("comma-separated sweep values cannot be empty")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="libri90,long27,tv", help="raw-mel datasets: libri90,long27,tv")
    ap.add_argument("--keys", default="", help="optional key filter applied to each dataset")
    ap.add_argument("--limit", type=int, default=0, help="per-dataset limit (0=all)")
    ap.add_argument("--libri90-limit", type=int, default=None)
    ap.add_argument("--w-caps", default=",".join(str(x) for x in W_CAPS))
    ap.add_argument("--hops", default=",".join(str(x) for x in HOPS))
    ap.add_argument("--h-rights", default=",".join(str(x) for x in H_RIGHTS))
    ap.add_argument("--la-k", default=",".join(str(x) for x in LA_KS))
    ap.add_argument("--holdbacks", default=",".join(str(x) for x in HOLDBACKS))
    ap.add_argument("--gate-config", default="auto",
                    help=f"config_id for top-level gate (auto: {PRIMARY_CONFIG.config_id}, or sole h4 config)")
    ap.add_argument("--paced", action=argparse.BooleanOptionalAction, default=True,
                    help="absolute wall-clock pacing; --no-paced is diagnostic and cannot PASS")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=str(TMP / "wave12" / "rewind_onnx_cache"))
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT, help="empty string disables checkpointing")
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--min-stable-ticks", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="datasets/schema only; no ORT or HeavyLock")
    return ap.parse_args(argv)


def load_work_items(args) -> list[tuple[str, dict]]:
    datasets = [x.strip().lower() for x in str(args.datasets).split(",") if x.strip()]
    if not datasets or any(ds not in ("libri90", "long27", "tv") for ds in datasets):
        raise ValueError("--datasets must be a nonempty comma list drawn from libri90,long27,tv")
    keys = [x.strip() for x in str(args.keys).split(",") if x.strip()] or None
    work = []
    for ds in datasets:
        limit = args.libri90_limit if ds == "libri90" and args.libri90_limit is not None else args.limit
        items = e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=int(limit) if limit else None)
        for item in items:
            if item.get("is_normalized") or item.get("raw_mel") is None:
                raise ValueError(f"{ds}:{item.get('key')} did not provide raw mels")
            work.append((ds, item))
    return work


def build_real_runner(args):
    """Build model objects; caller must hold HeavyLock.  Never called for dry-run/full resume."""
    t0 = time.perf_counter()
    enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
    session = se.build_encoder_session(
        enc_path, lookahead_q=16, threads=int(args.threads), cache_dir=Path(args.cache_dir),
        verbose=True, check=True, graph_opts=se.DEFAULT_GRAPH_OPTS,
    )
    decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
    import onnxruntime as ort
    runtime = {
        "threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
        "ort_version": str(ort.__version__), "ep": "CPUExecutionProvider",
        "cold_start_s": round(time.perf_counter() - t0, 6),
        "graph_cache_dir": str(args.cache_dir),
    }
    return OfflinePrefixRunner(session, decoder), runtime


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    out_path = _absolute(args.out_json)
    ckpt_path = _absolute(args.ckpt_dir) if args.ckpt_dir else None
    try:
        if args.limit < 0 or (args.libri90_limit is not None and args.libri90_limit < 0):
            raise ValueError("dataset limits must be >= 0")
        if args.threads < 1 or args.min_stable_ticks < 1:
            raise ValueError("threads and min-stable-ticks must be >= 1")
        if not math.isfinite(args.rate) or args.rate <= 0.0:
            raise ValueError("rate must be finite and > 0")
        w_caps, hops = _csv(args.w_caps, float), _csv(args.hops, float)
        h_rights, la_ks = _csv(args.h_rights, int), _csv(args.la_k, int)
        holdbacks = _csv(args.holdbacks, int)
        for label, got, allowed in (("w-caps", w_caps, W_CAPS), ("hops", hops, HOPS),
                                    ("h-rights", h_rights, H_RIGHTS), ("la-k", la_ks, LA_KS),
                                    ("holdbacks", holdbacks, HOLDBACKS)):
            bad = [x for x in got if x not in allowed]
            if bad:
                raise ValueError(f"--{label} values {bad} outside plan sweep {allowed}")
        configs = make_configs(w_caps, hops, h_rights, la_ks, holdbacks)
        preflight = [paced.disk_space_preflight(path, min_free_bytes=MIN_FREE_BYTES)
                     for path in (out_path, ckpt_path, TMP / "wave15") if path is not None]
        work = load_work_items(args)
        if not work:
            raise ValueError("no utterances selected")
    except (ValueError, KeyError, FileNotFoundError, RuntimeError, paced.DiskPreflightError) as exc:
        print(f"[exp11] preflight/config/dataset error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, paced.DiskPreflightError) else 1

    jobs = [(config, ds, item) for config in configs for ds, item in work]
    print(f"[exp11] configs={len(configs)} utterances={len(work)} rows={len(jobs)} "
          f"paced={args.paced} dry_run={args.dry_run}", flush=True)
    runtime = {"threads": int(args.threads), "cpu": platform.processor() or platform.machine(),
               "ort_version": None, "ep": "NOT_RUN_NO_ORT" if args.dry_run else "CPUExecutionProvider",
               "cold_start_s": None}
    if args.dry_run:
        for config, ds, item in jobs[: min(12, len(jobs))]:
            print(f"  {config.config_id} {ds}:{item['key']} raw_mel={np.asarray(item['raw_mel']).shape}", flush=True)
        result = result_schema([], configs, args, runtime, measurement_label="NOT_MEASURED",
                               planned_rows=len(jobs), preflight=preflight,
                               notes="DRY-RUN: no inference, no heavy lock; all measured metrics null")
        _write_result(out_path, result)
        print(f"[exp11] dry-run wrote {out_path}; no ORT session and no heavy_eval.lock", flush=True)
        return 0

    signature = {
        "experiment_id": "wave16_exp11_sliding_prefix_la", "schema_version": 1,
        "config_ids": [c.config_id for c in configs],
        "row_keys": [f"{ds}:{item['key']}" for ds, item in work],
        "paced": bool(args.paced), "rate": float(args.rate), "threads": int(args.threads),
        "min_stable_ticks": int(args.min_stable_ticks), "model_dir": args.model_dir,
        "cache_dir": args.cache_dir,
    }
    done: dict = {}
    ckpt = None
    rows_this_run = 0
    lock_wait_s = 0.0
    try:
        if ckpt_path is not None:
            ckpt = paced.Checkpoint(ckpt_path, signature)
            done = ckpt.load_rows()
            if done:
                print(f"[exp11] resume: {len(done)}/{len(jobs)} rows checkpointed", flush=True)
        pending = [job for job in jobs if f"{job[0].config_id}:{job[1]}:{job[2]['key']}" not in done]
        wn = e1a.get_whisper_normalizer()
        lock_context = (paced.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) if pending
                        else contextlib.nullcontext(SimpleNamespace(wait_s=0.0)))
        with lock_context as lock:
            lock_wait_s = float(getattr(lock, "wait_s", 0.0))
            runner = None
            if pending:
                runner, built_runtime = build_real_runner(args)
                runtime.update(built_runtime)
            for index, (config, ds, item) in enumerate(jobs):
                rid = f"{config.config_id}:{ds}:{item['key']}"
                if rid in done:
                    continue
                row = run_utterance(
                    config, item, runner, dataset=ds, is_paced=bool(args.paced), rate=float(args.rate),
                    wn=wn, min_stable_ticks=int(args.min_stable_ticks),
                )
                done[rid] = row
                rows_this_run += 1
                if ckpt is not None:
                    ckpt.append(row)
                print(f"[exp11] {index + 1}/{len(jobs)} {rid}: WER={row['final_wer']['wer']} "
                      f"commit={row['commit_wer']['wer']} RTF={row['rtf']:.4f} "
                      f"ticks={row['n_ticks']} cap_blocked={row['cap_blocked_count']}", flush=True)
        result = result_schema(
            list(done.values()), configs, args, runtime, measurement_label="MEASURED",
            planned_rows=len(jobs), preflight=preflight, lock_wait_s=lock_wait_s,
            notes=(f"run_rows={rows_this_run}; resumed_rows={len(done) - rows_this_run}; "
                   "Whisper-proxy WER in percent; top-level gate is config.gate_config"),
        )
        if ckpt_path is not None:
            result["ckpt_dir"] = str(ckpt_path)
        _write_result(out_path, result)
        print(f"[exp11] wrote {out_path} gate={result['gate_verdict']} "
              f"gate_config={result['config']['gate_config']}", flush=True)
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
