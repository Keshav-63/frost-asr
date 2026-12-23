#!/usr/bin/env python3
"""Exp 2E: poisoned tiny-Q negative control, clean-spine MT-KV, and H14.

Plan coverage (docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md §4 Exp 2E and
wave13_research/05 steps 1--3):

* deliberately cache-poisoning committed ``Q4/A4``, ``Q4/A6`` and ``Q8/A6``
  with zero-pad and all-chunk mean-halo arms, aligned running normalization;
* the same clips through the Exp 1B clean-spine MT-KV engine, including its
  ``A_min=6`` ephemeral probe transcript at the exact six-frame (480 ms)
  horizon (earliest-coverage WER(h), matching Exp 1A's convention);
* H14: chunk 0 ``Q16/A16`` + mean halo, then ``Q16/A24`` + zero pad.

No ORT/model work occurs at import, argument parsing, ``--check-env`` or
``--dry-run``.  Real runs hold ``heavy_eval.lock`` for *all* encoder/decoder
sessions and checkpoint after every dataset/clip/arm row.  A final mandatory
JSON document is written on success and on runtime/kill/error exits.

This file is new experiment scaffolding; it does not modify the streaming
runtime.  Tiny-Q collapses are expected measurements, not rescued away.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
import traceback
from collections import Counter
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
Checkpoint = mtkv.Checkpoint
CANARY_12 = mtkv.CANARY_12
H14_KILL_KEYS = frozenset(("known:1008", "known:1533"))


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str                 # tiny | mtkv | h14
    core_q: int
    lookahead: int
    halo: str                 # none | mean | chunk0_mean | mtkv_protocol

    @property
    def comparison_horizon(self) -> Optional[int]:
        return 6 if self.kind == "tiny" and self.lookahead == 6 else None


ARMS = {
    "q4a4_zero": ArmSpec("q4a4_zero", "tiny", 4, 4, "none"),
    "q4a4_halo": ArmSpec("q4a4_halo", "tiny", 4, 4, "mean"),
    "q4a6_zero": ArmSpec("q4a6_zero", "tiny", 4, 6, "none"),
    "q4a6_halo": ArmSpec("q4a6_halo", "tiny", 4, 6, "mean"),
    "q8a6_zero": ArmSpec("q8a6_zero", "tiny", 8, 6, "none"),
    "q8a6_halo": ArmSpec("q8a6_halo", "tiny", 8, 6, "mean"),
    "mtkv_a6": ArmSpec("mtkv_a6", "mtkv", 16, 24, "mtkv_protocol"),
    "h14": ArmSpec("h14", "h14", 16, 24, "chunk0_mean"),
}
DEFAULT_ARMS = tuple(ARMS)


@dataclass
class MetricChunk:
    """Minimal attribute surface consumed by ``se.CollapseDetector``."""
    chunk: int
    core: int
    pos_core: int
    tokens: list
    raw_mel_max: Optional[float]

    @property
    def tokens_emitted(self) -> int:
        return len(self.tokens)

    @property
    def speech_active(self) -> bool:
        return self.raw_mel_max is not None and self.raw_mel_max > se.GATE_RAW_MEL_MAX

    @property
    def core_end_s(self) -> float:
        return (self.pos_core / float(se.SUBSAMPLE) + int(self.core)) * se.FRAME_S


class H14Kill(RuntimeError):
    def __init__(self, row: dict):
        self.row = row
        super().__init__(f"H14 immediate kill: {row['dataset']}:{row['key']} collapsed")


class ArmCheckpoint(Checkpoint):
    """Checkpoint loader keyed by dataset/clip/arm, tolerating a truncated tail."""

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


# ---------------------------------------------------------------------------
# Pure scheduling / transcript helpers
# ---------------------------------------------------------------------------
def parse_arms(text: str | Sequence[str]) -> list[ArmSpec]:
    names = ([x.strip() for x in text.split(",") if x.strip()] if isinstance(text, str)
             else [str(x).strip() for x in text if str(x).strip()])
    if not names:
        raise ValueError("at least one experiment arm is required")
    unknown = [x for x in names if x not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; choose from {list(ARMS)}")
    if len(set(names)) != len(names):
        raise ValueError("duplicate experiment arms")
    return [ARMS[x] for x in names]


def row_id(dataset: str, key: str, arm: str) -> str:
    return f"{dataset}:{key}:{arm}"


def normalized_running_mel(raw_mel: np.ndarray, core_q: int, lookahead: int) -> np.ndarray:
    """Chunk-split-invariant aligned RunningNormalizer output for one utterance."""
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    if raw.ndim != 2 or raw.shape[0] != se.N_MELS:
        raise ValueError(f"raw_mel must be [128,n], got {raw.shape}")
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(int(core_q), int(lookahead))
    body = np.asarray(norm.update(raw), dtype=np.float32)
    tail = np.asarray(norm.flush(), dtype=np.float32)
    out = body if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([body, tail], axis=1))
    if out.shape != raw.shape:
        raise RuntimeError(f"normalized mel shape {out.shape} != raw {raw.shape}")
    return np.ascontiguousarray(out, dtype=np.float32)


def chunk_call_argument(enc, t_expected: int) -> Optional[int]:
    """``None`` for a full window, otherwise the finish/tail geometry guard."""
    ready_end = se.SUBSAMPLE * (int(enc.cache_len) + int(enc.core_q) + int(enc.lookahead))
    return None if int(enc.n_mel) >= ready_end else int(t_expected)


def lookahead_for(spec: ArmSpec, chunk_index: int) -> int:
    if spec.kind == "h14" and int(chunk_index) == 0:
        return 16
    return int(spec.lookahead)


def halo_for(spec: ArmSpec, chunk_index: int) -> str:
    if spec.halo == "mean":
        return "mean"
    if spec.halo == "chunk0_mean" and int(chunk_index) == 0:
        return "mean"
    return "none"


def _raw_core_max(raw: np.ndarray, pos_core: int, core: int) -> Optional[float]:
    lo = int(pos_core)
    hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(core))
    if hi <= lo:
        return None
    return float(np.max(raw[:, lo:hi]))


def _uncovered_minus(segments: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    out = []
    for a, b in segments:
        if b <= lo or a >= hi:
            out.append((a, b))
        else:
            if a < lo:
                out.append((a, lo))
            if b > hi:
                out.append((hi, b))
    return out


def tile_mtkv_probe(mtkv_row: dict, horizon: int = 6) -> dict:
    """Earliest-coverage MT-KV probe transcript at ``horizon >= A_min``.

    MT-KV probes decode only rows with at least ``a_min=6`` real future frames.
    Therefore h=6 is defined; h=4 must not be fabricated from those tokens.
    Each core segment uses the chronologically earliest probe covering it with
    horizon>=h; uncovered/EOS frames fall back to committed spine tokens.
    """
    h = int(horizon)
    a_min = int(mtkv_row.get("config_a_min", 6))
    if h < a_min:
        raise ValueError(f"MT-KV probes contain only horizon>={a_min} rows; h={h} is unavailable")
    ticks = list(mtkv_row.get("ticks") or [])
    ids: list[int] = []
    pieces: list[str] = []
    for chunk in mtkv_row.get("chunks") or []:
        s = int(chunk.get("emitted_before", chunk.get("spine_s_before", 0)))
        e = int(chunk.get("emitted_after", s + int(chunk.get("core", 0))))
        uncovered = [(s, e)] if e > s else []
        for tick in ticks:
            if not uncovered:
                break
            # Ticks at this spine precede its commit; older ticks are earlier still.
            if int(tick["spine_s"]) > s:
                continue
            tick_s = int(tick["spine_s"])
            tick_end = tick_s + int(tick["tick_E"]) - h
            for a, b in list(uncovered):
                lo, hi = max(a, tick_s), min(b, tick_end)
                if hi <= lo:
                    continue
                selected = [t for t in tick["tokens"]
                            if int(t["horizon"]) >= h and lo <= int(t["frame"]) < hi]
                ids.extend(int(t["token"]) for t in selected)
                pieces.extend(str(t["piece"]) for t in selected)
                uncovered = _uncovered_minus(uncovered, lo, hi)
        for a, b in uncovered:
            selected = [t for t in chunk.get("tokens") or [] if a <= int(t["frame"]) < b]
            ids.extend(int(t["token"]) for t in selected)
            pieces.extend(str(t["piece"]) for t in selected)
    return {"ids": ids, "pieces": pieces, "text": se.TDTDecoder.pieces_to_text(pieces),
            "horizon": h, "policy": "earliest_probe_coverage_then_spine"}


def _loop_4gram(text: str) -> bool:
    return bool(mtkv._count_loop_4gram(text))


def _collapse_fields(chunks: Sequence, text: str) -> dict:
    detector = se.CollapseDetector()
    for chunk in chunks:
        detector.update(chunk)
    detector.finish(chunks)
    empty = not bool((text or "").strip())
    loop = _loop_4gram(text)
    reasons = []
    if detector.alert is not None:
        reasons.append(str(detector.alert.get("reason", "detector")))
    if empty:
        reasons.append("empty")
    if loop:
        reasons.append("loop_4gram")
    return {
        "collapse_flagged": detector.alert is not None,
        "collapse_alert": copy.deepcopy(detector.alert),
        "collapsed": bool(reasons), "empty": empty, "loop_4gram": loop,
        "collapse_reasons": reasons,
    }


def _chunk_metrics(chunks: Sequence[dict]) -> dict:
    joins = sum(int(c.get("n_joins", 0)) for c in chunks)
    blanks = sum(int(c.get("n_blank_joins", 0)) for c in chunks)
    tokens = sum(int(c.get("n_tokens", 0)) for c in chunks)
    speech_zero = sum(1 for c in chunks if c.get("speech_active") and int(c.get("n_tokens", 0)) == 0)
    zero = sum(1 for c in chunks if int(c.get("n_tokens", 0)) == 0)
    max_zero_run = run = 0
    for c in chunks:
        run = run + 1 if c.get("speech_active") and int(c.get("n_tokens", 0)) == 0 else 0
        max_zero_run = max(max_zero_run, run)
    pb_n = sum(int(c.get("n_joins", 0)) for c in chunks if c.get("p_blank_mean") is not None)
    pb_sum = sum(float(c["p_blank_mean"]) * int(c.get("n_joins", 0))
                 for c in chunks if c.get("p_blank_mean") is not None)
    return {
        "n_chunks": len(chunks), "n_tokens": tokens, "n_joins": joins,
        "n_blank_joins": blanks, "blank_join_fraction": round(blanks / joins, 6) if joins else None,
        "tokens_per_chunk": round(tokens / len(chunks), 6) if chunks else None,
        "zero_token_chunks": zero, "speech_active_zero_token_chunks": speech_zero,
        "max_speech_active_zero_run": max_zero_run,
        "p_blank_mean_join_weighted": round(pb_sum / pb_n, 8) if pb_n else None,
    }


def _base_row(spec: ArmSpec, key: str, ref: str, dur_s: float, raw: np.ndarray) -> dict:
    return {
        "row_id": row_id("", key, spec.name).lstrip(":"), "key": key, "arm": spec.name,
        "kind": spec.kind, "Q": int(spec.core_q), "A": int(spec.lookahead),
        "halo_policy": spec.halo, "ref": ref, "dur_s": round(float(dur_s), 4),
        "raw_mel_frames": int(raw.shape[1]), "rescue": "off", "final_pass": "off",
    }


# ---------------------------------------------------------------------------
# Direct tiny-Q / H14 streaming pass
# ---------------------------------------------------------------------------
def run_direct(enc, tdt_decoder: se.TDTDecoder, raw_mel: np.ndarray, spec: ArmSpec, *,
               key: str, ref: str, dur_s: float, wn=None) -> dict:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    wall0 = time.perf_counter()
    norm_mel = normalized_running_mel(raw, 16 if spec.kind == "h14" else spec.core_q,
                                     24 if spec.kind == "h14" else spec.lookahead)
    tdt = se.IncrementalTDT(tdt_decoder, collect_join_stats=True)
    enc.reset()
    enc.set_chunk_halo_policy(None)
    enc._mel = norm_mel
    enc._mel_start = 0
    enc.n_mel = int(norm_mel.shape[1])
    t_expected = (int(norm_mel.shape[1]) + se.SUBSAMPLE - 1) // se.SUBSAMPLE
    chunks_for_detector = []
    chunk_rows = []
    enc_s = dec_s = 0.0
    while int(enc.cache_len) < t_expected:
        ci = int(enc.n_chunks)
        enc.lookahead = lookahead_for(spec, ci)
        enc.conv_halo = halo_for(spec, ci)
        ch = enc._run_chunk(chunk_call_argument(enc, t_expected))
        t0 = time.perf_counter()
        recs = tdt.feed(ch.frames)
        ds = time.perf_counter() - t0
        ch.tokens = recs
        ch.dec_s = float(ds)
        ch.tokens_cumulative = len(tdt.pieces)
        ch.raw_mel_max = _raw_core_max(raw, ch.pos_core, ch.core)
        ch.joiner = dict(tdt.last_feed_stats or {})
        ch.join_stats = dict(tdt.last_join_stats) if tdt.last_join_stats is not None else None
        chunks_for_detector.append(ch)
        feed_stats = tdt.last_feed_stats or {}
        join_stats = tdt.last_join_stats or {}
        chunk_rows.append({
            "chunk": ci, "core": int(ch.core), "E": int(ch.T_new), "A": int(enc.lookahead),
            "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "past_len": int(ch.cache_len_before), "T_total": int(ch.T_total),
            "halo_scale": float(ch.conv_halo_scale), "audio_ready_s": float(ch.audio_ready_s),
            "enc_s": round(float(ch.enc_s), 6), "dec_s": round(float(ds), 6),
            "n_tokens": len(recs), "tokens": recs,
            "n_joins": int(feed_stats.get("n_joins", 0)),
            "n_blank_joins": int(feed_stats.get("n_blank_joins", 0)),
            "frames_advanced": int(feed_stats.get("frames_advanced", 0)),
            "p_blank_mean": join_stats.get("p_blank_mean"),
            "token_logprob_mean": join_stats.get("token_logprob_mean"),
            "token_logprob_min": join_stats.get("token_logprob_min"),
            "raw_mel_max": ch.raw_mel_max, "speech_active": bool(ch.speech_active),
        })
        enc_s += float(ch.enc_s)
        dec_s += float(ds)
    text = tdt.text
    wer = e1a.wer_counts(ref, text, wn)
    row = _base_row(spec, key, ref, dur_s, raw)
    row.update({
        "evaluation_kind": "committed", "evaluation_text": text, "committed_text": text,
        "committed_ids": [int(t["token"]) for t in tdt.trace], "committed_pieces": list(tdt.pieces),
        "wer": wer, "committed_wer": wer, "chunks": chunk_rows,
        "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6), "diagnostic_dec_s": 0.0,
        "wall_s": round(time.perf_counter() - wall0, 6),
        "chunk_ms_list": [round(1000.0 * (c["enc_s"] + c["dec_s"]), 3) for c in chunk_rows],
        "chunk_metrics": _chunk_metrics(chunk_rows),
        "normalizer": f"running_aligned_Q{16 if spec.kind == 'h14' else spec.core_q}_A{24 if spec.kind == 'h14' else spec.lookahead}",
        "h14_schedule": ([{"chunk": 0, "A": 16, "halo": "mean"}, {"chunk": ">=1", "A": 24, "halo": "none"}]
                         if spec.kind == "h14" else None),
    })
    row.update(_collapse_fields(chunks_for_detector, text))
    return row


# ---------------------------------------------------------------------------
# Clean-spine MT-KV pass + decoder-only metric replay
# ---------------------------------------------------------------------------
def run_mtkv(engine: mtkv.MTKVEngine, tdt_decoder: se.TDTDecoder, raw_mel: np.ndarray, spec: ArmSpec, *,
             key: str, ref: str, dur_s: float, wn=None) -> dict:
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    base = engine.run_utterance(raw, key=key, ref=ref, dur_s=float(dur_s))
    base["config_a_min"] = int(engine.a_min)
    probe6 = tile_mtkv_probe(base, 6)

    # The engine retains commit frames for parity. Replay only TDT (no encoder)
    # to collect the same blank/join diagnostics as direct arms and verify token
    # identity; this diagnostic decode is reported separately from engine time.
    replay = se.IncrementalTDT(tdt_decoder, collect_join_stats=True)
    replay_dec_s = 0.0
    chunks_for_detector = []
    chunk_rows = []
    for ci, chunk in enumerate(base.get("chunks") or []):
        frames = chunk.get("frames")
        if frames is None:
            raise RuntimeError("MT-KV metric replay requires keep_commit_frames=True")
        t0 = time.perf_counter()
        recs = replay.feed(frames)
        replay_dec_s += time.perf_counter() - t0
        expected_ids = [int(t["token"]) for t in chunk.get("tokens") or []]
        if [int(t["token"]) for t in recs] != expected_ids:
            raise RuntimeError(f"MT-KV decoder metric replay changed tokens at chunk {ci}")
        emitted_before = int(chunk["emitted_before"])
        mc = MetricChunk(chunk=ci, core=int(chunk["core"]), pos_core=se.SUBSAMPLE * emitted_before,
                         tokens=recs, raw_mel_max=_raw_core_max(raw, se.SUBSAMPLE * emitted_before,
                                                                 int(chunk["core"])))
        chunks_for_detector.append(mc)
        feed_stats = replay.last_feed_stats or {}
        join_stats = replay.last_join_stats or {}
        chunk_rows.append({
            "chunk": ci, "kind": chunk["kind"], "core": int(chunk["core"]), "E": int(chunk["E"]),
            "A": 24, "emitted_before": emitted_before, "emitted_after": int(chunk["emitted_after"]),
            "past_len": int(chunk["past_len"]), "T_total": int(chunk["T_total"]),
            "halo_scale": float(chunk["halo_scale"]), "enc_s": float(chunk["enc_s"]),
            "dec_s": float(chunk["dec_s"]), "n_tokens": len(recs), "tokens": recs,
            "n_joins": int(feed_stats.get("n_joins", 0)),
            "n_blank_joins": int(feed_stats.get("n_blank_joins", 0)),
            "frames_advanced": int(feed_stats.get("frames_advanced", 0)),
            "p_blank_mean": join_stats.get("p_blank_mean"),
            "token_logprob_mean": join_stats.get("token_logprob_mean"),
            "token_logprob_min": join_stats.get("token_logprob_min"),
            "raw_mel_max": mc.raw_mel_max, "speech_active": bool(mc.speech_active),
        })
    spine_text = str(base["committed_text"])
    spine_wer = e1a.wer_counts(ref, spine_text, wn)
    probe_wer = e1a.wer_counts(ref, probe6["text"], wn)
    row = _base_row(spec, key, ref, dur_s, raw)
    row.update({
        "evaluation_kind": "mtkv_probe_earliest_h6", "evaluation_text": probe6["text"],
        "evaluation_ids": probe6["ids"], "evaluation_horizon": 6,
        "committed_text": spine_text, "committed_ids": list(base["committed_ids"]),
        "committed_pieces": list(base["committed_pieces"]),
        "wer": probe_wer, "committed_wer": spine_wer,
        "probe_wer_by_h": {"6": probe_wer}, "probe_text_by_h": {"6": probe6["text"]},
        "probe_ids_by_h": {"6": probe6["ids"]},
        "probe_token_survival_by_h": base.get("probe_token_survival_by_h", {}),
        "ticks": base.get("ticks") or [], "chunks": chunk_rows,
        "enc_s": round(float(base.get("enc_s_total", 0.0)) + float(base.get("enc_s_probe", 0.0)), 6),
        "enc_s_commit": float(base.get("enc_s_total", 0.0)), "enc_s_probe": float(base.get("enc_s_probe", 0.0)),
        "dec_s": float(base.get("dec_s_total", 0.0)), "diagnostic_dec_s": round(replay_dec_s, 6),
        "wall_s": float(base.get("wall_s", 0.0)), "chunk_ms_list": list(base.get("chunk_ms_list") or []),
        "chunk_metrics": _chunk_metrics(chunk_rows), "normalizer": "running_two_view",
        "config_a_min": int(engine.a_min), "spine_pure_wer": spine_wer,
    })
    row.update(_collapse_fields(chunks_for_detector, spine_text))
    return row


# ---------------------------------------------------------------------------
# Aggregation / mandatory JSON
# ---------------------------------------------------------------------------
def _pooled_wer(rows: Sequence[dict], field: str = "wer") -> Optional[float]:
    edits = sum(int((r.get(field) or {}).get("edits", 0)) for r in rows)
    words = sum(int((r.get(field) or {}).get("words", 0)) for r in rows)
    penalty = sum(int((r.get(field) or {}).get("penalty", 0)) for r in rows)
    return round(100.0 * (edits + penalty) / words, 5) if words else None


def _arm_summary(rows: Sequence[dict], spec: ArmSpec) -> dict:
    rows = list(rows)
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    chunks = [c for r in rows for c in (r.get("chunks") or [])]
    cm = _chunk_metrics(chunks)
    collapse_n = sum(1 for r in rows if r.get("collapsed"))
    detector_n = sum(1 for r in rows if r.get("collapse_flagged"))
    empty_n = sum(1 for r in rows if r.get("empty"))
    loop_n = sum(1 for r in rows if r.get("loop_4gram"))
    by_dataset = {}
    for ds in sorted({str(r.get("dataset")) for r in rows}):
        sub = [r for r in rows if r.get("dataset") == ds]
        by_dataset[ds] = {"n_utts": len(sub), "wer_percent": _pooled_wer(sub),
                          "collapse_rate": round(sum(1 for r in sub if r.get("collapsed")) / len(sub), 6)}
    summary = {
        "arm": spec.name, "kind": spec.kind, "Q": spec.core_q, "A": spec.lookahead,
        "halo_policy": spec.halo, "n_utts": len(rows), "audio_s": round(audio_s, 3),
        "evaluation_kind": rows[0].get("evaluation_kind") if rows else None,
        "wer_percent": _pooled_wer(rows), "spine_wer_percent": _pooled_wer(rows, "committed_wer"),
        "collapse_count": collapse_n, "collapse_rate": round(collapse_n / len(rows), 6) if rows else None,
        "detector_collapse_count": detector_n,
        "detector_collapse_rate": round(detector_n / len(rows), 6) if rows else None,
        "empty_count": empty_n, "loop_4gram_count": loop_n,
        "chunk_metrics": cm, "chunk_ms_stats": mtkv._stats_ms(
            [float(x) for r in rows for x in (r.get("chunk_ms_list") or [])]),
        "enc_s": round(sum(float(r.get("enc_s") or 0.0) for r in rows), 5),
        "dec_s": round(sum(float(r.get("dec_s") or 0.0) for r in rows), 5),
        "diagnostic_dec_s": round(sum(float(r.get("diagnostic_dec_s") or 0.0) for r in rows), 5),
        "wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in rows), 5),
        "enc_rtf": (round(sum(float(r.get("enc_s") or 0.0) for r in rows) / audio_s, 6)
                    if audio_s > 0 else None),
        "e2e_rtf": (round(sum(float(r.get("wall_s") or 0.0) for r in rows) / audio_s, 6)
                    if audio_s > 0 else None),
        "by_dataset": by_dataset,
        "collapse_reason_counts": dict(Counter(reason for r in rows for reason in r.get("collapse_reasons") or [])),
    }
    summary["gate_verdict"] = ("DIAGNOSTIC" if not rows else
                                "FAIL" if collapse_n or empty_n or loop_n else "PASS")
    return summary


def _comparison(rows: Sequence[dict], spec: ArmSpec) -> Optional[dict]:
    """Exact-h6 tiny-vs-MTKV comparison on intersection of completed clips."""
    if spec.comparison_horizon != 6:
        return None
    clean = {(r.get("dataset"), r.get("key")): r for r in rows if r.get("arm") == "mtkv_a6"}
    arm = {(r.get("dataset"), r.get("key")): r for r in rows if r.get("arm") == spec.name}
    keys = sorted(set(clean) & set(arm))
    if not keys:
        return {"arm": spec.name, "horizon": 6, "n_paired": 0}
    a_rows = [arm[k] for k in keys]
    c_rows = [clean[k] for k in keys]
    matched = arm_n = clean_n = 0
    exact_text = 0
    for k in keys:
        ai = list(arm[k].get("committed_ids") or [])
        ci = list(clean[k].get("evaluation_ids") or [])
        matched += mtkv.lcs_length(ai, ci)
        arm_n += len(ai)
        clean_n += len(ci)
        exact_text += int(arm[k].get("evaluation_text") == clean[k].get("evaluation_text"))
    a_wer, c_wer = _pooled_wer(a_rows), _pooled_wer(c_rows)
    a_coll = sum(1 for r in a_rows if r.get("collapsed")) / len(a_rows)
    c_coll = sum(1 for r in c_rows if r.get("collapsed")) / len(c_rows)
    return {
        "arm": spec.name, "clean_arm": "mtkv_a6", "horizon": 6, "n_paired": len(keys),
        "tiny_wer_percent": a_wer, "mtkv_probe_wer_percent": c_wer,
        "tiny_minus_mtkv_wer_pp": round(a_wer - c_wer, 5) if a_wer is not None and c_wer is not None else None,
        "tiny_collapse_rate": round(a_coll, 6), "mtkv_spine_collapse_rate": round(c_coll, 6),
        "tiny_minus_mtkv_collapse_rate": round(a_coll - c_coll, 6),
        "token_lcs": matched, "tiny_tokens": arm_n, "mtkv_probe_tokens": clean_n,
        "lcs_over_tiny": round(matched / arm_n, 6) if arm_n else None,
        "lcs_over_mtkv_probe": round(matched / clean_n, 6) if clean_n else None,
        "exact_text_rate": round(exact_text / len(keys), 6),
        "policy": "tiny committed vs MT-KV earliest-coverage h=6 probe on paired clips",
    }


def aggregate_rows(rows: Sequence[dict], args, specs: Sequence[ArmSpec], runtime: dict, *,
                   lock_wait_s: float = 0.0, error: Optional[str] = None,
                   h14_kill_events: Optional[Sequence[dict]] = None) -> dict:
    rows = list(rows)
    h14_kill_events = list(h14_kill_events or [])
    unique_clips = {(r.get("dataset"), r.get("key")) for r in rows}
    cfg = {
        "arms": [s.name for s in specs],
        "arm_geometry": {s.name: {"kind": s.kind, "Q": s.core_q, "A": s.lookahead, "halo": s.halo} for s in specs},
        "q_tick": 4, "q_commit": 16, "a_commit": 24, "a_min": 6, "L": 128, "W": 128,
        "normalizer": "running_aligned_tiny_and_two_view_mtkv", "boundary_fix": "per_arm",
        "rescue": "off", "final_pass": "off", "h14": "chunk0_A16_mean_then_A24_zero",
        "graph_opts": list(se.DEFAULT_GRAPH_OPTS) + ["conv_halo"],
    }
    res = mtkv.new_result_schema(
        experiment_id="exp2e_negative_control_tinyq_h14", track="A", config=cfg,
        dataset={"name": str(args.datasets), "n_utts": len(unique_clips),
                 "audio_s": round(sum(float(r.get("dur_s") or 0.0) for r in
                                      {(r.get("dataset"), r.get("key")): r for r in rows}.values()), 3),
                 "scorer": "whisper_proxy"},
        runtime=runtime,
        notes="Expected negative controls; tiny-Q collapse is measured, not rescued. WER values are percent.",
    )
    res["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    res["latency_s"]["tick_s"] = None  # offline raw-mel replay, not a paced 100 ms-tick run
    arm_summaries = {s.name: _arm_summary([r for r in rows if r.get("arm") == s.name], s) for s in specs}
    comparisons = {s.name: _comparison(rows, s) for s in specs if s.comparison_horizon == 6}
    mtkv_rows = [r for r in rows if r.get("arm") == "mtkv_a6"]
    primary = [r for r in rows if r.get("arm") == "q4a4_zero"]
    res["accuracy"].update({
        "offline_anchor_wer": None,
        "spine_pure_wer": _pooled_wer(mtkv_rows, "committed_wer"),
        "spine_effective_wer": None,
        "mutable_wer_by_h": {"4": None, "6": _pooled_wer(mtkv_rows), "8": None, "12": None},
        "token_survival_by_h": {"4": None, "6": None, "8": None, "12": None},
        "fallback_count": 0, "rescue_count": 0,
        "empty_count": sum(1 for r in primary if r.get("empty")),
        "loop_4gram_count": sum(1 for r in primary if r.get("loop_4gram")),
        "commit_exact_vs_u24": None,
        "negative_control_q4a4_zero_wer": _pooled_wer(primary),
        "negative_control_q4a4_zero_collapse_rate": (
            round(sum(1 for r in primary if r.get("collapsed")) / len(primary), 6) if primary else None),
    })
    audio_s = sum(float(r.get("dur_s") or 0.0) for r in rows)
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    enc_s = sum(float(r.get("enc_s") or 0.0) for r in rows)
    dec_s = sum(float(r.get("dec_s") or 0.0) for r in rows)
    all_chunk_ms = [float(x) for r in rows for x in (r.get("chunk_ms_list") or [])]
    cs = mtkv._stats_ms(all_chunk_ms)
    res["compute"].update({
        "e2e_rtf": round(wall_s / audio_s, 6) if audio_s > 0 else None,
        "enc_rtf": round(enc_s / audio_s, 6) if audio_s > 0 else None,
        "probe_rtf": None, "dec_rtf": round(dec_s / audio_s, 6) if audio_s > 0 else None,
        "chunk_ms_mean": cs["mean"], "chunk_ms_p50": cs["p50"],
        "chunk_ms_p95": cs["p95"], "chunk_ms_max": cs["max"],
        "cold_start_s": runtime.get("cold_start_s"),
    })
    res["gate_verdict"] = "FAIL" if h14_kill_events or error else "DIAGNOSTIC"
    res["diagnostics"] = {
        "label": "MEASURED" if rows else "NOT_MEASURED", "arms": arm_summaries,
        "exact_h6_comparisons": comparisons,
        "h14_kill_keys": sorted(H14_KILL_KEYS), "h14_kill_events": h14_kill_events,
        "error": error, "lock_wait_s": round(float(lock_wait_s), 3),
        "checkpoint_rows": len(rows), "run_rows": int(getattr(args, "_run_rows", 0)),
        "resumed_rows": int(getattr(args, "_resumed_rows", 0)),
        "mtkv_h_policy": "Earliest-coverage h=6 probe, spine fallback. h=4/8/12 are null: probes decode only a_min=6 rows.",
        "collapse_definition": "Z1/finish detector OR empty transcript OR repeated 4-gram loop; per-arm rates are not clip-unique across arms.",
        "timing_note": "MT-KV diagnostic decoder replay is reported separately and excluded from wall_s/e2e_rtf.",
    }
    if args.ckpt_dir:
        res["ckpt_dir"] = str(args.ckpt_dir)
    return res


def _write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=mtkv._json_default), encoding="utf-8")


def _error_result(args, specs: Sequence[ArmSpec], message: str, *, verdict: str = "BLOCKED") -> dict:
    res = mtkv.new_result_schema(experiment_id="exp2e_negative_control_tinyq_h14", track="A",
                                 dataset={"name": str(getattr(args, "datasets", ""))}, notes=message)
    res["gate_verdict"] = verdict
    res["diagnostics"] = {"error": message, "arms": [s.name for s in specs], "label": "NOT_MEASURED"}
    return res


# ---------------------------------------------------------------------------
# CLI / lock-guarded runtime
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 2E tiny-Q negative control + MT-KV h6 + H14 ramp/halo")
    ap.add_argument("--datasets", default="canaries", help="comma list: canaries,libri90,long27,long47,tv")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help=f"comma list from {','.join(ARMS)}")
    ap.add_argument("--keys", default="", help="optional comma key filter applied to every dataset")
    ap.add_argument("--limit", type=int, default=0, help="limit clips per dataset (0=all)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=str(WAVE15 / "exp2e_onnx_cache"),
                    help="root for Q-specific patched graph caches")
    ap.add_argument("--out-json", default=str(WAVE15 / "exp2e_negative_control.json"))
    ap.add_argument("--ckpt-dir", default=str(WAVE15 / "exp2e_negative_control_ckpt"))
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--check-env", action="store_true", help="asset/capability report; no ORT or lock")
    ap.add_argument("--dry-run", action="store_true", help="load raw mels and print work; no ORT or lock")
    return ap.parse_args(argv)


def _load_work(args):
    datasets = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    if not datasets:
        raise ValueError("no datasets selected")
    keys = [x.strip() for x in str(args.keys).split(",") if x.strip()] or None
    work = []
    for ds in datasets:
        items = e1a.load_dataset_items(ROOT, TMP, ds, keys=keys, limit=(args.limit or None))
        for item in items:
            if item.get("is_normalized"):
                raise ValueError(f"{ds}:{item.get('key')} is pre-normalized; Exp 2E requires raw log-mel")
            work.append((ds, item))
    if not work:
        raise ValueError("no clips selected")
    return datasets, work


def _signature(args, specs: Sequence[ArmSpec], datasets: Sequence[str], work) -> dict:
    return {
        "schema": 1, "experiment_id": "exp2e_negative_control_tinyq_h14",
        "datasets": list(datasets), "keys_by_dataset": {ds: [str(it["key"]) for d, it in work if d == ds]
                                                         for ds in datasets},
        "arms": [s.name for s in specs], "threads": int(args.threads),
        "model_dir": str(args.model_dir or "default"), "normalizer": "aligned_running_and_mtkv_two_view",
        "graph_opts": list(se.DEFAULT_GRAPH_OPTS) + ["conv_halo"],
        "mtkv_probe_h": 6, "h14": "A16_mean_chunk0_then_A24_zero",
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        specs = parse_arms(args.arms)
        if args.limit < 0 or args.threads < 1:
            raise ValueError("--limit must be >=0 and --threads >=1")
    except Exception as exc:  # noqa: BLE001
        print(f"[exp2e] argument error: {exc}", file=sys.stderr)
        return 2

    if args.check_env:
        cache_root = Path(args.cache_dir)
        payload = {
            "experiment_id": "exp2e_negative_control_tinyq_h14", "arms": {s.name: s.__dict__ for s in specs},
            "canary_12": list(CANARY_12), "h14_kill_keys": sorted(H14_KILL_KEYS),
            "heavy_lock": str(HEAVY_LOCK), "heavy_lock_busy": HEAVY_LOCK.exists(),
            "preview_normalize": hasattr(se.RunningNormalizer, "preview_normalize"),
            "arbitrary_geometry_alignment": hasattr(se.RunningNormalizer, "geometry_schedule"),
            "aligned_schedules": {f"Q{q}A{a}": se.RunningNormalizer.geometry_schedule(q, a)
                                  for q, a in ((4, 4), (4, 6), (8, 6), (16, 24))},
            "cache_root": str(cache_root), "cache_root_exists": cache_root.exists(),
            "libri90_meta": (TMP / "wave9_wavefront" / "meta_libri90.json").exists(),
            "long27_meta": (TMP / "wave9_wavefront" / "meta_long27.json").exists(),
            "long47_meta": (TMP / "wave11_collapse" / "meta_long47.json").exists(),
            "raw_mel_cache_dir": str(WAVE15), "out_json": args.out_json, "ckpt_dir": args.ckpt_dir,
        }
        print(json.dumps(payload, indent=1, default=mtkv._json_default))
        return 0

    try:
        datasets, work = _load_work(args)
    except Exception as exc:  # noqa: BLE001
        message = f"dataset error: {exc}"
        print(f"[exp2e] {message}", file=sys.stderr)
        _write_json(Path(args.out_json), _error_result(args, specs, message))
        return 1

    print(f"[exp2e] clips={len(work)} arms={len(specs)} rows={len(work) * len(specs)} datasets={datasets}", flush=True)
    if args.dry_run:
        for ds, item in work:
            raw = np.asarray(item["raw_mel"])
            print(f"  {ds:8s} {item['key']} raw_mel={raw.shape} dur_s={item.get('dur_s')} "
                  f"arms={','.join(s.name for s in specs)}", flush=True)
        return 0

    runtime = {"threads": int(args.threads), "cpu": mtkv._cpu_name(), "ort_version": None, "cold_start_s": None}
    lock_wait_s = 0.0
    done = {}
    ckpt = None
    h14_kills = []
    try:
        signature = _signature(args, specs, datasets, work)
        ckpt = ArmCheckpoint(Path(args.ckpt_dir), signature)
        done = ckpt.load_rows()
        expected_ids = {row_id(ds, str(it["key"]), s.name) for ds, it in work for s in specs}
        done = {k: v for k, v in done.items() if k in expected_ids}
        args._resumed_rows = len(done)
        args._run_rows = 0
        if done:
            print(f"[exp2e] resume: {len(done)}/{len(expected_ids)} rows complete", flush=True)

        pending_by_q = {q: [(s, ds, it) for s in specs if s.core_q == q for ds, it in work
                            if row_id(ds, str(it["key"]), s.name) not in done]
                        for q in sorted({s.core_q for s in specs})}
        if any(pending_by_q.values()):
            with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                lock_wait_s = lock.wait_s
                build0 = time.perf_counter()
                runtime["ort_version"] = mtkv._ort_version()
                tdt_decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
                wn = e1a.get_whisper_normalizer()
                for q, pending in pending_by_q.items():
                    if not pending:
                        continue
                    q0 = time.perf_counter()
                    enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
                    session = se.build_encoder_session(
                        enc_path, lookahead_q=int(q), threads=int(args.threads),
                        cache_dir=Path(args.cache_dir) / f"q{q}", verbose=True, check=True,
                        graph_opts=tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",))
                    print(f"[exp2e] Q={q} graph ready in {time.perf_counter() - q0:.1f}s; "
                          f"pending rows={len(pending)}", flush=True)
                    q_specs = [s for s in specs if s.core_q == q]
                    for spec in q_specs:
                        runner = None
                        if spec.kind == "mtkv":
                            enc = mtkv.MTKVEncoder(
                                session, core_q=16, lookahead=24, left_cache=128, cache_window=128,
                                mask_mode="chunk_full", hide_lookahead_keys=False,
                                use_iobinding=True, conv_halo="none")
                            runner = mtkv.MTKVEngine(enc, tdt_decoder, q_tick=4, q_commit=16, a_commit=24,
                                                     a_min=6, preview_mode="auto", keep_commit_frames=True,
                                                     horizons=(6,))
                        else:
                            runner = se.StatefulParakeetEncoder(
                                session, core_q=spec.core_q, lookahead=spec.lookahead,
                                left_cache=128, cache_window=128, mask_mode="chunk_full",
                                hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
                        for ds, item in work:
                            rid = row_id(ds, str(item["key"]), spec.name)
                            if rid in done:
                                continue
                            raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
                            key = str(item["key"])
                            ref = str(item.get("ref") or "")
                            dur_s = float(item.get("dur_s") or raw.shape[1] / 100.0)
                            if spec.kind == "mtkv":
                                row = run_mtkv(runner, tdt_decoder, raw, spec, key=key, ref=ref,
                                               dur_s=dur_s, wn=wn)
                            else:
                                row = run_direct(runner, tdt_decoder, raw, spec, key=key, ref=ref,
                                                 dur_s=dur_s, wn=wn)
                            row.update({"row_id": rid, "dataset": ds, "set": item.get("set"),
                                        "idx": item.get("idx"), "group": item.get("group")})
                            ckpt.append(row)
                            done[rid] = row
                            args._run_rows += 1
                            print(f"[exp2e] {args._run_rows + args._resumed_rows}/{len(expected_ids)} "
                                  f"{ds}:{key}:{spec.name} WER={row['wer']['wer']} "
                                  f"collapsed={row['collapsed']} tok={len(row['committed_ids'])} "
                                  f"chunks={len(row['chunks'])}", flush=True)
                            if spec.kind == "h14" and key in H14_KILL_KEYS and row["collapsed"]:
                                event = {"dataset": ds, "key": key, "arm": spec.name,
                                         "reasons": row["collapse_reasons"]}
                                h14_kills.append(event)
                                raise H14Kill(row)
                        del runner
                        gc.collect()
                    del session
                    gc.collect()
                runtime["cold_start_s"] = round(time.perf_counter() - build0, 3)
                del tdt_decoder
                gc.collect()
    except H14Kill as exc:
        message = str(exc)
        print(f"[exp2e] {message}", file=sys.stderr)
        result = aggregate_rows(done.values(), args, specs, runtime, lock_wait_s=lock_wait_s,
                                error=message, h14_kill_events=h14_kills)
        _write_json(Path(args.out_json), result)
        return 2
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        result = aggregate_rows(done.values(), args, specs, runtime, lock_wait_s=lock_wait_s, error=message,
                                h14_kill_events=h14_kills)
        _write_json(Path(args.out_json), result)
        print(f"[exp2e] wrote failure JSON {args.out_json}", flush=True)
        return 1

    result = aggregate_rows(done.values(), args, specs, runtime, lock_wait_s=lock_wait_s,
                            h14_kill_events=h14_kills)
    _write_json(Path(args.out_json), result)
    print(f"[exp2e] wrote {args.out_json} rows={len(done)} verdict={result['gate_verdict']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
