#!/usr/bin/env python3
"""Prototype live microphone server for the stateful streaming Parakeet encoder.

Self-contained localhost server (stdlib HTTP + SSE; no edits to ``web_ui/``):

    browser mic --(AudioWorklet / ScriptProcessor, int16 PCM POSTs)-->
    /api/audio --> per-session worker thread --> StatefulParakeetSession
    (incremental 128-mel, causal Welford normalization by default, fixed
    state-cached U24 encoder: Q=16 core, A=24 attention lookahead, L=128 left
    window, W=128 bounded KV cache; incremental greedy TDT) -->
    commit events (SSE) --> live committed text in the page.

The patched encoder (~650 MB, built in memory) + TDT sessions are created once
at startup; a browser "session" is one utterance (start = reset, stop = flush
tail and print final text).  One active utterance at a time; the page, worker
and queues are cleaned up on stop / idle timeout / disconnect.

Run:
    python experiments/stateful_live_server.py [--port 8765] [--threads 2]
Open http://127.0.0.1:8765/ in Chrome/Edge, click "Start microphone".

Notes:
* The live server runs only the fixed, validated committed **U24** config
  (L=128, W=128; see ``docs/STATEFUL_FIX_REPORT.md``).  The legacy U16 preset
  (A=16) is experimental/unreliable (collapses on long clips) and is rejected by
  ``/api/start`` (as are unknown provisional configs).
* Display-only provisional stream (``docs/PROVISIONAL_DISPLAY_REPORT.md``):
  ``/api/start`` accepts ``provisional`` (default ``true``) and
  ``provisional_config`` (``"M8"`` default, ``"U8"`` opt-in, ``"Off"`` ->
  disabled; non-causal ``normalizer="utterance"`` auto-disables it with
  ``reason="non_causal_normalizer"``).  The page selector sends
  ``provisional_config="M8"|"U8"|"Off"``.  The worker runs ONE
  ``StatefulParakeetSession`` (single shared ORT encoder session built with the
  mask-capable ``linpos_cache+linpos_pt+dw_exact+pre_nomask`` graph, since M8
  hides lookahead keys and cannot use the ``nomask`` graph).  Per 100 ms quantum,
  committed chunks are emitted first as unchanged ``commit`` events, then dim
  updates as ``provisional_update`` events (delta tokens with
  ``frame >= committed_after``, ready-to-render dim ``text``, ``lag_s``/
  ``intrinsic_lag_s``); provisional chunks sharing the same Q=16 frame grid as
  committed chunks.  Provisional tokens never commit, never touch committed
  text/detector/fallback; a provisional detector alert emits one degraded update
  clearing dim and stops provisional compute; ``finish()`` never flushes the
  provisional stream and no ``provisional_update`` is emitted after
  ``final``/``final_replace``/``done``.
* Derived structural view (``frost/view/structure.py`` /
  ``docs/STRUCTURAL_LAYOUT_REPORT.md``): committed events carry optional
  ``structured`` (``blocks``, ``tail_raw``, ``version``, ``finalized``) and
  ``structured_markdown`` fields; ``final`` / ``final_replace`` add
  ``structured`` (+ ``markdown``), ``structured_markdown`` and
  ``exports {txt, md, srt, vtt}``; ``provisional_stats`` summarizes the
  display stream.  All existing event fields are unchanged.
* Rare long-clip blank-run collapses are detected online with the Z1 tail-cancelled rule (alert at the
  first speech-active zero-token chunk after >= 3 tokens; confirmed by any later speech-active chunk,
  cancelled at finish as a normal blank tail), then the finish trailing-rate belt
  (``docs/STATEFUL_HARDEN_REPORT.md``, ``docs/WAVE9_NOVEL_REPORT.md``).  Commit events carry
  per-chunk ``n_tokens`` / ``zero_token`` / ``raw_mel_max`` / ``speech_active``
  / ``tokens_cumulative`` (plus ``collapse_alert`` on the firing step, which is the provisional Z1 alert);
  when a cancelled alert reaches finish the worker emits ``{"type": "collapse_cancel", "alert": ...}``.
  When an alert is confirmed, the worker runs the whole-file single-shot fallback once in
  ``finish()`` and emits a single ``final_replace`` event ``{utterance_id, text, text_source:
  "fallback_whole", replaced_commits, provisional_text, stream_text, alert, fallback_elapsed_s,
  stats}`` instead of ``final``; the page replaces the utterance bubble/text rather than appending.
* Final pass toggle (wave-10, page selector Off / Auto default / Always): ``/api/start`` accepts
  ``final_pass`` in ``{"off","auto","always"}`` (default ``"auto"``).  Off = no extra refinement
  (collapse fallback still active); Auto = whole-file single-shot refinement at finish when
  collapse-flagged OR utterance duration >= 6.0 s; Always = refine every utterance.  Collapse fallback
  takes precedence and is never refined twice.  For a non-collapse final pass the worker first emits
  the streaming ``final`` (immediate UX; ``final_pass.pending=true``), then ``{"type": "refining", ...}``,
  runs the refinement in the same worker (SSE stays open; ~0.06-0.10 RTF at stop, ~0.9 s for 12 s audio),
  then emits ``final_replace`` (``text_source="final_pass_whole"``, ``stream_text``/``stream_raw`` old
  streaming text, ``replaced=True``, rebuilt ``structured`` + ``exports``, ``final_pass`` info) when the
  refined text differs, or ``final_confirm`` (same text, provenance updated) when identical.  Both mic and
  file playback use this same async flow.  ``final``/``final_replace``/``final_confirm`` carry
  ``structured`` (+ ``markdown``), ``structured_markdown``, ``exports {txt, md, srt, vtt}`` and
  ``stats.final_pass``.  Program startup sets Windows HIGH_PRIORITY_CLASS via ctypes (``python
  experiments/stateful_live_server.py``; ``--no-high-priority`` to skip); threads=2 is kept.
* The page reuses the shipped read-only ``web_ui/frost-capture.worklet.js``
  capture processor (falls back to ScriptProcessor if AudioWorklet fails) and
  resamples non-16 kHz contexts server-side (scipy polyphase / linear fallback).
* ``normalizer: "utterance"`` via the API is non-causal (buffers the utterance
  and commits everything at Stop) - kept only for parity experiments; live
  default is ``running`` (causal per-feature Welford).
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import queue
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream.audio_ingest import StreamingResampler16k, resample_offline_16k  # noqa: E402
from frost.stream.stateful_encoder import (  # noqa: E402
    DEFAULT_CONFIG, DEFAULT_PROVISIONAL_CONFIG, FINAL_PASS_AUTO_MIN_DUR_S, FINAL_PASS_MODES, PROVISIONAL_CONFIGS,
    SAMPLE_RATE, STREAM_CONFIGS, StatefulParakeetEncoder, StatefulParakeetSession, TDTDecoder,
    build_encoder_session, get_provisional_config, get_stream_config, normalize_final_pass, resolve_model_paths,
)
from frost.view.structure import (  # noqa: E402
    blocks_to_markdown, blocks_to_srt, blocks_to_txt, blocks_to_vtt,
)

WORKLET_PATH = ROOT / "web_ui" / "frost-capture.worklet.js"

# Live server builds ONE shared ORT encoder session with the mask-capable optimized graph
# ("linpos_cache" + "linpos_pt" + "dw_exact" + "pre_nomask", WITHOUT "nomask"): the default
# display-only provisional stream M8 hides lookahead keys from attention (non-trivial masks), and the
# nomask graph removes the mask nodes.  pre_nomask only removes /pre_encode/conv padding-mask Muls
# (length == audio width invariant) and is independent of the self-attention mask; linpos_pt only
# pre-transposes the cached linear_pos layout.  Both committed U24 and provisional M8/U8 run on this
# single session with bit-identical outputs to the nomask default graph.  conv_halo adds the scalar
# halo_scale input (0.0 for U24/none = exact zero pad) so wave-11 halo presets work on the same session.
DEFAULT_LIVE_GRAPH_OPTS = ("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask", "conv_halo")
PROVISIONAL_CHOICES = ("M8", "U8", "Off")   # page/API selector values (Off disables the dim stream)
DEFAULT_LIVE_FINAL_PASS = "auto"


def set_high_priority(enable: bool = True) -> dict:
    """Windows: set this process to HIGH_PRIORITY_CLASS (0x80) via ctypes; no-op elsewhere.

    Wave-9 engine measurement: 1.15-1.18x faster busy-window chunk times (process-wide, zero risk).
    Returns an info dict {supported, set, previous, current, error}; never raises.
    """
    info = {"supported": False, "requested": bool(enable), "set": False, "previous": None, "current": None,
            "error": None}
    if os.name != "nt":
        info["error"] = "not windows (no-op)"
        return info
    info["supported"] = True
    if not enable:
        info["error"] = "disabled"
        return info
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
        k32.GetPriorityClass.restype = ctypes.c_uint32
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        prev = int(k32.GetPriorityClass(handle))
        HIGH_PRIORITY_CLASS = 0x00000080
        ok = int(k32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS))
        info["previous"] = prev
        info["current"] = int(k32.GetPriorityClass(handle))
        info["set"] = bool(ok) and info["current"] == HIGH_PRIORITY_CLASS
        if not ok:
            info["error"] = f"SetPriorityClass failed (winerr={ctypes.GetLastError()})"
    except Exception as e:  # noqa: BLE001 - priority is best effort only
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def resolve_start_request(req: dict):
    """Validate a ``/api/start`` JSON body (pure function; unit-testable without models).

    Returns ``(error_message_or_None, resolved_dict)``.  Committed ``config``
    validation is unchanged (only the fixed default ``U24``; legacy U16 and any
    experimental config are rejected).  Optional fields:
      * ``provisional`` (bool, default ``True``): enable the display-only dim tail;
      * ``provisional_config`` ("M8" default, "U8", or "Off" -> disables the dim tail; unknown -> error);
      * ``final_pass`` ("off" | "auto" | "always", default "auto"): whole-file refinement at finish.
        Auto refines when collapse-flagged OR audio duration >= 6.0 s; Always refines every utterance;
        Off = no extra refinement (collapse fallback safety stays active).
    A non-causal normalizer (``"utterance"``) auto-disables provisional with
    ``reason="non_causal_normalizer"``.
    """
    config = req.get("config", DEFAULT_CONFIG)
    normalizer = req.get("normalizer", "running")
    if not isinstance(config, str) or config.upper() not in STREAM_CONFIGS:
        return (f"bad config {config!r}; the live server runs the fixed default "
                f"{DEFAULT_CONFIG!r} (legacy U16 is experimental/unreliable)"), None
    cfg = get_stream_config(config)
    if cfg.experimental:
        return (f"config {cfg.name} is experimental/unreliable ({cfg.notes}); "
                f"the live server only runs the fixed default {DEFAULT_CONFIG}"), None
    if cfg.name != DEFAULT_CONFIG:
        return (f"config {cfg.name} is not the live default ({DEFAULT_CONFIG}); "
                f"the live server only runs the fixed default {DEFAULT_CONFIG}"), None
    if normalizer not in ("running", "utterance"):
        return f"bad normalizer {normalizer!r}", None
    prov_req = req.get("provisional", True)
    if not isinstance(prov_req, bool):
        return f"bad provisional {prov_req!r}; expected boolean", None
    prov_cfg_raw = req.get("provisional_config", DEFAULT_PROVISIONAL_CONFIG)
    if not isinstance(prov_cfg_raw, str) or prov_cfg_raw.strip().upper() not in {c.upper() for c in PROVISIONAL_CHOICES}:
        return (f"bad provisional_config {prov_cfg_raw!r}; choose from {list(PROVISIONAL_CHOICES)}"), None
    pv_key = prov_cfg_raw.strip().upper()
    if pv_key == "OFF":
        prov_name = "Off"
        prov_req_eff = False
    else:
        prov_name = get_provisional_config(prov_cfg_raw).name
        prov_req_eff = bool(prov_req)
    enabled = bool(prov_req_eff and normalizer == "running")
    if enabled:
        reason = None
    elif not prov_req_eff:
        reason = "disabled"
    else:
        reason = "non_causal_normalizer"
    provisional = {
        "requested": bool(prov_req_eff), "enabled": enabled, "config": prov_name,
        "active": enabled, "reason": reason,
    }
    fp_raw = req.get("final_pass", DEFAULT_LIVE_FINAL_PASS)
    if not isinstance(fp_raw, str) or fp_raw.strip().lower() not in FINAL_PASS_MODES:
        return f"bad final_pass {fp_raw!r}; choose from {list(FINAL_PASS_MODES)}", None
    final_pass = normalize_final_pass(fp_raw)
    return None, {"cfg": cfg, "normalizer": normalizer, "provisional": provisional, "final_pass": final_pass}


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Band-limited offline resample to 16 kHz (fails loudly if no backend exists)."""
    return resample_offline_16k(x, int(sr), target_sr=SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Live utterance session: queues + single inference worker thread
# ---------------------------------------------------------------------------
ENGINE: dict = {}
ACTIVE: dict = {"sess": None}
ACTIVE_LOCK = threading.Lock()
IDLE_TTL_S = 60.0


def _get_active():
    with ACTIVE_LOCK:
        return ACTIVE["sess"]


def _drop_active(sid: str) -> None:
    with ACTIVE_LOCK:
        s = ACTIVE["sess"]
        if s is not None and s.sid == sid:
            ACTIVE["sess"] = None


class _Event:
    """Sentinel-free event queue: list + condition (SSE reader waits for new items)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: list[dict] = []
        self._closed = False

    def put(self, ev: dict) -> None:
        with self._cond:
            self._items.append(ev)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def get(self, timeout: float):
        with self._cond:
            if not self._items and not self._closed:
                self._cond.wait(timeout)
            if self._items:
                return self._items.pop(0), False
            return None, self._closed


class LiveSession:
    """One utterance: audio POST queue -> worker thread -> event stream."""

    def __init__(self, sid: str, cfg, normalizer: str, provisional_info: dict | None = None,
                 final_pass: str = DEFAULT_LIVE_FINAL_PASS):
        self.sid = sid
        self.cfg = cfg
        self.normalizer = normalizer
        if provisional_info is None:
            enabled = (normalizer == "running")
            provisional_info = {"requested": enabled, "enabled": enabled, "config": DEFAULT_PROVISIONAL_CONFIG,
                                "active": enabled, "reason": None if enabled else "non_causal_normalizer"}
        self.provisional_info = dict(provisional_info)
        self.provisional_enabled = bool(self.provisional_info.get("enabled", False))
        self.provisional_config = self.provisional_info.get("config", DEFAULT_PROVISIONAL_CONFIG)
        self.final_pass = normalize_final_pass(final_pass)
        self.audio_q: "queue.Queue" = queue.Queue()
        self.events = _Event()
        self.stop_lock = threading.Lock()
        self.stop_sent = False
        self.stopping = False
        self.created = time.monotonic()
        self.last_activity = self.created
        self.thread = threading.Thread(target=self._worker, name=f"stateful-live-{sid}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    # -- called from HTTP handler threads --
    def push_audio(self, pcm: bytes, sr: int) -> bool:
        with self.stop_lock:
            if self.stop_sent:
                return False
            self.last_activity = time.monotonic()
            self.audio_q.put((pcm, sr))
            return True

    def request_stop(self) -> None:
        with self.stop_lock:
            self.last_activity = time.monotonic()
            if self.stop_sent:
                return
            self.stop_sent = True
            self.stopping = True
            self.audio_q.put(None)

    # -- worker thread (owns all engine state for this utterance) --
    def _worker(self) -> None:
        chunks: list = []
        t_wall0 = time.monotonic()
        # provisional display state (server-side mirror of the dim tail; UI also reconciles by frames)
        self._dim_tokens: list[dict] = []
        self._committed_after = 0
        self._prov_updates = 0
        self._prov_degraded = 0
        self._prov_displayed_tokens = 0
        self._prov_zero_chunks = 0
        self._prov_suppressed = False
        self._prov_first_update_wall = None
        self._prov_first_text_wall = None
        self._first_commit_text_wall = None
        self._boundary_ms: list[float] = []
        try:
            cfg = self.cfg
            encoder = StatefulParakeetEncoder(
                ENGINE["enc_sess"], core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
                cache_window=cfg.cache_window, mask_mode=cfg.mask_mode,
                hide_lookahead_keys=cfg.hide_lookahead_keys, conv_halo=cfg.conv_halo)
            sess = StatefulParakeetSession(
                encoder, ENGINE["tdt"], normalizer=self.normalizer,
                provisional_enabled=self.provisional_enabled,
                provisional_config=(self.provisional_config if self.provisional_enabled else None),
                structure_enabled=True, final_pass=self.final_pass,
                # wave-14 in-stream rewind retracts/replays earlier committed tokens; the live page's
                # append-only commit rendering does not reconcile that yet, so keep fallback-based
                # live behavior here (CLI/benchmarks use the rescue='auto' default).
                rescue="off")
            self.events.put({"type": "started", "sid": self.sid, "config": cfg.name,
                             "normalizer": self.normalizer, "provisional": dict(self.provisional_info),
                             "final_pass": self.final_pass,
                             "conv_halo": encoder.conv_halo,
                             "graph_opts": list(encoder.graph_opts),
                             "iobinding": encoder.iobinding_stats})
            resampler: StreamingResampler16k | None = None
            while True:
                item = self.audio_q.get()
                if item is None:
                    break
                pcm, sr = item
                if len(pcm) % 2:
                    pcm = pcm[:-1]
                if not pcm:
                    continue
                x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                sr_int = int(sr)
                if sr_int != SAMPLE_RATE:
                    if resampler is None or resampler.sr_in != sr_int:
                        if resampler is not None:
                            tail_r = resampler.flush()
                            if len(tail_r):
                                for a in range(0, len(tail_r), 1600):
                                    res = sess.feed_audio(tail_r[a:a + 1600], SAMPLE_RATE)
                                    self._emit_chunks(res.chunks, res.audio_s, chunks, t_wall0,
                                                      step_alert=res.collapse_alert, sess=sess)
                        resampler = StreamingResampler16k(sr_int, target_sr=SAMPLE_RATE)
                    x = resampler.process(x)
                # feed in 100 ms quanta so chunks fire close to their audio-clock boundary
                for a in range(0, len(x), 1600):
                    tb = time.monotonic()
                    res = sess.feed_audio(x[a:a + 1600], SAMPLE_RATE)
                    dt_ms = (time.monotonic() - tb) * 1000.0
                    if res.chunks or res.provisional_chunks:
                        self._boundary_ms.append(dt_ms)
                    # 1) committed chunks first — exact existing _emit_chunks/commit events (+ structured fields)
                    self._emit_chunks(res.chunks, res.audio_s, chunks, t_wall0, step_alert=res.collapse_alert,
                                      sess=sess)
                    for ch in res.chunks:
                        self._committed_after = max(self._committed_after, int(ch.emitted_after))
                        if ch.tokens and self._first_commit_text_wall is None:
                            self._first_commit_text_wall = round(time.monotonic() - t_wall0, 3)
                    if self._dim_tokens and res.chunks:
                        self._dim_tokens = [t for t in self._dim_tokens if t.frame >= self._committed_after]
                    # 2) provisional updates from the same feed step (after commits, never before)
                    if self.provisional_enabled and not self._prov_suppressed:
                        if res.collapse_alert is not None and res.chunks:
                            # committed online collapse: whole-file final_replace is guaranteed at stop;
                            # clear dim immediately and stop provisional display updates for this utterance.
                            self._dim_tokens = []
                            self._prov_suppressed = True
                            alert_chunk = next((c for c in res.chunks
                                                if c.chunk == int(res.collapse_alert.get("chunk", -1))), res.chunks[-1])
                            self._emit_committed_collapse_degraded(alert_chunk, res, sess, t_wall0, res.audio_s)
                        elif res.provisional_chunks:
                            self._emit_provisional_step(res, sess, t_wall0, res.audio_s)
            if resampler is not None:
                tail_r = resampler.flush()
                for a in range(0, len(tail_r), 1600):
                    res = sess.feed_audio(tail_r[a:a + 1600], SAMPLE_RATE)
                    self._emit_chunks(res.chunks, res.audio_s, chunks, t_wall0,
                                      step_alert=res.collapse_alert, sess=sess)
                    for ch in res.chunks:
                        self._committed_after = max(self._committed_after, int(ch.emitted_after))
            fin = sess.finish(defer_refinement=True)
            # tail commits (committed tail chunks; provisional finish is never run by the session)
            self._emit_chunks(fin.chunks, fin.audio_s, chunks, t_wall0, sess=sess)
            for ch in fin.chunks:
                self._committed_after = max(self._committed_after, int(ch.emitted_after))
            if self._dim_tokens and fin.chunks:
                self._dim_tokens = [t for t in self._dim_tokens if t.frame >= self._committed_after]
            dim_left_at_final = len(self._dim_tokens)
            self._dim_tokens = []
            audio_s = float(sess.audio_s)
            provisional_stats = self._provisional_stats(sess, dim_left_at_final, audio_s)
            if fin.collapse_cancelled:
                # Z1 tail-cancel: a provisional collapse alert fired online, but no later speech-active chunk
                # followed -> normal blank tail, no fallback.  Tell the page so it can drop the alert note.
                self.events.put({"type": "collapse_cancel", "utterance_id": self.sid,
                                 "alert": fin.collapse_cancelled_alert, "reason": "tail_cancelled",
                                 "text_source": "streaming", "audio_s": round(audio_s, 3),
                                 "wall_s": round(time.monotonic() - t_wall0, 3)})
                print(f"[live] collapse_cancel sid={self.sid} (provisional alert cancelled at finish: normal blank tail)",
                      flush=True)

            def build_stats():
                enc_s = float(sum(c.enc_s for c in chunks))
                dec_s = float(sum(c.dec_s for c in chunks))
                ms = [((c.enc_s + c.dec_s) * 1000.0) for c in chunks]
                return {
                    "config": cfg.name, "left_cache": encoder.left_cache, "cache_window": encoder.cache_window,
                    "normalizer": self.normalizer, "chunks": len(chunks),
                    "chunk_n_tokens": [len(c.tokens) for c in chunks],
                    "frames": int(sess.encoder.cache_len), "mel_frames": int(sess.encoder.n_mel),
                    "kv_past_end": int(sess.encoder.past_len), "kv_t_total_max": int(max((c.T_total for c in chunks), default=0)),
                    "n_tokens": len(sess.tokens), "n_joins": int(sess.tdt.joins),
                    "audio_s": round(audio_s, 3),
                    "wall_s": round(time.monotonic() - t_wall0, 3),
                    "enc_s": round(enc_s, 3), "dec_s": round(dec_s, 3),
                    "enc_rtf": round(enc_s / audio_s, 3) if audio_s > 0 else None,
                    "e2e_rtf": round((enc_s + dec_s) / audio_s, 3) if audio_s > 0 else None,
                    "chunk_ms_mean": round(float(np.mean(ms)), 1) if ms else 0.0,
                    "chunk_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else 0.0,
                    "collapse_flagged": bool(sess.collapse_flagged), "collapse_alert": sess.collapse_alert,
                    "collapse_confirmed": bool(sess.collapse_confirmed),
                    "collapse_cancelled": bool(fin.collapse_cancelled),
                    "text_source": sess.text_source, "replaced_provisional": bool(sess.replaced_provisional),
                    "fallback_elapsed_s": (round(sess.fallback_elapsed_s, 3) if sess.fallback_elapsed_s is not None else None),
                    "fallback_stats": sess.fallback_stats,
                    "final_pass": sess.final_pass_stats,
                    "iobinding": encoder.iobinding_stats,
                }

            def final_event(ev_type, **kw):
                structured, exports = self._structured_payload(sess._structure_snapshot())
                ev = {"type": ev_type, **kw, "stats": build_stats(),
                      "structured": structured, "structured_markdown": structured.get("markdown", ""),
                      "exports": exports}
                if provisional_stats is not None:
                    ev["provisional_stats"] = provisional_stats
                return ev

            def token_payload():
                return [{"index": t.index, "frame": t.frame, "token": t.token, "piece": t.piece,
                         "t_s": round(t.t_s, 3), "lag_s": round(max(0.0, t.lag_s), 3),
                         "chunk": t.chunk, "chunk_audio_ready_s": round(t.chunk_audio_ready_s, 3)}
                        for t in sess.tokens]

            if sess.refinement_pending and sess.pending_refinement_reason == "collapse_fallback":
                # committed collapse: run the whole-file fallback once now and emit a single final_replace
                # (existing contract).  If final_pass is auto/always it is NOT refined a second time.
                sess.apply_pending_refinement()
                ev = final_event(
                    "final_replace", utterance_id=self.sid, text=sess.text, raw=sess.raw,
                    text_source="fallback_whole",
                    replaced_commits=len(chunks), replaced_tokens=len(sess.tokens),
                    provisional_text=sess.provisional_text, stream_text=sess.stream_text,
                    stream_raw=sess.stream_raw, alert=sess.collapse_alert,
                    fallback_elapsed_s=round(sess.fallback_elapsed_s, 3),
                    final_pass=sess.final_pass_stats,
                    replaced=True, changed=True)
                print(f"[live] final_replace sid={self.sid} replaced_commits={len(chunks)} "
                      f"fallback_s={sess.fallback_elapsed_s:.2f}", flush=True)
                self.events.put(ev)
            elif sess.refinement_pending:
                # Final pass (non-collapse): emit the streaming `final` FIRST (immediate UX), then a
                # `refining` status event, run the whole-file single-shot refinement in this worker (SSE stays
                # open), then `final_replace` when the refined transcript differs or `final_confirm` if equal.
                # Applies to both mic and file playback (same async flow; ~0.06-0.10 RTF at stop).
                stream_text = sess.stream_text
                stream_raw = sess.stream_raw
                ev = final_event(
                    "final", text=sess.text, raw=sess.raw, tokens=token_payload(),
                    text_source="streaming", stream_text=stream_text, stream_raw=stream_raw,
                    final_pass=sess.final_pass_stats)
                self.events.put(ev)
                reason = sess.pending_refinement_reason
                self.events.put({"type": "refining", "utterance_id": self.sid, "mode": sess.final_pass,
                                 "reason": reason, "text_source": "final_pass_whole",
                                 "audio_s": round(audio_s, 3), "wall_s": round(time.monotonic() - t_wall0, 3),
                                 "stream_text": stream_text})
                t_ref = time.monotonic()
                sess.apply_pending_refinement()
                changed = bool(sess.raw != stream_raw or sess.text != stream_text)
                common = dict(utterance_id=self.sid, text=sess.text, raw=sess.raw,
                              text_source=sess.text_source, stream_text=stream_text, stream_raw=stream_raw,
                              replaced_commits=len(chunks), replaced_tokens=len(sess.tokens),
                              final_pass=sess.final_pass_stats, fallback_elapsed_s=round(sess.fallback_elapsed_s, 3),
                              refine_wall_s=round(time.monotonic() - t_ref, 3))
                if changed:
                    ev = final_event("final_replace", replaced=True, changed=True, **common)
                    print(f"[live] final_replace sid={self.sid} text_source=final_pass_whole "
                          f"replaced_commits={len(chunks)} refine_s={sess.fallback_elapsed_s:.2f}", flush=True)
                else:
                    ev = final_event("final_confirm", replaced=False, changed=False, **common)
                    print(f"[live] final_confirm sid={self.sid} text_source=final_pass_whole "
                          f"(refined text identical) refine_s={sess.fallback_elapsed_s:.2f}", flush=True)
                self.events.put(ev)
            else:
                ev = final_event(
                    "final", text=sess.text, raw=sess.raw, tokens=token_payload(),
                    text_source=sess.text_source, stream_text=sess.stream_text, stream_raw=sess.stream_raw,
                    final_pass=sess.final_pass_stats)
                self.events.put(ev)
        except Exception as e:  # noqa: BLE001 - surface failure to the page
            traceback.print_exc()
            self.events.put({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            _drop_active(self.sid)
            self.events.put({"type": "done"})
            self.events.close()

    # -- event helpers -------------------------------------------------------
    @staticmethod
    def _structured_payload(snap) -> tuple[dict, dict]:
        """Build the final ``structured`` and ``exports`` payloads from a structure snapshot."""
        if snap is None:
            return {"blocks": [], "markdown": "", "tail_raw": "", "version": 0, "finalized": True}, \
                   {"txt": "", "md": "", "srt": "", "vtt": ""}
        blocks = snap["blocks"]
        md = snap.get("markdown")
        if md is None:
            md = blocks_to_markdown(blocks)
        structured = {"blocks": blocks, "markdown": md, "tail_raw": snap.get("tail_raw", ""),
                      "version": int(snap.get("version", 0)), "finalized": bool(snap.get("finalized", False))}
        exports = {"txt": blocks_to_txt(blocks), "md": md, "srt": blocks_to_srt(blocks),
                   "vtt": blocks_to_vtt(blocks)}
        return structured, exports

    def _emit_chunks(self, step_chunks, audio_s: float, chunks: list, t_wall0: float,
                     step_alert: dict | None = None, sess=None) -> None:
        for ch in step_chunks:
            chunks.append(ch)
            now_wall = time.monotonic() - t_wall0
            ev = {
                "type": "commit", "chunk": ch.chunk, "core": ch.core, "T_new": ch.T_new,
                "emitted_before": ch.emitted_before, "emitted_after": ch.emitted_after,
                "kv_past_before": ch.cache_len_before, "kv_past_after": ch.cache_len_after,
                "core_start_s": round(ch.core_start_s, 3), "core_end_s": round(ch.core_end_s, 3),
                "audio_ready_s": round(ch.audio_ready_s, 3), "audio_s": round(float(audio_s), 3),
                "wall_s": round(now_wall, 3),
                "enc_ms": round(ch.enc_s * 1000.0, 1), "dec_ms": round(ch.dec_s * 1000.0, 1),
                "n_tokens": len(ch.tokens), "tokens_cumulative": ch.tokens_cumulative,
                "zero_token": len(ch.tokens) == 0,
                "raw_mel_max": (round(ch.raw_mel_max, 3) if ch.raw_mel_max is not None else None),
                "speech_active": bool(ch.speech_active), "joiner": ch.joiner,
                "tokens": [{"piece": t.piece, "frame": t.frame, "t_s": round(t.t_s, 3),
                            "lag_s": round(max(0.0, t.lag_s), 3)} for t in ch.tokens],
            }
            if step_alert is not None:
                ev["collapse_alert"] = step_alert
            snap = sess._structure_snapshot() if sess is not None else None
            if snap is not None:
                ev["structured"] = {"blocks": snap["blocks"], "tail_raw": snap["tail_raw"],
                                    "version": int(snap["version"]), "finalized": bool(snap["finalized"])}
                ev["structured_markdown"] = snap["markdown"]
            self.events.put(ev)

    def _dim_text(self) -> str:
        return "".join(t.piece for t in self._dim_tokens).replace("\u2581", " ").strip()

    def _emit_provisional_step(self, res, sess, t_wall0: float, audio_s: float) -> None:
        pcs = res.provisional_chunks
        alert = res.provisional_alert
        for idx, ch in enumerate(pcs):
            is_alert = alert is not None and (ch.chunk == int(alert.get("chunk", -1)) or idx == len(pcs) - 1)
            if is_alert:
                self._dim_tokens = []
                self._emit_provisional_update(ch, sess, t_wall0, audio_s, new_tokens=[], degraded=True,
                                              alert=alert, override_text="")
                break
            new = [t for t in ch.tokens if int(t.frame) >= self._committed_after]
            self._dim_tokens.extend(new)
            self._emit_provisional_update(ch, sess, t_wall0, audio_s, new_tokens=new, degraded=False, alert=None)

    def _emit_provisional_update(self, ch, sess, t_wall0: float, audio_s: float, *, new_tokens: list,
                                 degraded: bool, alert, override_text: str | None = None) -> None:
        now_wall = time.monotonic() - t_wall0
        self._prov_updates += 1
        if self._prov_first_update_wall is None:
            self._prov_first_update_wall = round(now_wall, 3)
        tok_objs = [{"index": int(t.index), "frame": int(t.frame), "piece": str(t.piece),
                     "t_s": round(float(t.t_s), 3), "lag_s": round(max(0.0, float(t.lag_s)), 3),
                     "chunk": int(t.chunk)} for t in new_tokens]
        zero_token = bool(degraded or len(ch.tokens) == 0)
        if degraded:
            self._prov_degraded += 1
            delta_text, full_text = "", (override_text or "")
        else:
            delta_text = "".join(t["piece"] for t in tok_objs).replace("\u2581", " ").strip()
            full_text = self._dim_text()
            self._prov_displayed_tokens += len(tok_objs)
            if tok_objs and self._prov_first_text_wall is None:
                self._prov_first_text_wall = round(now_wall, 3)
        if zero_token:
            self._prov_zero_chunks += 1
        pcfg = sess.provisional_config.name if sess.provisional_config is not None else self.provisional_config
        ev = {
            "type": "provisional_update", "utterance_id": self.sid, "provisional_config": pcfg,
            "chunk": int(ch.chunk), "frames": [int(ch.emitted_before), int(ch.emitted_after)],
            "core": int(ch.core), "T_new": int(ch.T_new),
            "committed_after_frames": int(self._committed_after),
            "tokens": tok_objs, "n_tokens": len(tok_objs),
            "zero_token": zero_token, "delta_text": delta_text, "text": full_text,
            "degraded": bool(degraded), "alert": (dict(alert) if alert is not None else None),
            "audio_ready_s": round(float(ch.audio_ready_s), 3), "audio_s": round(float(audio_s), 3),
            "wall_s": round(now_wall, 3),
            "enc_ms": round(float(ch.enc_s) * 1000.0, 1), "dec_ms": round(float(ch.dec_s) * 1000.0, 1),
            "lag_s": round(max(0.0, now_wall - float(ch.emitted_after) * 0.08), 3),
            "intrinsic_lag_s": round(max(0.0, float(ch.audio_ready_s) - float(ch.emitted_after) * 0.08), 3),
            "speech_active": bool(ch.speech_active),
            "raw_mel_max": (round(ch.raw_mel_max, 3) if ch.raw_mel_max is not None else None),
            "tokens_cumulative": int(ch.tokens_cumulative),
        }
        self.events.put(ev)

    def _emit_committed_collapse_degraded(self, ch, res, sess, t_wall0: float, audio_s: float) -> None:
        """One degraded provisional_update clearing the dim tail when the COMMITTED detector alerts."""
        now_wall = time.monotonic() - t_wall0
        self._prov_updates += 1
        self._prov_degraded += 1
        self._prov_zero_chunks += 1
        if self._prov_first_update_wall is None:
            self._prov_first_update_wall = round(now_wall, 3)
        pcfg = sess.provisional_config.name if sess.provisional_config is not None else self.provisional_config
        alert = {"reason": "committed_collapse", "committed_alert": dict(res.collapse_alert)}
        ev = {
            "type": "provisional_update", "utterance_id": self.sid, "provisional_config": pcfg,
            "chunk": int(ch.chunk), "frames": [int(ch.emitted_before), int(ch.emitted_after)],
            "core": int(ch.core), "T_new": int(ch.T_new),
            "committed_after_frames": int(self._committed_after),
            "tokens": [], "n_tokens": 0, "zero_token": True, "delta_text": "", "text": "",
            "degraded": True, "alert": alert,
            "audio_ready_s": round(float(ch.audio_ready_s), 3), "audio_s": round(float(audio_s), 3),
            "wall_s": round(now_wall, 3), "enc_ms": 0.0, "dec_ms": 0.0,
            "lag_s": round(max(0.0, now_wall - float(ch.emitted_after) * 0.08), 3),
            "intrinsic_lag_s": round(max(0.0, float(ch.audio_ready_s) - float(ch.emitted_after) * 0.08), 3),
            "speech_active": bool(ch.speech_active),
            "raw_mel_max": (round(ch.raw_mel_max, 3) if ch.raw_mel_max is not None else None),
            "tokens_cumulative": int(ch.tokens_cumulative),
        }
        self.events.put(ev)

    def _provisional_stats(self, sess, dim_left_at_final: int, audio_s: float):
        if not self.provisional_enabled:
            return None
        sp = sess.provisional_stats or {}
        bm = self._boundary_ms
        bstats = None
        if bm:
            a = np.asarray(bm, dtype=np.float64)
            bstats = {"n": int(a.size), "mean": round(float(a.mean()), 1), "p50": round(float(np.median(a)), 1),
                      "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}
        return {
            "config": self.provisional_config,
            "enabled": True,
            "aborted": bool(sess.provisional_aborted), "abort_reason": sess.provisional_abort_reason,
            "flagged": bool(sess.provisional_collapse_flagged), "alert": sess.provisional_collapse_alert,
            "feed_chunks": int(sp.get("feed_chunks", 0)), "feed_tokens": int(sp.get("feed_tokens", 0)),
            "chunk_n_tokens": sp.get("chunk_n_tokens", []),
            "zero_token_chunks": int(sp.get("zero_token_chunks", 0)),
            "updates": int(self._prov_updates), "degraded_updates": int(self._prov_degraded),
            "displayed_tokens": int(self._prov_displayed_tokens),
            "dim_tokens_cleared_at_final": int(dim_left_at_final),
            "enc_s": sp.get("enc_s", 0.0), "dec_s": sp.get("dec_s", 0.0),
            "enc_rtf": sp.get("enc_rtf"),
            "chunk_ms_mean": sp.get("chunk_ms_mean", 0.0), "chunk_ms_p95": sp.get("chunk_ms_p95", 0.0),
            "first_update_wall_s": self._prov_first_update_wall,
            "first_text_wall_s": self._prov_first_text_wall,
            "first_commit_text_wall_s": self._first_commit_text_wall,
            "boundary_ms": bstats,
        }


def sweeper(stop_evt: threading.Event) -> None:
    """Finalize sessions whose browser vanished (no audio POSTs for IDLE_TTL_S)."""
    while not stop_evt.wait(2.0):
        try:
            sess = _get_active()
            if sess is not None and time.monotonic() - sess.last_activity > IDLE_TTL_S:
                print(f"[live] session {sess.sid} idle > {IDLE_TTL_S:.0f}s, finalizing", flush=True)
                sess.request_stop()
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def _shutdown_active(timeout: float = 20.0) -> None:
    sess = _get_active()
    if sess is None:
        return
    sess.request_stop()
    sess.thread.join(timeout=timeout)


atexit.register(_shutdown_active)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    page_html: bytes = b""
    worklet_js: bytes = b""

    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, *a):
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _host_ok(self) -> bool:
        h = (self.headers.get("Host") or "").strip().lower()
        if h.startswith("["):
            host = h[1:h.find("]")] if "]" in h else ""
        else:
            host = h.rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost", "::1")

    def do_GET(self):
        if not self._host_ok():
            self._json(403, {"error": "bad host"})
            return
        u = urlparse(self.path)
        if u.path == "/":
            body = self.page_html
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/frost-capture.worklet.js":
            body = self.worklet_js
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/events":
            sid = parse_qs(u.query).get("sid", [""])[0]
            sess = _get_active()
            if sess is None or sess.sid != sid:
                self._json(404, {"error": "no such active session"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    ev, closed = sess.events.get(timeout=15.0)
                    if ev is None:
                        if closed:
                            break
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if ev.get("type") == "done":
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        elif u.path == "/api/status":
            sid = parse_qs(u.query).get("sid", [""])[0]
            sess = _get_active()
            self._json(200, {"active": sess.sid if sess else None, "mine": bool(sess and sess.sid == sid)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok():
            self._json(403, {"error": "bad host"})
            return
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._json(400, {"error": "bad content-length"})
            return
        caps = {"/api/start": 4096, "/api/stop": 4096, "/api/audio": 1 << 20}
        if u.path not in caps:
            self._json(404, {"error": "not found"})
            return
        if length < 0 or length > caps[u.path]:
            self.close_connection = True
            self._json(413, {"error": "body too large"})
            return
        body = self.rfile.read(length) if length else b""
        if u.path == "/api/start":
            try:
                req = json.loads(body or b"{}")
            except Exception:  # noqa: BLE001
                self._json(400, {"error": "bad json"})
                return
            if not isinstance(req, dict):
                self._json(400, {"error": "json object required"})
                return
            err, resolved = resolve_start_request(req)
            if err is not None:
                self._json(400, {"error": err})
                return
            cfg = resolved["cfg"]
            normalizer = resolved["normalizer"]
            provisional_info = resolved["provisional"]
            final_pass = resolved["final_pass"]
            with ACTIVE_LOCK:
                if ACTIVE["sess"] is not None:
                    self._json(409, {"error": "a session is already active — stop it first"})
                    return
                sid = uuid.uuid4().hex[:12]
                sess = LiveSession(sid, cfg, normalizer, provisional_info=provisional_info, final_pass=final_pass)
                ACTIVE["sess"] = sess
            try:
                sess.start()
            except Exception as e:  # noqa: BLE001
                _drop_active(sid)
                self._json(500, {"error": f"worker start failed: {e}"})
                return
            print(f"[live] start sid={sid} config={cfg.name} normalizer={normalizer} "
                  f"provisional={provisional_info} final_pass={final_pass}", flush=True)
            self._json(200, {"sid": sid, "config": cfg.name, "normalizer": normalizer,
                             "provisional": provisional_info, "final_pass": final_pass})
        elif u.path == "/api/audio":
            sid = qs.get("sid", [""])[0]
            sess = _get_active()
            if sess is None or sess.sid != sid:
                self._json(404, {"error": "no such active session"})
                return
            try:
                sr = int(qs.get("sr", [str(SAMPLE_RATE)])[0])
            except ValueError:
                self._json(400, {"error": "bad sr"})
                return
            if not (4000 <= sr <= 192000):
                self._json(400, {"error": "sr out of range"})
                return
            if not sess.push_audio(body, sr):
                self._json(409, {"error": "session is stopping"})
                return
            self._json(200, {"queued": len(body) // 2})
        elif u.path == "/api/stop":
            sid = qs.get("sid", [""])[0]
            sess = _get_active()
            if sess is None or sess.sid != sid:
                self._json(404, {"error": "no such active session"})
                return
            sess.request_stop()
            print(f"[live] stop sid={sid}", flush=True)
            self._json(200, {"ok": True})


# ---------------------------------------------------------------------------
# Minimal page (embedded so the prototype is a single file)
# ---------------------------------------------------------------------------
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stateful Parakeet — live prototype</title>
<style>
  :root { color-scheme: dark; }
  body { background:#11161c; color:#e6edf3; font-family: ui-monospace, 'Cascadia Mono', Consolas, monospace; margin:0; padding:28px 36px; }
  h1 { font-size:24px; margin:0 0 4px; font-weight:650; letter-spacing:.2px; }
  h1 span { color:#6e7d8c; font-weight:400; }
  .sub { color:#8b9aa8; font-size:13px; margin-bottom:22px; }
  .row { display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
  select { background:#1b232d; color:#e6edf3; border:1px solid #34414e; border-radius:8px; padding:7px 10px; font:inherit; font-size:13px; }
  button { background:#2ea043; color:#0b140d; border:0; border-radius:999px; padding:9px 20px; font:inherit; font-weight:700; cursor:pointer; }
  button.stop { background:#e6edf3; color:#11161c; }
  button:disabled { opacity:.45; cursor:default; }
  button.ghost { background:#1b232d; color:#c9d5e1; border:1px solid #34414e; font-weight:600; padding:6px 12px; }
  button.ghost.active { background:#2ea043; color:#0b140d; border-color:#2ea043; }
  button.ghost:disabled { opacity:.4; }
  .seg { display:inline-flex; gap:6px; align-items:center; }
  .segLabel { color:#8b9aa8; font-size:12.5px; }
  label.chk { color:#a9b7c4; font-size:12.5px; display:inline-flex; gap:6px; align-items:center; }
  #meterWrap { display:inline-block; width:120px; height:7px; background:#1f2933; border-radius:4px; overflow:hidden; }
  #meter { display:block; height:100%; width:0%; background:#2ea043; transition:width .08s linear; }
  #status { color:#8b9aa8; font-size:13px; }
  #caps, #structured { font-size:26px; line-height:1.45; min-height:110px; max-width:1100px; margin-bottom:22px; padding:16px 18px; background:#161d25; border:1px solid #232e3a; border-radius:12px; }
  #caps { white-space: pre-wrap; }
  #caps.replaced { border-color:#b58900; }
  #caps.empty::before { content:'committed tokens will appear here…'; color:#4d5b69; font-size:18px; }
  .dim { color:#7d8b99; }
  #structured { display:none; }
  #structured h1 { font-size:27px; margin:8px 0 10px; }
  #structured h2 { font-size:23px; margin:10px 0 8px; color:#cfe0ee; }
  #structured p { margin:0 0 14px; }
  #structured ol, #structured ul { margin:0 0 14px; padding-left:1.5em; }
  #structured li { margin:2px 0; }
  #structTail { white-space: pre-wrap; }
  .placeholder { color:#4d5b69; font-size:18px; }
  #tokens { max-height:240px; overflow:auto; font-size:12.5px; color:#a9b7c4; line-height:1.55; border-top:1px solid #232e3a; padding-top:10px; }
  .tok { white-space:pre; }
  .hint { color:#6e7d8c; font-size:12.5px; margin-top:16px; max-width:960px; line-height:1.5; }
  input[type=file] { color:#a9b7c4; font:inherit; font-size:12.5px; }
  input[type=file]:disabled { opacity:.45; }
  .mute { color:#8b9aa8; font-size:12.5px; }
  .hidden { display:none !important; }
  canvas { width:100%; height:150px; display:block; margin:4px 0 16px; background:#0d1217; border:1px solid #232e3a; border-radius:10px; }
  .badge { display:inline-block; font-size:11.5px; padding:3px 10px; border-radius:999px; border:1px solid #34414e; color:#a9b7c4; background:#1b232d; }
  .badge.finalpass { border-color:#2ea043; color:#7ee787; }
  .badge.fallback { border-color:#b58900; color:#e3b341; }
  #streamText { font-size:13px; color:#8b9aa8; background:#161d25; border:1px dashed #34414e; border-radius:10px; padding:10px 14px; margin:0 0 16px; max-width:1100px; white-space:pre-wrap; }
</style>
</head>
<body>
<h1>Stateful Parakeet <span>live prototype</span></h1>
<div class="sub">state-cached KV + conv/subsampling encoder · conv/attention lookahead · incremental greedy TDT · provisional dim tail (M8/U8/Off) · final pass (Off/Auto/Always) · structural view · 16 kHz mic / audio file</div>
<div class="row">
  <label>config
    <select id="cfg">
      <option value="U24" selected>U24 fixed — Q16 A24, left window L=128, KV cache W=128 (~2–3 s lag)</option>
    </select>
  </label>
  <label>provisional
    <select id="provCfg">
      <option value="M8" selected>M8 — Q16 A8, masked lookahead (default, stable)</option>
      <option value="U8">U8 — Q16 A8, visible lookahead (opt-in, cleaner text, rare collapse)</option>
      <option value="Off">Off — no dim display stream</option>
    </select>
  </label>
  <label>final pass
    <select id="finalPass">
      <option value="off">Off — committed streaming only (collapse fallback still active)</option>
      <option value="auto" selected>Auto — whole-file at stop when collapse-flagged or ≥ 6 s</option>
      <option value="always">Always — whole-file refinement every utterance</option>
    </select>
  </label>
  <button id="btn">Start microphone</button>
  <span id="status">idle</span>
  <span id="meterWrap" aria-hidden="true"><span id="meter"></span></span>
</div>
<div class="row">
  <label for="fileIn">Audio file:</label>
  <input type="file" id="fileIn" accept="audio/*">
  <button id="fileBtn" disabled>Play file live</button>
  <label class="mute"><input type="checkbox" id="mute"> mute file sound</label>
</div>
<div class="row">
  <span class="segLabel">view</span>
  <span class="seg">
    <button id="viewRaw" class="ghost active" type="button">Raw</button>
    <button id="viewStruct" class="ghost" type="button">Structured</button>
  </span>
  <span class="segLabel">export</span>
  <span class="seg">
    <button id="exportTxt" class="ghost" type="button" disabled>TXT</button>
    <button id="exportMd" class="ghost" type="button" disabled>Markdown</button>
    <button id="exportSrt" class="ghost" type="button" disabled>SRT</button>
    <button id="exportVtt" class="ghost" type="button" disabled>VTT</button>
  </span>
  <span id="provenance" class="badge" title="Transcript provenance">committed streaming (U24)</span>
  <button id="streamToggle" class="ghost" type="button" disabled>Show streaming text</button>
</div>
<div id="streamText" class="hidden"></div>
<canvas id="wave" width="1200" height="150" role="img" aria-label="Live audio waveform">Live audio waveform</canvas>
<div id="caps" class="empty" aria-live="polite"><span id="bright"></span><span id="dim" class="dim"></span></div>
<div id="structured" aria-live="polite">
  <div id="structPlaceholder" class="placeholder">structured blocks will appear here…</div>
  <div id="structStable"></div>
  <div id="structTail" class="dim"></div>
</div>
<div id="tokens"></div>
<p class="hint">Bright text = committed U24 tokens (append-only, exact). Dim grey text = display-only provisional stream (provisional selector: M8 default / U8 opt-in / Off; same Q=16 frame grid, never commits, replaced chunk-by-chunk by bright commits, cleared on final/fallback/alert). Raw view shows bright + dim; Structured view shows the derived word-preserving layout of committed text only (paragraphs / spoken enumerator lists / bullets / rare headings; blocks only grow, never flicker) plus the raw pending tail. Final pass (Off / Auto default / Always): at Stop the streaming <code>final</code> appears first; when Auto (collapse-flagged or audio ≥ 6 s) or Always applies, a whole-file single-shot refinement runs in the worker and the result arrives as <code>final_replace</code> (provenance badge “Final pass — whole-file”; streaming text kept behind “Show streaming text”) or <code>final_confirm</code> if the refined text is identical. TXT / Markdown / SRT / VTT exports are rebuilt from the refined transcript when replaced. Collapse fallback (whole-file) always runs once when the collapse detector confirms, regardless of the final-pass selector. One utterance per Start/Stop cycle; audio files are decoded in the browser and streamed in real time through the same engine (waveform: green = older than ~2.5 s, grey = recent).</p>
<script>
const $ = id => document.getElementById(id);
let live = false, starting = false, sid = null, evSrc = null, ctx = null, micStream = null;
let procNode = null, workletNode = null, workletSink = null, workletLoaded = false, carry = [];
let sendChain = Promise.resolve();
let tokenCount = 0;
let brightRaw = '', dimTokens = [], committedAfterFrames = 0, provisionalInfo = null, provDegraded = false;
let finalPassInfo = null;
let structSnap = null, structRenderedVersion = -1, lastExports = null;
let fileTimer = null, fileSrc = null, fileEnded = false;
let samples = [], lastDrawAt = 0;
const reducedMotion = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)');

function setStatus(s) { $('status').textContent = s; }
function setProvenance(kind, label) {
  const el = $('provenance');
  el.textContent = label;
  el.className = 'badge' + (kind === 'finalpass' ? ' finalpass' : (kind === 'fallback' ? ' fallback' : ''));
}
function provLabel() {
  if (!provisionalInfo) return '';
  if (provisionalInfo.enabled) return 'provisional ' + provisionalInfo.config + (provDegraded ? ' (degraded)' : ' (dim)');
  if (provisionalInfo.reason === 'non_causal_normalizer') return 'provisional off (non-causal normalizer)';
  return 'provisional off';
}
function finalPassLabel() {
  if (!finalPassInfo) return '';
  const m = finalPassInfo.mode || '';
  if (finalPassInfo.pending) return 'final pass ' + m + ' (refining…)';
  if (finalPassInfo.refined) return 'final pass ' + m + ' (' + (finalPassInfo.reason || '') + ')';
  return 'final pass ' + m + ' (' + (finalPassInfo.reason || 'skipped') + ')';
}
function resetButtons() {
  $('btn').disabled = false; $('btn').textContent = 'Start microphone'; $('btn').classList.remove('stop');
  $('fileBtn').textContent = 'Play file live';
  $('fileBtn').disabled = live || starting || !($('fileIn').files && $('fileIn').files.length);
  $('fileIn').disabled = false;
}
function floatToInt16(f) {
  const o = new Int16Array(f.length);
  for (let i = 0; i < f.length; i++) { let v = f[i]; if (v > 1) v = 1; else if (v < -1) v = -1; o[i] = Math.round(v * 32767); }
  return o;
}
function postAudio(int16, sr) {
  if (!sid) return;
  const body = int16.buffer, s = sid;
  sendChain = sendChain.catch(() => {}).then(() =>
    fetch('/api/audio?sid=' + s + '&sr=' + sr, {method: 'POST', body}).catch(() => {}));
}
function pushWave(f) {
  for (let i = 0; i < f.length; i += 16) samples.push(Math.abs(f[i]));
  if (samples.length > 4000) samples = samples.slice(-4000);
  drawWave();
}
function drawWave() {
  const nowMs = performance.now();
  if (reducedMotion && reducedMotion.matches && nowMs - lastDrawAt < 1000) return;
  lastDrawAt = nowMs;
  const c = $('wave'), g = c.getContext('2d');
  const W = c.width, H = c.height;
  g.fillStyle = '#0d1217'; g.fillRect(0, 0, W, H);
  const n = Math.min(samples.length, 160);
  const bw = W / 160;
  for (let i = 0; i < n; i++) {
    const v = samples[samples.length - n + i] || 0;
    const h = Math.max(2, Math.min(1, v * 1.6) * (H - 12));
    const ageMs = (n - i) * 16 * (ctx ? 1000 / ctx.sampleRate * 16 : 16);
    g.fillStyle = ageMs > 2500 ? '#2ea043' : '#6e7d8c';
    g.fillRect(i * bw + 1, (H - h) / 2, bw - 1.5, h);
  }
}
function clearWave() { samples = []; drawWave(); }
function setMeter(peak) {
  const pct = Math.min(100, Math.round(peak * 100));
  $('meter').style.width = pct + '%';
}
function onBatch(f, peak) {
  pushWave(f);
  setMeter(peak);
  postAudio(floatToInt16(f), ctx.sampleRate);
}

// ---- raw view: bright committed span + dim provisional span (textContent only) ----
function renderRaw() {
  const dimRaw = dimTokens.map(t => t.piece).join('');
  $('bright').textContent = brightRaw.replace(/\u2581/g, ' ');
  $('dim').textContent = dimRaw.replace(/\u2581/g, ' ');
  $('caps').classList.toggle('empty', brightRaw.length === 0 && dimRaw.length === 0);
}
function logNote(text) {
  const d = document.createElement('div'); d.className = 'tok';
  d.textContent = text;
  $('tokens').appendChild(d);
  $('tokens').scrollTop = $('tokens').scrollHeight;
}
function appendCommittedTokens(toks, commitT) {
  for (const t of toks) {
    brightRaw += t.piece; tokenCount++;
    const d = document.createElement('div'); d.className = 'tok';
    const tCommit = (commitT === undefined) ? t.t_s : commitT;
    d.textContent = '[t=' + Number(tCommit).toFixed(2) + 's] ' + JSON.stringify(t.piece) +
      '  frame=' + t.frame + ' end=' + Number(t.t_s).toFixed(2) + 's lag=' + Number(t.lag_s).toFixed(2) + 's';
    $('tokens').appendChild(d);
    $('tokens').scrollTop = $('tokens').scrollHeight;
  }
  renderRaw();
}

// ---- structured view: semantic HTML built exclusively via createElement/textContent ----
function appendStructuredBlock(root, b) {
  const type = b && b.type;
  const items = (b && b.items) || [];
  if (type === 'h1' || type === 'h2') {
    const el = document.createElement(type);
    el.textContent = items.length ? String(items[0].text || '') : '';
    root.appendChild(el);
  } else if (type === 'para') {
    const p = document.createElement('p');
    p.textContent = items.map(it => String(it.text || '')).join(' ');
    root.appendChild(p);
  } else if (type === 'ol' || type === 'ul') {
    const list = document.createElement(type);
    for (const it of items) {
      const li = document.createElement('li');
      li.textContent = String(it.text || '');
      if (it.raw_marker) li.dataset.rawMarker = String(it.raw_marker);
      if (it.marker) li.dataset.marker = String(it.marker);
      list.appendChild(li);
    }
    root.appendChild(list);
  }
}
function renderStructured() {
  const blocks = (structSnap && structSnap.blocks) || [];
  const tail = (structSnap && !structSnap.finalized) ? String(structSnap.tail_raw || '') : '';
  const ver = structSnap ? (String(structSnap.version) + '|' + (structSnap.finalized ? '1' : '0')) : '';
  if (structRenderedVersion !== ver) {
    structRenderedVersion = ver;
    const root = $('structStable');
    root.textContent = '';
    for (const b of blocks) appendStructuredBlock(root, b);
  }
  $('structTail').textContent = tail;
  $('structPlaceholder').style.display = (blocks.length === 0 && tail.length === 0) ? '' : 'none';
}
function applyStructured(m) {
  if (m.structured && typeof m.structured === 'object') {
    structSnap = {
      version: m.structured.version || 0,
      finalized: !!m.structured.finalized,
      blocks: m.structured.blocks || [],
      tail_raw: m.structured.tail_raw || '',
      markdown: m.structured.markdown || m.structured_markdown || ''
    };
    renderStructured();
  }
  if (m.exports && typeof m.exports === 'object') {
    lastExports = m.exports;
    for (const id of ['exportTxt', 'exportMd', 'exportSrt', 'exportVtt']) $(id).disabled = false;
  }
}
function setView(mode) {
  const raw = mode === 'raw';
  $('viewRaw').classList.toggle('active', raw);
  $('viewStruct').classList.toggle('active', !raw);
  $('caps').style.display = raw ? '' : 'none';
  $('structured').style.display = raw ? 'none' : '';
}

// ---- export downloads (Blob) ----
function downloadText(filename, text, mime) {
  const blob = new Blob([text == null ? '' : text], {type: (mime || 'text/plain') + ';charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click();
  setTimeout(() => { try { document.body.removeChild(a); } catch (e) {} URL.revokeObjectURL(url); }, 200);
}
function doExport(fmt) {
  if (!lastExports) return;
  const base = 'frost-transcript-' + (new Date().toISOString().replace(/[:.]/g, '-'));
  if (fmt === 'txt') downloadText(base + '.txt', lastExports.txt || '', 'text/plain');
  else if (fmt === 'md') downloadText(base + '.md', lastExports.md || '', 'text/markdown');
  else if (fmt === 'srt') downloadText(base + '.srt', lastExports.srt || '', 'application/x-subrip');
  else if (fmt === 'vtt') downloadText(base + '.vtt', lastExports.vtt || '', 'text/vtt');
}

function ensureCtx() {
  if (ctx) return ctx;
  const AC = window.AudioContext || window.webkitAudioContext;
  try { ctx = new AC({sampleRate: 16000}); } catch (e) { ctx = new AC(); }
  return ctx;
}
function cleanupCapture() {
  if (workletNode) { try { workletNode.disconnect(); } catch (e) {} workletNode = null; }
  if (workletSink) { try { workletSink.disconnect(); } catch (e) {} workletSink = null; }
  if (procNode) { try { procNode.disconnect(); } catch (e) {} procNode = null; }
  if (micStream) { try { micStream.getTracks().forEach(t => t.stop()); } catch (e) {} micStream = null; }
}
async function openSession() {
  const cfg = $('cfg').value;
  const pv = $('provCfg').value;
  const fp = $('finalPass').value;
  const reqBody = {config: cfg, provisional: pv !== 'Off', provisional_config: pv, final_pass: fp};
  const r = await fetch('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify(reqBody)});
  const j = await r.json();
  if (!r.ok || !j.sid) throw new Error(j.error || ('start failed (' + r.status + ')'));
  sid = j.sid; provisionalInfo = j.provisional || null; provDegraded = false; finalPassInfo = null;
  tokenCount = 0; brightRaw = ''; dimTokens = []; committedAfterFrames = 0;
  structSnap = null; structRenderedVersion = -1; lastExports = null;
  carry = []; sendChain = Promise.resolve();
  $('bright').textContent = ''; $('dim').textContent = '';
  $('caps').classList.remove('replaced'); $('caps').classList.add('empty');
  $('structStable').textContent = ''; $('structTail').textContent = '';
  $('structPlaceholder').style.display = '';
  $('tokens').textContent = '';
  $('streamText').textContent = ''; $('streamText').classList.add('hidden');
  $('streamToggle').disabled = true; $('streamToggle').textContent = 'Show streaming text';
  setProvenance('streaming', 'committed streaming (U24)');
  for (const id of ['exportTxt', 'exportMd', 'exportSrt', 'exportVtt']) $(id).disabled = true;
  setView('raw'); renderRaw(); renderStructured();
  clearWave();
  const es = new EventSource('/api/events?sid=' + sid);
  evSrc = es;
  es.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.type === 'started') {
      if (m.provisional) provisionalInfo = m.provisional;
      if (m.final_pass) finalPassInfo = {mode: m.final_pass, pending: false};
      setStatus('started — ' + (provLabel() || 'no provisional') + ', final pass ' + (m.final_pass || 'auto'));
    } else if (m.type === 'commit') {
      // committed text first: append bright pieces, drop dim tokens covered by this commit
      if (m.tokens && m.tokens.length) appendCommittedTokens(m.tokens, m.audio_ready_s);
      committedAfterFrames = Math.max(committedAfterFrames, Number(m.emitted_after) || 0);
      if (dimTokens.length) dimTokens = dimTokens.filter(t => t.frame >= committedAfterFrames);
      applyStructured(m);
      renderRaw();
      const ca = m.collapse_alert ? ' · collapse alert (' + m.collapse_alert.reason + '), fallback at stop if confirmed' : '';
      setStatus('streaming — chunk ' + m.chunk + ' (' + m.enc_ms.toFixed(0) + ' ms), audio ' + m.audio_s.toFixed(2) +
                ' s, committed ' + tokenCount + ' tok' + (dimTokens.length ? ', dim ' + dimTokens.length + ' tok' : '') +
                (provLabel() ? ' · ' + provLabel() : '') + ca);
    } else if (m.type === 'collapse_cancel') {
      const al = m.alert || {};
      logNote('[collapse] provisional alert cancelled at finish: chunk ' + al.chunk + ' / ' +
              Number(al.audio_end_s || 0).toFixed(2) + ' s — normal blank tail, no fallback');
      setStatus('finalizing — collapse alert cancelled (blank tail), streaming final…');
    } else if (m.type === 'refining') {
      if (m.stream_text != null) {
        $('streamText').textContent = 'streaming text (kept for comparison): ' + String(m.stream_text);
        $('streamToggle').disabled = false;
      }
      logNote('[refining] final pass (' + m.mode + ', ' + (m.reason || '') + ') — whole-file refinement running…');
      setProvenance('finalpass', 'Final pass — whole-file (refining…)');
      setStatus('refining — final pass whole-file (' + (m.reason || m.mode) + ')…');
    } else if (m.type === 'provisional_update') {
      // dim tail update: reconcile by frame boundary, append delta, clear on degraded/alert
      const ca = (m.committed_after_frames != null) ? Number(m.committed_after_frames) : committedAfterFrames;
      committedAfterFrames = Math.max(committedAfterFrames, ca);
      if (dimTokens.length) dimTokens = dimTokens.filter(t => t.frame >= committedAfterFrames);
      if (m.degraded || m.alert) {
        dimTokens = []; provDegraded = true;
        const al = m.alert || {};
        logNote('[provisional] degraded (' + (al.reason || 'alert') + ') at chunk ' + m.chunk + ' — dim cleared; committed text continues');
        setStatus('streaming — provisional ' + m.provisional_config + ' degraded (' + (al.reason || 'alert') +
                  '); dim cleared, committed ' + tokenCount + ' tok');
      } else {
        const seen = new Set(dimTokens.map(t => t.index));
        for (const t of (m.tokens || [])) {
          if (t.frame >= committedAfterFrames && !seen.has(t.index)) { dimTokens.push(t); seen.add(t.index); }
        }
        setStatus('streaming — provisional ' + m.provisional_config + ' chunk ' + m.chunk + ' (' +
                  m.enc_ms.toFixed(0) + ' ms), dim ' + dimTokens.length + ' tok, committed ' + tokenCount + ' tok, audio ' +
                  m.audio_s.toFixed(2) + ' s');
      }
      renderRaw();
    } else if (m.type === 'final') {
      brightRaw = (m.raw != null) ? String(m.raw) : ((m.tokens && m.tokens.length) ? m.tokens.map(t => t.piece).join('') : String(m.text || ''));
      dimTokens = [];
      if (m.tokens) tokenCount = m.tokens.length;
      if (m.final_pass) finalPassInfo = m.final_pass;
      if (m.text_source === 'streaming') setProvenance('streaming', 'committed streaming (U24)');
      applyStructured(m);
      renderRaw();
      const st = m.stats || {};
      const pend = (m.final_pass && m.final_pass.pending) ? ' · refining whole-file…' : ' · ' + finalPassLabel();
      setStatus('final — ' + st.n_tokens + ' tokens, ' + st.chunks + ' chunks, ' + st.audio_s + ' s audio, enc RTF ' + st.enc_rtf + pend);
    } else if (m.type === 'final_replace') {
      // whole-file refinement replaces the whole utterance (bright only, dim cleared): collapse fallback
      // (text_source=fallback_whole) or final pass (text_source=final_pass_whole)
      const isFinalPass = m.text_source === 'final_pass_whole';
      brightRaw = (m.raw != null) ? String(m.raw) : String(m.text || '');
      dimTokens = []; committedAfterFrames = 0; tokenCount = 0;
      $('caps').classList.add('replaced');
      $('tokens').textContent = '';
      structRenderedVersion = -1;   // refined structure is rebuilt from scratch: force re-render
      applyStructured(m);
      renderRaw();
      const st = m.stats || {};
      const keptStream = (m.stream_text != null) ? String(m.stream_text) : String(m.provisional_text || '');
      if (keptStream) {
        $('streamText').textContent = 'streaming text (kept for comparison): ' + keptStream;
        $('streamToggle').disabled = false;
      }
      if (isFinalPass) {
        finalPassInfo = m.final_pass || finalPassInfo;
        setProvenance('finalpass', 'Final pass — whole-file');
        const ft = (m.final_pass && m.final_pass.n_tokens) || 0;
        logNote('[final_pass_whole] refined whole-file transcript (' + ((m.final_pass && m.final_pass.reason) || '') + ', ' +
                Number(m.fallback_elapsed_s || 0).toFixed(2) + ' s): replaced ' + m.replaced_commits + ' streaming commit(s) (' +
                (m.replaced_tokens || 0) + ' tokens) with ' + ft + ' refined tokens; streaming text kept');
        setStatus('final (final pass — whole-file) — replaced ' + m.replaced_commits + ' streaming commit(s) with ' +
                  ft + ' refined tokens, enc RTF ' + st.enc_rtf);
      } else {
        const al = m.alert || {};
        setProvenance('fallback', 'Fallback — whole-file');
        logNote('[fallback_whole] replaced ' + m.replaced_commits + ' provisional commit(s) (' +
          (m.replaced_tokens || 0) + ' tokens) — alert ' + (al.reason || '?') + ' at chunk ' + al.chunk + ' / ' +
          Number(al.audio_end_s || 0).toFixed(2) + ' s; fallback ' + Number(m.fallback_elapsed_s || 0).toFixed(2) + ' s');
        const fbt = (st.fallback_stats && st.fallback_stats.n_tokens) || 0;
        setStatus('final (fallback whole-file) — replaced ' + m.replaced_commits + ' provisional commit(s) with ' +
                  fbt + ' fallback tokens, enc RTF ' + st.enc_rtf);
      }
    } else if (m.type === 'final_confirm') {
      // final pass ran, refined transcript is identical to the streaming text: keep text, update provenance
      if (m.final_pass) finalPassInfo = m.final_pass;
      const keptStream = (m.stream_text != null) ? String(m.stream_text) : brightRaw;
      $('streamText').textContent = 'streaming text (identical to refined text): ' + keptStream;
      $('streamToggle').disabled = false;
      setProvenance('finalpass', 'Final pass — whole-file (confirmed)');
      structRenderedVersion = -1;
      applyStructured(m);
      renderRaw();
      const st = m.stats || {};
      logNote('[final_pass_whole] refined whole-file transcript identical to streaming text (' +
              ((m.final_pass && m.final_pass.reason) || '') + ', ' + Number(m.fallback_elapsed_s || 0).toFixed(2) + ' s) — confirmed');
      setStatus('final (final pass — whole-file, confirmed) — text unchanged, enc RTF ' + st.enc_rtf);
    } else if (m.type === 'error') {
      dimTokens = []; renderRaw();
      setStatus('engine error: ' + m.error);
    } else if (m.type === 'done') {
      dimTokens = []; renderRaw();
      es.close(); if (evSrc === es) evSrc = null; sid = null;
      live = false; starting = false;
      if (fileTimer) { clearInterval(fileTimer); fileTimer = null; }
      fileSrc = null;
      cleanupCapture();
      resetButtons();
    }
  };
  return cfg;
}
async function start() {
  if (live || starting) return;
  starting = true; $('btn').disabled = true; $('fileBtn').disabled = true; $('fileIn').disabled = true;
  try {
    const cfg = await openSession();
    micStream = await navigator.mediaDevices.getUserMedia({audio: {
      echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    ensureCtx();
    await ctx.resume();
    const src = ctx.createMediaStreamSource(micStream);
    let useWorklet = false;
    if (ctx.audioWorklet) {
      try {
        if (!workletLoaded) { await ctx.audioWorklet.addModule('/frost-capture.worklet.js'); workletLoaded = true; }
        const batchSamples = ctx.sampleRate === 16000 ? 1024 : Math.max(128, Math.round(ctx.sampleRate * 64 / 1000));
        workletNode = new AudioWorkletNode(ctx, 'frost-capture', {
          numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
          processorOptions: {batchSize: batchSamples, targetSampleRate: 16000}});
        workletNode.port.onmessage = ev => { const m = ev.data; if (m.type === 'batch') onBatch(m.samples, m.peak); };
        workletSink = ctx.createGain(); workletSink.gain.value = 0;
        src.connect(workletNode); workletNode.connect(workletSink); workletSink.connect(ctx.destination);
        useWorklet = true;
      } catch (e) {
        if (workletNode) { try { workletNode.port.onmessage = null; workletNode.disconnect(); } catch (_) {} workletNode = null; }
        if (workletSink) { try { workletSink.disconnect(); } catch (_) {} workletSink = null; }
        try { src.disconnect(); } catch (_) {}
        useWorklet = false;
      }
    }
    if (!useWorklet) {
      procNode = ctx.createScriptProcessor(4096, 1, 1);
      procNode.onaudioprocess = e => {
        const f = e.inputBuffer.getChannelData(0);
        let peak = 0; for (let i = 0; i < f.length; i++) peak = Math.max(peak, Math.abs(f[i]));
        carry = carry.concat(Array.from(f));
        if (carry.length >= 2048) {
          const chunk = new Float32Array(carry.splice(0, carry.length));
          onBatch(chunk, peak);
        }
      };
      src.connect(procNode); procNode.connect(ctx.destination);
    }
    live = true; starting = false; $('btn').disabled = false;
    $('btn').textContent = 'Stop'; $('btn').classList.add('stop');
    $('fileBtn').disabled = true; $('fileIn').disabled = true;
    setStatus('listening — config ' + cfg + ', ' + (provLabel() || 'no provisional') + ', sr ' + ctx.sampleRate +
              ' Hz, capture ' + (useWorklet ? 'worklet' : 'scriptprocessor'));
  } catch (e) {
    starting = false; live = false;
    cleanupCapture();
    if (sid) { try { await fetch('/api/stop?sid=' + sid, {method: 'POST'}); } catch (_) {} }
    setStatus('error: ' + (e && e.message ? e.message : e) + ' — allow microphone access (Chrome/Edge on http://127.0.0.1)');
    if (!sid) resetButtons(); else { $('btn').disabled = false; $('fileBtn').disabled = true; }
  }
}
async function playFile() {
  if (live || starting) return;
  const f = $('fileIn').files && $('fileIn').files[0];
  if (!f) return;
  starting = true;
  $('btn').disabled = true; $('fileBtn').disabled = true; $('fileIn').disabled = true;
  try {
    const buf = await f.arrayBuffer();
    ensureCtx();
    await ctx.resume();
    const audio = await ctx.decodeAudioData(buf);
    const data = audio.getChannelData(0);
    const sr = audio.sampleRate;
    const cfg = await openSession();
    live = true; starting = false; fileEnded = false;
    $('btn').disabled = false; $('btn').textContent = 'Stop'; $('btn').classList.add('stop');
    $('fileBtn').textContent = 'Playing…'; $('fileBtn').disabled = true; $('fileIn').disabled = true;
    setStatus('playing file live (sound ' + ($('mute').checked ? 'muted' : 'on') + ') — ' + audio.duration.toFixed(1) +
              ' s, ' + sr + ' Hz, config ' + cfg + ', ' + (provLabel() || 'no provisional'));
    fileSrc = ctx.createBufferSource(); fileSrc.buffer = audio;
    if (!$('mute').checked) fileSrc.connect(ctx.destination);
    const t0 = ctx.currentTime + 0.03;
    fileSrc.start(t0);
    let pos = 0;
    const step = Math.round(sr * 0.32);
    const finishFile = () => { if (!fileEnded) { fileEnded = true; stop(false); } };
    fileSrc.onended = finishFile;
    fileTimer = setInterval(() => {
      const elapsed = ctx.currentTime - t0;
      const target = Math.min(data.length, Math.floor((elapsed + 0.05) * sr));
      while (pos < target) {
        const end = Math.min(target, pos + step);
        const chunk = data.slice(pos, end);
        pos = end;
        pushWave(chunk);
        let peak = 0; for (let i = 0; i < chunk.length; i += 8) { const a = Math.abs(chunk[i]); if (a > peak) peak = a; }
        setMeter(peak);
        postAudio(floatToInt16(chunk), sr);
      }
      if (pos >= data.length && elapsed >= audio.duration) finishFile();
    }, 100);
  } catch (e) {
    starting = false; live = false;
    if (fileTimer) { clearInterval(fileTimer); fileTimer = null; }
    if (fileSrc) { try { fileSrc.disconnect(); } catch (_) {} fileSrc = null; }
    if (sid) { try { await fetch('/api/stop?sid=' + sid, {method: 'POST'}); } catch (_) {} }
    setStatus('file error: ' + (e && e.message ? e.message : e));
    if (!sid) resetButtons(); else { $('btn').disabled = false; $('fileBtn').disabled = true; $('fileIn').disabled = false; }
  }
}
async function stop(manual = true) {
  if (!live && !sid) return;
  live = false;
  if (fileTimer) { clearInterval(fileTimer); fileTimer = null; }
  if (fileSrc) {
    if (manual) { try { fileSrc.stop(); } catch (e) {} }
    try { fileSrc.onended = null; fileSrc.disconnect(); } catch (e) {}
    fileSrc = null;
  }
  cleanupCapture();
  await sendChain.catch(() => {});
  if (sid) { try { await fetch('/api/stop?sid=' + sid, {method: 'POST'}); } catch (e) {} }
  setStatus('finalizing…');
  $('btn').disabled = true; $('fileBtn').disabled = true;
}
$('btn').onclick = () => { if (live) stop(); else if (sid && !starting) { setStatus('waiting for previous session to finish…'); } else if (!starting) start(); };
$('fileBtn').onclick = () => { if (!live && !starting) playFile(); };
$('fileIn').onchange = () => { if (!live && !starting) $('fileBtn').disabled = !($('fileIn').files && $('fileIn').files.length); };
$('viewRaw').onclick = () => setView('raw');
$('viewStruct').onclick = () => setView('structured');
$('exportTxt').onclick = () => doExport('txt');
$('exportMd').onclick = () => doExport('md');
$('exportSrt').onclick = () => doExport('srt');
$('exportVtt').onclick = () => doExport('vtt');
$('streamToggle').onclick = () => {
  const el = $('streamText');
  const hidden = el.classList.toggle('hidden');
  $('streamToggle').textContent = hidden ? 'Show streaming text' : 'Hide streaming text';
};
document.addEventListener('visibilitychange', () => {
  if (!ctx || !fileSrc) return;
  if (document.hidden) ctx.suspend(); else ctx.resume();
});
window.addEventListener('pagehide', () => { if (sid) navigator.sendBeacon('/api/stop?sid=' + sid); });
drawWave();
</script>
</body>
</html>"""


def main(argv: list[str] | None = None) -> int:
    global IDLE_TTL_S
    ap = argparse.ArgumentParser(description="Prototype live mic server for the stateful streaming Parakeet encoder.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--idle-ttl", type=float, default=60.0, help="auto-finalize a session with no audio POSTs for this long")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="optional patched-encoder ONNX cache dir (~650 MB; default memory only)")
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--no-high-priority", action="store_true",
                    help="skip setting Windows HIGH_PRIORITY_CLASS (default: set it; busy-window ~1.15-1.18x)")
    ap.add_argument("--graph-opts", default="linpos_cache+linpos_pt+dw_exact+pre_nomask+conv_halo",
                    help="graph_opts for the shared encoder session (default: linpos_cache+linpos_pt+dw_exact+"
                         "pre_nomask+conv_halo, mask-capable so provisional M8 works and conv_halo presets work)")
    args = ap.parse_args(argv)
    IDLE_TTL_S = float(args.idle_ttl)

    # Windows: HIGH_PRIORITY_CLASS improves busy-window chunk times (~1.15-1.18x in wave-9); no-op elsewhere.
    prio = set_high_priority(not args.no_high_priority)
    ENGINE["priority"] = prio
    print(f"[stateful-live] priority: {prio}", flush=True)

    # warm the resampler (first scipy call is slow)
    resample_to_16k(np.zeros(8192, dtype=np.float32), 48000)

    paths = resolve_model_paths(args.model_dir)
    print(f"[stateful-live] building patched encoder + TDT sessions (threads={args.threads}, "
          f"graph_opts={args.graph_opts}) ...", flush=True)
    t0 = time.perf_counter()
    try:
        enc_sess = build_encoder_session(paths.encoder, lookahead_q=16, threads=args.threads,
                                         cache_dir=args.cache_dir, verbose=args.verbose_build,
                                         graph_opts=args.graph_opts)
        tdt = TDTDecoder(paths.model_dir, threads=args.threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
    except Exception as e:  # noqa: BLE001
        print(f"[stateful-live] failed to load models: {e}", file=sys.stderr)
        return 3
    ENGINE["enc_sess"] = enc_sess
    ENGINE["tdt"] = tdt
    ENGINE["graph_opts"] = getattr(enc_sess, "_frost_graph_opts", None)
    print(f"[stateful-live] engine ready in {time.perf_counter() - t0:.1f}s "
          f"(graph_opts={ENGINE.get('graph_opts')})", flush=True)

    if not WORKLET_PATH.exists():
        print(f"[stateful-live] warning: {WORKLET_PATH} missing; page falls back to ScriptProcessor", flush=True)
        worklet_js = b""
    else:
        worklet_js = WORKLET_PATH.read_bytes()
    Handler.page_html = PAGE_HTML.encode("utf-8")
    Handler.worklet_js = worklet_js

    stop_evt = threading.Event()
    threading.Thread(target=sweeper, args=(stop_evt,), daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"[stateful-live] open http://{args.host}:{args.port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        _shutdown_active()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
