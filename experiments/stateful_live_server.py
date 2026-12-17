#!/usr/bin/env python3
"""Prototype live microphone server for the stateful streaming Parakeet encoder.

Self-contained localhost server (stdlib HTTP + SSE; no edits to ``web_ui/``):

    browser mic --(AudioWorklet / ScriptProcessor, int16 PCM POSTs)-->
    /api/audio --> per-session worker thread --> StatefulParakeetSession
    (incremental 128-mel, causal Welford normalization by default, state-cached
    encoder with U24/U16 lookahead schedule, incremental greedy TDT) -->
    commit events (SSE) --> live committed text in the page.

The patched encoder (~650 MB, built in memory) + TDT sessions are created once
at startup; a browser "session" is one utterance (start = reset, stop = flush
tail and print final text).  One active utterance at a time; the page, worker
and queues are cleaned up on stop / idle timeout / disconnect.

Run:
    python experiments/stateful_live_server.py [--port 8765] [--threads 2]
Open http://127.0.0.1:8765/ in Chrome/Edge, click "Start microphone".

Notes:
* Greedy TDT in this engine is append-only: "live text" = tokens committed so
  far for the current utterance (no provisional rewrites).  U24 commits tokens
  ~2.0-3.2 s behind the audio clock, U16 ~1.4-2.6 s (inherent lookahead).
* The page reuses the shipped read-only ``web_ui/frost-capture.worklet.js``
  capture processor (falls back to ScriptProcessor if AudioWorklet fails) and
  resamples non-16 kHz contexts server-side (scipy polyphase / linear fallback).
* ``--normalizer utterance`` is non-causal (buffers the utterance and commits
  everything at Stop) - kept only for parity experiments; live default is
  ``running`` (causal per-feature Welford).
"""
from __future__ import annotations

import argparse
import atexit
import json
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

from frost.stream.stateful_encoder import (  # noqa: E402
    DEFAULT_CONFIG, SAMPLE_RATE, STREAM_CONFIGS, StatefulParakeetEncoder, StatefulParakeetSession, TDTDecoder,
    build_encoder_session, get_stream_config, resolve_model_paths,
)

WORKLET_PATH = ROOT / "web_ui" / "frost-capture.worklet.js"


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Polyphase resample to 16 kHz (linear-interp fallback); same as web_ui/server.py."""
    if sr == SAMPLE_RATE or len(x) == 0:
        return x
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), SAMPLE_RATE)
        return resample_poly(x, SAMPLE_RATE // g, int(sr) // g)
    except Exception:  # noqa: BLE001
        n_out = int(round(len(x) * SAMPLE_RATE / float(sr)))
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)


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

    def __init__(self, sid: str, cfg, normalizer: str):
        self.sid = sid
        self.cfg = cfg
        self.normalizer = normalizer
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
        try:
            cfg = self.cfg
            encoder = StatefulParakeetEncoder(
                ENGINE["enc_sess"], core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
                mask_mode=cfg.mask_mode, hide_lookahead_keys=cfg.hide_lookahead_keys)
            sess = StatefulParakeetSession(encoder, ENGINE["tdt"], normalizer=self.normalizer)
            self.events.put({"type": "started", "sid": self.sid, "config": cfg.name,
                             "normalizer": self.normalizer})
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
                if int(sr) != SAMPLE_RATE:
                    x = np.asarray(resample_to_16k(x, int(sr)), dtype=np.float32)
                # feed in 100 ms quanta so chunks fire close to their audio-clock boundary
                for a in range(0, len(x), 1600):
                    res = sess.feed_audio(x[a:a + 1600], SAMPLE_RATE)
                    self._emit_chunks(res.chunks, res.audio_s, chunks, t_wall0)
            res = sess.finish()
            self._emit_chunks(res.chunks, res.audio_s, chunks, t_wall0)
            enc_s = float(sum(c.enc_s for c in chunks))
            dec_s = float(sum(c.dec_s for c in chunks))
            audio_s = float(sess.audio_s)
            ms = [((c.enc_s + c.dec_s) * 1000.0) for c in chunks]
            final = {
                "type": "final", "text": sess.text, "raw": sess.raw,
                "tokens": [{"index": t.index, "frame": t.frame, "token": t.token, "piece": t.piece,
                            "t_s": round(t.t_s, 3), "lag_s": round(max(0.0, t.lag_s), 3),
                            "chunk": t.chunk, "chunk_audio_ready_s": round(t.chunk_audio_ready_s, 3)}
                           for t in sess.tokens],
                "stats": {
                    "config": cfg.name, "normalizer": self.normalizer, "chunks": len(chunks),
                    "frames": int(sess.encoder.cache_len), "mel_frames": int(sess.encoder.n_mel),
                    "n_tokens": len(sess.tokens), "n_joins": int(sess.tdt.joins),
                    "audio_s": round(audio_s, 3),
                    "wall_s": round(time.monotonic() - t_wall0, 3),
                    "enc_s": round(enc_s, 3), "dec_s": round(dec_s, 3),
                    "enc_rtf": round(enc_s / audio_s, 3) if audio_s > 0 else None,
                    "e2e_rtf": round((enc_s + dec_s) / audio_s, 3) if audio_s > 0 else None,
                    "chunk_ms_mean": round(float(np.mean(ms)), 1) if ms else 0.0,
                    "chunk_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else 0.0,
                },
            }
            self.events.put(final)
        except Exception as e:  # noqa: BLE001 - surface failure to the page
            traceback.print_exc()
            self.events.put({"type": "error", "error": f"{type(e).__name__}: {e}"})
        finally:
            _drop_active(self.sid)
            self.events.put({"type": "done"})
            self.events.close()

    def _emit_chunks(self, step_chunks, audio_s: float, chunks: list, t_wall0: float) -> None:
        for ch in step_chunks:
            chunks.append(ch)
            self.events.put({
                "type": "commit", "chunk": ch.chunk, "core": ch.core, "T_new": ch.T_new,
                "audio_ready_s": round(ch.audio_ready_s, 3), "audio_s": round(float(audio_s), 3),
                "wall_s": round(time.monotonic() - t_wall0, 3),
                "enc_ms": round(ch.enc_s * 1000.0, 1), "dec_ms": round(ch.dec_s * 1000.0, 1),
                "tokens": [{"piece": t.piece, "frame": t.frame, "t_s": round(t.t_s, 3),
                            "lag_s": round(max(0.0, t.lag_s), 3)} for t in ch.tokens],
            })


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
            config = req.get("config", DEFAULT_CONFIG)
            normalizer = req.get("normalizer", "running")
            if not isinstance(config, str) or config.upper() not in STREAM_CONFIGS:
                self._json(400, {"error": f"bad config {config!r}; choose from {sorted(STREAM_CONFIGS)}"})
                return
            if normalizer not in ("running", "utterance"):
                self._json(400, {"error": f"bad normalizer {normalizer!r}"})
                return
            cfg = get_stream_config(config)
            with ACTIVE_LOCK:
                if ACTIVE["sess"] is not None:
                    self._json(409, {"error": "a session is already active — stop it first"})
                    return
                sid = uuid.uuid4().hex[:12]
                sess = LiveSession(sid, cfg, normalizer)
                ACTIVE["sess"] = sess
            try:
                sess.start()
            except Exception as e:  # noqa: BLE001
                _drop_active(sid)
                self._json(500, {"error": f"worker start failed: {e}"})
                return
            print(f"[live] start sid={sid} config={cfg.name} normalizer={normalizer}", flush=True)
            self._json(200, {"sid": sid, "config": cfg.name, "normalizer": normalizer})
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
  .row { display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin-bottom:18px; }
  select { background:#1b232d; color:#e6edf3; border:1px solid #34414e; border-radius:8px; padding:7px 10px; font:inherit; font-size:13px; }
  button { background:#2ea043; color:#0b140d; border:0; border-radius:999px; padding:9px 20px; font:inherit; font-weight:700; cursor:pointer; }
  button.stop { background:#e6edf3; color:#11161c; }
  button:disabled { opacity:.45; cursor:default; }
  #meterWrap { display:inline-block; width:120px; height:7px; background:#1f2933; border-radius:4px; overflow:hidden; }
  #meter { display:block; height:100%; width:0%; background:#2ea043; transition:width .08s linear; }
  #status { color:#8b9aa8; font-size:13px; }
  #caps { font-size:26px; line-height:1.45; min-height:110px; max-width:1100px; margin-bottom:22px; padding:16px 18px; background:#161d25; border:1px solid #232e3a; border-radius:12px; }
  #caps:empty::before { content:'committed tokens will appear here…'; color:#4d5b69; font-size:18px; }
  #tokens { max-height:240px; overflow:auto; font-size:12.5px; color:#a9b7c4; line-height:1.55; border-top:1px solid #232e3a; padding-top:10px; }
  .tok { white-space:pre; }
  .hint { color:#6e7d8c; font-size:12.5px; margin-top:16px; max-width:900px; line-height:1.5; }
</style>
</head>
<body>
<h1>Stateful Parakeet <span>live prototype</span></h1>
<div class="sub">state-cached KV + conv/subsampling encoder · conv/attention lookahead · incremental greedy TDT · 16 kHz mic</div>
<div class="row">
  <label>config
    <select id="cfg">
      <option value="U24" selected>U24 — best accuracy (~0.22 enc RTF, ~2.0–3.2 s lag)</option>
      <option value="U16">U16 — cheaper elbow (~0.18 enc RTF, ~1.4–2.6 s lag)</option>
    </select>
  </label>
  <button id="btn">Start microphone</button>
  <span id="status">idle</span>
  <span id="meterWrap" aria-hidden="true"><span id="meter"></span></span>
</div>
<div id="caps"></div>
<div id="tokens"></div>
<p class="hint">Committed text is append-only (greedy TDT; no provisional rewrites). Tokens commit in 1.28 s chunks once lookahead audio has arrived, so text trails speech by ~1.4–3.2 s depending on config — speak in sentences and click Stop to flush the tail. One utterance per Start/Stop cycle.</p>
<script>
const $ = id => document.getElementById(id);
let live = false, starting = false, sid = null, evSrc = null, ctx = null, micStream = null;
let procNode = null, workletNode = null, workletSink = null, workletLoaded = false, carry = [];
let sendChain = Promise.resolve(), text = '', tokenCount = 0;
function setStatus(s) { $('status').textContent = s; }
function resetBtn() { $('btn').disabled = false; $('btn').textContent = 'Start microphone'; $('btn').classList.remove('stop'); }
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
function onBatch(f, peak) {
  $('meter').style.width = Math.min(100, Math.round(peak * 100)) + '%';
  postAudio(floatToInt16(f), ctx.sampleRate);
}
function appendTokens(toks, commitT) {
  for (const t of toks) {
    text += t.piece; tokenCount++;
    const d = document.createElement('div'); d.className = 'tok';
    const tCommit = (commitT === undefined) ? t.t_s : commitT;
    d.textContent = '[t=' + Number(tCommit).toFixed(2) + 's] ' + JSON.stringify(t.piece) +
      '  frame=' + t.frame + ' end=' + Number(t.t_s).toFixed(2) + 's lag=' + Number(t.lag_s).toFixed(2) + 's';
    $('tokens').appendChild(d);
    $('tokens').scrollTop = $('tokens').scrollHeight;
  }
  $('caps').textContent = text.replace(/\u2581/g, ' ').trim();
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
async function start() {
  if (live || starting) return;
  starting = true; $('btn').disabled = true;
  try {
    const cfg = $('cfg').value;
    const r = await fetch('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                         body: JSON.stringify({config: cfg})});
    const j = await r.json();
    if (!r.ok || !j.sid) throw new Error(j.error || ('start failed (' + r.status + ')'));
    sid = j.sid; text = ''; tokenCount = 0; carry = []; sendChain = Promise.resolve();
    $('caps').textContent = ''; $('tokens').innerHTML = '';
    const es = new EventSource('/api/events?sid=' + sid);
    evSrc = es;
    es.onmessage = ev => {
      const m = JSON.parse(ev.data);
      if (m.type === 'commit') {
        if (m.tokens && m.tokens.length) appendTokens(m.tokens, m.audio_ready_s);
        setStatus('listening — chunk ' + m.chunk + ' (' + m.enc_ms.toFixed(0) + ' ms), audio ' + m.audio_s.toFixed(2) + ' s, tokens ' + tokenCount);
      } else if (m.type === 'final') {
        $('caps').textContent = m.text || '';
        const st = m.stats || {};
        setStatus('final — ' + st.n_tokens + ' tokens, ' + st.chunks + ' chunks, ' + st.audio_s + ' s audio, enc RTF ' + st.enc_rtf);
      } else if (m.type === 'error') {
        setStatus('engine error: ' + m.error);
      } else if (m.type === 'done') {
        es.close(); if (evSrc === es) evSrc = null; sid = null; resetBtn();
      }
    };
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
    setStatus('listening — config ' + cfg + ', sr ' + ctx.sampleRate + ' Hz, capture ' + (useWorklet ? 'worklet' : 'scriptprocessor'));
  } catch (e) {
    starting = false; live = false;
    cleanupCapture();
    if (sid) { try { await fetch('/api/stop?sid=' + sid, {method: 'POST'}); } catch (_) {} }
    setStatus('error: ' + (e && e.message ? e.message : e) + ' — allow microphone access (Chrome/Edge on http://127.0.0.1)');
    // keep button usable; sid/SSE will clean up via done event or allow retry after it clears
    if (!sid) resetBtn(); else $('btn').disabled = false;
  }
}
async function stop() {
  if (!live && !sid) return;
  live = false; $('btn').disabled = true;
  cleanupCapture();
  await sendChain.catch(() => {});
  if (sid) { try { await fetch('/api/stop?sid=' + sid, {method: 'POST'}); } catch (_) {} }
  setStatus('finalizing…');
}
$('btn').onclick = () => { if (live) stop(); else if (sid && !starting) { setStatus('waiting for previous session to finish…'); } else start(); };
window.addEventListener('pagehide', () => { if (sid) navigator.sendBeacon('/api/stop?sid=' + sid); });
</script>
</body>
</html>
"""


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
    args = ap.parse_args(argv)
    IDLE_TTL_S = float(args.idle_ttl)

    # warm the resampler (first scipy call is slow)
    resample_to_16k(np.zeros(8192, dtype=np.float32), 48000)

    paths = resolve_model_paths(args.model_dir)
    print(f"[stateful-live] building patched encoder + TDT sessions (threads={args.threads}) ...", flush=True)
    t0 = time.perf_counter()
    try:
        enc_sess = build_encoder_session(paths.encoder, lookahead_q=16, threads=args.threads,
                                         cache_dir=args.cache_dir, verbose=args.verbose_build)
        tdt = TDTDecoder(paths.model_dir, threads=args.threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
    except Exception as e:  # noqa: BLE001
        print(f"[stateful-live] failed to load models: {e}", file=sys.stderr)
        return 3
    ENGINE["enc_sess"] = enc_sess
    ENGINE["tdt"] = tdt
    print(f"[stateful-live] engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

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
