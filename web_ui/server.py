#!/usr/bin/env python3
"""Frost-ASR live web UI server (stdlib only).

Browser mic/file audio --(HTTP POST int16 chunks)--> this server
--(polyphase resample to 16 kHz)--> SSH pipe --> VM live_envad_server
--COMMIT/PROV/FINAL lines--> SSE --> browser captions.

Modes (intra-commit variants):
  off      : text only at pauses (segment-final commits, most accurate)
  gated10  : intra-commits after 10 s continuous speech, LA-3
  gated6   : intra-commits after 6 s continuous speech, LA-3

Backends:
  local06  : Parakeet-TDT-0.6B-v2 int8 on THIS laptop (default, fastest)
  vm110    : Parakeet-110M int8 on the VM over SSH (parked fallback)

Run:  python web_ui/server.py [--port 8000]
Open: http://127.0.0.1:8000
"""
import argparse
import atexit
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]
KEY = str(HOME / ".ssh" / "keshav-dev-vm_key.pem")
HTML = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")
WORKLET_JS = (Path(__file__).resolve().parent / "frost-capture.worklet.js").read_text(encoding="utf-8")

MODES = {
    "off": {"FROST_INTRA": "off"},
    "gated10": {"FROST_INTRA": "on", "FROST_INTRA_MIN_SEG_S": "10", "FROST_INTRA_AGREE": "2"},
    "gated6": {"FROST_INTRA": "on", "FROST_INTRA_MIN_SEG_S": "6", "FROST_INTRA_AGREE": "2"},
}
sessions: dict[str, dict] = {}


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or len(x) == 0:
        return x
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, 16000)
        return resample_poly(x, 16000 // g, sr // g)
    except Exception:  # noqa: BLE001
        n_out = int(round(len(x) * 16000 / sr))
        return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x)


def spawn(mode: str, backend: str = "local06") -> subprocess.Popen:
    if backend == "local06":
        env = {**os.environ, **MODES[mode]}
        return subprocess.Popen(
            [sys.executable, str(ROOT / "experiments/live_local_server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            bufsize=0, cwd=str(ROOT), env=env)
    env = " ".join(f"{k}={v}" for k, v in MODES[mode].items())
    remote = (f"cd ~/frost-asr && {env} PYTHONPATH=$HOME/frost-asr "
              "~/stt-research/venv/bin/python experiments/live_envad_server.py")
    return subprocess.Popen(
        ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "keshav@20.2.88.156", remote],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)


def _now() -> float:
    return time.monotonic()


# ---- prewarm pool: one spare local06/gated6 worker spawned at startup so
# its ~6s model load overlaps idle time (measured: warm checkout 4ms vs
# 6.28s cold spawn→READY). stderr piped; reader thread watches for READY.
POOL_MODE, POOL_BACKEND = "gated6", "local06"
_pool_lock = threading.Lock()
_pool_entry = None       # {"proc", "event", "failed", "spawned_at", "ready_at"}
_pool_refilling = False


def _terminate_proc(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin:
            proc.stdin.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=5)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.terminate()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _pool_reader(entry: dict) -> None:
    proc = entry["proc"]
    assert proc.stderr is not None
    try:
        while True:
            raw = proc.stderr.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("READY"):
                entry["ready_at"] = time.monotonic()
                print(f"[pool] READY pid={proc.pid} "
                      f"spawn_to_ready={entry['ready_at'] - entry['spawned_at']:.2f}s",
                      file=sys.stderr, flush=True)
                entry["event"].set()
            elif line:
                print(f"[pool pid={proc.pid}] {line}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass
    finally:
        if not entry["event"].is_set():
            entry["failed"] = True
            entry["event"].set()


def spawn_pooled() -> dict:
    env = {**os.environ, **MODES[POOL_MODE]}
    entry = {"proc": None, "event": threading.Event(), "failed": False,
             "spawned_at": time.monotonic(), "ready_at": None}
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "experiments/live_local_server.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        bufsize=0, cwd=str(ROOT), env=env)
    entry["proc"] = proc
    print(f"[pool] spawning pid={proc.pid} mode={POOL_MODE} backend={POOL_BACKEND}",
          file=sys.stderr, flush=True)
    threading.Thread(target=_pool_reader, args=(entry,), daemon=True).start()
    return entry


def _refill_worker() -> None:
    global _pool_entry, _pool_refilling
    try:
        entry = spawn_pooled()
    except Exception as e:  # noqa: BLE001
        print(f"[pool] refill spawn failed: {e!r}", file=sys.stderr, flush=True)
        entry = None
    with _pool_lock:
        _pool_refilling = False
        if entry is not None and _pool_entry is None:
            _pool_entry = entry
            entry = None
    if entry is not None:  # pool filled meanwhile: drop surplus worker
        _terminate_proc(entry["proc"])


def refill_pool_async() -> None:
    global _pool_refilling
    with _pool_lock:
        if _pool_entry is not None or _pool_refilling:
            return
        _pool_refilling = True
    threading.Thread(target=_refill_worker, daemon=True).start()


def checkout_pooled(wait_s: float = 60.0):
    """Claim pooled worker; returns (proc, waited_s) or (None, waited_s)."""
    global _pool_entry
    with _pool_lock:
        entry, _pool_entry = _pool_entry, None
    if entry is None:
        return None, 0.0
    t0 = time.monotonic()
    got = entry["event"].wait(wait_s)
    waited = time.monotonic() - t0
    proc = entry["proc"]
    if got and not entry["failed"] and proc.poll() is None:
        refill_pool_async()
        return proc, waited
    _terminate_proc(proc)
    return None, waited


def _pool_atexit() -> None:
    global _pool_entry
    with _pool_lock:
        entry, _pool_entry = _pool_entry, None
    if entry is not None:
        print(f"[pool] atexit terminate pid={entry['proc'].pid}", file=sys.stderr, flush=True)
        _terminate_proc(entry["proc"])


atexit.register(_pool_atexit)


def sweeper() -> None:
    """Reap idle/dead sessions (tab closed without stop, crashed child)."""
    while True:
        time.sleep(5)
        try:
            now = _now()
            for sid, sess in list(sessions.items()):
                proc = sess["proc"]
                idle = now - sess.get("last_seen", now)
                if (proc.poll() is not None and idle > 5) or idle > 600:
                    cleanup(sid)
        except Exception:  # noqa: BLE001 - one bad session must not kill reaping
            pass


def reader(sid: str, q: "queue.Queue", proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    sess = sessions.get(sid)
    done_event = sess.get("done_event") if sess else None
    try:
        _reader_loop(q, proc)
    except Exception:  # noqa: BLE001 - surface failure instead of silent EOF
        import traceback

        traceback.print_exc()
        try:
            q.put_nowait({"type": "error", "text": "reader failed"})
        except queue.Full:
            pass
    finally:
        if done_event is not None:
            done_event.set()
        try:
            q.put_nowait({"type": "done"})
        except queue.Full:
            pass
        cleanup(sid)


def _reader_loop(q: "queue.Queue", proc: subprocess.Popen) -> None:
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("COMMIT"):
            ev = {"type": "commit", "text": line[6:].strip()}
        elif line.startswith("PROV"):
            ev = {"type": "prov", "text": line[4:].strip()}
        elif line.startswith("FINAL"):
            ev = {"type": "final", "text": line[5:].strip()}
        elif line:
            ev = {"type": "log", "text": line}
        else:
            continue
        if ev["type"] in ("prov", "log"):
            try:
                q.put_nowait(ev)  # drop under backlog; commits are sacred
            except queue.Full:
                pass
        else:
            try:
                q.put(ev, timeout=10)
            except queue.Full:
                pass


def cleanup(sid: str) -> None:
    """Pop session and reap its child (idempotent)."""
    sess = sessions.pop(sid, None)
    if sess is None:
        return
    proc = sess["proc"]
    try:
        with sess["lock"]:
            if proc.stdin:
                proc.stdin.close()
    except Exception:  # noqa: BLE001
        pass

    def _reap():
        try:
            proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass

    threading.Thread(target=_reap, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: avoid TCP+thread spawn per POST

    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, *a):  # quiet
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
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
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/frost-capture.worklet.js":
            body = WORKLET_JS.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/events":
            sid = parse_qs(u.query).get("sid", [""])[0]
            sess = sessions.get(sid)
            if sess is None:
                self._json(404, {"error": "no session"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")  # SSE: no length/chunking
            self.end_headers()
            self.close_connection = True
            q = sess["queue"]
            done_event = sess.get("done_event")
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                    except queue.Empty:
                        if done_event is not None and done_event.is_set():
                            break
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                    if ev["type"] == "done":
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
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
        if length < 0 or length > caps.get(u.path, 1 << 20):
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
            mode = req.get("mode", "gated6")
            backend = req.get("backend", "local06")
            if not isinstance(mode, str) or not isinstance(backend, str) \
                    or mode not in MODES or backend not in ("local06", "vm110"):
                self._json(400, {"error": f"bad mode/backend {mode!r}/{backend!r}"})
                return
            if len(sessions) >= 4:
                self._json(429, {"error": "too many sessions"})
                return
            sid = uuid.uuid4().hex[:12]
            prewarmed, pool_wait, proc = False, 0.0, None
            try:
                if (backend, mode) == (POOL_BACKEND, POOL_MODE):
                    proc, pool_wait = checkout_pooled()
                    prewarmed = proc is not None
                if proc is None:
                    proc = spawn(mode, backend)
            except OSError as e:
                self._json(500, {"error": f"spawn failed: {e}"})
                return
            # local06: flush-per-POST (512-sample floor); vm110: VM server
            # BufferedReader.read(10240) re-blocks to 320ms, so keep 5120.
            block = 512 if backend == "local06" else 5120
            q: queue.Queue = queue.Queue(maxsize=512)
            sessions[sid] = {"proc": proc, "queue": q, "buf": np.zeros(0),
                             "lock": threading.Lock(), "block": block, "backend": backend,
                             "stopped": False, "last_seen": _now(),
                             "done_event": threading.Event()}
            threading.Thread(target=reader, args=(sid, q, proc), daemon=True).start()
            self._json(200, {"sid": sid, "mode": mode, "prewarmed": prewarmed,
                             "pool_wait_s": round(pool_wait, 3)})
        elif u.path == "/api/audio":
            sid = qs.get("sid", [""])[0]
            sess = sessions.get(sid)
            if sess is None:
                self._json(404, {"error": "no session"})
                return
            if sess.get("stopped"):
                self._json(409, {"error": "session stopped"})
                return
            try:
                sr = int(qs.get("sr", ["16000"])[0])
            except ValueError:
                self._json(400, {"error": "bad sr"})
                return
            if not (4000 <= sr <= 192000):
                self._json(400, {"error": "sr out of range"})
                return
            sess["last_seen"] = _now()
            if len(body) % 2:
                body = body[:-1]  # odd trailing byte: drop, never crash handler
            x = np.frombuffer(body, dtype=np.int16).astype(np.float64)
            y = resample_to_16k(x, sr)
            with sess["lock"]:
                buf = np.concatenate([sess["buf"], y])
                blk = sess["block"]
                n_out = (len(buf) // blk) * blk
                sess["buf"] = buf[n_out:]
                if n_out and sess["proc"].stdin:
                    out = np.clip(buf[:n_out], -32767, 32767).astype(np.int16)
                    try:
                        sess["proc"].stdin.write(out.tobytes())
                        sess["proc"].stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
            self._json(200, {"sent16k": int(n_out)})
        elif u.path == "/api/stop":
            sid = qs.get("sid", [""])[0]
            sess = sessions.get(sid)
            if sess is not None and sess["proc"].stdin:
                with sess["lock"]:
                    sess["stopped"] = True
                    sess["last_seen"] = _now()
                    rem = sess["buf"]
                    # local06: os.read loop pushes EOF remainder itself — just
                    # close. vm110: zero-pad to a full 5120 block (VM reader
                    # fill-to-n would otherwise wait for EOF anyway).
                    if len(rem) and sess["backend"] != "local06":
                        out = np.clip(np.pad(rem, (0, 5120 - len(rem) % 5120)), -32767, 32767).astype(np.int16)
                        try:
                            sess["proc"].stdin.write(out.tobytes())
                            sess["proc"].stdin.flush()
                        except (BrokenPipeError, OSError, ValueError):
                            pass
                    elif len(rem):
                        try:
                            sess["proc"].stdin.write(
                                np.clip(rem, -32767, 32767).astype(np.int16).tobytes())
                            sess["proc"].stdin.flush()
                        except (BrokenPipeError, OSError, ValueError):
                            pass
                    try:
                        sess["proc"].stdin.close()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
                cleanup(sid)  # pop + reap; SSE queue object survives via captured ref
            self._json(200, {"ok": True})
        else:
            self._json(404, {"error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    # Warm the resampler now (first scipy resample_poly call otherwise stalls
    # the first audio POST by seconds — measured transport audit).
    resample_to_16k(np.zeros(8192), 48000)
    refill_pool_async()  # prewarm default worker during idle time
    threading.Thread(target=sweeper, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Frost-ASR web UI: http://{args.host}:{args.port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
