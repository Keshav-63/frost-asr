#!/usr/bin/env python3
"""Frost-ASR live web UI server (stdlib only).

Browser mic/file audio --(HTTP POST int16 chunks)--> this server
--(polyphase resample to 16 kHz)--> SSH pipe --> VM live_envad_server
--COMMIT/PROV/FINAL lines--> SSE --> browser captions.

Modes (intra-commit variants):
  off      : text only at pauses (segment-final commits, most accurate)
  gated10  : intra-commits after 10 s continuous speech, LA-3 (default)
  gated6   : intra-commits after 6 s continuous speech, LA-3

Backends:
  local06  : Parakeet-TDT-0.6B-v2 int8 on THIS laptop (default, fastest)
  vm110    : Parakeet-110M int8 on the VM over SSH (parked fallback)

Run:  python web_ui/server.py [--port 8000]
Open: http://127.0.0.1:8000
"""
import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]
KEY = str(HOME / ".ssh" / "keshav-dev-vm_key.pem")
HTML = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")

MODES = {
    "off": {"FROST_INTRA": "off"},
    "gated10": {"FROST_INTRA": "on", "FROST_INTRA_MIN_SEG_S": "10", "FROST_INTRA_AGREE": "3"},
    "gated6": {"FROST_INTRA": "on", "FROST_INTRA_MIN_SEG_S": "6", "FROST_INTRA_AGREE": "3"},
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


def reader(sid: str, proc: subprocess.Popen) -> None:
    q = sessions[sid]["queue"]
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("COMMIT"):
            q.put({"type": "commit", "text": line[6:].strip()})
        elif line.startswith("PROV"):
            q.put({"type": "prov", "text": line[4:].strip()})
        elif line.startswith("FINAL"):
            q.put({"type": "final", "text": line[5:].strip()})
        elif line:
            q.put({"type": "log", "text": line})
    q.put({"type": "done"})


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
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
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
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                    if ev["type"] in ("final", "done"):
                        break
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if u.path == "/api/start":
            req = json.loads(body or b"{}")
            mode = req.get("mode", "gated10")
            backend = req.get("backend", "local06")
            if mode not in MODES or backend not in ("local06", "vm110"):
                self._json(400, {"error": f"bad mode/backend {mode!r}/{backend!r}"})
                return
            sid = uuid.uuid4().hex[:12]
            proc = spawn(mode, backend)
            # local06: flush-per-POST (512-sample floor); vm110: VM server
            # BufferedReader.read(10240) re-blocks to 320ms, so keep 5120.
            block = 512 if backend == "local06" else 5120
            sessions[sid] = {"proc": proc, "queue": queue.Queue(), "buf": np.zeros(0),
                             "lock": threading.Lock(), "block": block, "backend": backend}
            threading.Thread(target=reader, args=(sid, proc), daemon=True).start()
            self._json(200, {"sid": sid, "mode": mode})
        elif u.path == "/api/audio":
            sid = qs.get("sid", [""])[0]
            sr = int(qs.get("sr", ["16000"])[0])
            sess = sessions.get(sid)
            if sess is None:
                self._json(404, {"error": "no session"})
                return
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
                    except (BrokenPipeError, OSError):
                        pass
            self._json(200, {"sent16k": int(n_out)})
        elif u.path == "/api/stop":
            sid = qs.get("sid", [""])[0]
            sess = sessions.get(sid)
            if sess is not None and sess["proc"].stdin:
                with sess["lock"]:
                    rem = sess["buf"]
                    # local06: os.read loop pushes EOF remainder itself — just
                    # close. vm110: zero-pad to a full 5120 block (VM reader
                    # fill-to-n would otherwise wait for EOF anyway).
                    if len(rem) and sess["backend"] != "local06":
                        out = np.clip(np.pad(rem, (0, 5120 - len(rem) % 5120)), -32767, 32767).astype(np.int16)
                        try:
                            sess["proc"].stdin.write(out.tobytes())
                            sess["proc"].stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                    elif len(rem):
                        try:
                            sess["proc"].stdin.write(
                                np.clip(rem, -32767, 32767).astype(np.int16).tobytes())
                            sess["proc"].stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                    try:
                        sess["proc"].stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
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
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Frost-ASR web UI: http://{args.host}:{args.port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
