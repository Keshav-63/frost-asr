#!/usr/bin/env python3
"""Localhost Q8/A6 dual-state microphone/file ASR server on port 8766."""
from __future__ import annotations

import argparse
import sys
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import stateful_live_server as base  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402

UI_DIR = ROOT / "web_ui"


def pcm_to_float32(pcm: bytes, sr: int) -> np.ndarray:
    """Decode little-endian PCM16, dropping an odd trailing byte, and resample."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    if not pcm:
        return np.zeros((0,), dtype=np.float32)
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if int(sr) != se.SAMPLE_RATE:
        samples = np.asarray(base.resample_to_16k(samples, int(sr)), dtype=np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def dual_resolve_start_request(req: dict):
    """Fixed Q8/A6 start contract; no experimental geometry or final-pass options."""
    if not isinstance(req, dict):
        return "json object required", None
    if req.get("config", "Q8A6_dual_preview") != "Q8A6_dual_preview":
        return "only Q8A6_dual_preview is supported by this server", None
    cfg = SimpleNamespace(name="Q8A6_dual_preview")
    provisional = {"requested": True, "enabled": True, "active": True,
                   "config": "A6_same_encoder", "reason": None}
    return None, {"cfg": cfg, "normalizer": "running",
                  "provisional": provisional, "final_pass": "off"}


class DualLiveSession(base.LiveSession):
    """One live utterance using the same model for stable and preview output."""

    def _worker(self) -> None:
        t_wall0 = time.monotonic()
        try:
            encoder = e1a.LookaheadEncoder(
                base.ENGINE["enc_sess"], core_q=8, lookahead=6,
                left_cache=s3.BASELINE_L, cache_window=s3.BASELINE_W,
                mask_mode="chunk_full", hide_lookahead_keys=False,
                use_iobinding=True, conv_halo="mean")
            tdt = se.IncrementalTDT(base.ENGINE["tdt"], collect_join_stats=True)
            recorder = s3.JoinStatsRecorder()
            recorder.install(tdt)
            stream = DualStateEventStream(tdt, recorder, self.sid)
            mel = se.StreamingLogMel()
            normalizer = se.RunningNormalizer()
            normalizer.set_encoder_geometry(8, 6)
            self.events.put({
                "event_type": "started", "sid": self.sid, "config": "Q8A6_dual_preview",
                "normalizer": "running_aligned_Q8_A6", "preview": "revisable_A6_same_encoder",
                "alignment_clock": "model_clock", "graph_opts": list(encoder.graph_opts),
            })

            def emit(chunks):
                events = stream.process(
                    chunks, event_wall_s=time.monotonic() - t_wall0,
                    t_expected=int(encoder.T_expected),
                    clock=lambda: time.monotonic() - t_wall0)
                for event in events:
                    self.events.put(s3.to_jsonable(event))

            while True:
                item = self.audio_q.get()
                if item is None:
                    break
                pcm, sr = item
                samples = pcm_to_float32(pcm, int(sr))
                for offset in range(0, len(samples), 1600):
                    raw = mel.process(samples[offset:offset + 1600])
                    normalized = normalizer.update(raw)
                    emit(encoder.feed_mel(normalized))

            tail = mel.flush()
            if tail.shape[1]:
                emit(encoder.feed_mel(normalizer.update(tail)))
            normalized_tail = normalizer.flush()
            if normalized_tail.shape[1]:
                emit(encoder.feed_mel(normalized_tail))
            emit(encoder.finish())
            final_events = stream.finish(
                event_wall_s=time.monotonic() - t_wall0, t_expected=int(encoder.T_expected))
            audio_s = float(encoder.n_mel) / 100.0
            enc_s = sum(float(chunk.enc_s) for chunk in stream.chunks)
            dec_s = sum(float(chunk.dec_s) for chunk in stream.chunks)
            compute_s = enc_s + dec_s + float(stream.preview_decode_s)
            for event in final_events:
                event["stats"] = {
                    "audio_s": round(audio_s, 3),
                    "wall_s": round(time.monotonic() - t_wall0, 3),
                    "chunks": len(stream.chunks), "tokens": len(tdt.trace),
                    "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
                    "preview_decode_s": round(float(stream.preview_decode_s), 6),
                    "compute_rtf": round(compute_s / audio_s, 6) if audio_s > 0 else None,
                    "alignment_clock": "model_clock",
                }
                self.events.put(s3.to_jsonable(event))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.events.put({"event_type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            base._drop_active(self.sid)
            self.events.put({"event_type": "done"})
            self.events.close()


class DualHandler(base.Handler):
    """Existing HTTP/SSE lifecycle plus the focused static UI assets."""

    def do_GET(self):
        from urllib.parse import urlparse

        path = urlparse(self.path).path
        if path == "/favicon.ico":
            if not self._host_ok():
                self._json(403, {"error": "bad host"})
                return
            self.send_response(204)
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return
        if path in ("/dual_state_live.css", "/dual_state_live.js"):
            if not self._host_ok():
                self._json(403, {"error": "bad host"})
                return
            file = UI_DIR / path.rsplit("/", 1)[-1]
            if file.exists():
                body = file.read_bytes()
                content_type = ("text/css; charset=utf-8" if file.suffix == ".css"
                                else "application/javascript; charset=utf-8")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--idle-ttl", type=float, default=60.0)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--no-high-priority", action="store_true")
    args = ap.parse_args(argv)
    if int(args.threads) != 2:
        print("dual-live: exactly two ORT threads are required", file=sys.stderr)
        return 2
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("dual-live: only loopback hosts are supported", file=sys.stderr)
        return 2
    if args.cache_dir is not None:
        print("dual-live: graph construction is memory-only; omit --cache-dir", file=sys.stderr)
        return 2

    base.IDLE_TTL_S = float(args.idle_ttl)
    base.ENGINE["priority"] = base.set_high_priority(not args.no_high_priority)
    base.resample_to_16k(np.zeros(8192, dtype=np.float32), 48000)
    paths = se.resolve_model_paths(args.model_dir)
    stop_evt = threading.Event()
    try:
        with e1a.HeavyLock(verbose=True):
            t0 = time.perf_counter()
            base.ENGINE["enc_sess"] = se.build_encoder_session(
                paths.encoder, lookahead_q=8, threads=2, cache_dir=args.cache_dir,
                verbose=args.verbose_build, graph_opts=s3.GRAPH_OPTS)
            base.ENGINE["tdt"] = se.TDTDecoder(paths.model_dir, threads=2)
            print(f"[dual-live] engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

            base.LiveSession = DualLiveSession
            base.resolve_start_request = dual_resolve_start_request
            DualHandler.page_html = ((UI_DIR / "dual_state_live.html").read_bytes()
                                     if (UI_DIR / "dual_state_live.html").exists()
                                     else b"<html><body>Frost dual-state live</body></html>")
            DualHandler.worklet_js = ((base.WORKLET_PATH).read_bytes()
                                      if base.WORKLET_PATH.exists() else b"")
            threading.Thread(target=base.sweeper, args=(stop_evt,), daemon=True).start()
            server = ThreadingHTTPServer((args.host, args.port), DualHandler)
            server.daemon_threads = True
            print(f"[dual-live] open http://{args.host}:{args.port}/ (Ctrl+C to stop)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                stop_evt.set()
                base._shutdown_active()
                server.server_close()
    except Exception as exc:  # noqa: BLE001
        print(f"[dual-live] failed to start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
