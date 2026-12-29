#!/usr/bin/env python3
"""Localhost Q8/A6 dual-state microphone/file ASR server on port 8766."""
from __future__ import annotations

import argparse
import json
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
from frost.stream.audio_ingest import StreamingResampler16k  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402

UI_DIR = ROOT / "web_ui"
RECENT_SESSIONS: dict[str, tuple[float, "DualLiveSession"]] = {}
RECENT_TTL_S = 30.0
SSE_RECONNECT_GRACE_S = 2.0
_SSE_LOCK = threading.Lock()


def _prune_recent_locked(now: float) -> None:
    expired = [sid for sid, (finished, _) in RECENT_SESSIONS.items()
               if now - finished > RECENT_TTL_S]
    for sid in expired:
        del RECENT_SESSIONS[sid]


def _retain_recent(session: "DualLiveSession") -> None:
    now = time.monotonic()
    with _SSE_LOCK:
        RECENT_SESSIONS[session.sid] = (now, session)
        _prune_recent_locked(now)


def _get_recent(sid: str):
    now = time.monotonic()
    with _SSE_LOCK:
        _prune_recent_locked(now)
        entry = RECENT_SESSIONS.get(sid)
        return entry[1] if entry is not None else None


def _sse_open(session: "DualLiveSession") -> None:
    with _SSE_LOCK:
        session.sse_connections = getattr(session, "sse_connections", 0) + 1
        session.sse_generation = getattr(session, "sse_generation", 0) + 1


def _stop_if_disconnected(session: "DualLiveSession", generation: int) -> None:
    with _SSE_LOCK:
        disconnected = (getattr(session, "sse_connections", 0) == 0
                        and getattr(session, "sse_generation", 0) == generation)
    if disconnected and base._get_active() is session and not session.stop_sent:
        session.request_stop()


def _sse_close(session: "DualLiveSession") -> None:
    with _SSE_LOCK:
        session.sse_connections = max(0, getattr(session, "sse_connections", 1) - 1)
        generation = getattr(session, "sse_generation", 0)
        schedule = session.sse_connections == 0
    if schedule and base._get_active() is session and not session.stop_sent:
        timer = threading.Timer(SSE_RECONNECT_GRACE_S, _stop_if_disconnected, args=(session, generation))
        timer.daemon = True
        timer.start()


def decode_pcm16_mono(pcm: bytes) -> np.ndarray:
    """Decode little-endian PCM16 mono, dropping an odd trailing byte."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    if not pcm:
        return np.zeros((0,), dtype=np.float32)
    return np.ascontiguousarray(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0,
                                dtype=np.float32)


def pcm_to_float32(pcm: bytes, sr: int) -> np.ndarray:
    """Decode little-endian PCM16, dropping an odd trailing byte, and resample offline."""
    samples = decode_pcm16_mono(pcm)
    if samples.size == 0 or int(sr) == se.SAMPLE_RATE:
        return samples
    return np.ascontiguousarray(base.resample_to_16k(samples, int(sr)), dtype=np.float32)


LIVE_MODE_SPECS: dict[str, dict] = {
    "Q8A6_dual_preview": dict(chunk0_a=6, norm_q=8, norm_a=6, eos_mode="off",
                              norm_label="running_aligned_Q8_A6"),
    "Q8H8_N8_16_P3Z":    dict(chunk0_a=8, norm_q=8, norm_a=16, eos_mode="p3z",
                              norm_label="running_aligned_Q8_A16_c0A8"),
    "Q8H14_N8_16_P3Z":   dict(chunk0_a=16, norm_q=8, norm_a=16, eos_mode="p3z",
                              norm_label="running_aligned_Q8_A16_c0A16"),
    "Q8A6_DEVL_utt":     dict(chunk0_a=6, norm_q=8, norm_a=6, eos_mode="always",
                              norm_label="running_aligned_Q8_A6_eos_utt"),
}
DEFAULT_LIVE_CONFIG = "Q8A6_dual_preview"


def dual_resolve_start_request(req: dict):
    """Validate dual-state start contract against the supported frozen modes."""
    if not isinstance(req, dict):
        return "json object required", None
    name = str(req.get("config", DEFAULT_LIVE_CONFIG))
    spec = LIVE_MODE_SPECS.get(name)
    if spec is None:
        return f"unsupported config {name!r}; choose from {sorted(LIVE_MODE_SPECS)}", None
    cfg = SimpleNamespace(name=name, **spec)
    provisional = {"requested": True, "enabled": True, "active": True,
                   "config": "A6_same_encoder", "reason": None}
    return None, {"cfg": cfg, "normalizer": "running",
                  "provisional": provisional, "final_pass": spec["eos_mode"]}


class DualLiveSession(base.LiveSession):
    """One live utterance using the same model for stable and preview output."""

    def _worker(self) -> None:
        t_wall0 = time.monotonic()
        try:
            mode_name = str(getattr(self.cfg, "name", DEFAULT_LIVE_CONFIG))
            spec = LIVE_MODE_SPECS.get(mode_name, LIVE_MODE_SPECS[DEFAULT_LIVE_CONFIG])
            c0a = int(spec["chunk0_a"])
            nq, na = int(spec["norm_q"]), int(spec["norm_a"])
            eos_mode = str(spec["eos_mode"])
            encoder = e1a.LookaheadEncoder(
                base.ENGINE["enc_sess"], core_q=8, lookahead=6,
                left_cache=s3.BASELINE_L, cache_window=s3.BASELINE_W,
                mask_mode="chunk_full", hide_lookahead_keys=False,
                use_iobinding=True, conv_halo="mean",
                chunk0_lookahead=(c0a if c0a != 6 else None),
                chunk0_conv_halo=("mean" if c0a != 6 else None))
            tdt = se.IncrementalTDT(base.ENGINE["tdt"], collect_join_stats=True)
            recorder = s3.JoinStatsRecorder()
            recorder.install(tdt)
            stream = DualStateEventStream(tdt, recorder, self.sid)
            mel = se.StreamingLogMel()
            normalizer = se.RunningNormalizer()
            normalizer.set_encoder_geometry(nq, na)
            raw_chunks: list[np.ndarray] = []
            self.events.put({
                "event_type": "started", "sid": self.sid, "config": mode_name,
                "normalizer": spec["norm_label"], "preview": "revisable_A6_same_encoder",
                "eos_mode": eos_mode,
                "alignment_clock": "model_clock", "graph_opts": list(encoder.graph_opts),
            })

            def emit(chunks, *, terminal=False):
                events = stream.process(
                    chunks, event_wall_s=time.monotonic() - t_wall0,
                    t_expected=int(encoder.T_expected) if terminal else None,
                    clock=lambda: time.monotonic() - t_wall0)
                for event in events:
                    self.events.put(s3.to_jsonable(event))

            resampler: StreamingResampler16k | None = None

            def feed_samples(samples: np.ndarray) -> None:
                for offset in range(0, len(samples), 1600):
                    raw = mel.process(samples[offset:offset + 1600])
                    if eos_mode != "off" and raw.shape[1]:
                        raw_chunks.append(np.ascontiguousarray(raw, dtype=np.float32))
                    normalized = normalizer.update(raw)
                    emit(encoder.feed_mel(normalized))

            while True:
                item = self.audio_q.get()
                if item is None:
                    break
                pcm, sr = item
                samples = decode_pcm16_mono(pcm)
                if samples.size == 0:
                    continue
                sr_int = int(sr)
                if sr_int != se.SAMPLE_RATE:
                    if resampler is None or resampler.sr_in != sr_int:
                        if resampler is not None:
                            feed_samples(resampler.flush())
                        resampler = StreamingResampler16k(sr_int, target_sr=se.SAMPLE_RATE)
                    samples = resampler.process(samples)
                elif resampler is not None:
                    feed_samples(resampler.flush())
                    resampler = None
                feed_samples(samples)

            if resampler is not None:
                feed_samples(resampler.flush())
            tail = mel.flush()
            if tail.shape[1]:
                if eos_mode != "off":
                    raw_chunks.append(np.ascontiguousarray(tail, dtype=np.float32))
                emit(encoder.feed_mel(normalizer.update(tail)))
            normalized_tail = normalizer.flush()
            if normalized_tail.shape[1]:
                emit(encoder.feed_mel(normalized_tail))
            emit(encoder.finish(), terminal=True)
            final_events = stream.finish(
                event_wall_s=time.monotonic() - t_wall0, t_expected=int(encoder.T_expected))
            eos_refine_s = 0.0
            eos_refined = False
            if eos_mode != "off" and raw_chunks:
                raw_full = np.ascontiguousarray(np.concatenate(raw_chunks, axis=1), dtype=np.float32)
                should_refine = (eos_mode == "always")
                if eos_mode == "p3z":
                    det = se.CollapseDetector()
                    for ch in stream.chunks:
                        lo = int(ch.pos_core)
                        hi = min(int(raw_full.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
                        ch.raw_mel_max = float(np.max(raw_full[:, lo:hi])) if hi > lo else None
                        det.update(ch)
                    det.finish(stream.chunks)
                    should_refine = det.alert is not None
                if should_refine:
                    t_ref0 = time.perf_counter()
                    u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw_full), dtype=np.float32)
                    frames = se.single_shot_encode(base.ENGINE["enc_sess"], u_mel)
                    ref_text, _joins, ref_trace = se.batch_tdt(
                        base.ENGINE["tdt"], frames, return_trace=True)
                    eos_refine_s = time.perf_counter() - t_ref0
                    eos_refined = True
                    if final_events:
                        final_events[-1]["text"] = str(ref_text)
                        final_events[-1]["visible_text"] = str(ref_text)
                        final_events[-1]["final_token_count"] = len(ref_trace)
                        final_events[-1]["text_source"] = "eos_single_shot_utt"
            audio_s = float(encoder.n_mel) / 100.0
            enc_s = sum(float(chunk.enc_s) for chunk in stream.chunks)
            dec_s = sum(float(chunk.dec_s) for chunk in stream.chunks)
            compute_s = enc_s + dec_s + float(stream.preview_decode_s) + eos_refine_s
            resampler_stats = resampler.stats() if resampler is not None else {
                "backend": "passthrough", "sr_in": se.SAMPLE_RATE, "target_sr": se.SAMPLE_RATE,
                "warnings": [],
            }
            for event in final_events:
                event["stats"] = {
                    "audio_s": round(audio_s, 3),
                    "wall_s": round(time.monotonic() - t_wall0, 3),
                    "chunks": len(stream.chunks), "tokens": len(tdt.trace),
                    "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
                    "preview_decode_s": round(float(stream.preview_decode_s), 6),
                    "eos_refine_s": round(eos_refine_s, 6),
                    "eos_refined": eos_refined,
                    "compute_rtf": round(compute_s / audio_s, 6) if audio_s > 0 else None,
                    "alignment_clock": "model_clock",
                    "resampler": resampler_stats,
                }
                self.events.put(s3.to_jsonable(event))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.events.put({"event_type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            self.events.put({"event_type": "done"})
            self.events.close()
            _retain_recent(self)
            base._drop_active(self.sid)


class DualHandler(base.Handler):
    """Existing HTTP/SSE lifecycle plus the focused static UI assets."""

    def _stream_events(self, session: DualLiveSession) -> None:
        _sse_open(session)
        try:
            while True:
                event, closed = session.events.get(timeout=15.0)
                if event is None:
                    if closed:
                        break
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if event.get("event_type") == "done" or event.get("type") == "done":
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            _sse_close(session)

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse

        path = urlparse(self.path).path
        if path == "/api/events":
            if not self._host_ok():
                self._json(403, {"error": "bad host"})
                return
            sid = parse_qs(urlparse(self.path).query).get("sid", [""])[0]
            session = base._get_active()
            if session is None or session.sid != sid:
                session = _get_recent(sid)
            if session is None:
                self._json(404, {"error": "no such active or recent session"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._stream_events(session)
            return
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
    global DEFAULT_LIVE_CONFIG
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--idle-ttl", type=float, default=60.0)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--config", choices=tuple(LIVE_MODE_SPECS.keys()), default=DEFAULT_LIVE_CONFIG,
                    help="default start config when request omits config")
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

            DEFAULT_LIVE_CONFIG = str(args.config)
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
