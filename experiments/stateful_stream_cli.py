#!/usr/bin/env python3
"""Realtime-paced file simulator for the stateful streaming Parakeet encoder.

Feeds a 16 kHz mono WAV through ``StatefulParakeetSession`` (state-cached KV +
conv/subsampling cache + conv/attention lookahead schedule, incremental greedy
TDT) and prints each token the moment it commits, with its audio-clock
timestamp ``[t=...]``.  In realtime mode audio is fed in 10 ms quanta paced to
the wall clock by default; ``--no-realtime`` feeds everything as fast as
possible (tests / parity harness).  No microphone needed.

Examples
--------
    python experiments/stateful_stream_cli.py mic_ptrons.wav
    python experiments/stateful_stream_cli.py mic_ptrons.wav --config U16 --no-realtime
    python experiments/stateful_stream_cli.py clip.wav --no-realtime --norm utterance --json out.json

Notes
-----
* ``--norm running`` (default, causal Welford per-feature stats) is the live
  default.  ``--norm utterance`` reproduces the sweep harness normalization
  (non-causal; audio is buffered until ``finish()``) and is the mode to use
  when comparing transcripts/tokens against
  ``results/combined_stream_eval_sweep_q16.json``.
* ``[t=...]`` is the audio-clock time needed to produce the chunk's mel window
  (``chunk.audio_ready_s``), i.e. when the chunk can commit in a real stream.
  Tokens commit ``(Q+A)*80 ms`` minus their own frame end behind the audio:
  U24 ~2.0-3.2 s, U16 ~1.4-2.6 s.  A token's own audio end time is
  ``(frame+1)*0.08 s`` ("end=").
* The patched encoder is built in memory from
  ``models-native/parakeet06b-v2/encoder.int8.onnx`` (override with
  ``--model-dir`` or ``FROST_STATEFUL_MODEL_DIR``).  Nothing is written to disk
  unless ``--cache-dir`` is given explicitly (~650 MB file).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream.stateful_encoder import (  # noqa: E402
    DEFAULT_CONFIG, DEFAULT_NORMALIZER, N_MELS, SAMPLE_RATE, STREAM_CONFIGS, StatefulParakeetSession,
    get_stream_config,
)


def read_wav_16k(path: str | Path) -> np.ndarray:
    """Read a 16 kHz WAV as mono float32 (first channel if multichannel)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"wav not found: {p}")
    try:
        import soundfile as sf

        x, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001 - stdlib fallback (16-bit PCM WAV)
        with wave.open(str(p), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError(f"unsupported sample width {w.getsampwidth() * 8} bit (need 16-bit PCM or soundfile)")
            sr = w.getframerate()
            ch = w.getnchannels()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            x = raw.reshape(-1, ch) if ch > 1 else raw
    if int(sr) != SAMPLE_RATE:
        raise ValueError(f"{p}: sample rate {sr} Hz, expected 16000 Hz mono")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x[:, 0]
    return np.ascontiguousarray(x.ravel())


def _ms_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 1),
        "p50": round(float(np.median(a)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": round(float(a.max()), 1),
    }


def _s_stats(values_s: list[float]) -> dict:
    if not values_s:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(values_s, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.median(a)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(a.max()), 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Realtime-paced streaming simulator for the state-cached Parakeet-TDT encoder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("wav", help="16 kHz mono WAV file")
    ap.add_argument("--config", default=DEFAULT_CONFIG, choices=sorted(STREAM_CONFIGS),
                    help="streaming config: U24 (best accuracy, default) or U16 (cheaper elbow)")
    ap.add_argument("--no-realtime", action="store_true", help="feed as fast as possible (no sleeping)")
    ap.add_argument("--pace-ms", type=float, default=10.0,
                    help="audio quantum in realtime mode (milliseconds; 10 ms = one mel frame)")
    ap.add_argument("--norm", default=DEFAULT_NORMALIZER, choices=["running", "utterance"],
                    help="normalization: running=causal Welford (live default), utterance=per-utterance parity mode")
    ap.add_argument("--threads", type=int, default=2, help="ORT intra-op threads")
    ap.add_argument("--model-dir", default=None, help="model dir (default: models-native/parakeet06b-v2 or env)")
    ap.add_argument("--cache-dir", default=None,
                    help="optional dir to cache patched encoder ONNX bytes (~650 MB; default: memory only)")
    ap.add_argument("--json", default=None, help="optional path to write summary JSON")
    ap.add_argument("--verbose", action="store_true", help="also print a line per chunk (even when it emits no token)")
    ap.add_argument("--verbose-build", action="store_true", help="print graph build progress")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    cfg = get_stream_config(args.config)
    try:
        x = read_wav_16k(args.wav)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2
    audio_s = len(x) / float(SAMPLE_RATE)

    t_load = time.perf_counter()
    try:
        session = StatefulParakeetSession.from_pretrained(
            config=cfg, normalizer=args.norm, threads=args.threads, model_dir=args.model_dir,
            cache_dir=args.cache_dir, verbose=args.verbose_build)
    except Exception as e:  # noqa: BLE001
        print(f"error: failed to build/load stateful encoder: {e}", file=sys.stderr)
        return 3
    load_s = time.perf_counter() - t_load
    print(f"[load] patched encoder + TDT ready in {load_s:.1f}s", file=sys.stderr, flush=True)
    mode = "fast" if args.no_realtime else "realtime"
    print(f"config={cfg.name} Q={cfg.core_q} A={cfg.lookahead} L={cfg.left_cache} norm={args.norm} "
          f"mode={mode} audio={audio_s:.2f}s samples={len(x)} threads={args.threads} wav={Path(args.wav).name}",
          flush=True)

    chunks: list = []
    tokens: list = []
    session.reset()

    def handle(res) -> None:
        for ch in res.chunks:
            chunks.append(ch)
            tokens.extend(ch.tokens)
            if ch.tokens:
                for ev in ch.tokens:
                    print(f"[t={ch.audio_ready_s:7.2f}s] {ev.piece!r}  frame={ev.frame} end={ev.t_s:6.2f}s "
                          f"lag={max(0.0, ev.lag_s):5.2f}s chunk={ch.chunk} enc={ch.enc_s * 1000:5.0f}ms",
                          flush=True)
            if args.verbose:
                print(f"[t={ch.audio_ready_s:7.2f}s] (chunk {ch.chunk}: core={ch.core} T_new={ch.T_new} "
                      f"cache={ch.cache_len_before}->{ch.cache_len_after} window_mel={ch.window_mel} "
                      f"enc={ch.enc_s * 1000:.0f}ms dec={ch.dec_s * 1000:.0f}ms tokens={len(ch.tokens)})", flush=True)

    t_feed = time.perf_counter()
    if args.no_realtime:
        handle(session.feed_audio(x))
        handle(session.finish())
        wall_s = time.perf_counter() - t_feed
    else:
        step = max(1, int(round(SAMPLE_RATE * args.pace_ms / 1000.0)))
        t0 = time.perf_counter()
        for pos in range(0, len(x), step):
            target = t0 + pos / float(SAMPLE_RATE)
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            handle(session.feed_audio(x[pos:pos + step]))
        # hold the audio clock to the end of the file before flushing the tail
        dt = t0 + audio_s - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
        handle(session.finish())
        wall_s = time.perf_counter() - t0

    # ---- summary -----------------------------------------------------------
    enc_s = float(sum(ch.enc_s for ch in chunks))
    dec_s = float(sum(ch.dec_s for ch in chunks))
    enc_ms = _ms_stats([ch.enc_s * 1000.0 for ch in chunks])
    tot_ms = _ms_stats([(ch.enc_s + ch.dec_s) * 1000.0 for ch in chunks])
    lags = [max(0.0, ev.lag_s) for ev in tokens]
    lag_stats = _s_stats(lags)
    text = session.text
    frames = int(session.encoder.cache_len)
    mel_frames = int(session.encoder.n_mel)
    summary = {
        "wav": str(args.wav),
        "config": cfg.name, "core_q": cfg.core_q, "lookahead": cfg.lookahead, "left_cache": cfg.left_cache,
        "normalizer": args.norm, "mode": mode, "threads": int(args.threads),
        "audio_s": round(audio_s, 4), "samples": int(len(x)),
        "load_s": round(load_s, 2), "feed_wall_s": round(wall_s, 3),
        "mel_frames": mel_frames, "frames": frames, "frames_expected": (mel_frames + 7) // 8,
        "n_chunks": len(chunks), "n_tokens": len(tokens), "n_joins": int(session.tdt.joins),
        "enc_s": round(enc_s, 4), "dec_s": round(dec_s, 4),
        "enc_rtf": round(enc_s / audio_s, 4) if audio_s > 0 else None,
        "dec_rtf": round(dec_s / audio_s, 4) if audio_s > 0 else None,
        "e2e_rtf": round((enc_s + dec_s) / audio_s, 4) if audio_s > 0 else None,
        "wall_rtf": round(wall_s / audio_s, 4) if audio_s > 0 else None,
        "chunk_ms_enc": enc_ms, "chunk_ms_total": tot_ms, "token_lag_s": lag_stats,
        "text": text, "raw": session.raw,
        "tokens": [
            {"index": ev.index, "frame": ev.frame, "token": ev.token, "piece": ev.piece, "t_s": round(ev.t_s, 3),
             "chunk_audio_ready_s": round(ev.chunk_audio_ready_s, 3), "lag_s": round(max(0.0, ev.lag_s), 3),
             "chunk": ev.chunk} for ev in tokens],
        "chunks": [
            {"chunk": ch.chunk, "T_new": ch.T_new, "core": ch.core, "sub_start": ch.sub_start,
             "cache_len_before": ch.cache_len_before, "cache_len_after": ch.cache_len_after,
             "T_total": ch.T_total, "window_start_mel": ch.window_start_mel, "window_end_mel": ch.window_end_mel,
             "window_mel": ch.window_mel, "audio_ready_s": round(ch.audio_ready_s, 3),
             "masked_frac": round(ch.masked_frac, 5), "enc_ms": round(ch.enc_s * 1000.0, 1),
             "dec_ms": round(ch.dec_s * 1000.0, 1), "n_tokens": len(ch.tokens)} for ch in chunks],
    }
    print("-" * 72)
    print(f"text: {text}")
    print(f"tokens={len(tokens)} joins={summary['n_joins']} frames={frames}/{summary['frames_expected']} "
          f"mel_frames={mel_frames} chunks={len(chunks)}")
    print(f"audio={audio_s:.2f}s load={load_s:.1f}s feed_wall={wall_s:.2f}s wall_rtf={summary['wall_rtf']} "
          f"enc_rtf={summary['enc_rtf']} dec_rtf={summary['dec_rtf']} e2e_rtf={summary['e2e_rtf']}")
    print(f"chunk_ms[enc]   mean={enc_ms['mean']} p50={enc_ms['p50']} p95={enc_ms['p95']} max={enc_ms['max']}")
    print(f"chunk_ms[total] mean={tot_ms['mean']} p50={tot_ms['p50']} p95={tot_ms['p95']} max={tot_ms['max']}")
    print(f"token_lag_s     mean={lag_stats['mean']} p50={lag_stats['p50']} p95={lag_stats['p95']} "
          f"max={lag_stats['max']} (n={lag_stats['n']})")
    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"json: {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
