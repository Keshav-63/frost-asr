#!/usr/bin/env python3
"""Reproducibility pack: rerun the 5 key FROST-ASR solo benches sequentially.

Run this ONLY on an idle machine. The benches are timing-sensitive (wall
times, commit lag); a contended/swarm machine invalidates them. The script
samples CPU load before starting (and before each bench) and REFUSES to
run (exit 3, warning on stderr) if the load is high, unless --force.

The 5 benches, strictly sequentially (no parallelism anywhere here):

  1. Monsoon20 offline 0.6B WER
     sherpa OfflineRecognizer (Parakeet-TDT-0.6B-v2 int8) over the first
     20 sorted Monsoon wavs vs refs.json. Mirrors
     experiments/bench_parakeet06b_local.py (same decode parameters).
     Historical: WER 0.0680 / CER 0.0276, wall ~20.7 s
     (results/parakeet06b_v2_local.json).
     Also decodes testing_video + mic_laptop offline with the same
     recognizer: those same-model texts are the streaming-tax references
     for benches 2-4 (no human verbatim ref exists for either file).

  2. TV session gated6 WER/lag
     testing_video_english_16k.wav through FrostASR.from_en_vad_transducer
     with intra_commit=True, intra_min_seg_s=6.0, intra_agree=3,
     intra_guard_s=1.28 (the gated6_la3 config of
     experiments/bench_parakeet06b_session.py), pushed in 5120-sample
     chunks. WER/CER vs the bench-1 offline TV text; commit lag =
     fed_s - event.end_time_s for committed events seen during push_audio.
     Historical vs-offline: WER 0.0809 / CER 0.0469, 11 commits
     (results/testing_video_intra_grid.json, gated6_g128_la3_DEFAULT).

  3. TV intra-off WER
     Same TV session with intra_commit=False.
     Historical vs-offline: WER 0.0636 / CER 0.0337, 3 commits
     (results/testing_video_intra_grid.json, "off").

  4. mic_laptop session WER vs offline ref
     mic_laptop.wav through the same Frost session (default gated6_la3,
     --mic-mode off for intra-off), WER/CER vs the bench-1 offline mic
     text. No historical session number exists; that is the point of
     re-measuring it solo.

  5. Web smoke local06 15s
     Spawns web_ui/server.py (backend=local06, mode=gated6, the web UI
     defaults), POSTs the first --web-smoke-seconds (15) of the TV wav to
     /api/audio, stops, and collects the SSE /api/events stream.
     PASS = a FINAL event with >=3 words before timeout. The spawned
     server is always terminated afterwards.

Each bench writes an atomic JSON checkpoint into --out-dir as soon as it
finishes (benchN_<name>.json), and summary.json is rewritten after every
bench, so a load-abort or crash mid-pack leaves usable evidence.
With --resume, benches whose checkpoint already exists in --out-dir with
status ok/pass are skipped and reused.

Heavy deps (numpy, scipy, sherpa_onnx) and the frost package are imported
lazily inside the bench functions, after the load check, so --help and
--dry-run work on a bare stdlib machine. Default paths point at the
author's laptop layout (repo C:\\Users\\Keshav suthar\\Desktop\\frost-asr,
Monsoon bench under %LOCALAPPDATA%\\Temp\\opencode\\monsoon); every path
is overridable on the command line.

Exit codes: 0 = all selected benches ok/pass, 1 = a bench errored/failed,
3 = refused/aborted due to high load. (argparse uses 2.)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import wave
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TEMP_OPENCODE = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "Temp" / "opencode"

BENCH_NAMES = {
    1: "monsoon20_offline_0.6b_wer",
    2: "tv_session_gated6_wer_lag",
    3: "tv_session_intra_off_wer",
    4: "mic_laptop_session_wer_vs_offline",
    5: "web_smoke_local06_15s",
}

# Historical reference values (for deviation reporting only; never asserted).
EXPECTED = {
    1: {"wer": 0.0680, "cer": 0.0276,
        "source": "results/parakeet06b_v2_local.json"},
    2: {"wer_vs_offline": 0.0809, "cer_vs_offline": 0.0469, "n_commits": 11,
        "source": "results/testing_video_intra_grid.json (gated6_g128_la3_DEFAULT)"},
    3: {"wer_vs_offline": 0.0636, "cer_vs_offline": 0.0337, "n_commits": 3,
        "source": "results/testing_video_intra_grid.json (off)"},
    4: None,  # no historical mic_laptop *session* number; see bench 1 offline text
    5: None,  # pass/fail smoke, no historical numeric target
}


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def write_checkpoint(path: Path, payload: dict) -> None:
    """Atomic JSON write (tmp file + replace) so a crash never leaves a torn checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------
# Idle / load gate
# --------------------------------------------------------------------------

class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]


def _win_cpu_busy_pct(sample_s: float):
    """CPU busy % sampled over sample_s via GetSystemTimes (win32 has no loadavg)."""
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    def totals():
        idle, kern, user = _FILETIME(), _FILETIME(), _FILETIME()
        if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
            return None
        conv = lambda ft: (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return conv(idle), conv(kern), conv(user)
    t0 = totals()
    if t0 is None:
        return None
    time.sleep(max(0.05, sample_s))
    t1 = totals()
    if t1 is None:
        return None
    idle_d = t1[0] - t0[0]
    total_d = (t1[1] - t0[1]) + (t1[2] - t0[2])  # kernel time includes idle
    if total_d <= 0:
        return None
    return round(100.0 * (1.0 - idle_d / total_d), 1)


def load_snapshot(sample_s: float, max_load_ratio: float, max_cpu_pct: float) -> dict:
    """One-shot idle measurement. POSIX: 1-min loadavg / cores. Windows: sampled CPU busy %."""
    cpus = os.cpu_count() or 1
    snap = {"sampled_s": sample_s, "cpu_count": cpus,
            "max_load_ratio": max_load_ratio, "max_cpu_pct": max_cpu_pct}
    high = False
    if hasattr(os, "getloadavg"):
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = None
        snap["loadavg_1m"] = round(load1, 3) if load1 is not None else None
        snap["load_ratio"] = round(load1 / cpus, 3) if load1 is not None else None
        snap["kind"] = "posix_loadavg"
        high = load1 is not None and (load1 / cpus) > max_load_ratio
    elif sys.platform.startswith("win"):
        snap["loadavg_1m"] = None
        snap["load_ratio"] = None
        snap["kind"] = "windows_cpu_busy_pct (no loadavg on win32)"
        busy = _win_cpu_busy_pct(sample_s)
        snap["cpu_busy_pct"] = busy
        high = busy is not None and busy > max_cpu_pct
    else:  # pragma: no cover - exotic platform
        snap["kind"] = "unknown-platform-check-skipped"
    snap["high"] = bool(high)
    return snap


def refuse_if_loaded(snap: dict, force: bool, where: str) -> bool:
    """Print a loud warning and return True if the machine is too busy to trust timings."""
    if not snap.get("high"):
        return False
    print(f"WARNING: machine is BUSY ({where}); timings would be invalid. {snap}", file=sys.stderr, flush=True)
    if force:
        print("WARNING: --force given; proceeding anyway (results NOT solo-valid).", file=sys.stderr, flush=True)
        return False
    print("REFUSING to run: load is high. Wait for an idle machine, or pass --force to override.",
          file=sys.stderr, flush=True)
    return True


# --------------------------------------------------------------------------
# Audio / decode helpers (lazy heavy imports; logic mirrors the original benches)
# --------------------------------------------------------------------------

def read16(path: Path):
    """Read a wav as float32 mono 16 kHz. Mirrors bench_parakeet06b_local.read16."""
    import numpy as np

    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        try:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(sr, 16000)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        except Exception:  # noqa: BLE001 - scipy optional; linear fallback (mic_client.py does the same)
            n_out = int(round(len(x) * 16000 / sr))
            x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
    return x


def _syspath(repo: Path) -> None:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def make_offline_recognizer(args, repo: Path):
    _syspath(repo)
    import sherpa_onnx

    m = Path(args.model_dir)
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(m / "tokens.txt"), encoder=str(m / "encoder.int8.onnx"),
        decoder=str(m / "decoder.int8.onnx"), joiner=str(m / "joiner.int8.onnx"),
        num_threads=args.threads, decoding_method="greedy_search", provider="cpu",
        sample_rate=16000, feature_dim=128, model_type="nemo_transducer")


def offline_decode(rec, path: Path) -> tuple[str, float]:
    x = read16(Path(path))
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    return s.result.text.strip(), len(x) / 16000.0


def _percentile(sorted_vals: list[float], frac: float):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(round(frac * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 3)


def run_session(args, repo: Path, wav_path: Path, *, intra_commit: bool,
                intra_min_seg_s: float = 6.0, intra_agree: int = 3,
                intra_guard_s: float = 1.28):
    """One FrostASR VAD-segment session over a wav, 5120-sample pushes.

    Lag collection mirrors bench_parakeet06b_session.py: committed events
    observed during push_audio only (finalize() returns no event list, so
    commits landing inside finalize are not enumerated — see checkpoint).
    """
    _syspath(repo)
    from frost import FrostASR

    m = Path(args.model_dir)
    eng = FrostASR.from_en_vad_transducer(
        str(m / "encoder.int8.onnx"), str(m / "decoder.int8.onnx"),
        str(m / "joiner.int8.onnx"), str(m / "tokens.txt"),
        str(args.vad), threads=args.threads,
        intra_commit=intra_commit, intra_min_seg_s=intra_min_seg_s,
        intra_agree=intra_agree, intra_guard_s=intra_guard_s)
    x = read16(Path(wav_path))
    sess = eng.create_session()
    lags: list[float] = []
    commit_texts: list[str] = []
    fed = 0
    t0 = time.time()
    try:
        for i in range(0, len(x), 5120):
            piece = x[i:i + 5120]
            fed += len(piece)
            for ev in sess.push_audio(piece, 16000):
                if ev.stability == "committed":
                    commit_texts.append(ev.text)
                    if ev.end_time_s is not None:
                        lags.append(fed / 16000.0 - ev.end_time_s)
        final = sess.finalize()
        wall = time.time() - t0
        text = final.committed_text
        metrics = final.metrics
        mtr = {"audio_duration_s": round(float(metrics.audio_duration_s), 3),
               "compute_time_s": round(float(metrics.compute_time_s), 3)}
        if metrics.audio_duration_s > 0:
            mtr["rtf"] = round(float(metrics.compute_time_s) / float(metrics.audio_duration_s), 4)
    finally:
        del eng
        gc.collect()
    lags_sorted = sorted(lags)
    lag = {"n": len(lags_sorted),
           # p50 via the original bench's sorted[n//2] convention:
           "p50": round(lags_sorted[len(lags_sorted) // 2], 3) if lags_sorted else None,
           "p95": _percentile(lags_sorted, 0.95),
           "max": round(lags_sorted[-1], 3) if lags_sorted else None,
           "lags_s": [round(v, 3) for v in lags]}
    return {"text": text, "wall_s": round(wall, 2), "audio_s": round(len(x) / 16000.0, 2),
            "lag": lag, "commit_texts_push": commit_texts, "session_metrics": mtr}


# --------------------------------------------------------------------------
# Offline references for benches 2-4 (same-model whole-file decodes)
# --------------------------------------------------------------------------

_OFFLINE_REF_CACHE: dict[str, str] = {}


def offline_ref(args, repo: Path, key: str, wav_path: Path, out_dir: Path) -> tuple[str, str]:
    """Return (text, provenance). Order: in-memory cache -> bench1 checkpoint in
    out_dir (--resume / --only subsets) -> fresh ephemeral offline decode."""
    if key in _OFFLINE_REF_CACHE:
        return _OFFLINE_REF_CACHE[key], "computed this run (bench 1 recognizer)"
    ckpt = out_dir / f"bench1_{BENCH_NAMES[1]}.json"
    if ckpt.exists():
        try:
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            refs = (data.get("metrics") or {}).get("offline_refs") or {}
            if key in refs and refs[key]:
                _OFFLINE_REF_CACHE[key] = refs[key]
                return refs[key], f"bench1 checkpoint {ckpt}"
        except Exception:  # noqa: BLE001 - stale/corrupt checkpoint: recompute
            pass
    rec = make_offline_recognizer(args, repo)
    try:
        text, _dur = offline_decode(rec, Path(wav_path))
    finally:
        del rec
        gc.collect()
    _OFFLINE_REF_CACHE[key] = text
    return text, "computed on demand (ephemeral offline recognizer)"


# --------------------------------------------------------------------------
# The 5 benches. Each returns a metrics dict; main() wraps it in a checkpoint.
# --------------------------------------------------------------------------

def bench1_monsoon20_offline(args, repo: Path, out_dir: Path) -> dict:
    _syspath(repo)
    from frost.wer import corpus_cer, corpus_wer

    base = Path(args.monsoon_dir)
    refs_path = base / "refs.json"
    refs = {r["id"]: r["text"] for r in json.loads(refs_path.read_text(encoding="utf-8-sig"))}
    wavs = sorted(base.glob("*.wav"))[:20]
    if len(wavs) < 20:
        raise FileNotFoundError(f"Monsoon20 needs 20 wavs in {base}, found {len(wavs)}")
    rec = make_offline_recognizer(args, repo)
    hyps, rlist, per_clip = [], [], []
    t0 = time.time()
    try:
        for wav in wavs:
            hyp, dur = offline_decode(rec, wav)
            ref = refs.get(wav.stem, "")
            hyps.append(hyp)
            rlist.append(ref)
            per_clip.append({"id": wav.stem, "duration_s": round(dur, 2),
                             "ref": ref, "hyp": hyp, "ref_missing": wav.stem not in refs})
        # Same-model offline refs for benches 2-4 (bench_parakeet06b_local.py
        # decodes exactly these two files right after Monsoon20).
        tv_text, tv_dur = offline_decode(rec, Path(args.tv_wav))
        mic_text, mic_dur = offline_decode(rec, Path(args.mic_wav))
    finally:
        del rec
        gc.collect()
    wall = time.time() - t0
    _OFFLINE_REF_CACHE["tv"] = tv_text
    _OFFLINE_REF_CACHE["mic"] = mic_text
    return {
        "n_clips": len(wavs),
        "wer": round(corpus_wer(rlist, hyps), 4),
        "cer": round(corpus_cer(rlist, hyps), 4),
        "wall_s": round(wall, 2),
        "n_missing_refs": sum(1 for c in per_clip if c["ref_missing"]),
        "per_clip": per_clip,
        "offline_refs": {
            "tv": {"text": tv_text, "duration_s": round(tv_dur, 2), "wav": str(args.tv_wav)},
            "mic": {"text": mic_text, "duration_s": round(mic_dur, 2), "wav": str(args.mic_wav)},
        },
        "note": "offline_refs are same-model whole-file decodes (streaming-tax references for benches 2-4).",
    }


def bench2_tv_gated6(args, repo: Path, out_dir: Path) -> dict:
    _syspath(repo)
    from frost.wer import cer, wer

    ref, prov = offline_ref(args, repo, "tv", Path(args.tv_wav), out_dir)
    r = run_session(args, repo, Path(args.tv_wav), intra_commit=True,
                    intra_min_seg_s=6.0, intra_agree=3, intra_guard_s=1.28)
    return {
        "config": {"intra_commit": True, "intra_min_seg_s": 6.0, "intra_agree": 3,
                   "intra_guard_s": 1.28, "chunk_samples": 5120},
        "wer_vs_offline": round(wer(ref, r["text"]), 4),
        "cer_vs_offline": round(cer(ref, r["text"]), 4),
        "lag": r["lag"],
        "n_commits": len(r["commit_texts_push"]),
        "wall_s": r["wall_s"], "audio_s": r["audio_s"],
        "session_metrics": r["session_metrics"],
        "commit_texts_push": r["commit_texts_push"],
        "hypothesis": r["text"],
        "offline_ref": ref, "offline_ref_provenance": prov,
        "note": "n_commits/lag count committed events observed during push_audio; "
                "commits landing inside finalize() are not enumerated by FinalResult.",
    }


def bench3_tv_intra_off(args, repo: Path, out_dir: Path) -> dict:
    _syspath(repo)
    from frost.wer import cer, wer

    ref, prov = offline_ref(args, repo, "tv", Path(args.tv_wav), out_dir)
    r = run_session(args, repo, Path(args.tv_wav), intra_commit=False,
                    intra_min_seg_s=6.0, intra_agree=3, intra_guard_s=1.28)
    return {
        "config": {"intra_commit": False, "intra_min_seg_s": 6.0, "intra_agree": 3,
                   "intra_guard_s": 1.28, "chunk_samples": 5120},
        "wer_vs_offline": round(wer(ref, r["text"]), 4),
        "cer_vs_offline": round(cer(ref, r["text"]), 4),
        "lag": r["lag"],
        "n_commits": len(r["commit_texts_push"]),
        "wall_s": r["wall_s"], "audio_s": r["audio_s"],
        "session_metrics": r["session_metrics"],
        "commit_texts_push": r["commit_texts_push"],
        "hypothesis": r["text"],
        "offline_ref": ref, "offline_ref_provenance": prov,
        "note": "n_commits/lag count committed events observed during push_audio; "
                "commits landing inside finalize() are not enumerated by FinalResult.",
    }


def bench4_mic_session(args, repo: Path, out_dir: Path) -> dict:
    _syspath(repo)
    from frost.wer import cer, wer

    gated = args.mic_mode == "gated6"
    ref, prov = offline_ref(args, repo, "mic", Path(args.mic_wav), out_dir)
    r = run_session(args, repo, Path(args.mic_wav), intra_commit=gated,
                    intra_min_seg_s=6.0, intra_agree=3, intra_guard_s=1.28)
    return {
        "config": {"mode": args.mic_mode, "intra_commit": gated,
                   "intra_min_seg_s": 6.0, "intra_agree": 3, "intra_guard_s": 1.28,
                   "chunk_samples": 5120},
        "wer_vs_offline": round(wer(ref, r["text"]), 4),
        "cer_vs_offline": round(cer(ref, r["text"]), 4),
        "lag": r["lag"],
        "n_commits": len(r["commit_texts_push"]),
        "wall_s": r["wall_s"], "audio_s": r["audio_s"],
        "session_metrics": r["session_metrics"],
        "commit_texts_push": r["commit_texts_push"],
        "hypothesis": r["text"],
        "offline_ref": ref, "offline_ref_provenance": prov,
        "note": "No historical mic_laptop session WER exists to compare against; "
                "this bench creates the solo baseline. Default mode gated6_la3 "
                "(live_local_server.py default) via --mic-mode.",
    }


def _http(method: str, url: str, body: bytes = b"", timeout_s: float = 30.0):
    req = urllib.request.Request(url, data=body if method == "POST" else None,
                                 method=method,
                                 headers={"Content-Type": "application/json"} if method == "POST" else {})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, resp.read()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def bench5_web_smoke(args, repo: Path, out_dir: Path) -> dict:
    """Web smoke: real web_ui/server.py + local06 backend, first 15 s of TV wav.

    Returns metrics with pass=True/False. The server subprocess is terminated
    in a finally block; its log lands at web_server.log in out_dir.
    """
    import numpy as np

    # Read the TV wav as raw int16 (channel 0) and slice the first N seconds
    # at the file's own sample rate; the server resamples to 16 kHz itself.
    with wave.open(str(args.tv_wav)) as w:
        sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(nframes)
    x = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    n_take = min(len(x), int(round(args.web_smoke_seconds * sr)))
    x = x[:n_take]
    audio_s = len(x) / sr

    port = args.web_port
    port_note = f"requested {port}"
    if port == 0 or _port_in_use(port):
        port = _free_port()
        port_note += f" -> auto-selected free port {port} (requested port 0/unavailable; never hijack a running UI)"
    base = f"http://127.0.0.1:{port}"

    log_path = out_dir / "web_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "FROST_THREADS": str(args.threads)}
    events: list[dict] = []
    reader_error: list[str] = []
    done_evt = threading.Event()
    proc = None
    t_start = time.time()
    server_ready_s = None
    final_text, n_commit, n_prov, got_done = "", 0, 0, False
    err = None
    with open(log_path, "wb") as logf:
        try:
            proc = subprocess.Popen(
                [sys.executable, str(Path(repo) / "web_ui" / "server.py"),
                 "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(repo), env=env, stdout=logf, stderr=subprocess.STDOUT)
            # Wait for GET / to answer (server warms the resampler first).
            deadline = time.time() + min(args.web_timeout_s, 120.0)
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"web server exited early rc={proc.returncode}; see {log_path}")
                try:
                    _http("GET", base + "/", timeout_s=5.0)
                    break
                except Exception:  # noqa: BLE001 - not up yet
                    time.sleep(0.5)
            else:
                raise TimeoutError("web server did not answer GET / in time")
            server_ready_s = round(time.time() - t_start, 2)

            _st, body = _http("POST", base + "/api/start",
                              json.dumps({"mode": args.web_mode, "backend": "local06"}).encode(),
                              timeout_s=args.web_timeout_s)
            sid = json.loads(body.decode())["sid"]

            def sse_reader():
                try:
                    req = urllib.request.Request(base + f"/api/events?sid={sid}")
                    with urllib.request.urlopen(req, timeout=args.web_timeout_s) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", "replace").strip()
                            if line.startswith("data:"):
                                try:
                                    events.append(json.loads(line[5:].strip()))
                                except json.JSONDecodeError:
                                    pass
                except Exception as e:  # noqa: BLE001
                    reader_error.append(f"{type(e).__name__}: {e}")
                finally:
                    done_evt.set()

            th = threading.Thread(target=sse_reader, daemon=True, name="web-smoke-sse")
            th.start()
            for i in range(0, len(x), 5120):
                _http("POST", base + f"/api/audio?sid={sid}&sr={sr}",
                      x[i:i + 5120].astype(np.int16).tobytes(), timeout_s=args.web_timeout_s)
            _http("POST", base + f"/api/stop?sid={sid}", b"", timeout_s=args.web_timeout_s)
            done_evt.wait(timeout=args.web_timeout_s)
            th.join(timeout=10.0)
        except Exception as e:  # noqa: BLE001 - recorded in checkpoint, server killed below
            err = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10.0)
    wall = round(time.time() - t_start, 2)
    for ev in events:
        if ev.get("type") == "commit":
            n_commit += 1
        elif ev.get("type") == "prov":
            n_prov += 1
        elif ev.get("type") == "final":
            final_text = str(ev.get("text", ""))
        elif ev.get("type") == "done":
            got_done = True
    n_words = len(final_text.split())
    passed = err is None and n_words >= 3 and bool(final_text.strip())
    return {
        "pass": passed,
        "error": err,
        "mode": args.web_mode, "backend": "local06",
        "port": port, "port_note": port_note, "base_url": base,
        "smoke_seconds": args.web_smoke_seconds, "audio_s": round(audio_s, 2),
        "wav_sr": sr, "server_ready_s": server_ready_s,
        "wall_s": wall,
        "n_commit_events": n_commit, "n_prov_events": n_prov,
        "got_done_event": got_done,
        "final_words": n_words, "final_text": final_text,
        "commit_texts": [ev.get("text", "") for ev in events if ev.get("type") == "commit"],
        "sse_reader_error": reader_error or None,
        "server_log": str(log_path),
        "pass_criteria": "FINAL event received with >=3 words before timeout",
        "note": "Server spawned with FROST_THREADS=<threads> so live_local_server.py "
                "uses the same thread count as benches 1-4 (its own default is 2).",
    }


BENCH_FUNCS = {1: bench1_monsoon20_offline, 2: bench2_tv_gated6, 3: bench3_tv_intra_off,
               4: bench4_mic_session, 5: bench5_web_smoke}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def parse_only(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Rerun the 5 key FROST-ASR solo benches sequentially on an idle machine "
                    "(Monsoon20 offline 0.6B WER; TV gated6 WER/lag; TV intra-off WER; "
                    "mic_laptop session vs offline ref; web smoke local06 15s). "
                    "Each bench writes a JSON checkpoint. Refuses to run when load is high.")
    ap.add_argument("--repo", default=str(DEFAULT_REPO),
                    help=f"frost-asr repo root (default: {DEFAULT_REPO})")
    ap.add_argument("--out-dir", default="",
                    help="checkpoint dir (default: %%LOCALAPPDATA%%\\Temp\\opencode\\repro_swarm_keybenches_out\\<timestamp>)")
    ap.add_argument("--only", default="1,2,3,4,5",
                    help="comma-separated bench numbers to run, in order (default: 1,2,3,4,5)")
    ap.add_argument("--threads", type=int, default=4,
                    help="recognizer threads for all benches (default: 4, as in the original local benches)")
    ap.add_argument("--monsoon-dir", default=str(TEMP_OPENCODE / "monsoon"),
                    help="Monsoon bench dir holding wavs + refs.json (default: %%LOCALAPPDATA%%\\Temp\\opencode\\monsoon)")
    ap.add_argument("--model-dir", default="",
                    help="Parakeet 0.6B int8 dir (default: <repo>/models-native/parakeet06b-v2)")
    ap.add_argument("--vad", default="",
                    help="silero_vad_v5.onnx path (default: <repo>/models-native/silero_vad_v5.onnx)")
    ap.add_argument("--tv-wav", default="", help="testing-video wav (default: <repo>/testing_video_english_16k.wav)")
    ap.add_argument("--mic-wav", default="", help="mic_laptop wav (default: <repo>/mic_laptop.wav)")
    ap.add_argument("--mic-mode", choices=["gated6", "off"], default="gated6",
                    help="bench 4 session mode (default: gated6_la3, the live_local_server default; off = intra-off)")
    ap.add_argument("--web-port", type=int, default=8000,
                    help="web smoke server port (default: 8000; 0 or occupied -> auto free port)")
    ap.add_argument("--web-mode", choices=["off", "gated10", "gated6"], default="gated6",
                    help="web smoke mode (default: gated6, the web UI default; backend is always local06)")
    ap.add_argument("--web-smoke-seconds", type=float, default=15.0,
                    help="seconds of TV audio POSTed in bench 5 (default: 15)")
    ap.add_argument("--web-timeout-s", type=float, default=180.0,
                    help="per-phase web smoke timeout in seconds (default: 180)")
    ap.add_argument("--max-load-ratio", type=float, default=1.0,
                    help="refuse when 1-min loadavg / cpu_count exceeds this (POSIX; default: 1.0)")
    ap.add_argument("--max-cpu-pct", type=float, default=60.0,
                    help="refuse when sampled CPU busy %% exceeds this (Windows; default: 60)")
    ap.add_argument("--load-sample-s", type=float, default=2.0,
                    help="CPU sampling window in seconds (default: 2)")
    ap.add_argument("--force", action="store_true",
                    help="override the load refusal (results will NOT be solo-valid; a warning is printed)")
    ap.add_argument("--fail-fast", action="store_true",
                    help="stop at the first bench error instead of continuing to the next bench")
    ap.add_argument("--resume", action="store_true",
                    help="skip benches whose checkpoint already exists in --out-dir with status ok/pass")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and check that input paths exist; run no bench, write no checkpoint, "
                         "do not refuse on load (load is reported only)")
    return ap


def resolve_defaults(args) -> None:
    repo = Path(args.repo)
    args.model_dir = args.model_dir or str(repo / "models-native" / "parakeet06b-v2")
    args.vad = args.vad or str(repo / "models-native" / "silero_vad_v5.onnx")
    args.tv_wav = args.tv_wav or str(repo / "testing_video_english_16k.wav")
    args.mic_wav = args.mic_wav or str(repo / "mic_laptop.wav")
    if not args.out_dir:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out_dir = str(TEMP_OPENCODE / "repro_swarm_keybenches_out" / stamp)


def critical_paths(args) -> dict[str, Path]:
    repo = Path(args.repo)
    m = Path(args.model_dir)
    return {
        "repo/frost package": repo / "frost",
        "model encoder": m / "encoder.int8.onnx",
        "model decoder": m / "decoder.int8.onnx",
        "model joiner": m / "joiner.int8.onnx",
        "model tokens": m / "tokens.txt",
        "vad": Path(args.vad),
        "monsoon refs": Path(args.monsoon_dir) / "refs.json",
        "tv wav": Path(args.tv_wav),
        "mic wav": Path(args.mic_wav),
        "web server": repo / "web_ui" / "server.py",
    }


def print_dry_run(args, selected: list[int]) -> int:
    print("DRY RUN - no bench will be executed, no checkpoint written.")
    print(f"repo       : {args.repo}")
    print(f"out-dir    : {args.out_dir}")
    print(f"threads    : {args.threads}   mic-mode: {args.mic_mode}   web: mode={args.web_mode} backend=local06 "
          f"port={args.web_port} seconds={args.web_smoke_seconds}")
    print(f"load gate  : refuse if load_ratio>{args.max_load_ratio} (POSIX) or cpu_busy>{args.max_cpu_pct}% "
          f"(Windows), unless --force. Sample {args.load_sample_s}s.")
    print("benches (sequential):")
    for n in selected:
        print(f"  {n}. {BENCH_NAMES[n]}")
    print("input path check:")
    missing = 0
    for label, p in critical_paths(args).items():
        ok = p.exists()
        missing += 0 if ok else 1
        print(f"  [{'OK ' if ok else 'MISS'}] {label}: {p}")
    n_wav = len(list(Path(args.monsoon_dir).glob("*.wav"))) if Path(args.monsoon_dir).exists() else 0
    print(f"  monsoon wavs found: {n_wav} (bench 1 needs >=20)")
    if n_wav < 20:
        missing += 1
    snap = load_snapshot(args.load_sample_s, args.max_load_ratio, args.max_cpu_pct)
    print(f"load snapshot (informational only in dry-run): {snap}")
    if snap.get("high"):
        print("NOTE: load is currently HIGH - a real run would refuse without --force.")
    print(f"dry-run done; missing={missing}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    resolve_defaults(args)
    repo = Path(args.repo)
    out_dir = Path(args.out_dir)
    try:
        selected = parse_only(args.only)
    except ValueError:
        print(f"WARNING: --only must be comma-separated bench numbers, got {args.only!r}", file=sys.stderr)
        return 2
    bad = [n for n in selected if n not in BENCH_NAMES]
    if bad or not selected:
        print(f"WARNING: --only contains invalid benches {bad}; valid: 1,2,3,4,5", file=sys.stderr)
        return 2
    selected = sorted(set(selected))  # sequential numeric order, no duplicates

    if args.dry_run:
        return print_dry_run(args, selected)

    # Pre-flight: paths, then the idle gate (before loading any model).
    missing = [f"{k}: {v}" for k, v in critical_paths(args).items() if not v.exists()]
    if missing:
        print("REFUSING to run: missing inputs:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"started_at": _iso_now(), "repo": str(repo), "out_dir": str(out_dir),
               "threads": args.threads, "selected": selected, "benches": {}, "status": "running"}
    write_checkpoint(out_dir / "summary.json", summary)

    snap0 = load_snapshot(args.load_sample_s, args.max_load_ratio, args.max_cpu_pct)
    print(f"load check: {snap0}", flush=True)
    if refuse_if_loaded(snap0, args.force, "pre-flight"):
        summary["status"] = "refused_load"
        summary["load_preflight"] = snap0
        summary["finished_at"] = _iso_now()
        write_checkpoint(out_dir / "summary.json", summary)
        print(f"refusal recorded in {out_dir / 'summary.json'}", file=sys.stderr)
        return 3

    overall = 0
    aborted_load = False
    for n in selected:
        name = BENCH_NAMES[n]
        ckpt_path = out_dir / f"bench{n}_{name}.json"

        if args.resume and ckpt_path.exists():
            try:
                prev = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if prev.get("status") in ("ok", "pass"):
                    print(f"[bench {n}] resumed/skipped ({name}): checkpoint status={prev.get('status')}", flush=True)
                    summary["benches"][str(n)] = {"name": name, "status": prev.get("status"),
                                                  "checkpoint": str(ckpt_path), "resumed": True,
                                                  "metrics_summary": _metrics_summary(n, prev.get("metrics"))}
                    write_checkpoint(out_dir / "summary.json", summary)
                    continue
            except Exception:  # noqa: BLE001 - corrupt checkpoint: rerun the bench
                pass

        # Re-check idleness between benches (a neighbouring swarm can start up mid-pack).
        snap = load_snapshot(args.load_sample_s, args.max_load_ratio, args.max_cpu_pct)
        print(f"[bench {n}] load check: {snap}", flush=True)
        if refuse_if_loaded(snap, args.force, f"before bench {n}"):
            payload = {"bench": n, "name": name, "status": "skipped_load", "expected": EXPECTED[n],
                       "started_at": _iso_now(), "finished_at": _iso_now(),
                       "load_before": snap,
                       "error": "skipped: machine load high (see load_before); earlier checkpoints remain valid"}
            write_checkpoint(ckpt_path, payload)
            summary["benches"][str(n)] = {"name": name, "status": "skipped_load", "checkpoint": str(ckpt_path)}
            aborted_load = True
            break

        print(f"[bench {n}] {name} ...", flush=True)
        t0 = time.time()
        payload = {"bench": n, "name": name, "expected": EXPECTED[n],
                   "started_at": _iso_now(), "load_before": snap,
                   "config": {"repo": str(repo), "threads": args.threads,
                              "model_dir": args.model_dir, "vad": args.vad,
                              "tv_wav": args.tv_wav, "mic_wav": args.mic_wav,
                              "monsoon_dir": args.monsoon_dir}}
        try:
            metrics = BENCH_FUNCS[n](args, repo, out_dir)
            payload["metrics"] = metrics
            if n == 5:
                payload["status"] = "pass" if metrics.get("pass") else "fail"
                if not metrics.get("pass"):
                    overall = 1
            else:
                payload["status"] = "ok"
            gc.collect()
        except Exception as e:  # noqa: BLE001 - checkpoint the failure, keep going unless --fail-fast
            payload["status"] = "error"
            payload["error"] = f"{type(e).__name__}: {e}"
            payload["traceback"] = traceback.format_exc()
            overall = 1
            traceback.print_exc()
        payload["finished_at"] = _iso_now()
        payload["wall_s"] = round(time.time() - t0, 2)
        write_checkpoint(ckpt_path, payload)
        print(f"[bench {n}] {name}: status={payload['status']} wall={payload['wall_s']}s "
              f"-> {ckpt_path}", flush=True)
        summary["benches"][str(n)] = {"name": name, "status": payload["status"],
                                      "checkpoint": str(ckpt_path), "wall_s": payload["wall_s"],
                                      "metrics_summary": _metrics_summary(n, payload.get("metrics"))}
        write_checkpoint(out_dir / "summary.json", summary)
        if payload["status"] == "error" and args.fail_fast:
            break

    summary["finished_at"] = _iso_now()
    if aborted_load:
        summary["status"] = "aborted_load"
        overall = 3
    else:
        summary["status"] = "ok" if overall == 0 else "completed_with_errors"
    write_checkpoint(out_dir / "summary.json", summary)
    print(f"done. status={summary['status']} summary -> {out_dir / 'summary.json'}", flush=True)
    return overall


def _metrics_summary(n: int, metrics) -> dict:
    if not isinstance(metrics, dict):
        return {}
    keys = {1: ["wer", "cer", "wall_s", "n_clips"],
            2: ["wer_vs_offline", "cer_vs_offline", "n_commits", "wall_s"],
            3: ["wer_vs_offline", "cer_vs_offline", "n_commits", "wall_s"],
            4: ["wer_vs_offline", "cer_vs_offline", "n_commits", "wall_s"],
            5: ["pass", "final_words", "n_commit_events", "wall_s"]}[n]
    out = {k: metrics.get(k) for k in keys if k in metrics}
    if n in (2, 3, 4) and isinstance(metrics.get("lag"), dict):
        out["lag_p50_s"] = metrics["lag"].get("p50")
        out["lag_p95_s"] = metrics["lag"].get("p95")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
