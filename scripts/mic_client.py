#!/usr/bin/env python3
"""Local live-mic client for the FrostASR streaming demo (English).

Mic (this PC) -> SSH stdin pipe -> FrostASR windowed session on the VM over
the OFFLINE English model (our Frost buffered streaming conversion, not a
native streaming model) -> COMMIT/PROV lines printed live here.

Usage (speak after READY; Ctrl+C to stop and finalize):
  python scripts/mic_client.py

Test without mic (file through the same live pipeline):
  python scripts/mic_client.py --wav path/to/english.wav [--realtime]
"""
import argparse
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz


def spawn_server() -> subprocess.Popen:
    key = str(Path.home() / ".ssh" / "keshav-dev-vm_key.pem")
    remote = ("cd ~/frost-asr && PYTHONPATH=$HOME/frost-asr "
              "~/stt-research/venv/bin/python experiments/live_windowed_server.py")
    return subprocess.Popen(
        ["ssh", "-i", key, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "keshav@20.2.88.156", remote],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)


def reader_thread(proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        ts = time.strftime("%H:%M:%S")
        if line.startswith("COMMIT"):
            print(f"[{ts}] *** COMMIT *** {line[7:]}", flush=True)
        elif line.startswith("PROV"):
            print(f"[{ts}]     provisional {line[5:]}", flush=True)
        elif line.startswith("FINAL"):
            print(f"[{ts}] FINAL: {line[6:]}", flush=True)
        else:
            print(f"[{ts}] {line}", flush=True)


def stream_mic(proc: subprocess.Popen, device, seconds: float) -> None:
    import sounddevice as sd

    print("Opening microphone... speak now (Ctrl+C to stop).", flush=True)
    t0 = time.time()
    with sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                        device=device, blocksize=CHUNK_SAMPLES) as stream:
        while True:
            if seconds > 0 and time.time() - t0 > seconds:
                break
            data, _ = stream.read(CHUNK_SAMPLES)
            proc.stdin.write(np.asarray(data, dtype=np.int16).tobytes())
            proc.stdin.flush()


def stream_wav(proc: subprocess.Popen, wav_path: str, realtime: bool) -> None:
    with wave.open(wav_path, "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.int16)
    print(f"Streaming wav {wav_path} ({len(x)/16000:.1f}s) through Frost session...", flush=True)
    for i in range(0, len(x), CHUNK_SAMPLES):
        chunk = x[i:i + CHUNK_SAMPLES]
        if len(chunk) < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
        proc.stdin.write(chunk.astype(np.int16).tobytes())
        proc.stdin.flush()
        if realtime:
            time.sleep(CHUNK_SAMPLES / 16000.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="", help="test mode: stream this wav instead of mic")
    ap.add_argument("--realtime", action="store_true", help="wav mode: pace chunks in real time")
    ap.add_argument("--seconds", type=float, default=0.0, help="mic mode: stop after N seconds (0=until Ctrl+C)")
    ap.add_argument("--device", type=int, default=-1, help="sounddevice input index (-1=default)")
    args = ap.parse_args()

    proc = spawn_server()
    t = threading.Thread(target=reader_thread, args=(proc,), daemon=True)
    t.start()
    try:
        if args.wav:
            stream_wav(proc, args.wav, args.realtime)
        else:
            stream_mic(proc, None if args.device < 0 else args.device, args.seconds)
    except KeyboardInterrupt:
        print("\nStopping — finalizing session...", flush=True)
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except BrokenPipeError:
            pass
    t.join(timeout=180)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
