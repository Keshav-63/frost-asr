#!/usr/bin/env python3
"""Offline-decode a wav with the parismita English NeMo CTC model (VM sherpa).
Diagnostic: separates capture-chain damage from live-session damage."""
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

HOME = Path.home()
STT = HOME / "stt-research"


def read_wav16(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def main() -> int:
    wav = sys.argv[1]
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(STT / "models/parismita-en/model.int8.onnx"),
        tokens=str(STT / "models/parismita-en/tokens.txt"),
        num_threads=1, decoding_method="greedy_search", provider="cpu")
    x = read_wav16(wav)
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    print(f"RESULT: {s.result.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
