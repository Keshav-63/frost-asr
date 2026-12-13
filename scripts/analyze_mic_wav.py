#!/usr/bin/env python3
"""Analyze a recorded mic-test wav: per-320ms RMS, gated-zero fraction, peaks."""
import sys
import wave
from pathlib import Path

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "mic_test.wav"
with wave.open(path, "rb") as w:
    sr, ch, n, sw = w.getframerate(), w.getnchannels(), w.getnframes(), w.getsampwidth()
    raw = w.readframes(n)
x = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
if ch > 1:
    x = x.reshape(-1, ch)[:, 0]
print(f"{path}: sr={sr} ch={ch} sampwidth={sw} dur={len(x)/sr:.1f}s peak={np.max(np.abs(x)):.0f}")
chunk = int(sr * 0.32)
rms = [float(np.sqrt(np.mean(x[i:i+chunk] ** 2))) for i in range(0, len(x), chunk)]
zero_frac = sum(1 for r in rms if r == 0) / max(1, len(rms))
print(f"chunks={len(rms)} zero_chunks={zero_frac:.1%} rms_median={np.median(rms):.0f} rms_p90={np.percentile(rms, 90):.0f}")
print("rms per chunk:", " ".join(f"{r:.0f}" for r in rms))
