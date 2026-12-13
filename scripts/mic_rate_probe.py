#!/usr/bin/env python3
"""Diagnose mic sample-rate actually delivered vs requested.

Opens the default input at 16000 Hz and at its native rate; times how long
5120-frame reads take to arrive. At a true 16000 Hz, each read takes ~0.32 s.
If the device silently delivers 44100 Hz samples, reads return in ~0.116 s
(audio labelled 16k but really 44.1k -> sped-up garbage for ASR).
"""
import time

import numpy as np
import sounddevice as sd

dev = sd.query_devices(kind="input")
print(f"default input: {dev['name']} index={dev['index']} native_sr={dev['default_samplerate']}")

for sr in (16000, int(dev["default_samplerate"])):
    print(f"\n-- requested sr={sr} --")
    with sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=5120) as s:
        print(f"  stream samplerate = {s.samplerate} (actual)")
        for i in range(6):
            t0 = time.perf_counter()
            data, overflowed = s.read(5120)
            dt = time.perf_counter() - t0
            rms = float(np.sqrt(np.mean(np.asarray(data, dtype=np.float64) ** 2))) if len(data) else 0.0
            implied = 5120 / dt if dt > 0 else 0
            print(f"  read{i}: {dt:.3f}s implied_rate={implied:.0f}Hz rms={rms:.0f} overflow={overflowed}")
