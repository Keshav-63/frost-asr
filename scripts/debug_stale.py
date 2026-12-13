#!/usr/bin/env python3
"""Isolate stale-assembly: do prefix encoder outputs actually differ?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import soundfile as sf
import torch

from probe_density_whisper import _pad3000, log_mel
from stale_horizon_whisper import assemble, encode_all, load_model

torch.set_num_threads(1)
_, enc, _, _, _, _, _ = load_model("openai/whisper-tiny")
wav = Path.home() / "stt-research/data/bench/monsoon/0001_40631389_215_58_229_71.wav"
arr, sr = sf.read(str(wav), dtype="float32")
if arr.ndim > 1:
    arr = arr.mean(axis=1)
mel = log_mel(arr, sr)
floor = float(mel.min())
seq, bounds = encode_all(enc, mel, floor)
print(f"seq len={len(seq)} bounds[:3]={bounds[:3]} bounds[-1]={bounds[-1]} shape={seq[-1].shape}")
full = seq[-1]
for i in (0, 1, 5, len(seq) // 2):
    d = (seq[i] - full).norm(dim=-1) / full.norm(dim=-1).clamp(min=1e-9)
    print(f"seq[{i}] (t={bounds[i]}) vs full: mean_rel={float(d.mean()):.5f} "
          f"first50_mean={float(d[:50].mean()):.5f} max={float(d.max()):.5f}")
for h in (0, 50, None):
    asm = assemble(seq, bounds, h)
    d = (asm - full).norm(dim=-1) / full.norm(dim=-1).clamp(min=1e-9)
    print(f"H={h}: mean_rel={float(d.mean()):.5f} first50={float(d[:50].mean()):.5f} "
          f"max={float(d.max()):.5f} n_diff={(d > 1e-6).sum().item()}")
