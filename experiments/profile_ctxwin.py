#!/usr/bin/env python3
"""Profile ContextWindowSession costs: init, mel_frontend, ORT run, per push."""
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

HOME = Path.home()
STT = HOME / "stt-research"
WAV = STT / "data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav"

with wave.open(str(WAV), "rb") as w:
    raw = w.readframes(w.getnframes())
x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
print(f"clip samples={len(x)} dur={len(x)/16000:.1f}s")

t0 = time.perf_counter()
from frost.context_engine import _load_frontend_tensors

fb, win = _load_frontend_tensors(str(STT / "models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"))
print(f"load_frontend_tensors: {time.perf_counter()-t0:.2f}s")

torch.set_num_threads(1)
from frost.nemo_conformer import mel_frontend

for secs in (2, 8):
    seg = torch.from_numpy(x[: int(secs * 16000)])
    t0 = time.perf_counter()
    mel = mel_frontend(seg, fb, win, normalize="per_feature")
    print(f"mel_frontend {secs}s: {time.perf_counter()-t0:.3f}s frames={mel.shape[1]}")

import onnxruntime as ort

t0 = time.perf_counter()
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = ort.InferenceSession(str(STT / "models/parismita/hi/model.int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
print(f"ort_session_create: {time.perf_counter()-t0:.2f}s")

mel8 = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")
iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
for i in range(3):
    t0 = time.perf_counter()
    outs = sess.run(None, {iname: mel8.numpy()[None].astype(np.float32), lname: np.array([mel8.shape[1]], dtype=np.int64)})
    print(f"ort_run full-clip #{i}: {time.perf_counter()-t0:.3f}s")

t0 = time.perf_counter()
from frost.context_engine import ContextWindowSession

s = ContextWindowSession(
    onnx_path=str(STT / "models/parismita/hi/model.int8.onnx"),
    nemo_path=str(STT / "models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"),
    tokens_path=str(STT / "models/parismita/tokens.txt"),
    window_s=12.0, step_s=2.0, left_s=2.0, right_s=2.0, norm_mode="window", threads=1)
print(f"session_init: {time.perf_counter()-t0:.2f}s")

chunk_n = int(16000 * 0.32)
t0 = time.perf_counter()
for i in range(0, len(x), chunk_n):
    s.push_audio(x[i:i + chunk_n], 16000)
print(f"push_all (no finalize): {time.perf_counter()-t0:.2f}s")
t0 = time.perf_counter()
s.finalize()
print(f"finalize: {time.perf_counter()-t0:.2f}s")
