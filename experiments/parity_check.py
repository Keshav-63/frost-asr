"""Parity check: static-DQL encoder vs original int8 encoder on TV full file.
Runs sequentially (one session at a time) to keep RAM low. Temp only.
Usage: python parity_check.py <model_dir_with_encoder> <tag>
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode")
D = TMP / "dql_static"
sys.path.insert(0, str(ROOT))
from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel  # noqa: E402

FB = librosa_fb(128)


def read16(path):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    return x


def mel_norm(x):
    raw = sherpa_logmel(x, fb=FB, normalize="none")
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


def run_encoder(enc_path, mel):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    t0 = time.time()
    s = ort.InferenceSession(str(enc_path), sess_options=so, providers=["CPUExecutionProvider"])
    t1 = time.time()
    outs = s.run(None, {"audio_signal": np.ascontiguousarray(mel[None]),
                        "length": np.array([mel.shape[1]], dtype=np.int64)})
    t2 = time.time()
    del s
    return outs, t1 - t0, t2 - t1


def stats(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    d = np.abs(a - b)
    denom = max(float(np.abs(b).max()), 1e-12)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "max_rel_to_peak": float(d.max() / denom),
            "rel_l2": float(np.sqrt((d ** 2).sum() / max((b ** 2).sum(), 1e-12))),
            "exact_frac": float((a == b).mean())}


def main():
    model_dir = Path(sys.argv[1])
    tag = sys.argv[2]
    x = read16(ROOT / "testing_video_english_16k.wav")
    if len(sys.argv) > 3:
        sec = float(sys.argv[3])
        x = x[: int(sec * 16000)]
    mel = mel_norm(x)
    print("audio sec", round(len(x) / 16000, 1), "mel T", mel.shape[1], flush=True)
    orig_out, l1, r1 = run_encoder(ROOT / "models-native/parakeet06b-v2/encoder.int8.onnx", mel)
    print("orig load", round(l1, 1), "run", round(r1, 2), flush=True)
    st_out, l2, r2 = run_encoder(model_dir / "encoder.int8.onnx", mel)
    print("static load", round(l2, 1), "run", round(r2, 2), flush=True)
    res = {"model_dir": str(model_dir), "audio_sec": round(len(x) / 16000, 2), "mel_T": int(mel.shape[1]),
           "orig_run_s": round(r1, 2), "static_run_s": round(r2, 2),
           "encoder_output": stats(st_out[0], orig_out[0])}
    (D / f"parity_{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
