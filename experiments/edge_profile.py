#!/usr/bin/env python3
"""Edge-reliability profile (spec §4.3): argmax agreement vs whole-file
decode as a function of distance from window edges.

For each file: whole-file ids = reference. Slide W=12s/S=2s windows (mel
per window, N0), for every covered global frame record agreement by
distance from right edge and from left edge. Buckets in encoder frames
(80 ms EN). Output sets fusion ramp D/F from data, not guesses.

Run on VM solo:
  PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
    experiments/edge_profile.py --out results/edge_profile.json
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"
BUCKETS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 10 ** 9]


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


def bucket_of(d: int) -> int:
    for i in range(len(BUCKETS) - 1):
        if BUCKETS[i] <= d < BUCKETS[i + 1]:
            return i
    return len(BUCKETS) - 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+",
                    default=[str(STT / "data/bench/long_en3.wav"),
                             str(STT / "data/bench/long10_en.wav")])
    ap.add_argument("--window-s", type=float, default=12.0)
    ap.add_argument("--step-s", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.nemo_conformer import mel_frontend

    torch.set_num_threads(1)
    fb, win = _load_frontend_tensors(frontend_path=str(STT / "models/frontend_hi.pt"))
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(STT / "models/parismita-en/model.int8.onnx"), sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name

    def decode_ids(wave_np):
        with torch.no_grad():
            mel = mel_frontend(torch.from_numpy(np.asarray(wave_np, dtype=np.float32)),
                               fb, win, normalize="per_feature")
        outs = sess.run(None, {iname: mel.numpy()[None].astype(np.float32),
                               lname: np.array([mel.shape[1]], dtype=np.int64)})
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        return logp.argmax(-1)

    W = int(args.window_s * 16000)
    S = int(args.step_s * 16000)
    per_file = {}
    agg_r = {b: [0, 0] for b in range(len(BUCKETS) - 1)}  # bucket -> [agree, total]
    agg_l = {b: [0, 0] for b in range(len(BUCKETS) - 1)}
    for fpath in args.files:
        x = read_wav16(fpath)
        ref_ids = decode_ids(x)
        n_ref = len(ref_ids)
        r_counts = {b: [0, 0] for b in range(len(BUCKETS) - 1)}
        l_counts = {b: [0, 0] for b in range(len(BUCKETS) - 1)}
        start = 0
        while start < len(x):
            seg = x[start:start + W]
            if len(seg) < 1600:
                break
            ids = decode_ids(seg)
            start_enc = start // 1280
            for gi in range(start_enc, min(start_enc + len(ids), n_ref)):
                local = gi - start_enc
                agree = int(ids[local] == ref_ids[gi])
                d_right = len(ids) - 1 - local
                d_left = local
                br = bucket_of(d_right)
                r_counts[br][0] += agree
                r_counts[br][1] += 1
                agg_r[br][0] += agree
                agg_r[br][1] += 1
                bl = bucket_of(d_left)
                l_counts[bl][0] += agree
                l_counts[bl][1] += 1
                agg_l[bl][0] += agree
                agg_l[bl][1] += 1
            start += S
        per_file[Path(fpath).name] = {
            "n_frames": int(n_ref),
            "right_edge": {f"{BUCKETS[b]}-{BUCKETS[b+1]-1 if BUCKETS[b+1] < 10**9 else '+'}":
                           {"agree": v[0], "total": v[1],
                            "rate": round(v[0] / v[1], 4) if v[1] else None}
                           for b, v in r_counts.items()},
            "left_edge": {f"{BUCKETS[b]}-{BUCKETS[b+1]-1 if BUCKETS[b+1] < 10**9 else '+'}":
                          {"agree": v[0], "total": v[1],
                           "rate": round(v[0] / v[1], 4) if v[1] else None}
                          for b, v in l_counts.items()},
        }
        print(f"[edge] {Path(fpath).name} done", flush=True)

    def fmt(agg):
        return {f"{BUCKETS[b]}-{BUCKETS[b+1]-1 if BUCKETS[b+1] < 10**9 else '+'}":
                {"agree": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else None}
                for b, v in agg.items()}

    payload = {"evidence_status": "MEASURED-LOCAL (VM solo)", "window_s": args.window_s,
               "step_s": args.step_s, "frame_s": 0.08,
               "aggregate_right": fmt(agg_r), "aggregate_left": fmt(agg_l),
               "per_file": per_file}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[edge] wrote {out}", flush=True)
    for b in sorted(agg_r):
        a, t = agg_r[b]
        la, lt = agg_l[b]
        print(f"[edge] bucket {BUCKETS[b]:>4}: right={a/t if t else 0:.4f} (n={t}) left={la/lt if lt else 0:.4f} (n={lt})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
