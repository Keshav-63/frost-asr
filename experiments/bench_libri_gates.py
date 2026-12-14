#!/usr/bin/env python3
"""Gate sweep on LibriSpeech sampled subsets, REALTIME-PACED like live mic.

Same 90 clips (60 test-clean + 30 test-other, stride-sampled) for every arm.
Arms: direct (reference, fast-dump) + Frost session configs:
  off, g4_a2, g4_a3, g6_a2 (shipped), g6_a3, g10_a2, g10_a3
Session pushes are paced at 1x real time (absolute schedule), so wall and
lag numbers are live-like. WER/CER via frost.wer. Checkpoint JSON per config.
"""
import argparse, io, json, sys, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
import numpy as np
import soundfile as sf
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models-native/parakeet06b-v2"
DATA = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\librispeech")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--clean-n", type=int, default=60)
ap.add_argument("--other-n", type=int, default=30)
ap.add_argument("--configs", default="direct,off,g4_a2,g4_a3,g6_a2,g6_a3,g10_a2,g10_a3")
args = ap.parse_args()

import pyarrow.parquet as pq
from frost.wer import corpus_wer, corpus_cer
from frost.vad_engine import EnglishVadSegmentSession

def load_set(name, n_target):
    t = pq.read_table(DATA / name)
    audios = t.column("audio").to_pylist()
    texts = t.column("text").to_pylist()
    stride = max(1, len(texts) // n_target)
    rows = []
    for i in range(0, len(texts), stride):
        if len(rows) >= n_target:
            break
        raw = audios[i]
        b = raw["bytes"] if isinstance(raw, dict) else raw
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x[:, 0]
        assert sr == 16000
        rows.append({"text": texts[i], "audio": np.asarray(x, dtype=np.float32)})
    return rows

sets = {"test-clean": load_set("test.clean.parquet", args.clean_n),
        "test-other": load_set("test.other.parquet", args.other_n)}
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    tokens=str(M / "tokens.txt"), encoder=str(M / "encoder.int8.onnx"),
    decoder=str(M / "decoder.int8.onnx"), joiner=str(M / "joiner.int8.onnx"),
    num_threads=2, decoding_method="greedy_search", provider="cpu",
    sample_rate=16000, feature_dim=128, model_type="nemo_transducer")
vad = str(ROOT / "models-native/silero_vad_v5.onnx")

def run_direct(rows):
    hyps, wall, aud = [], 0.0, 0.0
    for r in rows:
        s = rec.create_stream()
        s.accept_waveform(16000, r["audio"])
        t0 = time.time()
        rec.decode_stream(s)
        wall += time.time() - t0
        aud += len(r["audio"]) / 16000.0
        hyps.append(s.result.text.strip())
    return hyps, wall, aud

def run_session(rows, kw):
    hyps, lags, ncom, wall_t0 = [], [], 0, time.time()
    max_late = 0.0
    for r in rows:
        x = r["audio"]
        sess = EnglishVadSegmentSession(rec, vad_model_path=vad, threads=2,
                                        max_seg_s=20.0, **kw)
        fed = 0
        t_start = time.perf_counter()
        for i in range(0, len(x), 5120):
            piece = x[i:i+5120]
            fed += len(piece)
            for ev in sess.push_audio(piece, 16000):
                if ev.stability == "committed":
                    ncom += 1
                    lags.append(fed / 16000.0 - ev.end_time_s)
            target = t_start + fed / 16000.0
            now = time.perf_counter()
            max_late = max(max_late, now - target)
            dt_sleep = target - now
            if dt_sleep > 0:
                time.sleep(dt_sleep)
        hyps.append(sess.finalize().committed_text)
    wall = time.time() - wall_t0
    aud = sum(len(r["audio"]) / 16000.0 for r in rows)
    ls = sorted(lags)
    stats = {"n_commits": ncom, "lag_p50_s": round(ls[len(ls)//2], 3) if ls else None,
             "lag_p95_s": round(ls[min(len(ls)-1, int(0.95*len(ls)))], 3) if ls else None,
             "lag_max_s": round(ls[-1], 3) if ls else None, "max_late_s": round(max_late, 2)}
    return hyps, wall, aud, stats

CONFIGS = {
    "off": dict(intra_commit=False),
    "g4_a2": dict(intra_commit=True, intra_min_seg_s=4.0, intra_agree=2),
    "g4_a3": dict(intra_commit=True, intra_min_seg_s=4.0, intra_agree=3),
    "g6_a2": dict(intra_commit=True, intra_min_seg_s=6.0, intra_agree=2),
    "g6_a3": dict(intra_commit=True, intra_min_seg_s=6.0, intra_agree=3),
    "g10_a2": dict(intra_commit=True, intra_min_seg_s=10.0, intra_agree=2),
    "g10_a3": dict(intra_commit=True, intra_min_seg_s=10.0, intra_agree=3),
}
out = {"sample": {"test-clean": len(sets["test-clean"]), "test-other": len(sets["test-other"])},
       "pacing": "realtime 1x, 320ms pushes", "threads": 2, "results": {}}
for name in args.configs.split(","):
    entry = {}
    for sname, rows in sets.items():
        refs = [r["text"] for r in rows]
        if name == "direct":
            hyps, wall, aud = run_direct(rows)
            entry[sname] = {"wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                            "audio_s": round(aud, 1), "wall_s": round(wall, 1), "rtf": round(wall/aud, 3)}
        else:
            hyps, wall, aud, stats = run_session(rows, CONFIGS[name])
            entry[sname] = {"wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                            "audio_s": round(aud, 1), "wall_s": round(wall, 1),
                            "rtf_wall": round(wall/aud, 3), **stats}
        print(f"[{name}] {sname} {entry[sname]}", flush=True)
    out["results"][name] = entry
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", args.out)
