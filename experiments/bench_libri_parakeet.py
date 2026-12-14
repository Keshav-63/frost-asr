"""Parakeet 0.6B-v2 LibriSpeech bench: direct sherpa vs Frost session.

Sampled subsets (stride across full sets for speaker spread):
  test-clean: every 22nd row -> ~120 clips (of 2620)
  test-other: every 50th row -> ~59 clips (of 2939)
Refs: dataset transcripts (uppercased in source; frost.wer normalizes).
Arms: direct (whole-utterance sherpa decode) vs session (Frost gated6 defaults).
Writes JSON checkpoint per arm to the --out path.
"""
import argparse, io, json, sys, time
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from pathlib import Path
import numpy as np
import soundfile as sf
import sherpa_onnx

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
M = ROOT / "models-native/parakeet06b-v2"
DATA = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\librispeech")

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["direct", "session"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--clean-n", type=int, default=120)
ap.add_argument("--other-n", type=int, default=60)
args = ap.parse_args()

import pyarrow.parquet as pq

def load_set(parquet_name, n_target):
    t = pq.read_table(DATA / parquet_name)
    audio_col = t.column("audio").to_pylist()
    texts = t.column("text").to_pylist()
    ids = t.column("id").to_pylist() if "id" in t.column_names else [str(i) for i in range(len(texts))]
    stride = max(1, len(texts) // n_target)
    rows = []
    for i in range(0, len(texts), stride):
        if len(rows) >= n_target:
            break
        raw = audio_col[i]
        b = raw["bytes"] if isinstance(raw, dict) else raw
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x[:, 0]
        assert sr == 16000, sr
        rows.append({"id": ids[i], "text": texts[i], "audio": np.asarray(x, dtype=np.float32)})
    return rows

sets = {"test-clean": load_set("test.clean.parquet", args.clean_n),
        "test-other": load_set("test.other.parquet", args.other_n)}
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    tokens=str(M / "tokens.txt"), encoder=str(M / "encoder.int8.onnx"),
    decoder=str(M / "decoder.int8.onnx"), joiner=str(M / "joiner.int8.onnx"),
    num_threads=2, decoding_method="greedy_search", provider="cpu",
    sample_rate=16000, feature_dim=128, model_type="nemo_transducer")

from frost.wer import corpus_wer, corpus_cer

out = {"arm": args.arm, "threads": 2, "sets": {}}
if args.arm == "direct":
    for sname, rows in sets.items():
        hyps, wall, aud = [], 0.0, 0.0
        for r in rows:
            s = rec.create_stream()
            s.accept_waveform(16000, r["audio"])
            t0 = time.time()
            rec.decode_stream(s)
            wall += time.time() - t0
            aud += len(r["audio"]) / 16000.0
            hyps.append(s.result.text.strip())
        refs = [r["text"] for r in rows]
        out["sets"][sname] = {"n": len(rows), "wer": round(corpus_wer(refs, hyps), 4),
                              "cer": round(corpus_cer(refs, hyps), 4),
                              "audio_s": round(aud, 1), "decode_s": round(wall, 1),
                              "rtf": round(wall / aud, 3) if aud else None}
        print(sname, out["sets"][sname], flush=True)
else:
    from frost import FrostASR
    eng = FrostASR.from_en_vad_transducer(
        str(M / "encoder.int8.onnx"), str(M / "decoder.int8.onnx"), str(M / "joiner.int8.onnx"),
        str(M / "tokens.txt"), str(ROOT / "models-native/silero_vad_v5.onnx"), threads=2)
    for sname, rows in sets.items():
        hyps, wall, aud, lags, ncom = [], 0.0, 0.0, [], 0
        for r in rows:
            x = r["audio"]
            sess = eng.create_session()
            fed = 0
            t0 = time.time()
            for i in range(0, len(x), 5120):
                piece = x[i:i+5120]
                fed += len(piece)
                for ev in sess.push_audio(piece, 16000):
                    if ev.stability == "committed":
                        ncom += 1
                        lags.append(fed / 16000.0 - ev.end_time_s)
            fin = sess.finalize()
            wall += time.time() - t0
            aud += len(x) / 16000.0
            hyps.append(fin.committed_text)
        refs = [r["text"] for r in rows]
        ls = sorted(lags)
        out["sets"][sname] = {"n": len(rows), "wer": round(corpus_wer(refs, hyps), 4),
                              "cer": round(corpus_cer(refs, hyps), 4),
                              "audio_s": round(aud, 1), "wall_s": round(wall, 1),
                              "rtf_wall": round(wall / aud, 3) if aud else None,
                              "push_commits": ncom,
                              "lag_p50_s": round(ls[len(ls)//2], 3) if ls else None,
                              "lag_p95_s": round(ls[min(len(ls)-1, int(0.95*len(ls)))], 3) if ls else None}
        print(sname, out["sets"][sname], flush=True)
Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", args.out)
