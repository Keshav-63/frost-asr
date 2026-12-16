#!/usr/bin/env python3
"""Direct-decode LibriSpeech subset accuracy for a (masked) Parakeet encoder."""
import argparse, io, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\librispeech")
import pyarrow.parquet as pq
from frost.wer import corpus_wer, corpus_cer


def load_set(name, n_target):
    t = pq.read_table(DATA / name)
    audios = t.column("audio").to_pylist(); texts = t.column("text").to_pylist()
    stride = max(1, len(texts) // n_target)
    rows = []
    for i in range(0, len(texts), stride):
        if len(rows) >= n_target: break
        raw = audios[i]; b = raw["bytes"] if isinstance(raw, dict) else raw
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        if x.ndim > 1: x = x[:, 0]
        rows.append({"text": texts[i], "audio": np.asarray(x, dtype=np.float32)})
    return rows

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--clean-n", type=int, default=60)
ap.add_argument("--other-n", type=int, default=30)
args = ap.parse_args()
d = Path(args.model_dir)
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
    decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
    num_threads=args.threads, decoding_method="greedy_search", provider="cpu",
    sample_rate=16000, feature_dim=128, model_type="nemo_transducer")
out = {}
for sname, fname, n in (("test-clean", "test.clean.parquet", args.clean_n), ("test-other", "test.other.parquet", args.other_n)):
    rows = load_set(fname, n)
    hyps, wall, aud = [], 0.0, 0.0
    for r in rows:
        s = rec.create_stream(); s.accept_waveform(16000, r["audio"])
        t0 = time.time(); rec.decode_stream(s); wall += time.time() - t0
        aud += len(r["audio"]) / 16000.0
        hyps.append(s.result.text.strip())
    refs = [r["text"] for r in rows]
    out[sname] = {"wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                  "rtf": round(wall / aud, 3)}
    print(sname, out[sname], flush=True)
Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", args.out)
