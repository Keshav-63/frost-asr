#!/usr/bin/env python3
"""Evaluate a masked-attention encoder through sherpa (whole-file decode)."""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read16(path):
    import numpy as np

    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="dir with encoder.int8.onnx+decoder+joiner+tokens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    import sherpa_onnx

    from frost.wer import corpus_cer, corpus_wer, cer, wer

    d = Path(args.model_dir)
    t0 = time.time()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
        num_threads=args.threads, decoding_method="greedy_search", provider="cpu",
        sample_rate=16000, feature_dim=128, model_type="nemo_transducer")
    load_s = time.time() - t0

    base = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon")
    refs = {r["id"]: r["text"] for r in json.loads((base / "refs.json").read_text(encoding="utf-8-sig"))}
    wavs6 = sorted(base.glob("*.wav"))[:6]
    tv = read16(ROOT / "testing_video_english_16k.wav")
    tv_ref = json.loads((ROOT / "results/parakeet06b_v2_local.json").read_text(encoding="utf-8"))["testing_video_text"]

    def dec(x):
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        t = time.time()
        rec.decode_stream(s)
        return s.result.text.strip(), time.time() - t

    hyps, rlist, dts = [], [], []
    for w in wavs6:
        h, dt = dec(read16(w))
        hyps.append(h); rlist.append(refs.get(w.stem, "")); dts.append(dt)
    tv_hyp, tv_dt = dec(tv)
    out = {
        "model_dir": str(d), "threads": args.threads, "load_s": round(load_s, 1),
        "monsoon6_wer": round(corpus_wer(rlist, hyps), 4),
        "monsoon6_cer": round(corpus_cer(rlist, hyps), 4),
        "tv_wer_vs_06b_offline": round(wer(tv_ref, tv_hyp), 4),
        "tv_cer_vs_06b_offline": round(cer(tv_ref, tv_hyp), 4),
        "tv_dt_s": round(tv_dt, 2),
        "tv_hyp": tv_hyp,
        "monsoon_hyps": hyps,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("tv_hyp", "monsoon_hyps")}, ensure_ascii=False))
    print("TV:", tv_hyp[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
