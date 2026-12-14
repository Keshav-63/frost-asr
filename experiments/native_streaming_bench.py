#!/usr/bin/env python3
"""Native-streaming baseline bench (NOT a Frost conversion).

Runs a sherpa-onnx OnlineRecognizer (streaming-trained Zipformer transducer,
int8) locally over wav files in 100 ms chunks with endpointing, and reports
segment-final texts, partial count, deep-revision churn (prefix changes
before the last word), and RTF. Purpose: measure what true streaming
stability looks like on the same audio the Frost live routes struggle with.

Usage:
  python experiments/native_streaming_bench.py <wav> [wav...] [--out results/x.json]
Model dir: models-native/zipformer-en-20m (downloaded from HF
csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17).
"""
import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--model-dir", default="models-native/zipformer-en-20m")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import sherpa_onnx

    m = Path(args.model_dir)
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(m / "tokens.txt"),
        encoder=str(m / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(m / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(m / "joiner-epoch-99-avg-1.int8.onnx"),
        num_threads=args.threads,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=1.2,
        rule3_min_utterance_length=20.0,
    )
    results = {}
    for path in args.wavs:
        with wave.open(path) as w:
            sr, ch = w.getframerate(), w.getnchannels()
            raw = w.readframes(w.getnframes())
        assert sr == 16000 and ch == 1, (path, sr, ch)
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        stream = rec.create_stream()
        partials, segments = [], []
        t0 = time.time()
        for i in range(0, len(x), 1600):  # 100 ms chunks
            stream.accept_waveform(16000, x[i:i + 1600])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            t = str(rec.get_result(stream)).strip()
            if t and t != (partials[-1] if partials else ""):
                partials.append(t)
            if rec.is_endpoint(stream):
                if t:
                    segments.append(t)
                stream = rec.create_stream()
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        tail = str(rec.get_result(stream)).strip()
        if tail:
            segments.append(tail)
        wall = time.time() - t0
        churn = 0
        for a, b in zip(partials, partials[1:]):
            aw, bw = a.split(), b.split()
            k = 0
            for xw, yw in zip(aw, bw):
                if xw != yw:
                    break
                k += 1
            if k < min(len(aw), len(bw)) - 1:
                churn += 1
        dur = len(x) / 16000.0
        results[path] = {
            "dur_s": dur, "wall_s": wall, "rtf": wall / dur,
            "segments": segments, "final": " ".join(segments),
            "n_partials": len(partials), "deep_revisions": churn,
        }
        print(f"{path}: dur={dur:.1f}s RTF={wall/dur:.3f} partials={len(partials)} deep_revisions={churn}")
        print("FINAL:", results[path]["final"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
