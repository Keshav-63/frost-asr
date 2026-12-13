#!/usr/bin/env python3
"""Direct-sherpa (NO Frost gate) native streaming bench, same clips/normaliser
as experiments/engine_bench.py. Isolates gate cost: feed whole wav + 0.5 s tail
silence, input_finished, decode, final text. Compare vs engine_bench rows.

Routes: candA (zipformer2 CTC) | henil (transducer, lang-prefix stripped) |
        candB (transducer)
"""
import argparse
import json
import resource
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sherpa_onnx

from frost.wer import corpus_wer

HOME = Path.home()
STT = HOME / "stt-research"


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


def make_rec(route: str):
    # Installed sherpa-onnx exposes classmethod constructors (no
    # OnlineRecognizerConfig in this build) -- mirror frost/engine.py.
    if route == "candA":
        b = STT / "models/streaming-hi-hinglish"
        return sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=str(b / "tokens.txt"),
            model=str(b / "exp/ctc-epoch-99-avg-1-chunk-16,32,64,-1-left-64,128,256,-1.int8.onnx"),
            num_threads=1, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
    if route == "henil":
        b = STT / "models/henil-640/640ms"
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(b / "tokens.txt"), encoder=str(b / "encoder.int8.onnx"),
            decoder=str(b / "decoder.int8.onnx"), joiner=str(b / "joiner-hi.int8.onnx"),
            num_threads=1, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
    if route == "candB":
        d = STT / "models/streaming-en-indian"
        p = "encoder-epoch-10-avg-5-chunk-64-left-256.int8.onnx"
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"), encoder=str(d / p),
            decoder=str(d / p.replace("encoder", "decoder")),
            joiner=str(d / p.replace("encoder", "joiner")),
            num_threads=1, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
    raise ValueError(route)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True, choices=["candA", "henil", "candB"])
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rec = make_rec(args.route)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    rows, refs_l, hyps_l = [], [], []
    tot_wall = tot_audio = 0.0
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        t0 = time.perf_counter()
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        s.accept_waveform(16000, np.zeros(int(0.5 * 16000), dtype=np.float32))
        if hasattr(s, "input_finished"):
            s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        text = rec.get_result_all(s).text.replace("▁", " ").strip()
        if args.route == "henil" and text.startswith("hi>"):
            text = text[3:].strip()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2), "hyp": text})
        print(f"[direct:{args.route}] {wav.stem} wall={wall:.2f}s hyp={text[:50]!r}", flush=True)
    summary = {"route": args.route, "n": len(rows), "gate": "none",
               "wer": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[direct:{args.route}] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[direct:{args.route}] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
