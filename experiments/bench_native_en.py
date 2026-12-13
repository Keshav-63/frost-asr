#!/usr/bin/env python3
"""Bench native-streaming English candidates (baselines for Frost routes).

Kinds: transducer | zipformer2ctc | nemo_ctc (online NeMo CTC if available).
Feeds wav in 160 ms chunks through sherpa OnlineRecognizer, tracks first
non-empty result (fed-audio seconds = algorithmic latency proxy), final WER.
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


def make_rec(args):
    if args.kind == "transducer":
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=args.tokens, encoder=args.encoder, decoder=args.decoder,
            joiner=args.joiner, num_threads=1, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
    if args.kind == "zipformer2ctc":
        return sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=args.tokens, model=args.model, num_threads=1,
            sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
    if args.kind == "nemo_ctc":
        fn = getattr(sherpa_onnx.OnlineRecognizer, "from_nemo_ctc", None)
        if fn is None:
            print("AVAILABLE:", [x for x in dir(sherpa_onnx.OnlineRecognizer) if not x.startswith("_")], flush=True)
            raise SystemExit("from_nemo_ctc not available in this sherpa build")
        return fn(model=args.model, tokens=args.tokens, num_threads=1,
                  sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
    raise ValueError(args.kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["transducer", "zipformer2ctc", "nemo_ctc"])
    ap.add_argument("--model", default="")
    ap.add_argument("--encoder", default="")
    ap.add_argument("--decoder", default="")
    ap.add_argument("--joiner", default="")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rec = make_rec(args)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    chunk_n = int(16000 * 0.16)
    rows, refs_l, hyps_l, firsts = [], [], [], []
    tot_wall = tot_audio = 0.0
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        t0 = time.perf_counter()
        s = rec.create_stream()
        fed = 0
        first_fed = None
        for i in range(0, len(x), chunk_n):
            piece = x[i:i + chunk_n]
            fed += len(piece)
            s.accept_waveform(16000, piece)
            while rec.is_ready(s):
                rec.decode_stream(s)
            if first_fed is None:
                txt = rec.get_result_all(s).text.strip()
                if txt:
                    first_fed = fed / 16000.0
        s.accept_waveform(16000, np.zeros(int(0.5 * 16000), dtype=np.float32))
        if hasattr(s, "input_finished"):
            s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        text = rec.get_result_all(s).text.replace("▁", " ").strip()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        if first_fed is not None:
            firsts.append(first_fed)
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2),
                     "first_fed_s": first_fed, "hyp": text})
        print(f"[bench-native:{args.kind}] {wav.stem} wall={wall:.2f}s first={first_fed} hyp={text[:60]!r}", flush=True)
    summary = {"kind": args.kind, "tag": args.tag, "n": len(rows),
               "wer": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "first_fed_s_median": round(float(np.median(firsts)), 2) if firsts else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[bench-native:{args.kind}] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench-native:{args.kind}] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
