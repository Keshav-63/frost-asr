#!/usr/bin/env python3
"""Generic sherpa online-transducer bench (chunked feed, WER/RTF/events)."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--joiner", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=args.tokens, encoder=args.encoder, decoder=args.decoder, joiner=args.joiner,
        num_threads=args.threads, sample_rate=16000, feature_dim=80,
        decoding_method="greedy_search")
    print(f"loaded in {time.perf_counter()-t0:.1f}s", flush=True)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    chunk_n = int(16000 * args.chunk_ms / 1000)
    rows, refs_l, hyps_l = [], [], []
    tot_c = tot_a = 0.0
    first_fed = []
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        stream = rec.create_stream()
        last, n_ev, first = "", 0, None
        t0 = time.perf_counter()
        for i in range(0, len(x), chunk_n):
            stream.accept_waveform(16000, x[i:i + chunk_n])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            txt = rec.get_result_all(stream).text.strip()
            if txt and txt != last:
                n_ev += 1
                if first is None:
                    first = min(len(x), i + chunk_n) / 16000.0
                last = txt
        stream.accept_waveform(16000, np.zeros(int(0.5 * 16000), dtype=np.float32))
        if hasattr(stream, "input_finished"):
            try:
                stream.input_finished()
            except Exception:
                pass
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        hyp = rec.get_result_all(stream).text.replace("▁", " ").strip()
        dt = time.perf_counter() - t0
        tot_c += dt
        tot_a += dur
        if first is not None:
            first_fed.append(first)
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(hyp)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(dt, 2),
                     "events": n_ev, "first_fed_s": first, "hyp": hyp})
        print(f"[trans] {wav.stem} dur={dur:.1f}s wall={dt:.2f}s ev={n_ev} hyp={hyp[:55]!r}", flush=True)
    summary = {"n": len(rows), "wer": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf": round(tot_c / tot_a, 4) if tot_a else None,
               "first_token_fed_s_median": round(float(np.median(first_fed)), 2) if first_fed else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[trans] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[trans] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
