#!/usr/bin/env python3
"""Whole-file offline bench for sherpa NeMo-CTC exports (P4 model bench).

Generic: --model/--tokens paths, wav-dir+refs or single wav-file.
Reports WER (frost.wer), RTF (solo timing), peak RSS. Also prints entity
presence flags for clip1-style wrong forms when --entities-json given.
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--wav-dir", default="")
    ap.add_argument("--wav-file", default="")
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=args.model, tokens=args.tokens, num_threads=1,
        decoding_method="greedy_search", provider="cpu")
    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    if args.wav_file:
        wavs = [Path(args.wav_file)]
        refs = {wavs[0].stem: refs_raw.get("text", "")} if isinstance(refs_raw, dict) \
            else {r["id"]: r["text"] for r in refs_raw}
    else:
        refs = {r["id"]: r["text"] for r in refs_raw}
        wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    rows, refs_l, hyps_l = [], [], []
    tot_wall = tot_audio = 0.0
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        t0 = time.perf_counter()
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        text = s.result.text.strip()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        ref = refs.get(wav.stem, "")
        refs_l.append(ref)
        hyps_l.append(text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2), "hyp": text})
        print(f"[offline-nemoctc] {wav.stem} wall={wall:.2f}s hyp={text[:60]!r}", flush=True)
    summary = {"tag": args.tag, "model": args.model, "n": len(rows),
               "wer": round(corpus_wer(refs_l, hyps_l), 4) if rows and any(refs_l) else None,
               "rtf": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[offline-nemoctc] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[offline-nemoctc] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
