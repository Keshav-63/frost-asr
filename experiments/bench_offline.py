#!/usr/bin/env python3
"""Offline-model bench (same clips/normaliser as engine_bench) for newly
hunted candidates:
  --kind dolphin  : sherpa OfflineRecognizer.from_dolphin_ctc (multi-lang CTC)
  --kind whisper  : sherpa OfflineRecognizer.from_whisper (Oriserve/paperista exports)
Whole-utterance decode. WER via frost.wer (marks kept) + CER.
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

from frost.wer import corpus_cer, corpus_wer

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


def make_rec(args):
    if args.kind == "dolphin":
        fn = getattr(sherpa_onnx.OfflineRecognizer, "from_dolphin_ctc", None)
        if fn is None:
            print("AVAILABLE:", [x for x in dir(sherpa_onnx.OfflineRecognizer) if not x.startswith("_")], flush=True)
            raise SystemExit("from_dolphin_ctc not available in this sherpa build")
        return fn(model=args.model, tokens=args.tokens, num_threads=1,
                  decoding_method="greedy_search", provider="cpu")
    if args.kind == "whisper":
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=args.encoder, decoder=args.decoder, tokens=args.tokens,
            num_threads=1, language=args.language, task="transcribe")
    raise ValueError(args.kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["dolphin", "whisper"])
    ap.add_argument("--model", default="")
    ap.add_argument("--encoder", default="")
    ap.add_argument("--decoder", default="")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--language", default="en")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rec = make_rec(args)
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
        rec.decode_stream(s)
        text = s.result.text.strip()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2), "hyp": text})
        print(f"[bench-offline:{args.kind}] {wav.stem} wall={wall:.2f}s hyp={text[:60]!r}", flush=True)
    summary = {"kind": args.kind, "tag": args.tag, "n": len(rows),
               "wer": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "cer": round(corpus_cer(refs_l, hyps_l), 4) if rows else None,
               "rtf": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[bench-offline:{args.kind}] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench-offline:{args.kind}] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
