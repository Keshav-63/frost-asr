#!/usr/bin/env python3
"""Session-level bench for the VAD-segment route: streams a long-form file
in 320 ms pushes through FrostASR.from_indic_vad, records when (in fed-audio
seconds) each segment commits, final WER/RTF vs committed text.
Compare vs offline-segment vad_hybrid (WER 14.61% RTF 0.087 on long10_hi).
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

from frost import FrostASR
from frost.wer import wer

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-file", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-silence-s", type=float, default=0.5)
    ap.add_argument("--pad-s", type=float, default=0.15)
    ap.add_argument("--chunk-ms", type=int, default=320)
    args = ap.parse_args()

    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    ref = refs_raw.get("text", "") if isinstance(refs_raw, dict) else refs_raw[0]["text"]

    engine = FrostASR.from_indic_vad(
        str(STT / "models/parismita/hi/model.int8.onnx"),
        str(STT / "models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"),
        str(STT / "models/parismita/tokens.txt"),
        str(STT / "models/silero_vad_v5.onnx"),
        min_silence_s=args.min_silence_s, pad_s=args.pad_s, threads=1)
    session = engine.create_session()

    x = read_wav16(args.wav_file)
    dur = len(x) / 16000.0
    chunk_n = int(16000 * args.chunk_ms / 1000)
    commits = []
    t0 = time.perf_counter()
    fed = 0
    for i in range(0, len(x), chunk_n):
        piece = x[i:i + chunk_n]
        fed += len(piece)
        for ev in session.push_audio(piece, 16000):
            commits.append({"fed_s": round(fed / 16000.0, 2), "emit_s": round(ev.emit_time_s, 2),
                            "start_s": ev.start_time_s, "end_s": ev.end_time_s,
                            "text": ev.text.strip()})
            print(f"[vad-session] commit fed={fed/16000:.1f}s seg=[{ev.start_time_s},{ev.end_time_s}] {ev.text.strip()[:50]!r}", flush=True)
    final = session.finalize()
    wall = time.perf_counter() - t0
    summary = {"wer": round(wer(ref, final.committed_text), 4),
               "rtf": round(wall / dur, 4) if dur else None,
               "audio_s": round(dur, 1), "n_commits": len(commits),
               "replay_ratio": round(session.replay_ratio, 3),
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[vad-session] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "hyp": final.committed_text,
                               "ref": ref, "commits": commits}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[vad-session] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
