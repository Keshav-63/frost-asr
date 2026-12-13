#!/usr/bin/env python3
"""Session bench for the English VAD-segment route (dir mode, like engine_bench).

Feeds each wav in 320 ms pushes through FrostASR.from_en_vad; WER on
committed text, wall RTF, first-commit fed seconds, peak RSS.
Compare vs native-streaming baselines (experiments/bench_native_en.py).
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--chunk-ms", type=int, default=320)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(STT / "models/parismita-en/model.int8.onnx"))
    ap.add_argument("--tokens", default=str(STT / "models/parismita-en/tokens.txt"))
    ap.add_argument("--logit", action="store_true", help="logit beam+WS decode per segment (frontend_hi.pt)")
    ap.add_argument("--frontend", default=str(STT / "models/frontend_hi.pt"))
    args = ap.parse_args()

    if args.logit:
        engine = FrostASR.from_en_vad_logit(
            args.model, args.frontend, args.tokens,
            str(STT / "models/silero_vad_v5.onnx"),
            threads=1, min_silence_s=0.5, pad_s=0.4, max_seg_s=15.0, ws_boost=5.0)
    else:
        engine = FrostASR.from_en_vad(
            args.model,
            args.tokens,
            str(STT / "models/silero_vad_v5.onnx"),
            threads=1, min_silence_s=0.5, pad_s=0.4, max_seg_s=15.0)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    chunk_n = int(16000 * args.chunk_ms / 1000)
    rows, refs_l, hyps_l = [], [], []
    tot_wall = tot_audio = 0.0
    first_commits = []
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        session = engine.create_session()
        fed = 0
        first_commit_fed = None
        n_prov = 0
        t0 = time.perf_counter()
        for i in range(0, len(x), chunk_n):
            piece = x[i:i + chunk_n]
            fed += len(piece)
            for ev in session.push_audio(piece, 16000):
                if ev.stability == "committed" and first_commit_fed is None:
                    first_commit_fed = fed / 16000.0
                if ev.stability == "provisional":
                    n_prov += 1
        final = session.finalize()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        if first_commit_fed is not None:
            first_commits.append(first_commit_fed)
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(final.committed_text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2),
                     "first_commit_fed_s": first_commit_fed, "n_prov": n_prov,
                     "replay_ratio": round(session.replay_ratio, 3),
                     "hyp": final.committed_text})
        print(f"[envad-bench] {wav.stem} wall={wall:.2f}s first_commit={first_commit_fed} "
              f"prov={n_prov} hyp={final.committed_text[:60]!r}", flush=True)
    summary = {"route": "en_vad_segment", "n": len(rows),
               "wer_committed": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf_wall": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "first_commit_fed_s_median": round(float(np.median(first_commits)), 2) if first_commits else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[envad-bench] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[envad-bench] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
