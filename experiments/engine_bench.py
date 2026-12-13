#!/usr/bin/env python3
"""With-Frost engine bench: WER/RTF/first-commit through FrostASR sessions.

Routes (VM paths): henil | candA | candB | ctxwin
Feeds wav in 320ms pushes via session.push_audio; WER on committed text.
Compare against direct-sherpa numbers (test_* scripts / indic_arms).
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


def make_engine(route: str) -> FrostASR:
    if route == "henil":
        b = STT / "models/henil-640/640ms"
        return FrostASR.from_sherpa_transducer(
            str(b / "tokens.txt"), str(b / "encoder.int8.onnx"),
            str(b / "decoder.int8.onnx"), str(b / "joiner-hi.int8.onnx"),
            threads=1, lang_prefix="hi>")
    if route == "candA":
        return FrostASR.from_sherpa_zipformer2_ctc(
            str(STT / "models/streaming-hi-hinglish/tokens.txt"),
            str(STT / "models/streaming-hi-hinglish/exp/ctc-epoch-99-avg-1-chunk-16,32,64,-1-left-64,128,256,-1.int8.onnx"),
            threads=1)
    if route == "candB":
        d = STT / "models/streaming-en-indian"
        return FrostASR.from_sherpa_transducer(
            str(d / "tokens.txt"),
            str(d / "encoder-epoch-10-avg-5-chunk-64-left-256.int8.onnx"),
            str(d / "decoder-epoch-10-avg-5-chunk-64-left-256.int8.onnx"),
            str(d / "joiner-epoch-10-avg-5-chunk-64-left-256.int8.onnx"),
            threads=1)
    if route == "ctxwin":
        return FrostASR.from_indic_context_window(
            str(STT / "models/parismita/hi/model.int8.onnx"),
            str(STT / "models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"),
            str(STT / "models/parismita/tokens.txt"),
            window_s=12.0, step_s=2.0, left_s=2.0, right_s=2.0, norm_mode="window", threads=1)
    raise ValueError(route)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True, choices=["henil", "candA", "candB", "ctxwin"])
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--chunk-ms", type=int, default=320)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    engine = make_engine(args.route)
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
        t0 = time.perf_counter()
        for i in range(0, len(x), chunk_n):
            piece = x[i:i + chunk_n]
            fed += len(piece)
            for ev in session.push_audio(piece, 16000):
                if ev.stability == "committed" and first_commit_fed is None:
                    first_commit_fed = fed / 16000.0
        final = session.finalize()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        if first_commit_fed is not None:
            first_commits.append(first_commit_fed)
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(final.committed_text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2),
                     "first_commit_fed_s": first_commit_fed, "hyp": final.committed_text})
        print(f"[engine-bench:{args.route}] {wav.stem} wall={wall:.2f}s first_commit_fed={first_commit_fed} hyp={final.committed_text[:50]!r}", flush=True)
    summary = {"route": args.route, "n": len(rows),
               "wer_committed": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "first_commit_fed_s_median": round(float(np.median(first_commits)), 2) if first_commits else None,
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[engine-bench:{args.route}] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[engine-bench:{args.route}] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
