#!/usr/bin/env python3
"""StreamSessionV2 bench: WER, wall RTF, commit-lag percentiles, forced rate.

Modes: --wav-dir DIR --refs FILE (multi-clip) or --wav-file F --refs FILE
(single long file, refs dict or one-entry list). Feeds 320 ms pushes.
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
from frost.wer import corpus_wer, wer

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
    ap.add_argument("--wav-dir", default="")
    ap.add_argument("--wav-file", default="")
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--fusion", default="F0")
    ap.add_argument("--norm-mode", default="N0")
    ap.add_argument("--ws-boost", type=float, default=5.0)
    ap.add_argument("--lang", choices=["en", "hi"], default="en")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.lang == "hi":
        engine = FrostASR.from_hi_stream_v2(
            str(STT / "models/parismita/hi/model.int8.onnx"),
            str(STT / "models/frontend_hi.pt"),
            str(STT / "models/parismita/tokens.txt"),
            threads=1, fusion=args.fusion, norm_mode=args.norm_mode,
            ws_boost=None)  # TECH_PACK is English; Hindi WS deferred
    else:
        engine = FrostASR.from_en_stream_v2(
            str(STT / "models/parismita-en/model.int8.onnx"),
            str(STT / "models/frontend_hi.pt"),
            str(STT / "models/parismita-en/tokens.txt"),
            threads=1, fusion=args.fusion, norm_mode=args.norm_mode,
            ws_boost=(None if args.ws_boost < 0 else args.ws_boost))
    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    if args.wav_file:
        wavs = [Path(args.wav_file)]
        refs = {wavs[0].stem: refs_raw.get("text", "")} if isinstance(refs_raw, dict) else \
            {wavs[0].stem: refs_raw[0]["text"]}
    else:
        refs = {r["id"]: r["text"] for r in refs_raw}
        wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    chunk_n = int(16000 * 0.32)
    rows, refs_l, hyps_l = [], [], []
    tot_wall = tot_audio = 0.0
    all_lags, first_provs, first_commits = [], [], []
    for wav in wavs:
        x = read_wav16(wav)
        dur = len(x) / 16000.0
        session = engine.create_session()
        fed = 0
        first_prov = first_commit = None
        lags = []
        n_prov = 0
        t0 = time.perf_counter()
        for i in range(0, len(x), chunk_n):
            piece = x[i:i + chunk_n]
            fed += len(piece)
            for ev in session.push_audio(piece, 16000):
                fed_s = fed / 16000.0
                if ev.stability == "provisional":
                    n_prov += 1
                    if first_prov is None:
                        first_prov = fed_s
                elif ev.stability == "committed":
                    if first_commit is None:
                        first_commit = fed_s
                    if ev.end_time_s is not None:
                        lags.append(max(0.0, fed_s - ev.end_time_s))
        final = session.finalize()
        wall = time.perf_counter() - t0
        tot_wall += wall
        tot_audio += dur
        all_lags += lags
        if first_prov is not None:
            first_provs.append(first_prov)
        if first_commit is not None:
            first_commits.append(first_commit)
        ref = refs.get(wav.stem, "")
        refs_l.append(ref)
        hyps_l.append(final.committed_text)
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "wall_s": round(wall, 2),
                     "first_prov_fed_s": first_prov, "first_commit_fed_s": first_commit,
                     "n_prov": n_prov, "lag_p50": round(float(np.percentile(lags, 50)), 2) if lags else None,
                     "lag_p95": round(float(np.percentile(lags, 95)), 2) if lags else None,
                     "forced": session.controller.forced_count,
                     "replay_ratio": round(session.replay_ratio, 3),
                     "hyp": final.committed_text})
        print(f"[v2-bench] {wav.stem} wall={wall:.2f}s first_prov={first_prov} "
              f"first_commit={first_commit} forced={session.controller.forced_count}", flush=True)

    def pct(v, q):
        return round(float(np.percentile(v, q)), 2) if v else None

    summary = {"route": "en_stream_v2", "fusion": args.fusion, "norm_mode": args.norm_mode,
               "ws_boost": args.ws_boost, "n": len(rows),
               "wer_committed": round(corpus_wer(refs_l, hyps_l), 4) if rows else None,
               "rtf_wall": round(tot_wall / tot_audio, 4) if tot_audio else None,
               "first_prov_fed_s_median": round(float(np.median(first_provs)), 2) if first_provs else None,
               "first_commit_fed_s_median": round(float(np.median(first_commits)), 2) if first_commits else None,
               "lag_p50_s": pct(all_lags, 50), "lag_p95_s": pct(all_lags, 95),
               "forced_total": sum(r["forced"] for r in rows),
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    print(f"[v2-bench] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v2-bench] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
