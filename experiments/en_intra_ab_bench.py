#!/usr/bin/env python3
"""A/B bench: EN VAD session with intra-segment commits ON vs OFF.

Same Parakeet sherpa-text model, same Monsoon clips, 320 ms pushes.
Reports committed-text WER for both, plus audio-time commit lag
(fed_audio_s at emit minus word end_s, from event spans) for intra mode.
Baseline reference: segment-final-only Parakeet session = 7.93% (prior).
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from frost.vad_engine import EnglishVadSegmentSession
from frost.wer import corpus_wer

HOME = Path.home()
STT = HOME / "stt-research"
P110 = STT / "models/parakeet110/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"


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


def run_mode(rec, vad, wavs, refs, sess_kw: dict, chunk_n: int):
    hyps, lags, firsts = [], [], []
    for wav in wavs:
        x = read_wav16(wav)
        s = EnglishVadSegmentSession(
            rec, vad_model_path=vad, threads=1, min_silence_s=0.5,
            pad_s=0.4, max_seg_s=15.0, **sess_kw)
        fed = 0
        clip_lags, first = [], None
        for i in range(0, len(x), chunk_n):
            piece = x[i:i + chunk_n]
            fed += len(piece)
            for ev in s.push_audio(piece, 16000):
                if ev.stability == "committed":
                    if first is None:
                        first = fed / 16000.0
                    clip_lags.append(fed / 16000.0 - ev.end_time_s)
        final = s.finalize()
        hyps.append(final.committed_text)
        lags.extend(clip_lags)
        firsts.append(first)
        print(f"[intra-ab] {sess_kw} {wav.stem} hyp={final.committed_text[:60]!r}", flush=True)
    wer = corpus_wer([refs[w.stem] for w in wavs], hyps)
    lag_stats = None
    if lags:
        a = sorted(lags)
        lag_stats = {"n_commits": len(a),
                     "p50_s": round(a[len(a) // 2], 2),
                     "p95_s": round(a[min(len(a) - 1, int(0.95 * len(a)))], 2),
                     "max_s": round(a[-1], 2)}
    return {"wer": round(wer, 4), "hyps": hyps, "commit_lag": lag_stats,
            "first_commit_fed_s": [None if f is None else round(f, 2) for f in firsts]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(STT / "data/bench/monsoon"))
    ap.add_argument("--refs", default=str(STT / "data/bench/monsoon_refs.json"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(P110 / "model.int8.onnx"), tokens=str(P110 / "tokens.txt"),
        num_threads=1, decoding_method="greedy_search", provider="cpu")
    vad = str(STT / "models/silero_vad_v5.onnx")
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[:args.limit]
    chunk_n = 5120
    configs = [
        ("off", dict(intra_commit=False)),
        ("gated6_g128_la2", dict(intra_commit=True, intra_guard_s=1.28,
                                 intra_min_seg_s=6.0, intra_agree=2)),
        ("gated0_g256_la2", dict(intra_commit=True, intra_guard_s=2.56,
                                 intra_min_seg_s=0.0, intra_agree=2)),
        ("gated6_g128_la3", dict(intra_commit=True, intra_guard_s=1.28,
                                 intra_min_seg_s=6.0, intra_agree=3)),
    ]
    out = {"n": len(wavs), "model": "parakeet110-int8 sherpa-text", "configs": {}}
    for name, kw in configs:
        t0 = time.time()
        res = run_mode(rec, vad, wavs, refs, kw, chunk_n)
        res["wall_s"] = round(time.time() - t0, 1)
        res["kwargs"] = kw
        out["configs"][name] = res
        print(f"[intra-ab] {name} WER={res['wer']} lag={res['commit_lag']}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[intra-ab] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
