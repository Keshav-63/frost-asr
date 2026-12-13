#!/usr/bin/env python3
"""Smoke test for the English context-window route (FrostASR.from_en_context_window).

Decodes a wav whole-file with the sherpa parismita-en offline recognizer as
reference, then replays it through an en context-window session in 320 ms
pushes with a window large enough to cover the file in a single window, so
finalize().committed_text should equal the reference text exactly.
"""
import argparse
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sherpa_onnx

from frost import FrostASR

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
    ap.add_argument("--wav", default=str(STT / "data/bench/long_en3.wav"))
    ap.add_argument("--onnx", default=str(STT / "models/parismita-en/model.int8.onnx"))
    ap.add_argument("--tokens", default=str(STT / "models/parismita-en/tokens.txt"))
    ap.add_argument("--frontend", default=str(STT / "models/frontend_hi.pt"))
    ap.add_argument("--window-s", type=float, default=None,
                    help="context window in seconds (default: wav duration + 5 s)")
    args = ap.parse_args()

    x = read_wav16(args.wav)
    dur = len(x) / 16000.0
    window_s = args.window_s if args.window_s is not None else dur + 5.0
    print(f"[en-ctxwin-smoke] wav={args.wav} dur={dur:.2f}s window_s={window_s:.2f}",
          flush=True)

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=args.onnx, tokens=args.tokens, num_threads=1,
        decoding_method="greedy_search", provider="cpu")
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    reference = s.result.text.strip()

    engine = FrostASR.from_en_context_window(
        args.onnx, args.frontend, args.tokens,
        window_s=window_s, step_s=2.0, left_s=2.0, right_s=2.0,
        norm_mode="window", threads=1)
    session = engine.create_session()
    chunk_n = int(16000 * 320 / 1000)
    for i in range(0, len(x), chunk_n):
        session.push_audio(x[i:i + chunk_n], 16000)
    committed = session.finalize().committed_text.strip()

    ok = committed == reference
    print(f"[en-ctxwin-smoke] {'PASS' if ok else 'FAIL'} "
          f"reference_len={len(reference)} committed_len={len(committed)}", flush=True)
    print(f"[en-ctxwin-smoke] reference[:300]: {reference[:300]!r}", flush=True)
    print(f"[en-ctxwin-smoke] committed[:300]: {committed[:300]!r}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
