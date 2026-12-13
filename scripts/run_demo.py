#!/usr/bin/env python3
"""Engine v1 demo: feed a wav in chunks, print committed/provisional events.

Routes (VM paths via flags):
  --route indic        IndicConformer offline export (blackbox_window)
  --route transducer   Candidate B sherpa bundle (native_streaming)
  --route zipformer2   Candidate A sherpa export (native_streaming)
  --route ctxwin       IndicConformer context-window commit (buffered)
  --route vad          IndicConformer VAD-segment hybrid (best long-form)

Example:
  python scripts/run_demo.py --route indic \
    --model ~/stt-research/models/parismita/hi/model.int8.onnx \
    --tokens ~/stt-research/models/parismita/tokens.txt \
    --wav ~/stt-research/data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=["indic", "transducer", "zipformer2", "ctxwin", "vad"], required=True)
    ap.add_argument("--onnx", default="", help="ctxwin/vad: sherpa graph path")
    ap.add_argument("--nemo", default="", help="ctxwin/vad: .nemo path (frontend tensors)")
    ap.add_argument("--vad-model", default="", help="vad: silero VAD onnx path")
    ap.add_argument("--min-silence-s", type=float, default=0.5, help="vad: segment split silence")
    ap.add_argument("--pad-s", type=float, default=0.4, help="vad: context pad around segments")
    ap.add_argument("--window-s", type=float, default=12.0)
    ap.add_argument("--left-s", type=float, default=2.0)
    ap.add_argument("--right-s", type=float, default=2.0)
    ap.add_argument("--norm-mode", default="window", choices=["window", "frozen2s"])
    ap.add_argument("--lang-prefix", default="", help="transducer: strip leading lang token e.g. hi>")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--tokens", default="")
    ap.add_argument("--encoder", default="")
    ap.add_argument("--decoder", default="")
    ap.add_argument("--joiner", default="")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-ms", type=int, default=320)
    ap.add_argument("--step-s", type=float, default=2.0, help="indic windowed re-decode step")
    ap.add_argument("--min-prefix-s", type=float, default=3.0, help="indic: first decode at this prefix length")
    ap.add_argument("--hold-words", type=int, default=2)
    ap.add_argument("--ref", default="")
    args = ap.parse_args()

    import soundfile as sf

    from frost.engine import FrostASR
    from frost.wer import wer

    if args.route == "indic":
        engine = FrostASR.from_sherpa_indic(args.model, args.tokens, threads=args.threads,
                                            step_s=args.step_s, hold_words=args.hold_words,
                                            min_prefix_s=args.min_prefix_s)
    elif args.route == "ctxwin":
        engine = FrostASR.from_indic_context_window(
            args.onnx, args.nemo, args.tokens, window_s=args.window_s, step_s=args.step_s,
            left_s=args.left_s, right_s=args.right_s, norm_mode=args.norm_mode,
            threads=args.threads)
    elif args.route == "vad":
        engine = FrostASR.from_indic_vad(
            args.onnx, args.nemo, args.tokens, args.vad_model,
            min_silence_s=args.min_silence_s, pad_s=args.pad_s,
            threads=args.threads)
    elif args.route == "transducer":
        engine = FrostASR.from_sherpa_transducer(args.tokens, args.encoder, args.decoder,
                                                 args.joiner, threads=args.threads,
                                                 hold_words=args.hold_words,
                                                 lang_prefix=args.lang_prefix)
    else:
        engine = FrostASR.from_sherpa_zipformer2_ctc(args.tokens, args.model,
                                                     threads=args.threads,
                                                     hold_words=args.hold_words)

    arr, sr = sf.read(args.wav, dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    session = engine.create_session()
    print(f"[demo] route={args.route} mode={session.certificate['mode']} "
          f"encode_once={session.certificate['encode_once']} wav={Path(args.wav).name} "
          f"dur={len(arr)/sr:.2f}s sr={sr}", flush=True)

    chunk_n = int(sr * args.chunk_ms / 1000)
    committed_seen = ""
    t0 = time.perf_counter()
    for i in range(0, len(arr), chunk_n):
        for ev in session.push_audio(arr[i:i + chunk_n], sr):
            fed = min(len(arr), i + chunk_n) / sr
            if ev.stability == "committed":
                committed_seen += (" " if committed_seen else "") + ev.text
                print(f"[demo] t={fed:5.2f}s COMMIT    {ev.text!r}", flush=True)
            else:
                print(f"[demo] t={fed:5.2f}s provisional {ev.text!r}", flush=True)
        # invariant: session committed text must equal what we assembled
        # (ctxwin/vad deltas carry their own separators; skip assembly assert there)
        if args.route not in ("ctxwin", "vad"):
            assert session.committed_text == committed_seen, (session.committed_text, committed_seen)
    final = session.finalize()
    wall = time.perf_counter() - t0
    m = final.metrics
    print(f"[demo] FINAL({final.mode}): {final.text!r}", flush=True)
    print(f"[demo] committed: {final.committed_text!r}", flush=True)
    print(f"[demo] wall={wall:.2f}s audio={m.audio_duration_s:.2f}s rtf={m.rtf} "
          f"first_commit_ms={m.first_token_latency_ms} replayed_s={session.certificate['replayed_audio_s']:.1f}",
          flush=True)
    if hasattr(session, "replay_ratio"):
        print(f"[demo] replay_ratio={session.replay_ratio:.2f} (blackbox_window; 1.0 = no replay)", flush=True)
    if args.ref:
        print(f"[demo] WER={wer(args.ref, final.text):.4f} ref={args.ref[:80]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
