#!/usr/bin/env python3
"""VAD-segment hybrid: segment long-form audio with Silero VAD, decode each
segment with the unchanged offline Indic graph (per-segment utterance stats +
full bidirectional context inside the segment), concatenate.

Hypothesis (consensus #1): natural sentence boundaries restore near-offline
conditions (normalization stats, right context from trailing silence) at
~1x replay compute, beating sliding-window ctxwin on long-form.
Segments longer than --max-seg-s are sub-split with ctxwin-style sliding
windows committed by agreement (simple: decode each W-second sub-window with
S step overlap and take the centre S seconds' text via frame-commit -- reuse
indic_context_commit.run_utt on the segment mel if available; fallback:
split at VAD-internal pauses by forcing min_silence smaller).

Usage (VM):
  python experiments/vad_hybrid.py --wav-file ~/stt-research/data/bench/long10_hi.wav \
      --refs ~/stt-research/data/bench/long10_hi_refs.json --out results/vad_long10.json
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

from frost.wer import corpus_wer, wer

HOME = Path.home()
STT = HOME / "stt-research"
ONNX = STT / "models/parismita/hi/model.int8.onnx"
TOKENS = STT / "models/parismita/tokens.txt"
VAD_MODEL = STT / "models/silero_vad_v5.onnx"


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


def vad_segments(x, threshold=0.5, min_silence_s=0.5, min_speech_s=0.3, pad_s=0.15):
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_s
    cfg.silero_vad.min_speech_duration = min_speech_s
    cfg.sample_rate = 16000
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=300)
    # Canonical usage: feed in 100 ms chunks (whole-file feed misbehaves).
    step = 1600
    for i in range(0, len(x), step):
        vad.accept_waveform(x[i:i + step])
    vad.flush()
    segs = []
    while not vad.empty():
        s = vad.front  # property in sherpa-onnx python bindings
        vad.pop()
        # s.start is in SAMPLES (measured: 1941183 for a 121.7 s file)
        segs.append((int(s.start), np.asarray(s.samples, dtype=np.float32)))
    # Return raw (start_samp, end_samp) ranges; padding/merging happen in caller.
    return [(st, st + len(sm)) for st, sm in segs if len(sm) >= 1600]


def merge_short_ranges(ranges, min_samp):
    """Merge ranges shorter than min_samp into the NEXT range (last into prev).

    Short segments decode to junk insertions (measured on long_hi3: a 1.76 s
    segment produced spurious words). Joint decode of merged ranges restores
    context. Audio between merged ranges (the silence gap) is included.
    """
    if min_samp <= 0 or len(ranges) <= 1:
        return ranges
    merged = []
    cur_s, cur_e = ranges[0]
    for s, e in ranges[1:]:
        if e - cur_s < min_samp:
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def apply_pad(x, ranges, pad_samp):
    out = []
    for s, e in ranges:
        lo = max(0, s - pad_samp)
        hi = min(len(x), e + pad_samp)
        out.append((lo / 16000.0, x[lo:hi]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-file", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-silence-s", type=float, default=0.5)
    ap.add_argument("--min-speech-s", type=float, default=0.3)
    ap.add_argument("--pad-s", type=float, default=0.15)
    ap.add_argument("--min-seg-s", type=float, default=0.0,
                    help="merge decode ranges shorter than this into the next range")
    ap.add_argument("--max-seg-s", type=float, default=20.0,
                    help="segments longer than this are flagged (not split in v1)")
    args = ap.parse_args()

    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    if isinstance(refs_raw, dict):
        ref = refs_raw.get("text", "")
    else:
        ref = refs_raw[0]["text"] if refs_raw else ""

    x = read_wav16(args.wav_file)
    dur = len(x) / 16000.0
    t0 = time.perf_counter()
    ranges = vad_segments(x, threshold=args.threshold, min_silence_s=args.min_silence_s,
                          min_speech_s=args.min_speech_s, pad_s=args.pad_s)
    ranges = merge_short_ranges(ranges, int(args.min_seg_s * 16000))
    segs = apply_pad(x, ranges, int(args.pad_s * 16000))
    vad_s = time.perf_counter() - t0
    print(f"[vad] {len(segs)} segments, vad_time={vad_s:.2f}s", flush=True)
    for i, (st, sx) in enumerate(segs):
        print(f"[vad] seg{i} start={st:.2f}s dur={len(sx)/16000:.2f}s", flush=True)

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(ONNX), tokens=str(TOKENS), num_threads=1,
        decoding_method="greedy_search", provider="cpu")

    rows, hyps = [], []
    tot_wall = vad_s
    for i, (st, sx) in enumerate(segs):
        t1 = time.perf_counter()
        s = rec.create_stream()
        s.accept_waveform(16000, sx)
        rec.decode_stream(s)
        text = s.result.text.strip()
        dt = time.perf_counter() - t1
        tot_wall += dt
        hyps.append(text)
        rows.append({"seg": i, "start_s": round(st, 2), "dur_s": round(len(sx) / 16000, 2),
                     "wall_s": round(dt, 2), "hyp": text,
                     "overlong": len(sx) / 16000 > args.max_seg_s})
    full = " ".join(h for h in hyps if h).strip()
    summary = {
        "n_segments": len(segs), "audio_s": round(dur, 1),
        "wer": round(wer(ref, full), 4),
        "rtf": round(tot_wall / dur, 4) if dur else None,
        "seg_dur_median_s": round(float(np.median([len(sx) for _, sx in segs]) / 16000), 2) if segs else None,
        "seg_dur_max_s": round(max(len(sx) for _, sx in segs) / 16000, 2) if segs else None,
        "n_overlong": sum(r["overlong"] for r in rows),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    print(f"[vad] SUMMARY {summary}", flush=True)
    print(f"[vad] FULL HYP: {full[:300]!r}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"evidence_status": "MEASURED-LOCAL (VM)", "summary": summary,
                               "hyp": full, "ref": ref, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[vad] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
