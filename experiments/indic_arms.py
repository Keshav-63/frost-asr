#!/usr/bin/env python3
"""Phase-1 WER arms for IndicConformer (sherpa int8 offline export) on the VM.

Arms (all black-box through the same OfflineRecognizer.from_nemo_ctc):
  offline    : one decode of the whole utterance (reference)
  naive      : decode fixed-length chunks independently, concatenate text
  sliding    : overlapping windows + LocalAgreement-style common-prefix commit

A true stale-cache arm is NOT possible through this black-box interface
(it needs internal encoder state); it is deferred to the torch/NeMo probe.
This script therefore quantifies boundary collapse (naive) and the cost of
the practical no-training baseline (sliding), which any reflow engine must beat.

Run on the VM, e.g.:
  PYTHONPATH=/path/to/frost-asr ~/stt-research/venv/bin/python \
    experiments/indic_arms.py --limit 20 --threads 1 --out results/indic_arms_mucs20_t1.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import sherpa_onnx
    import soundfile as sf
except ImportError as e:  # pragma: no cover - VM-only script
    raise SystemExit(f"VM deps missing ({e}); run inside ~/stt-research/venv on keshav-dev-vm")

from frost.wer import corpus_cer, corpus_wer  # noqa: E402


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def decode(rec, arr, sr: int) -> str:
    stream = rec.create_stream()
    stream.accept_waveform(sr, arr)
    rec.decode_stream(stream)
    return stream.result.text.strip()


def load_wav(path: Path):
    arr, sr = sf.read(str(path), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def arm_naive(rec, arr, sr: int, chunk_s: float) -> str:
    n = int(chunk_s * sr)
    parts = []
    for i in range(0, len(arr), n):
        seg = arr[i:i + n]
        if len(seg) < int(0.1 * sr):
            continue
        t = decode(rec, seg, sr)
        if t:
            parts.append(t)
    return " ".join(parts)


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def arm_sliding(rec, arr, sr: int, window_s: float, step_s: float) -> str:
    """LocalAgreement-lite: commit word prefix agreed by consecutive windows."""
    win, step = int(window_s * sr), int(step_s * sr)
    if len(arr) <= win:
        return decode(rec, arr, sr)
    committed: list[str] = []
    prev_words: list[str] | None = None
    starts = list(range(0, max(1, len(arr) - win + 1), step))
    if starts[-1] != len(arr) - win:
        starts.append(len(arr) - win)
    for s in starts:
        words = decode(rec, arr[s:s + win], sr).split()
        if prev_words is not None:
            agree = _common_prefix_len(words, prev_words)
            # indices are window-relative; map committed count by agreement on
            # the overlapping tail is approximate -- we commit the agreed
            # prefix of the current window beyond what is already committed
            # only when the window advanced, using word-count bookkeeping.
            new_commit = words[:agree]
            if len(new_commit) > len(committed):
                # Only extend if the agreed prefix extends our committed text
                if committed == new_commit[:len(committed)]:
                    committed = new_commit
        prev_words = words
    final_words = decode(rec, arr[starts[-1]:starts[-1] + win], sr).split()
    if committed and final_words[:len(committed)] == committed:
        return " ".join(final_words)
    return " ".join(committed + final_words[len(committed):]) if committed else " ".join(final_words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True, help="json list of {id,text,...}")
    ap.add_argument("--model", required=True, help="path to model.int8.onnx")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-s", type=float, default=2.0)
    ap.add_argument("--window-s", type=float, default=6.0)
    ap.add_argument("--step-s", type=float, default=2.0)
    ap.add_argument("--arms", default="offline,naive,sliding")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    if not wavs:
        raise SystemExit(f"no wavs under {args.wav_dir}")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    t0 = time.perf_counter()
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=args.model, tokens=args.tokens, num_threads=args.threads,
        decoding_method="greedy_search", provider="cpu")
    load_s = time.perf_counter() - t0
    print(f"[indic-arms] loaded in {load_s:.2f}s peakRSS={peak_mb():.0f}MB arms={arms} n={len(wavs)}", flush=True)

    rows = []
    agg = {a: {"refs": [], "hyps": [], "audio_s": 0.0, "compute_s": 0.0} for a in arms}
    for wav in wavs:
        ref = refs.get(wav.stem, "")
        arr, sr = load_wav(wav)
        dur = len(arr) / sr
        row = {"id": wav.stem, "audio_s": round(dur, 3), "ref": ref}
        for arm in arms:
            ta = time.perf_counter()
            if arm == "offline":
                hyp = decode(rec, arr, sr)
            elif arm == "naive":
                hyp = arm_naive(rec, arr, sr, args.chunk_s)
            elif arm == "sliding":
                hyp = arm_sliding(rec, arr, sr, args.window_s, args.step_s)
            else:
                raise SystemExit(f"unknown arm {arm}")
            dt = time.perf_counter() - ta
            row[arm] = {"hyp": hyp, "time_s": round(dt, 3)}
            agg[arm]["refs"].append(ref)
            agg[arm]["hyps"].append(hyp)
            agg[arm]["audio_s"] += dur
            agg[arm]["compute_s"] += dt
            print(f"[indic-arms] {wav.stem} {arm} audio={dur:.2f}s time={dt:.2f}s", flush=True)
        rows.append(row)

    summary = {}
    for arm, a in agg.items():
        summary[arm] = {
            "n": len(a["refs"]), "audio_s": round(a["audio_s"], 3),
            "compute_s": round(a["compute_s"], 3),
            "rtf": round(a["compute_s"] / a["audio_s"], 4) if a["audio_s"] else None,
            "wer": round(corpus_wer(a["refs"], a["hyps"]), 4),
            "cer": round(corpus_cer(a["refs"], a["hyps"]), 4),
        }
        print(f"[indic-arms] SUMMARY {arm}: {summary[arm]}", flush=True)

    out = {"threads": args.threads, "load_s": round(load_s, 3),
           "peak_rss_mb": round(peak_mb(), 1),
           "config": {"chunk_s": args.chunk_s, "window_s": args.window_s, "step_s": args.step_s,
                      "limit": args.limit, "wav_dir": str(args.wav_dir), "refs": str(args.refs),
                      "model": args.model},
           "summary": summary, "rows": rows}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[indic-arms] wrote {out_path} peakRSS={peak_mb():.0f}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
