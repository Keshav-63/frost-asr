#!/usr/bin/env python3
"""Step 0.3 — Stock offline window curve T_off(L) + RSS (FROST realtime master plan).

Measures stock whole-prefix offline inference cost (mel_frontend utterance norm ->
single_shot_encode -> batch_tdt greedy) on one long LibriSpeech utterance sliced to
dur_s in {0.64..10.0}. For each thread count: model load time, steady/peak RSS,
median/p95 wall ms (default 10 reps after 3 warm-ups) for encoder, decoder and total.
Heavy lock is held for the whole run. Output: results/wave16_offline_window_curve.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments.offline_libri_bench import HeavyEvalLock, _decode_audio, _iter_parquet  # noqa: E402

DURATIONS = [0.64, 0.96, 1.28, 1.60, 2.00, 2.56, 3.20, 4.00, 4.80, 6.40, 8.00, 10.00]


def _rss_mb() -> float:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1048576.0, 1)
    except Exception:  # noqa: BLE001
        return -1.0


def _stats(vals) -> dict:
    v = sorted(float(x) for x in vals)
    n = len(v)
    if not n:
        return {"n": 0}
    return {
        "n": n, "mean": round(float(np.mean(v)), 4), "p50": round(v[n // 2], 4),
        "p95": round(v[min(n - 1, int(0.95 * n))], 4), "min": round(v[0], 4), "max": round(v[-1], 4),
    }


def _find_long_utterance(min_dur_s: float):
    parquet = TMP / "librispeech" / "test.clean.parquet"
    for idx, uid, raw_audio, ref in _iter_parquet(parquet, {"id"}):
        x = _decode_audio(raw_audio)
        if len(x) / 16000.0 >= min_dur_s:
            return {"split": "test-clean", "idx": idx, "uid": uid, "ref": ref, "audio": x}
    raise RuntimeError(f"no utterance >= {min_dur_s}s found")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--durations", default=",".join(str(d) for d in DURATIONS))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--threads-list", default="2,1")
    ap.add_argument("--cache-dir", default=str(TMP / "wave12" / "rewind_onnx_cache"))
    ap.add_argument("--out-json", default="results/wave16_offline_window_curve.json")
    args = ap.parse_args(argv)
    durations = [float(d) for d in args.durations.split(",") if d.strip()]
    thread_counts = [int(t) for t in args.threads_list.split(",") if t.strip()]

    utt = _find_long_utterance(max(durations) + 0.25)
    print(f"[probe] utterance {utt['uid']} dur={len(utt['audio'])/16000.0:.2f}s", flush=True)
    rows = []
    lock = HeavyEvalLock(TMP / "heavy_eval.lock", "wave16-offline-window-curve")
    lock.acquire()
    try:
            for threads in thread_counts:
                rss0 = _rss_mb()
                t0 = time.perf_counter()
                sess = se.build_encoder_session(None, lookahead_q=16, threads=threads, arena=True,
                                                cache_dir=Path(args.cache_dir), verbose=False, check=True)
                tdt = se.TDTDecoder(None, threads=threads)
                load_s = time.perf_counter() - t0
                rss_load = _rss_mb()
                print(f"[probe] threads={threads} loaded in {load_s:.2f}s rss={rss_load}MB", flush=True)
                peak_rss = rss_load
                for dur in durations:
                    x = utt["audio"][: int(dur * 16000)]
                    mel = se.mel_frontend(np.ascontiguousarray(x, dtype=np.float32))
                    enc_times, dec_times, wall_times, hyp = [], [], [], ""
                    total = args.warmups + args.reps
                    for i in range(total):
                        t1 = time.perf_counter()
                        frames = se.single_shot_encode(sess, mel)
                        t2 = time.perf_counter()
                        hyp, _ = se.batch_tdt(tdt, frames)
                        t3 = time.perf_counter()
                        peak_rss = max(peak_rss, _rss_mb())
                        if i >= args.warmups:
                            enc_times.append(t2 - t1)
                            dec_times.append(t3 - t2)
                            wall_times.append(t3 - t1)
                    row = {
                        "threads": threads, "dur_s": dur, "mel_frames": int(mel.shape[1]),
                        "enc_frames": int(frames.shape[0]),
                        "wall_ms": _stats([1000 * t for t in wall_times]),
                        "enc_ms": _stats([1000 * t for t in enc_times]),
                        "dec_ms": _stats([1000 * t for t in dec_times]),
                        "rtf_median": round(float(np.median(wall_times)) / dur, 6),
                        "hyp_preview": hyp[:80],
                    }
                    rows.append(row)
                    print(f"[probe] t={threads} dur={dur:.2f}s wall_p50={row['wall_ms']['p50']:.1f}ms "
                          f"p95={row['wall_ms']['p95']:.1f}ms rtf={row['rtf_median']:.4f}", flush=True)
                rows.append({"threads": threads, "model_load_s": round(load_s, 3),
                             "rss_before_load_mb": rss0, "rss_after_load_mb": rss_load,
                             "rss_peak_mb": peak_rss, "summary_for_threads": True})
                del sess, tdt
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 1
    finally:
        lock.release()

    result = {
        "experiment_id": "wave16_offline_window_curve",
        "label": "MEASURED",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "utterance": {"uid": utt["uid"], "split": utt["split"], "idx": utt["idx"],
                      "dur_s": round(len(utt["audio"]) / 16000.0, 3)},
        "config": {"reps": args.reps, "warmups": args.warmups,
                   "path": "mel_frontend(utterance norm) -> single_shot_encode -> batch_tdt (greedy)",
                   "precision": "int8 ONNX parakeet-tdt-0.6b-v2", "hardware": "i3-1115G4 2C/4T",
                   "ort_version": se.ort.__version__ if hasattr(se, "ort") else "1.22.0"},
        "rows": rows,
        "notes": "wall/enc/dec are per whole-prefix call; RTF = wall/dur_s; steady vs peak RSS per thread block.",
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[probe] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
