"""STEP 3: streaming WER/CER evaluation of the combined stateful Parakeet-0.6B-v2 encoder.

Same LibriSpeech subset as experiments/causal_mask_libri.py (test-clean 60 + test-other 30,
stride sample), frost.wer normaliser (marks kept), incremental greedy TDT decode.
threads=2 (intra_op=2, inter_op=1) to match shipped default.

Usage:
  python eval_combined.py --mode dynamic --configs A,B,C --out eval_dynamic.json
  python eval_combined.py --mode static  --configs A     --out eval_static.json
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as w
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
OUT = TMP / "combined_stream"
sys.path.insert(0, str(OUT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import combined_lib as cl
from frost.wer import corpus_wer, corpus_cer

LOCK = TMP / "heavy_eval.lock"
LOCK_STALE_S = 15 * 60
LOCK_MAX_WAIT_S = 20 * 60

CONFIGS = {
    "A": {"label": "A_Q16_L32_chunkfull", "Q": 16, "L": 32, "mask_mode": "chunk_full"},
    "B": {"label": "B_Q16_L32_sliding", "Q": 16, "L": 32, "mask_mode": "sliding"},
    "C": {"label": "C_Q8_L32_chunkfull", "Q": 8, "L": 32, "mask_mode": "chunk_full"},
    "D": {"label": "D_Q8_L32_sliding", "Q": 8, "L": 32, "mask_mode": "sliding"},
}


class _MEM(ctypes.Structure):
    _fields_ = [("l", w.DWORD), ("mp", w.DWORD), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def mem_mb():
    m = _MEM()
    m.l = ctypes.sizeof(_MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap >> 20, m.ae >> 20


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _lock_age():
    age = 0.0
    try:
        age = time.time() - LOCK.stat().st_mtime
        hb = LOCK / "hb"
        if hb.exists():
            age = min(age, time.time() - hb.stat().st_mtime)
    except FileNotFoundError:
        return None
    return age


def heartbeat():
    try:
        (LOCK / "hb").write_text(f"{time.time():.3f} {os.getpid()}\n")
        os.utime(LOCK, None)
    except Exception:
        pass


def acquire_lock(max_wait_s=LOCK_MAX_WAIT_S):
    t0 = time.time()
    last_print = 0.0
    while True:
        try:
            os.makedirs(LOCK)
            heartbeat()
            log(f"lock acquired: {LOCK}")
            return
        except FileExistsError:
            age = _lock_age()
            if age is None:
                continue
            if age > LOCK_STALE_S:
                log(f"lock stale ({age:.0f}s > {LOCK_STALE_S}s), removing {LOCK}")
                shutil.rmtree(LOCK, ignore_errors=True)
                continue
            waited = time.time() - t0
            if waited > max_wait_s:
                raise TimeoutError(f"could not acquire {LOCK} after {waited:.0f}s (holder age {age:.0f}s)")
            if time.time() - last_print > 10:
                log(f"waiting for {LOCK.name}: holder heartbeat age {age:.0f}s, waited {waited:.0f}s "
                    f"(mem avail phys/commit {mem_mb()} MB)")
                last_print = time.time()
            time.sleep(3)


def release_lock():
    shutil.rmtree(LOCK, ignore_errors=True)
    log("lock released")


def evaluate_config(streamer, tdt, data, cfg, threads, out_cb=None, heartbeat_cb=None):
    per_set = {}
    all_chunk_s = []
    for sname in ("test-clean", "test-other"):
        rows = data[sname]
        utts = []
        for i, r in enumerate(rows):
            if heartbeat_cb:
                heartbeat_cb()
            mel = r["mel"]
            collect = (i == 0)  # batch-vs-incremental parity check on first utt of each set
            t0 = time.perf_counter()
            res = streamer.run(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                               decode=True, collect_frames=collect)
            wall = time.perf_counter() - t0
            chunk_s = [x["enc_s"] for x in res["rows"]]
            all_chunk_s.extend(chunk_s)
            parity = None
            if collect:
                frames = res.pop("enc_frames")
                btext, bjoins = cl.batch_tdt(tdt, frames)
                parity = {"incremental_equals_batch": bool(res["text"] == btext), "batch_joins": int(bjoins)}
                assert parity["incremental_equals_batch"], (sname, i, res["text"], btext)
            utts.append({
                "set": sname, "idx": r["idx"], "dur_s": round(r["dur_s"], 4), "T_mel": int(mel.shape[1]),
                "frames": int(res["frames"]), "n_chunks": int(res["n_chunks"]),
                "enc_s": round(res["enc_s"], 5), "dec_s": round(res["dec_s"], 5), "wall_s": round(wall, 5),
                "n_tokens": int(res["n_tokens"]), "n_joins": int(res["n_joins"]),
                "chunk_s": [round(x, 5) for x in chunk_s],
                "chunk_T_new": [int(x["T_new"]) for x in res["rows"]],
                "chunk_T_total": [int(x["T_total"]) for x in res["rows"]],
                "chunk_masked_frac": [round(x["masked_frac"], 5) for x in res["rows"]],
                "parity": parity,
                "ref": r["text"], "hyp": res["text"],
            })
            if (i + 1) % 10 == 0 or i == 0:
                log(f"  {cfg['label']} {sname} {i+1}/{len(rows)}: last enc_s={res['enc_s']:.3f} chunks={res['n_chunks']} "
                    f"tokens={res['n_tokens']}")
        refs = [u["ref"] for u in utts]
        hyps = [u["hyp"] for u in utts]
        audio_s = sum(u["dur_s"] for u in utts)
        enc_s = sum(u["enc_s"] for u in utts)
        dec_s = sum(u["dec_s"] for u in utts)
        wall_s = sum(u["wall_s"] for u in utts)
        cs = np.array([x for u in utts for x in u["chunk_s"]], dtype=np.float64)
        n_chunks = int(sum(u["n_chunks"] for u in utts))
        n_tokens = int(sum(u["n_tokens"] for u in utts))
        summary = {
            "n": len(utts), "wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
            "audio_s": round(audio_s, 2), "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2),
            "wall_s": round(wall_s, 2),
            "enc_rtf": round(enc_s / audio_s, 4),
            "end2end_rtf": round((enc_s + dec_s) / audio_s, 4),
            "total_wall_rtf": round(wall_s / audio_s, 4),
            "frames": int(sum(u["frames"] for u in utts)), "n_chunks": n_chunks,
            "chunk_s_mean_ms": round(float(cs.mean() * 1000), 1),
            "chunk_s_p50_ms": round(float(np.median(cs) * 1000), 1),
            "chunk_s_p95_ms": round(float(np.percentile(cs, 95) * 1000), 1),
            "chunk_s_max_ms": round(float(cs.max() * 1000), 1),
            "n_tokens": n_tokens,
            "n_joins": int(sum(u["n_joins"] for u in utts)),
            "parity_first_utt": utts[0]["parity"],
        }
        per_set[sname] = {"summary": summary, "utts": utts}
        log(f"  >>> {cfg['label']} {sname}: WER {summary['wer']:.4f} CER {summary['cer']:.4f} "
            f"enc_rtf {summary['enc_rtf']:.4f} e2e_rtf {summary['end2end_rtf']:.4f} "
            f"chunk ms mean/p50/p95/max {summary['chunk_s_mean_ms']}/{summary['chunk_s_p50_ms']}/"
            f"{summary['chunk_s_p95_ms']}/{summary['chunk_s_max_ms']} chunks={n_chunks} tokens={n_tokens}")
    cs_all = np.array(all_chunk_s, dtype=np.float64)
    return {
        "config": cfg,
        "sets": per_set,
        "overall_chunk_s": {"mean_ms": round(float(cs_all.mean() * 1000), 1),
                            "p50_ms": round(float(np.median(cs_all) * 1000), 1),
                            "p95_ms": round(float(np.percentile(cs_all, 95) * 1000), 1),
                            "max_ms": round(float(cs_all.max() * 1000), 1)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--configs", default="A,B,C")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arena", type=int, default=1)
    ap.add_argument("--clean-n", type=int, default=60)
    ap.add_argument("--other-n", type=int, default=30)
    ap.add_argument("--hold-lock", action="store_true", default=True)
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (OUT / f"eval_{args.mode}.json")
    keys = [k.strip() for k in args.configs.split(",") if k.strip()]
    for k in keys:
        assert k in CONFIGS, k

    t_all = time.time()
    log(f"eval_combined mode={args.mode} configs={keys} threads={args.threads} arena={args.arena} out={out_path}")

    # ---- data (precompute mels once, before holding lock)
    t0 = time.time()
    data = cl.load_libri_mels(clean_n=args.clean_n, other_n=args.other_n, verbose=True)
    log(f"mels ready in {time.time()-t0:.1f}s")

    # resume support: keep existing configs in out json if present
    res = {}
    if out_path.exists():
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            res = {}
    res.setdefault("mode", args.mode)
    res["threads"] = args.threads
    res["arena"] = bool(args.arena)
    res["static_calib"] = str(cl.DQL_TV_CALIB) if args.mode == "static" else None
    res.setdefault("configs", {})
    res.setdefault("build", {})

    pending = [k for k in keys if k not in res["configs"] or "sets" not in res["configs"][k]]
    if not pending:
        log(f"all requested configs already in {out_path}; nothing to do")
        return

    acquire_lock()
    try:
        # ---- build combined model in memory + session
        t0 = time.time()
        static_calib = cl.DQL_TV_CALIB if args.mode == "static" else None
        b = cl.build_bytes(static_calib=static_calib, verbose=True)
        heartbeat()
        res["build"] = {"build_s": round(time.time() - t0, 1), "bytes_mb": round(len(b) / 1e6, 1)}
        t1 = time.time()
        sess = cl.make_session(b, threads=args.threads, arena=bool(args.arena))
        del b
        gc.collect()
        res["build"]["session_create_s"] = round(time.time() - t1, 1)
        res["build"]["mem_after_session_mb"] = list(mem_mb())
        log(f"build+session done: {res['build']}")
        heartbeat()
        tdt = cl.TDTDecoder(threads=args.threads)
        streamer = cl.CombinedStreamer(sess, tdt=tdt)

        for k in keys:
            if k not in pending:
                log(f"config {k} already present, skipping")
                continue
            cfg = CONFIGS[k]
            log(f"=== config {k}: {cfg}")
            t0 = time.time()
            r = evaluate_config(streamer, tdt, data, cfg, args.threads, heartbeat_cb=heartbeat)
            r["eval_s"] = round(time.time() - t0, 1)
            res["configs"][k] = r
            out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"=== config {k} done in {r['eval_s']}s, saved {out_path}")
            heartbeat()
        del sess, streamer, tdt
        gc.collect()
        log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        release_lock()


if __name__ == "__main__":
    main()
