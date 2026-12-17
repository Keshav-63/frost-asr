"""Bonus: streaming WER/CER of the conv right-lookahead variant of the combined graph.

Same stateful KV-cache graph + subsampling stream, but each call feeds Q core frames + A lookahead
frames (depthwise-conv right context) and keeps only the first Q frames' outputs/KV; conv_state_next
is sliced at [Q:Q+4]. Lookahead keys are optionally masked out of attention (hide=True).
Model built in memory with lookahead_q=16. Same Libri subset / frost.wer / incremental TDT as
eval_combined.py. threads=2.
"""
from __future__ import annotations

import argparse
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
import eval_combined as ec

LA_CONFIGS = {
    "LK4": {"label": "LK_Q16_L32_chunkfull_A4_hid", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 4, "hide": True},
    "LK8": {"label": "LK_Q16_L32_chunkfull_A8_hid", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 8, "hide": True},
    "LK8v": {"label": "LK_Q16_L32_chunkfull_A8_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 8, "hide": False},
    "LK4v": {"label": "LK_Q16_L32_chunkfull_A4_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 4, "hide": False},
    # sweep round 2: Q=16 conv-lookahead A=12/16/24, lookahead keys MASKED (hid)
    "M12": {"label": "LK_Q16_L32_chunkfull_A12_hid", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 12, "hide": True},
    "M16": {"label": "LK_Q16_L32_chunkfull_A16_hid", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 16, "hide": True},
    "M24": {"label": "LK_Q16_L32_chunkfull_A24_hid", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 24, "hide": True},
    # sweep round 2: Q=16 conv-lookahead A=8/16/24, lookahead keys UNMASKED (vis = attention lookahead)
    "U8": {"label": "LK_Q16_L32_chunkfull_A8_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 8, "hide": False},
    "U16": {"label": "LK_Q16_L32_chunkfull_A16_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 16, "hide": False},
    "U24": {"label": "LK_Q16_L32_chunkfull_A24_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full", "lookahead": 24, "hide": False},
    # sweep round 2: Q=8 low-latency, A=8 lookahead keys UNMASKED (requires model lookahead_q=8)
    "Q8U8": {"label": "LK_Q8_L32_chunkfull_A8_vis", "Q": 8, "L": 32, "mask_mode": "chunk_full", "lookahead": 8, "hide": False},
    "Q8M8": {"label": "LK_Q8_L32_chunkfull_A8_hid", "Q": 8, "L": 32, "mask_mode": "chunk_full", "lookahead": 8, "hide": True},
}


def evaluate_config(streamer, tdt, data, cfg, heartbeat_cb=None):
    log = ec.log
    per_set = {}
    all_chunk_s = []
    for sname in ("test-clean", "test-other"):
        rows = data[sname]
        utts = []
        for i, r in enumerate(rows):
            if heartbeat_cb:
                heartbeat_cb()
            mel = r["mel"]
            collect = (i == 0)
            t0 = time.perf_counter()
            res = streamer.run_lookahead(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True,
                                         collect_frames=collect, lookahead=cfg["lookahead"],
                                         hide_lookahead_keys=cfg["hide"])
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
                "chunk_core": [int(x["core"]) for x in res["rows"]],
                "chunk_T_total": [int(x["T_total"]) for x in res["rows"]],
                "chunk_masked_frac": [round(x["masked_frac"], 5) for x in res["rows"]],
                "parity": parity, "ref": r["text"], "hyp": res["text"],
            })
            if (i + 1) % 10 == 0 or i == 0:
                log(f"  {cfg['label']} {sname} {i+1}/{len(rows)}: last enc_s={res['enc_s']:.3f} chunks={res['n_chunks']} tokens={res['n_tokens']}")
        refs = [u["ref"] for u in utts]
        hyps = [u["hyp"] for u in utts]
        audio_s = sum(u["dur_s"] for u in utts)
        enc_s = sum(u["enc_s"] for u in utts)
        dec_s = sum(u["dec_s"] for u in utts)
        wall_s = sum(u["wall_s"] for u in utts)
        cs = np.array([x for u in utts for x in u["chunk_s"]], dtype=np.float64)
        summary = {
            "n": len(utts), "wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
            "audio_s": round(audio_s, 2), "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2),
            "wall_s": round(wall_s, 2), "enc_rtf": round(enc_s / audio_s, 4),
            "end2end_rtf": round((enc_s + dec_s) / audio_s, 4), "total_wall_rtf": round(wall_s / audio_s, 4),
            "frames": int(sum(u["frames"] for u in utts)), "n_chunks": int(sum(u["n_chunks"] for u in utts)),
            "chunk_s_mean_ms": round(float(cs.mean() * 1000), 1), "chunk_s_p50_ms": round(float(np.median(cs) * 1000), 1),
            "chunk_s_p95_ms": round(float(np.percentile(cs, 95) * 1000), 1),
            "chunk_s_max_ms": round(float(cs.max() * 1000), 1),
            "n_tokens": int(sum(u["n_tokens"] for u in utts)), "n_joins": int(sum(u["n_joins"] for u in utts)),
            "parity_first_utt": utts[0]["parity"],
        }
        per_set[sname] = {"summary": summary, "utts": utts}
        log(f"  >>> {cfg['label']} {sname}: WER {summary['wer']:.4f} CER {summary['cer']:.4f} "
            f"enc_rtf {summary['enc_rtf']:.4f} e2e_rtf {summary['end2end_rtf']:.4f} "
            f"chunk ms mean/p50/p95/max {summary['chunk_s_mean_ms']}/{summary['chunk_s_p50_ms']}/"
            f"{summary['chunk_s_p95_ms']}/{summary['chunk_s_max_ms']} chunks={summary['n_chunks']} tokens={summary['n_tokens']}")
    cs_all = np.array(all_chunk_s, dtype=np.float64)
    return {"config": cfg, "sets": per_set,
            "overall_chunk_s": {"mean_ms": round(float(cs_all.mean() * 1000), 1),
                                "p50_ms": round(float(np.median(cs_all) * 1000), 1),
                                "p95_ms": round(float(np.percentile(cs_all, 95) * 1000), 1),
                                "max_ms": round(float(cs_all.max() * 1000), 1)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--configs", default="LK4,LK8")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arena", type=int, default=1)
    ap.add_argument("--core-q", type=int, default=16,
                    help="core frames Q the conv_state_next slice was built for (must equal cfg['Q'])")
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else (OUT / f"eval_lookahead_{args.mode}.json")
    keys = [k.strip() for k in args.configs.split(",") if k.strip()]
    for k in keys:
        assert k in LA_CONFIGS, k
        assert LA_CONFIGS[k]["Q"] == args.core_q, (k, LA_CONFIGS[k]["Q"], args.core_q)
    t_all = time.time()
    ec.log(f"eval_lookahead mode={args.mode} core_q={args.core_q} configs={keys} threads={args.threads} out={out_path}")
    data = cl.load_libri_mels(verbose=True)
    res = {}
    if out_path.exists():
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            res = {}
    res.setdefault("mode", args.mode)
    res["threads"] = args.threads
    res["arena"] = bool(args.arena)
    res["model"] = (f"combined lookahead_q={args.core_q} variant (conv_state_next = conv_in[{args.core_q}:{args.core_q + 4}]); "
                    f"core Q={args.core_q}")
    res["static_calib"] = str(cl.DQL_TV_CALIB) if args.mode == "static" else None
    res.setdefault("configs", {})
    pending = [k for k in keys if k not in res["configs"]]
    if not pending:
        ec.log("nothing to do")
        return
    ec.acquire_lock()
    try:
        t0 = time.time()
        static_calib = cl.DQL_TV_CALIB if args.mode == "static" else None
        b = cl.build_bytes(static_calib=static_calib, verbose=True, lookahead_q=args.core_q)
        ec.heartbeat()
        res["build"] = {"build_s": round(time.time() - t0, 1), "bytes_mb": round(len(b) / 1e6, 1)}
        t1 = time.time()
        sess = cl.make_session(b, threads=args.threads, arena=bool(args.arena))
        del b
        gc.collect()
        res["build"]["session_create_s"] = round(time.time() - t1, 1)
        ec.log(f"build+session done: {res['build']}")
        tdt = cl.TDTDecoder(threads=args.threads)
        streamer = cl.CombinedStreamer(sess, tdt=tdt)
        for k in keys:
            if k not in pending:
                continue
            cfg = LA_CONFIGS[k]
            ec.log(f"=== config {k}: {cfg}")
            t0 = time.time()
            r = evaluate_config(streamer, tdt, data, cfg, heartbeat_cb=ec.heartbeat)
            r["eval_s"] = round(time.time() - t0, 1)
            res["configs"][k] = r
            out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            ec.log(f"=== config {k} done in {r['eval_s']}s, saved {out_path}")
        del sess, streamer, tdt
        gc.collect()
        ec.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        ec.release_lock()


if __name__ == "__main__":
    main()
