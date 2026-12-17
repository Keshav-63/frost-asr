"""Task 2: causal normalization test on LibriSpeech 60+30 (U24 primary, U16 optional) and quick
TV + Monsoon6 check. Raw log-mel (sherpa_logmel normalize='none') is computed from raw audio;
per-feature normalization is then applied chunk-by-chunk (chunk = 128 mel frames = 1.28 s at Q=16)
by the selected causal normalizer, and the SAME stateful U24/U16 streamer consumes the mel.
Modes: whole (reference), cum (Welford running, incl current block), cum_floor (std floor 0.05),
cum_prior (calibration stats as 128 pseudo-frames prior), fixed_calib (fixed vector from 30
held-out clean Libri clips), fixed_tv (TV-calibrated fixed vector), fixed_first (first-block
stats frozen), ema (EMA alpha=0.25 per block). Checkpointed per (config, dataset, mode)."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time

import numpy as np

import sv_lib as sv  # noqa: E402

OUT = sv.SV / "task2_causal_norm.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="U24")
    ap.add_argument("--modes", default="whole,cum,cum_floor,cum_prior,fixed_calib,fixed_first,ema")
    ap.add_argument("--datasets", default="libri,tvmonsoon")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = sv.Path(args.out)
    sv.set_log("task2_causal_norm.log")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    t_all = time.time()

    out = {}
    if out_path.exists():
        try:
            out = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    out.setdefault("threads", 2)
    out.setdefault("arena", True)
    out.setdefault("model", "combined lookahead_q=16 (built in memory bytes)")
    out.setdefault("chunk_mel_frames", 128)
    out.setdefault("desc", "causal normalization test: raw logmel -> chunk-causal per-feature normalizer -> same U24/U16 streamer")
    out.setdefault("configs", {})

    todo = []
    for key in configs:
        for ds in datasets:
            for mode in modes:
                if mode not in out["configs"].get(key, {}).get(ds, {}):
                    todo.append((key, ds, mode))
    if not todo:
        sv.log("nothing to do")
        return

    ctx = sv.get_calib()
    libri_items = None
    tvm_items = None
    if "libri" in datasets:
        t0 = time.time()
        libri_items = sv.load_libri_raw(clean_n=60, other_n=30)
        # sanity: whole mode must reproduce the combined_lib whole-utterance normalization bit-exactly
        assert np.array_equal(sv.normalize_mel(libri_items[0]["raw"], "whole", ctx), libri_items[0]["mel"])
        sv.log(f"libri 60+30 raw items ready in {time.time()-t0:.1f}s "
               f"(audio_s clean {sum(r['dur_s'] for r in libri_items if r['set']=='test-clean'):.1f}, "
               f"other {sum(r['dur_s'] for r in libri_items if r['set']=='test-other'):.1f})")
    if "tvmonsoon" in datasets:
        t0 = time.time()
        tvm_items = [sv.tv_item()] + sv.monsoon_items()
        sv.log(f"TV + monsoon6 raw items ready in {time.time()-t0:.1f}s")

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        t1 = time.time()
        nbytes = len(b)
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        out["build"] = {"build_s": round(time.time() - t0, 1), "bytes_mb": round(nbytes / 1e6, 1),
                        "session_create_s": round(time.time() - t1, 1)}
        sv.log(f"build+session done: {out['build']}")
        sv.ec.heartbeat()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)
        for key, ds, mode in todo:
            cfg = sv.CFG[key]
            items = libri_items if ds == "libri" else tvm_items
            label = f"{key}/{ds}/{mode}"
            sv.log(f"=== {label} cfg={cfg}")
            t0 = time.time()
            r = sv.evaluate_items(streamer, tdt, items, cfg, label, heartbeat_cb=sv.ec.heartbeat,
                                  norm_mode=mode, calib=ctx, parity=False, progress_every=10)
            r["eval_s"] = round(time.time() - t0, 1)
            out["configs"].setdefault(key, {}).setdefault(ds, {})[mode] = r
            sv.save_json(out_path, out)
            sv.log(f"=== {label} done in {r['eval_s']}s")
            sv.ec.heartbeat()
        del sess, streamer, tdt
        gc.collect()
        sv.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
