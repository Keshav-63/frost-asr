"""Representative 60+30 sample (15 clean + 15 other out of the 90-clip subset) with fixed U24
signals + whole single-shot, to check detector FPR and fallback regressions. Saves probe_sample.json."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import harden_lib as hd  # noqa: E402
sv = hd.sv; fx = hd.fx; cl = hd.cl
OUT = hd.HD / "probe_sample.json"
CFG_FIX = {"L": 128, "lookahead": 24, "cache_window": 128}


def main():
    hd.set_log("probe_sample.log")
    out = {}
    if OUT.exists():
        try:
            out = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    t_all = time.time()
    all90 = sv.load_libri_raw(clean_n=60, other_n=30)
    hd.log(f"loaded 90 raw items in {time.time()-t_all:.1f}s")
    sel = []
    for s in ("test-clean", "test-other"):
        rows = [r for r in all90 if r["set"] == s]
        rows.sort(key=lambda r: r["idx"])
        n = 15
        step = (len(rows) - 1) / (n - 1)
        for i in range(n):
            sel.append(rows[int(round(i * step))])
    hd.log(f"selected {len(sel)} 60+30 sample clips: {[(r['set'][5:], r['idx'], round(r['dur_s'],1)) for r in sel]}")

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = cl.make_session(b, threads=2, arena=True)
        del b; gc.collect()
        out["build_s"] = round(time.time() - t0, 1)
        hd.log(f"session built {out['build_s']}s")
        tdt = cl.TDTDecoder(threads=2)
        streamer = cl.CombinedStreamer(sess, tdt=tdt)
        results = out.setdefault("items", {})
        for n, it in enumerate(sel):
            key = f"sample60_30:{it['set']}:{it['idx']}"
            if key in results:
                continue
            sv.ec.heartbeat()
            t1 = time.time()
            res = hd.run_stream_signals(streamer, it["mel"], raw_mel=it["raw"], audio=it["x"], Q=16,
                                        L=CFG_FIX["L"], lookahead=CFG_FIX["lookahead"],
                                        cache_window=CFG_FIX["cache_window"], collect_frames=False)
            w = fx.whole_frames(streamer, tdt, it["mel"])
            ref = it["ref"]
            rec = {
                "tag": "sample60_30", "set": it["set"], "idx": it["idx"], "dur_s": round(it["dur_s"], 3),
                "T_mel": res["T_mel"], "frames": res["frames"], "n_chunks": res["n_chunks"],
                "ref": ref, "stream_text": res["text"], "whole_text": w["text"],
                "stream_wer": round(sv.wer(ref, res["text"]), 4), "whole_wer": round(sv.wer(ref, w["text"]), 4),
                "stream_tokens": res["n_tokens"], "whole_tokens": len(w["text"].split()),
                "chunk_tokens": res["chunk_tokens"], "tok_frames": [t["frame"] for t in res["trace"]],
                "rows": res["rows"], "stream_enc_s": round(res["enc_s"], 3), "whole_enc_s": round(w["enc_s"], 3),
            }
            results[key] = rec
            hd.log(f"  [{n+1}/{len(sel)}] {key} dur={it['dur_s']:.2f}s chunks={res['n_chunks']} tok={res['n_tokens']}/{rec['whole_tokens']} "
                   f"WER s={rec['stream_wer']} w={rec['whole_wer']} chunks_tokens={res['chunk_tokens']} ({time.time()-t1:.1f}s)")
            hd.save_json(OUT, out)
        del sess, streamer, tdt; gc.collect()
        hd.log(f"probe_sample done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
