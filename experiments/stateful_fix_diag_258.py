"""Diagnose new regression on Libri 60+30 clean idx 258 (16.04s, 13 chunks) under U24 L=64 slice64.
Dynamic DQL session: try L in {32,64,128,-1} x {full, slice=W} + A variants + compare chunks_tokens."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import fix_lib as fx  # noqa: E402
sv = fx.sv
OUT = fx.SV / "diag_258.json"


def main():
    fx.set_log("diag_258.log")
    out = {}
    clips = {it["idx"]: it for it in fx.load_clean_rows([258, 1008, 1533])}
    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b; gc.collect()
        out["build_s"] = round(time.time() - t0, 1)
        sv.log(f"dynamic session built in {out['build_s']}s")
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)
        it = clips[258]; ref = it["ref"]
        tests = [
            ("L32_full", dict(L=32, lookahead=24, cache_window=None)),
            ("L32_s32", dict(L=32, lookahead=24, cache_window=32)),
            ("L64_full", dict(L=64, lookahead=24, cache_window=None)),
            ("L64_s64", dict(L=64, lookahead=24, cache_window=64)),
            ("L128_full", dict(L=128, lookahead=24, cache_window=None)),
            ("L128_s128", dict(L=128, lookahead=24, cache_window=128)),
            ("L-1_full", dict(L=-1, lookahead=24, cache_window=None)),
            ("L64_s64_A20", dict(L=64, lookahead=20, cache_window=64)),
            ("L64_s64_A28", dict(L=64, lookahead=28, cache_window=64)),
            ("L64_s64_A32", dict(L=64, lookahead=32, cache_window=64)),
            ("L128_s128_A28", dict(L=128, lookahead=28, cache_window=128)),
        ]
        R = {}
        for name, kw in tests:
            sv.ec.heartbeat()
            r = fx.run_stream(streamer, it["mel"], Q=16, mask_mode="chunk_full", hide_lookahead_keys=False, decode=True, **kw)
            R[name] = {"tokens": r["n_tokens"], "wer": round(sv.wer(ref, r["text"]), 4), "cer": round(sv.cer(ref, r["text"]), 4),
                       "chunk_tokens": r["chunk_tokens"], "enc_s": round(r["enc_s"], 3), "text": r["text"]}
            sv.log(f"  idx258 {name}: tokens={r['n_tokens']} wer={R[name]['wer']:.4f} chunks_tokens={r['chunk_tokens']} hyp={r['text'][:70]!r}")
        out["idx258"] = R
        fx.sv.save_json(OUT, out)
        # also 1008 L128 slice128 and L-1 for completeness
        it = clips[1008]
        R2 = {}
        for name, kw in [("L64_s64", dict(L=64, lookahead=24, cache_window=64)),
                         ("L128_s128", dict(L=128, lookahead=24, cache_window=128)),
                         ("L128_full", dict(L=128, lookahead=24, cache_window=None))]:
            r = fx.run_stream(streamer, it["mel"], Q=16, mask_mode="chunk_full", hide_lookahead_keys=False, decode=True, **kw)
            R2[name] = {"tokens": r["n_tokens"], "wer": round(sv.wer(it["ref"], r["text"]), 4), "chunk_tokens": r["chunk_tokens"]}
            sv.log(f"  idx1008 {name}: tokens={r['n_tokens']} wer={R2[name]['wer']:.4f} chunks_tokens={r['chunk_tokens']}")
        out["idx1008"] = R2
        fx.sv.save_json(OUT, out)
        del sess, streamer, tdt; gc.collect()
        sv.log("diag_258 done")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
