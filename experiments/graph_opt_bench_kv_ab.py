"""A-B-B-A timing: combo_exact vs combo_exact_kv (and baseline vs kv), one session at a time."""
import json, gc, time, sys, traceback
from pathlib import Path
import numpy as np
import psutil
import gopt_lib as G

OUT = G.GOPT / "bench_kv_ab.json"
LOG = G.GOPT / "bench_kv_ab.log"


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    seq = [("combo_exact", ["linpos", "nomask", "dw:exact_intconv"]),
           ("combo_exact_kv", ["linpos", "nomask", "dw:exact_intconv", "kv"]),
           ("combo_exact_kv", ["linpos", "nomask", "dw:exact_intconv", "kv"]),
           ("combo_exact", ["linpos", "nomask", "dw:exact_intconv"]),
           ("kv", ["kv"]), ("baseline", []), ("baseline", []), ("kv", ["kv"])]
    rec = {"runs": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        cache = None
        for idx, (label, tr) in enumerate(seq):
            has_lin = "linpos" in tr; has_kv = "kv" in tr
            b, info = G.build_model_bytes(tr)
            sess, cs = G.make_session(b); del b; gc.collect()
            f = dict(feedA)
            if has_lin:
                if cache is None:
                    from frost.stream import stateful_encoder as se
                    m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
                    buf, params = G.extract_linpos_params(m); del m; gc.collect()
                    pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
                    cache = G.LinPosCache(pm.SerializeToString()); del pm; gc.collect()
                o = cache.get(168)
                for k in range(24): f[f"linear_pos_{k}"] = o[k]
            if has_kv: f["core_keep"] = np.array(16, dtype=np.int64)
            st, outs = G.bench(sess, f, warmup=3, n=15)
            del outs, sess; gc.collect()
            rec["runs"].setdefault(label, []).append({"mean": st["mean"], "median": st["median"], "min": st["min"], "p95": st["p95"], "max": st["max"], "times": st["times_ms"]})
            log(f"[{idx}] {label}: mean {st['mean']} med {st['median']} min {st['min']} p95 {st['p95']} max {st['max']}")
            OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    finally:
        lock.release()


if __name__ == "__main__":
    main()
