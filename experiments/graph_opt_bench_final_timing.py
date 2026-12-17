"""Final compact steady-chunk timing (E=40/past=128/T_total=168, threads=2): baseline vs exact variants.
Memory-safe: one session at a time; baseline blocks interleaved; combo measured with warm linpos cache."""
import json, gc, time, sys
from pathlib import Path
import numpy as np
import gopt_lib as G

OUT = G.GOPT / "bench_final.json"
LOG = G.GOPT / "bench_final_timing.log"
COMBO = ["linpos", "nomask", "dw:exact_intconv"]
SEQ = [("baseline", []), ("combo", COMBO), ("combo", COMBO), ("baseline", []),
       ("linpos", ["linpos"]), ("dw_exact", ["dw:exact_intconv"]), ("baseline", []),
       ("nomask", ["nomask"]), ("combo", COMBO), ("baseline", [])]
N = 15


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"runs": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n": N}
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        cache = None
        for idx, (label, tr) in enumerate(SEQ):
            has_lin = "linpos" in tr; has_kv = "kv" in tr
            b, info = G.build_model_bytes(tr)
            sess, cs = G.make_session(b); del b; gc.collect()
            f = dict(feedA)
            warm_prefix_s = 0.0
            if has_lin:
                if cache is None:
                    from frost.stream import stateful_encoder as se
                    m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
                    buf, params = G.extract_linpos_params(m); del m; gc.collect()
                    pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
                    cache = G.LinPosCache(pm.SerializeToString(), max_tail_entries=2); del pm; gc.collect()
                o = cache.get(168)
                warm_prefix_s = cache.last_compute_s
                for k in range(24): f[f"linear_pos_{k}"] = o[k]
            if has_kv: f["core_keep"] = np.array(16, dtype=np.int64)
            st, outs = G.bench(sess, f, warmup=3, n=N)
            del outs, sess; gc.collect()
            rec["runs"].setdefault(label, []).append({"mean": st["mean"], "median": st["median"], "min": st["min"], "p95": st["p95"], "max": st["max"], "times": st["times_ms"]})
            log(f"[{idx}] {label}: mean {st['mean']} med {st['median']} min {st['min']} p95 {st['p95']} max {st['max']} (first prefix {round(warm_prefix_s*1000,1)}ms)")
            OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        if cache is not None:
            rec["prefix_compute_ms"] = dict(cache.compute_ms)
            rec["cache_bytes_mb"] = round(cache.cache_bytes() / 1e6, 1)
            OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    finally:
        lock.release()


if __name__ == "__main__":
    main()
