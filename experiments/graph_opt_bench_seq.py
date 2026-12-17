"""Sequential memory-safe timing: one session at a time, baseline interleaved between variants."""
import json, gc, time, sys, traceback
from pathlib import Path
import numpy as np
import psutil
import gopt_lib as G

OUT = G.GOPT / "bench_seq.json"
LOG = G.GOPT / "bench_seq.log"
SEQUENCE = [
    ("baseline", []),
    ("linpos", ["linpos"]),
    ("nomask", ["nomask"]),
    ("dw_exact_intconv", ["dw:exact_intconv"]),
    ("baseline", []),
    ("combo_exact", ["linpos", "nomask", "dw:exact_intconv"]),
    ("kv", ["kv"]),
    ("combo_exact_kv", ["linpos", "nomask", "dw:exact_intconv", "kv"]),
    ("baseline", []),
    ("dw_fp32_conv", ["dw:fp32_conv"]),
    ("dw_exact_shift", ["dw:exact_shift"]),
    ("baseline", []),
]
N = 15


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    n_arg = int(sys.argv[1]) if len(sys.argv) > 1 else N
    rec = {"runs": {}, "order": [], "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n": n_arg}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        cache = None
        prefix_bytes = None
        for idx, (label, tr) in enumerate(SEQUENCE):
            rv = {}
            try:
                has_lin = "linpos" in tr; has_kv = "kv" in tr
                t0 = time.perf_counter()
                b, info = G.build_model_bytes(tr)
                sess, cs = G.make_session(b); del b; gc.collect()
                rv["info"] = info; rv["session_create_s"] = cs
                f = dict(feedA)
                extra_s = 0.0
                if has_lin:
                    if cache is None:
                        from frost.stream import stateful_encoder as se
                        m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
                        buf, params = G.extract_linpos_params(m); del m; gc.collect()
                        pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
                        cache = G.LinPosCache(pm.SerializeToString()); del pm; gc.collect()
                    t1 = time.perf_counter()
                    o = cache.get(168 if not has_kv or True else 168)
                    # note: for kv variant, feed still E=40/past=128 so T_total=168
                    extra_s = time.perf_counter() - t1
                    for k in range(24): f[f"linear_pos_{k}"] = o[k]
                if has_kv:
                    f["core_keep"] = np.array(16, dtype=np.int64)
                st, outs = G.bench(sess, f, warmup=3, n=n_arg)
                del outs
                # collect CPU load during bench (approx)
                rv.update({"stats": st, "linpos_cache_get_s": round(extra_s, 4),
                           "total_step_s": round(time.perf_counter() - t0, 2),
                           "mem_avail_gb": round(psutil.virtual_memory().available / 1e9, 2)})
                log(f"[{idx}] {label}: mean {st['mean']} med {st['median']} min {st['min']} p95 {st['p95']} max {st['max']} "
                    f"(build {info['build_s']}s create {cs}s bytes {info['bytes_mb']})")
                del sess; gc.collect()
            except Exception as e:
                rv["error"] = str(e); rv["trace"] = traceback.format_exc()[-1500:]
                log(f"{label} FAILED: {e}\n{rv['trace']}")
            rec["runs"].setdefault(label, []).append(rv)
            rec["order"].append(label); save()
        if cache is not None:
            rec["prefix_compute_ms"] = dict(cache.compute_ms)
        rec["done"] = time.strftime("%H:%M:%S"); save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
