"""Paired benchmark of exact/semi-exact graph variants vs baseline (same process, interleaved blocks)."""
import json, gc, time, sys, traceback, os
from pathlib import Path
import numpy as np
import psutil
import gopt_lib as G

OUT = G.GOPT / "bench_variants.json"
LOG = G.GOPT / "bench_variants.log"
VARIANTS = [
    ["linpos"],
    ["nomask"],
    ["dw:exact_intconv"],
    ["linpos", "nomask", "dw:exact_intconv"],
    ["kv"],
    ["linpos", "nomask", "dw:exact_intconv", "kv"],
    ["dw:fp32_conv"],
]
NFEED_A = {"E": 40, "past": 128}
ROUNDS = 3
K = 5


def stats(arr):
    a = np.asarray(arr, dtype=float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "min": round(float(a.min()), 2), "max": round(float(a.max()), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 2)}


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"variants": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lock = G.HeavyLock(); lock.acquire()
    proc = psutil.Process()
    def meminfo():
        vm = psutil.virtual_memory()
        return {"rss_mb": round(proc.memory_info().rss / 1e6), "avail_mb": round(vm.available / 1e6), "cpu_pct": vm.percent}
    try:
        conv, pk, pv = G.build_base_arrays()
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        pk16 = {k: np.ascontiguousarray(v[:, :, :, :16]) for k, v in pk.items()}
        pv16 = {k: np.ascontiguousarray(v[:, :, :16, :]) for k, v in pv.items()}
        feedB = G.make_feed(24, conv, pk16, pv16, past=16, seed=11)

        # extra geometry checks for exactness (T_total values across ramp/steady/tail)
        extra_feeds = []
        for (E, past, seed) in [(40, 0, 21), (40, 16, 22), (40, 112, 23), (24, 128, 24), (13, 64, 25), (9, 32, 26), (40, 64, 27), (31, 128, 28)]:
            pkk = {k: np.ascontiguousarray(v[:, :, :, :past]) for k, v in pk.items()} if past else {k: np.zeros((1, 8, 128, 0), np.float32) for k in pk}
            pvv = {k: np.ascontiguousarray(v[:, :, :past, :]) for k, v in pv.items()} if past else {k: np.zeros((1, 8, 0, 128), np.float32) for k in pv}
            extra_feeds.append((E, past, G.make_feed(E, conv, pkk, pvv, past=past, seed=seed)))

        b0, info0 = G.build_model_bytes(())
        sessB, cs = G.make_session(b0); del b0; gc.collect()
        names = [o.name for o in sessB.get_outputs()]
        refA = [np.array(o) for o in sessB.run(None, feedA)]
        refB = [np.array(o) for o in sessB.run(None, feedB)]
        extra_refs = [(E, past, [np.array(o) for o in sessB.run(None, f)]) for (E, past, f) in extra_feeds]
        log(f"baseline session ready ({cs}s) mem={meminfo()}")
        rec["baseline_info"] = info0

        # prefix cache session (small) built once
        from frost.stream import stateful_encoder as se
        m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
        buf, params = G.extract_linpos_params(m); del m; gc.collect()
        pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
        prefix_bytes = pm.SerializeToString(); del pm; gc.collect()
        cache = G.LinPosCache(prefix_bytes)
        rec["prefix_compute_ms"] = {}

        def make_variant_feeds(transforms, has_linpos, has_kv):
            fA = dict(feedA); fB = dict(feedB)
            if has_kv:
                fA["core_keep"] = np.array(16, dtype=np.int64); fB["core_keep"] = np.array(16, dtype=np.int64)
            if has_linpos:
                oA = cache.get(168)
                for k in range(24): fA[f"linear_pos_{k}"] = oA[k]
                oB = cache.get(40)
                for k in range(24): fB[f"linear_pos_{k}"] = oB[k]
            return fA, fB

        for tr in VARIANTS:
            label = "+".join(tr)
            rv = {"transforms": tr}
            try:
                has_linpos = "linpos" in tr; has_kv = "kv" in tr
                t0 = time.perf_counter()
                b, info = G.build_model_bytes(tr)
                rv["info"] = info
                n_in = len([i for i in onnx_input_names(b)]) if False else info["n_inputs"]
                sessV, cs = G.make_session(b); del b; gc.collect()
                rv["session_create_s"] = cs
                log(f"=== {label}: built {info} create {cs}s mem={meminfo()}")
                vnames = [o.name for o in sessV.get_outputs()]
                fA, fB = make_variant_feeds(tr, has_linpos, has_kv)

                # --- correctness on A/B + extra geometries ---
                def cmp_feed(feedsV, ref, core=16):
                    outs = [np.array(o) for o in sessV.run(None, feedsV)]
                    if not has_kv:
                        return G.cmp_outputs(ref, outs, names)
                    idx = {nm: i for i, nm in enumerate(names)}; vidx = {nm: i for i, nm in enumerate(vnames)}
                    res = {"kv": True, "max_abs": 0.0, "n_ident_non_kv": 0, "n_non_kv": 0, "kv_ident": 0, "kv_n": 0}
                    past = int(feedsV["cache_len"])
                    hi = past + core; lo = max(0, hi - 128); exp_keep = hi - lo
                    for nm in names:
                        if nm.startswith("present_key_") or nm.startswith("present_value_"):
                            base = ref[idx[nm]]; var = outs[vidx[nm]]
                            exp = base[:, :, :, lo:hi] if nm.startswith("present_key_") else base[:, :, lo:hi, :]
                            assert var.shape == exp.shape, (nm, var.shape, exp.shape, lo, hi)
                            res["kv_n"] += 1
                            if np.array_equal(var, exp): res["kv_ident"] += 1
                            else: res["max_abs"] = max(res["max_abs"], float(np.max(np.abs(var - exp))))
                        else:
                            res["n_non_kv"] += 1
                            if np.array_equal(ref[idx[nm]], outs[vidx[nm]]): res["n_ident_non_kv"] += 1
                    return res

                cA = cmp_feed(fA, refA, 16); cB = cmp_feed(fB, refB, 16)
                rv["cmpA"] = cA; rv["cmpB"] = cB
                # extra geometries
                extra_ok = 0; extra_n = 0; extra_maxabs = 0.0
                for (E, past, f), (_, _, ref) in zip(extra_feeds, extra_refs):
                    fv = dict(f)
                    core = min(16, E)
                    if has_kv: fv["core_keep"] = np.array(core, dtype=np.int64)
                    T_total = past + E
                    if has_linpos:
                        o = cache.get(T_total)
                        for k in range(24): fv[f"linear_pos_{k}"] = o[k]
                    c = cmp_feed(fv, ref, core)
                    extra_n += 1
                    if has_kv:
                        ok = c["kv_ident"] == c["kv_n"] and c["n_ident_non_kv"] == c["n_non_kv"]
                        extra_maxabs = max(extra_maxabs, c["max_abs"])
                    else:
                        ok = c["bit_identical_all"]; extra_maxabs = max(extra_maxabs, c["max_abs_diff_float"])
                    extra_ok += int(ok)
                rv["extra_geom"] = {"ok": extra_ok, "n": extra_n, "max_abs": extra_maxabs, "T_totals": [p + E for (E, p, _) in extra_feeds]}
                log(f"  {label}: cmpA ident={cA.get('bit_identical_all', (cA.get('kv_ident'), cA.get('n_ident_non_kv')))} "
                    f"cmpB ident={cB.get('bit_identical_all', (cB.get('kv_ident'), cB.get('n_ident_non_kv')))} "
                    f"extra {extra_ok}/{extra_n} maxabs={extra_maxabs:.3e}")
                rec["prefix_compute_ms"] = dict(cache.compute_ms)

                # --- paired timing blocks on steady feed A ---
                base_ms = []; var_ms = []; rounds = []
                # warmup both
                sessB.run(None, feedA); sessV.run(None, fA)
                for r in range(ROUNDS):
                    if r % 2 == 0:
                        sb, _ = G.bench(sessB, feedA, warmup=1, n=K); sv, _ = G.bench(sessV, fA, warmup=1, n=K)
                    else:
                        sv, _ = G.bench(sessV, fA, warmup=1, n=K); sb, _ = G.bench(sessB, feedA, warmup=1, n=K)
                    base_ms += sb["times_ms"]; var_ms += sv["times_ms"]
                    rounds.append({"base_mean": sb["mean"], "var_mean": sv["mean"], "base_med": sb["median"], "var_med": sv["median"],
                                   "delta_mean": round(sv["mean"] - sb["mean"], 2), "delta_med": round(sv["median"] - sb["median"], 2)})
                    log(f"  round {r}: base {sb['mean']}/{sb['median']} var {sv['mean']}/{sv['median']} delta {rounds[-1]['delta_mean']:+.2f}/{rounds[-1]['delta_med']:+.2f} ms")
                rv["timing_A"] = {"base": stats(base_ms), "var": stats(var_ms), "rounds": rounds,
                                  "delta_mean_all": round(float(np.mean(var_ms) - np.mean(base_ms)), 2),
                                  "delta_median_all": round(float(np.median(var_ms) - np.median(base_ms)), 2),
                                  "mean_round_delta": round(float(np.mean([r["delta_mean"] for r in rounds])), 2),
                                  "speedup_mean": round(float(np.mean(base_ms) / np.mean(var_ms)), 4)}
                log(f"  {label} A: base mean/med {rv['timing_A']['base']['mean']}/{rv['timing_A']['base']['median']} "
                    f"var {rv['timing_A']['var']['mean']}/{rv['timing_A']['var']['median']} "
                    f"delta_mean {rv['timing_A']['delta_mean_all']:+.2f} delta_med {rv['timing_A']['delta_median_all']:+.2f} "
                    f"speedup {rv['timing_A']['speedup_mean']}")
                rec["variants"][label] = rv; save()
                del sessV, fA, fB; gc.collect()
            except Exception as e:
                rv["error"] = str(e); rv["trace"] = traceback.format_exc()[-1800:]
                rec["variants"][label] = rv; save()
                log(f"{label} FAILED: {e}\n{rv['trace']}")
        del sessB, cache; gc.collect()
        rec["done"] = time.strftime("%H:%M:%S"); save()
    except Exception as e:
        rec["fatal"] = {"error": str(e), "trace": traceback.format_exc()[-2500:]}
        log(f"FATAL {e}\n{rec['fatal']['trace']}"); save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
