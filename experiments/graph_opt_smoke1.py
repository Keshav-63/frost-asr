"""Smoke test: build baseline + variants, verify outputs + benchmark steady feed."""
import json, gc, time, sys, traceback
from pathlib import Path
import numpy as np
import gopt_lib as G

OUT = G.GOPT / "smoke1.json"
LOG = G.GOPT / "smoke1.log"


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"phases": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        # Feed A: steady state E=40, past=128, T_total=168; Feed B: E=24, past=16, T_total=40
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        pk16 = {k: np.ascontiguousarray(v[:, :, :, :16]) for k, v in pk.items()}
        pv16 = {k: np.ascontiguousarray(v[:, :, :16, :]) for k, v in pv.items()}
        feedB = G.make_feed(24, conv, pk16, pv16, past=16, seed=11)
        # ---------- baseline ----------
        b0, info0 = G.build_model_bytes(())
        log(f"baseline built: {info0}")
        sess, cs = G.make_session(b0)
        del b0; gc.collect()
        names = [o.name for o in sess.get_outputs()]
        stA, outA = G.bench(sess, feedA, warmup=3, n=10)
        stB, outB = G.bench(sess, feedB, warmup=2, n=5)
        refA = [np.array(o) for o in outA]; refB = [np.array(o) for o in outB]
        del outA, outB
        rec["baseline"] = {"info": info0, "session_create_s": cs, "A": stA, "B": stB}
        log(f"baseline: A mean {stA['mean']} med {stA['median']} min {stA['min']} | B mean {stB['mean']} med {stB['median']}")
        del sess; gc.collect(); save()

        # ---------- variant runs ----------
        def run_variant(label, transforms, extra_feed_fn=None, cmp_mode="all"):
            rec_v = {}
            try:
                t0 = time.perf_counter()
                b, info = G.build_model_bytes(transforms)
                sess, cs = G.make_session(b)
                del b; gc.collect()
                vnames = [o.name for o in sess.get_outputs()]
                extraA = extra_feed_fn(168, 16) if extra_feed_fn else None
                extraB = extra_feed_fn(40, 16) if extra_feed_fn else None
                fA = dict(feedA, **(extraA or {}))
                fB = dict(feedB, **(extraB or {}))
                stA, outA = G.bench(sess, fA, warmup=3, n=10)
                stB, outB = G.bench(sess, fB, warmup=2, n=5)
                # correctness
                if cmp_mode == "all":
                    cA = G.cmp_outputs(refA, outA, names)
                    cB = G.cmp_outputs(refB, outB, names)
                elif cmp_mode == "kv":
                    # compare non-KV outputs directly; KV against baseline slice (past + core = 128+16 -> lo=16, hi=144)
                    idx = {nm: i for i, nm in enumerate(names)}
                    vidx = {nm: i for i, nm in enumerate(vnames)}
                    cA = {"kv": True, "max_abs": 0.0, "n_ident_non_kv": 0, "n_non_kv": 0, "kv_ident": 0}
                    for nm in names:
                        if nm.startswith("present_key_") or nm.startswith("present_value_"):
                            k = int(nm.rsplit("_", 1)[1])
                            base = refA[idx[nm]]; var = outA[vidx[nm]]
                            if nm.startswith("present_key_"):
                                exp = base[:, :, :, 16:144]
                            else:
                                exp = base[:, :, 16:144, :]
                            assert var.shape == exp.shape, (nm, var.shape, exp.shape)
                            if np.array_equal(var, exp): cA["kv_ident"] += 1
                            else: cA["max_abs"] = max(cA["max_abs"], float(np.max(np.abs(var - exp))))
                        else:
                            cA["n_non_kv"] += 1
                            if np.array_equal(refA[idx[nm]], outA[vidx[nm]]): cA["n_ident_non_kv"] += 1
                    # feed B: past=16, E=24, core=16 -> lo=0, hi=32 (keep=32)
                    cB = {"kv": True, "max_abs": 0.0, "n_ident_non_kv": 0, "n_non_kv": 0, "kv_ident": 0}
                    for nm in names:
                        if nm.startswith("present_key_") or nm.startswith("present_value_"):
                            base = refB[idx[nm]]; var = outB[vidx[nm]]
                            exp = base[:, :, :, 0:32] if nm.startswith("present_key_") else base[:, :, 0:32, :]
                            assert var.shape == exp.shape, (nm, var.shape, exp.shape)
                            if np.array_equal(var, exp): cB["kv_ident"] += 1
                            else: cB["max_abs"] = max(cB["max_abs"], float(np.max(np.abs(var - exp))))
                        else:
                            cB["n_non_kv"] += 1
                            if np.array_equal(refB[idx[nm]], outB[vidx[nm]]): cB["n_ident_non_kv"] += 1
                rec_v = {"info": info, "session_create_s": cs, "A": stA, "B": stB, "cmpA": cA, "cmpB": cB}
                log(f"{label}: A mean {stA['mean']} med {stA['median']} min {stA['min']} | B mean {stB['mean']} | "
                    f"cmpA ident={cA.get('bit_identical_all', cA.get('kv_ident'))} diff={cA.get('n_diff', '')} maxabs={cA.get('max_abs_diff_float', cA.get('max_abs'))} "
                    f"build={info['build_s']}s create={cs}s bytes={info['bytes_mb']}MB")
                del sess, outA, outB, fA, fB
                gc.collect()
            except Exception as e:
                rec_v = {"error": str(e), "trace": traceback.format_exc()[-1500:]}
                log(f"{label} FAILED: {e}\n{rec_v['trace']}")
            rec["phases"][label] = rec_v
            save()

        prefix_bytes = None
        for tr in ["nomask", "dw:fp32_conv", "dw:exact_intconv", "dw:exact_shift"]:
            run_variant(tr, [tr])

        # ---------- linpos: build prefix cache from a freshly patched model ----------
        try:
            from frost.stream import stateful_encoder as se
            m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
            buf, params = G.extract_linpos_params(m)
            del m; gc.collect()
            pm = G.build_linpos_prefix_model(buf, params)
            del buf, params; gc.collect()
            prefix_bytes = pm.SerializeToString(); del pm; gc.collect()
            cache = G.LinPosCache(prefix_bytes)
            def extra_linpos(T_total, core):
                outs = cache.get(T_total)
                return {f"linear_pos_{k}": outs[k] for k in range(24)}
            run_variant("linpos", ["linpos"], extra_feed_fn=extra_linpos)
            rec["linpos_prefix"] = {"compute_ms": cache.compute_ms, "cache_shapes": {str(k): [list(x.shape) for x in v[:1]] for k, v in cache.cache.items()}}
            del cache; gc.collect()
        except Exception as e:
            rec["linpos_build_error"] = {"error": str(e), "trace": traceback.format_exc()[-1500:]}
            log(f"linpos build failed: {e}\n{rec['linpos_build_error']['trace']}")
        save()

        # ---------- kv ----------
        run_variant("kv", ["kv"], extra_feed_fn=lambda T_total, core: {"core_keep": np.array(core, dtype=np.int64)}, cmp_mode="kv")

        rec["done"] = time.strftime("%H:%M:%S")
        save()
    except Exception as e:
        rec["fatal"] = {"error": str(e), "trace": traceback.format_exc()[-2000:]}
        log(f"FATAL {e}\n{rec['fatal']['trace']}")
        save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
