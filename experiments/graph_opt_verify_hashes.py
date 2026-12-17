"""Verify variants against baseline output hashes across 15 chunk geometries (exactness)."""
import json, gc, time, sys, traceback
from pathlib import Path
import numpy as np
import gopt_lib as G
from make_ref_hashes import build_feed_arrays, GEOMS

OUT = G.GOPT / "verify_hashes.json"
LOG = G.GOPT / "verify_hashes.log"
VARIANTS = [
    ["linpos"],
    ["nomask"],
    ["dw:exact_intconv"],
    ["dw:exact_shift"],
    ["kv"],
    ["linpos", "nomask", "dw:exact_intconv"],
    ["linpos", "nomask", "dw:exact_intconv", "kv"],
    ["dw:fp32_conv"],
]


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    ref = json.loads((G.GOPT / "ref_hashes.json").read_text())
    rec = {"variants": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lock = G.HeavyLock(); lock.acquire()
    cache = None
    try:
        conv, pk, pv = G.build_base_arrays()
        feeds = {}
        for (label, E, past, core, seed) in GEOMS:
            f = build_feed_arrays(E, past, seed, pk, pv)
            f.update(conv)
            feeds[label] = f
        if any("linpos" in v for v in VARIANTS):
            from frost.stream import stateful_encoder as se
            m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
            buf, params = G.extract_linpos_params(m); del m; gc.collect()
            pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
            cache = G.LinPosCache(pm.SerializeToString()); del pm; gc.collect()
        for tr in VARIANTS:
            label = "+".join(tr)
            rv = {"transforms": tr}
            try:
                has_lin = "linpos" in tr; has_kv = "kv" in tr
                b, info = G.build_model_bytes(tr)
                rv["info"] = info
                sess, cs = G.make_session(b); del b; gc.collect()
                rv["session_create_s"] = cs
                names = [o.name for o in sess.get_outputs()]
                ok_all = True; detail = {}
                for (g_label, E, past, core, seed) in GEOMS:
                    r = ref["feeds"][g_label]
                    fv = dict(feeds[g_label])
                    if has_kv: fv["core_keep"] = np.array(core, dtype=np.int64)
                    if has_lin:
                        o = cache.get(r["T_total"])
                        for k in range(24): fv[f"linear_pos_{k}"] = o[k]
                    outs = sess.run(None, fv)
                    # compare
                    bad = []; maxabs = 0.0; cosmin = 1.0; ndiff = 0
                    for nm, a in zip(names, outs):
                        if has_kv and (nm.startswith("present_key_") or nm.startswith("present_value_")):
                            exp_shape = r["kv_slice_shapes"][nm]; exp_hash = r["kv_slice_hashes"][nm]
                            hh = G.hash_outputs([a], [nm])[nm]
                            if list(a.shape) != exp_shape or hh[2] != exp_hash:
                                bad.append(nm); ok_all = False
                            continue
                        exp_shape = r["shapes"][nm]; exp_hash = r["hashes"][nm]
                        if list(a.shape) != exp_shape:
                            bad.append(nm + ":shape"); ok_all = False; continue
                        hh = G.hash_outputs([a], [nm])[nm]
                        if hh[2] != exp_hash:
                            bad.append(nm); ok_all = False
                            # compute diff vs baseline for diag only if non-exact variant present
                            ndiff += 1
                    detail[g_label] = {"ok": len(bad) == 0, "n_bad": len(bad), "bad_sample": bad[:4]}
                    del outs
                rv["exact_all"] = ok_all
                rv["geoms"] = detail
                n_ok = sum(1 for v in detail.values() if v["ok"])
                log(f"{label}: EXACT {n_ok}/{len(GEOMS)} geoms | inputs={info['n_inputs']} outputs={info['n_outputs']} nodes={info['n_nodes']} bytes={info['bytes_mb']}MB build={info['build_s']}s create={cs}s")
                del sess, names; gc.collect()
            except Exception as e:
                rv["error"] = str(e); rv["trace"] = traceback.format_exc()[-1500:]
                log(f"{label} FAILED: {e}\n{rv['trace']}")
            rec["variants"][label] = rv; save()
        if cache is not None:
            rec["prefix_compute_ms"] = dict(cache.compute_ms)
        save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
