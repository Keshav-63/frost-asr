"""Smoke test 2: depthwise conv variants (fp32_conv, exact_intconv, exact_shift) vs baseline."""
import json, gc, time, sys, traceback
from pathlib import Path
import numpy as np
import gopt_lib as G

OUT = G.GOPT / "smoke2.json"
LOG = G.GOPT / "smoke2.log"


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"phases": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        feedA = G.make_feed(40, conv, pk, pv, past=128, seed=7)
        pk16 = {k: np.ascontiguousarray(v[:, :, :, :16]) for k, v in pk.items()}
        pv16 = {k: np.ascontiguousarray(v[:, :, :16, :]) for k, v in pv.items()}
        feedB = G.make_feed(24, conv, pk16, pv16, past=16, seed=11)
        b0, info0 = G.build_model_bytes(())
        sess, cs = G.make_session(b0); del b0; gc.collect()
        names = [o.name for o in sess.get_outputs()]
        stA, outA = G.bench(sess, feedA, warmup=3, n=12)
        stB, outB = G.bench(sess, feedB, warmup=2, n=6)
        refA = [np.array(o) for o in outA]; refB = [np.array(o) for o in outB]
        del outA, outB, sess; gc.collect()
        rec["baseline"] = {"A": stA, "B": stB}
        log(f"baseline: A mean {stA['mean']} med {stA['median']} min {stA['min']} | B mean {stB['mean']} med {stB['median']} min {stB['min']}")
        save()

        for tr in ["dw:exact_intconv", "dw:fp32_conv", "dw:exact_shift"]:
            rv = {}
            try:
                b, info = G.build_model_bytes([tr])
                sess, cs = G.make_session(b); del b; gc.collect()
                stA, outA = G.bench(sess, feedA, warmup=3, n=12)
                stB, outB = G.bench(sess, feedB, warmup=2, n=6)
                cA = G.cmp_outputs(refA, outA, names); cB = G.cmp_outputs(refB, outB, names)
                # also max diff on outputs only
                rv = {"info": info, "session_create_s": cs, "A": stA, "B": stB, "cmpA": cA, "cmpB": cB}
                log(f"{tr}: A mean {stA['mean']} med {stA['median']} min {stA['min']} | B mean {stB['mean']} med {stB['median']} | "
                    f"identA={cA['bit_identical_all']} n_diff={cA['n_diff']} maxabs={cA['max_abs_diff_float']:.3e} "
                    f"build={info['build_s']}s bytes={info['bytes_mb']}")
                del sess, outA, outB; gc.collect()
            except Exception as e:
                rv = {"error": str(e), "trace": traceback.format_exc()[-1500:]}
                log(f"{tr} FAILED: {e}\n{rv['trace']}")
            rec["phases"][tr] = rv; save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
