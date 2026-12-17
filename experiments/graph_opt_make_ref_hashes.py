"""Compute exact output hashes for baseline on a battery of chunk geometries (one session, no variants held)."""
import json, gc, time, sys
from pathlib import Path
import numpy as np
import gopt_lib as G

OUT = G.GOPT / "ref_hashes.json"
LOG = G.GOPT / "make_ref_hashes.log"

# (name, E, past, core, seed)
GEOMS = [
    ("steady_168", 40, 128, 16, 7),
    ("ramp_40", 40, 0, 16, 21),
    ("ramp_56", 40, 16, 16, 22),
    ("ramp_72", 40, 32, 16, 29),
    ("ramp_88", 40, 48, 16, 23),
    ("ramp_104", 40, 64, 16, 27),
    ("ramp_120", 40, 80, 16, 30),
    ("ramp_136", 40, 96, 16, 31),
    ("ramp_152", 40, 112, 16, 24),
    ("e24_past128_152", 24, 128, 16, 11),
    ("tail_t77_c13", 13, 64, 13, 25),
    ("tail_t41_c9", 9, 32, 9, 26),
    ("tail_t159_c16", 31, 128, 16, 28),
    ("tail_t135_c7", 7, 128, 7, 32),
    ("tail_t168_c8", 40, 128, 8, 33),
]


def build_feed_arrays(E, past, seed, pk, pv):
    if past:
        pkk = {k: np.ascontiguousarray(v[:, :, :, :past]) for k, v in pk.items()}
        pvv = {k: np.ascontiguousarray(v[:, :, :past, :]) for k, v in pv.items()}
    else:
        pkk = {k: np.zeros((1, 8, 128, 0), np.float32) for k in pk}
        pvv = {k: np.zeros((1, 8, 0, 128), np.float32) for k in pv}
    return G.make_feed(E, {}, pkk, pvv, past=past, seed=seed)


def main():
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    lock = G.HeavyLock(); lock.acquire()
    try:
        conv, pk, pv = G.build_base_arrays()
        b, info = G.build_model_bytes(())
        sess, cs = G.make_session(b); del b; gc.collect()
        names = [o.name for o in sess.get_outputs()]
        feeds = {}
        for (label, E, past, core, seed) in GEOMS:
            f = build_feed_arrays(E, past, seed, pk, pv)
            f.update(conv)
            feeds[label] = f
        # save feeds meta + arrays needed to reconstruct (seeds/pasts); store only hashes (and sliced KV hashes)
        rec = {"info": info, "session_create_s": cs, "geoms": GEOMS, "feeds": {}}
        for (label, E, past, core, seed) in GEOMS:
            f = feeds[label]
            outs = sess.run(None, f)
            h = G.hash_outputs(outs, names)
            T_total = past + E
            hi = past + core; lo = max(0, hi - 128)
            kv_slice = {}
            for nm, arr in zip(names, outs):
                if nm.startswith("present_key_"):
                    kv_slice[nm] = G.hash_outputs([arr[:, :, :, lo:hi]], [nm])[nm]
                elif nm.startswith("present_value_"):
                    kv_slice[nm] = G.hash_outputs([arr[:, :, lo:hi, :]], [nm])[nm]
            rec["feeds"][label] = {"E": E, "past": past, "core": core, "seed": seed, "T_total": T_total,
                                   "T_rel": 2 * T_total - 1, "kv_lo": lo, "kv_hi": hi, "kv_keep": hi - lo,
                                   "shapes": {nm: h[nm][0] for nm in names},
                                   "hashes": {nm: h[nm][2] for nm in names},
                                   "kv_slice_hashes": {nm: v[2] for nm, v in kv_slice.items()},
                                   "kv_slice_shapes": {nm: v[0] for nm, v in kv_slice.items()}}
            log(f"{label}: E={E} past={past} core={core} T_total={T_total} keep={hi-lo} [{lo}:{hi}] out_shape={list(outs[names.index('outputs')].shape)}")
            del outs
        # also keep (don't write) big arrays; store JSON
        OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        log(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
        del sess; gc.collect()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
