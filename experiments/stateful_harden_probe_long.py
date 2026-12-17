"""Probe collapse rate of fixed U24 (L=128, KV slice W=128, A=24) on out-of-set long Libri clips
(20 clean + 20 other >=9 s), short clips (8+8), known special clips (1008/1533/1701/567/1029/258/1455),
and synthetic silence/noise/silence-padded clips. Collects per-chunk streaming signals (tokens,
joiner blank stats, frame stats, input energy), whole single-shot reference, frame divergence, and
tests alternative configs on collapsing clips. Saves probe_long.json."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import harden_lib as hd  # noqa: E402
sv = hd.sv; fx = hd.fx; cl = hd.cl
OUT = hd.HD / "probe_long.json"
CFG_FIX = {"Q": 16, "L": 128, "lookahead": 24, "cache_window": 128}


def main():
    hd.set_log("probe_long.log")
    out = {}
    if OUT.exists():
        try:
            out = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    t_all = time.time()
    items = hd.load_items(hd.HD / "harden_sets.json", tags=("long", "short"))
    items += hd.load_known_items()
    base = next(it for it in items if it["tag"] == "test-clean_long" and it["idx"] not in (1455,))
    syn = hd.make_synthetic_items(base)
    items += syn
    hd.log(f"loaded {len(items)} items: long={sum(1 for i in items if i['tag'].endswith('_long'))}, "
           f"short={sum(1 for i in items if i['tag'].endswith('_short'))}, known={sum(1 for i in items if i['tag']=='known')}, synth={len(syn)}")

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = cl.make_session(b, threads=2, arena=True)
        del b; gc.collect()
        out["build_s"] = round(time.time() - t0, 1)
        hd.log(f"dynamic session built {out['build_s']}s")
        tdt = cl.TDTDecoder(threads=2)
        streamer = cl.CombinedStreamer(sess, tdt=tdt)

        results = out.setdefault("items", {})
        for n, it in enumerate(items):
            key = f"{it['tag']}:{it['idx']}" if it["tag"] != "synthetic" else f"synthetic:{it['name']}"
            if key in results:
                continue
            sv.ec.heartbeat()
            t1 = time.time()
            res = hd.run_stream_signals(streamer, it["mel"], raw_mel=it["raw"], audio=it["x"], Q=16,
                                        L=CFG_FIX["L"], lookahead=CFG_FIX["lookahead"],
                                        cache_window=CFG_FIX["cache_window"], collect_frames=True)
            enc_frames = res.pop("enc_frames")
            w = fx.whole_frames(streamer, tdt, it["mel"])
            wf = w["frames"]
            # frame divergence per chunk vs whole single-shot
            cos = (enc_frames * wf).sum(1) / np.maximum(np.linalg.norm(enc_frames, axis=1) * np.linalg.norm(wf, axis=1), 1e-12)
            diff = enc_frames - wf
            maxabs = np.abs(diff).max(axis=1)
            nch = res["n_chunks"]
            chunk_div = []
            for c in range(nch):
                a, b_ = 16 * c, min(res["frames"], 16 * c + 16)
                chunk_div.append({"chunk": c, "cos_mean": round(float(cos[a:b_].mean()), 4),
                                  "cos_min": round(float(cos[a:b_].min()), 4),
                                  "maxabs_max": round(float(maxabs[a:b_].max()), 2)})
            ref = it["ref"]
            stream_wer = round(sv.wer(ref, res["text"]), 4) if ref else None
            whole_wer = round(sv.wer(ref, w["text"]), 4) if ref else None
            rec = {
                "tag": it["tag"], "set": it["set"], "idx": it["idx"], "name": it.get("name"), "dur_s": round(it["dur_s"], 3),
                "T_mel": res["T_mel"], "frames": res["frames"], "n_chunks": nch,
                "ref": ref, "stream_text": res["text"], "whole_text": w["text"],
                "stream_wer": stream_wer, "whole_wer": whole_wer,
                "stream_tokens": res["n_tokens"], "whole_tokens": len(w["text"].split()),
                "chunk_tokens": res["chunk_tokens"], "tok_frames": [t["frame"] for t in res["trace"]],
                "rows": res["rows"], "chunk_div": chunk_div,
                "cos_mean": round(float(cos.mean()), 4), "cos_min": round(float(cos.min()), 4),
                "stream_enc_s": round(res["enc_s"], 3), "stream_dec_s": round(res["dec_s"], 3),
                "whole_enc_s": round(w["enc_s"], 3), "whole_dec_s": round(w["dec_s"], 3),
                "stream_rtf": round((res["enc_s"] + res["dec_s"]) / max(1e-9, it["dur_s"]), 4),
                "whole_rtf": round((w["enc_s"] + w["dec_s"]) / max(1e-9, it["dur_s"]), 4),
            }
            # preliminary collapse flag (will be refined in analysis)
            coll = False
            if ref and stream_wer is not None and stream_wer > 0.30:
                coll = True
            if rec["whole_tokens"] > 0 and res["n_tokens"] < 0.7 * rec["whole_tokens"]:
                coll = True
            rec["collapse_prelim"] = coll
            results[key] = rec
            hd.log(f"  [{n+1}/{len(items)}] {key} dur={it['dur_s']:.2f}s chunks={nch} tok={res['n_tokens']}/{rec['whole_tokens']} "
                   f"WER s={stream_wer} w={whole_wer} coll={coll} chunks_tokens={res['chunk_tokens']} ({time.time()-t1:.1f}s)")
            if (n + 1) % 5 == 0:
                hd.save_json(OUT, out)

        hd.save_json(OUT, out)
        # ---- alternative config tests on collapsing clips (out-of-set long + known)
        alt = out.setdefault("alt_configs", {})
        coll_keys = [k for k, v in results.items() if v.get("collapse_prelim") and v["tag"] in ("test-clean_long", "test-other_long", "known")]
        hd.log(f"=== alt configs on {len(coll_keys)} collapsing clips: {coll_keys}")
        alt_cfgs = {
            "A32_L128_s128": dict(L=128, lookahead=32, cache_window=128),
            "A28_L128_s128": dict(L=128, lookahead=28, cache_window=128),
            "A24_L64_s64": dict(L=64, lookahead=24, cache_window=64),
            "A24_L32_full": dict(L=32, lookahead=24, cache_window=None),
        }
        for k in coll_keys:
            if k in alt:
                continue
            rec = results[k]
            # rebuild item: find by tag/idx
            if rec["tag"] == "known":
                it = next(i for i in items if i["tag"] == "known" and i["idx"] == rec["idx"])
            else:
                it = next(i for i in items if i["tag"] == rec["tag"] and i["idx"] == rec["idx"])
            R = {}
            for cname, kw in alt_cfgs.items():
                sv.ec.heartbeat()
                r = fx.run_stream(streamer, it["mel"], Q=16, decode=True, **kw)
                R[cname] = {"tokens": r["n_tokens"], "wer": round(sv.wer(it["ref"], r["text"]), 4),
                            "chunk_tokens": r["chunk_tokens"], "enc_s": round(r["enc_s"], 3),
                            "text": r["text"]}
                hd.log(f"  alt {k} {cname}: tokens={r['n_tokens']} wer={R[cname]['wer']:.4f} chunks_tokens={r['chunk_tokens']}")
            alt[k] = R
            hd.save_json(OUT, out)

        del sess, streamer, tdt; gc.collect()
        hd.log(f"probe_long done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
