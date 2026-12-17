"""Root-cause diagnosis for long-utterance streaming truncations (Libri 180 U24 idx 1008; U16 idx
1533/1701/567/1029) and long-audio chunk cost (TV). Dynamic-DQL lookahead_q=16 combined graph.
Parts: A) streamed vs whole single-shot frame divergence + token-stop timeline; B) H2 mask L sweep
(L=32/64/128/unlimited); C) H3 runner-side KV cache slicing (W=L=32) parity + failing clips + TV
timing; D) H4 tail zero-lookahead-padding variant. Saves diag_rootcause.json (checkpointed)."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import fix_lib as fx  # noqa: E402
sv = fx.sv

OUT = fx.SV / "diag_rootcause.json"
FAIL = [("U24", 1008), ("U16", 1533), ("U16", 1701), ("U16", 567), ("U16", 1029)]


def rlist(a, nd=4):
    return [round(float(x), nd) for x in np.asarray(a).ravel()]


def main():
    fx.set_log("diag_rootcause.log")
    out = {}
    if OUT.exists():
        try:
            out = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    t_all = time.time()

    idxs = [0] + sorted({i for _, i in FAIL})
    clips = {it["idx"]: it for it in fx.load_clean_rows(idxs)}
    sv.log(f"clips loaded: {[(i, round(clips[i]['dur_s'], 2)) for i in idxs]}")
    tv = sv.tv_item()

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        nbytes = len(b)
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        out["build"] = {"bytes_mb": round(nbytes / 1e6, 1), "session_s": round(time.time() - t0, 1)}
        sv.log(f"dynamic session built: {out['build']}")
        sv.ec.heartbeat()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)

        # ================= PART A: frame divergence + token stop timeline =================
        if "A_frames" not in out:
            sv.log("=== PART A: streamed vs whole single-shot frame divergence")
            A = {}
            whole_cache = {}
            for idx in idxs:
                it = clips[idx]
                sv.ec.heartbeat()
                w = fx.whole_frames(streamer, tdt, it["mel"])
                whole_cache[idx] = w
                for key in ("U24", "U16"):
                    cfg = fx.CFG[key]
                    sv.ec.heartbeat()
                    res = fx.run_stream(streamer, it["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                                        lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"],
                                        collect_frames=True, decode=True)
                    div = fx.frame_divergence(res["enc_frames"], w["frames"])
                    cos = div["cos"]; rel = div["rel_l2"]; mabs = div["max_abs"]
                    T = res["frames"]
                    n_ch = res["n_chunks"]
                    chunk_agg = []
                    for c in range(n_ch):
                        a, b_ = 16 * c, min(T, 16 * c + 16)
                        tok_frames = [t["frame"] for t in res["trace"] if 16 * c <= t["frame"] < 16 * c + 16]
                        chunk_agg.append({
                            "chunk": c, "frames": [int(a), int(b_)],
                            "cos_mean": round(float(cos[a:b_].mean()), 4), "cos_min": round(float(cos[a:b_].min()), 4),
                            "rel_mean": round(float(rel[a:b_].mean()), 4),
                            "maxabs_max": round(float(mabs[a:b_].max()), 2),
                            "tokens": len(tok_frames), "token_frames": tok_frames,
                        })
                    pos = {}
                    for p in range(16):
                        ii = [16 * c + p for c in range(n_ch) if 16 * c + p < T]
                        if ii:
                            pos[str(p)] = {"cos_mean": round(float(cos[ii].mean()), 4),
                                           "cos_min": round(float(cos[ii].min()), 4),
                                           "maxabs_max": round(float(mabs[ii].max()), 2)}
                    onset = {}
                    for thr in (0.999, 0.99, 0.95, 0.9, 0.8, 0.5):
                        hits = np.where(cos < thr)[0]
                        onset[str(thr)] = ({"frame": int(hits[0]), "chunk": int(hits[0] // 16),
                                            "pos": int(hits[0] % 16)} if len(hits) else None)
                    # first chunk with 0 tokens after which tokens never resume / token stop frame
                    zero_chunks = [c for c, ca in enumerate(chunk_agg) if ca["tokens"] == 0]
                    last_tok = res["trace"][-1]["frame"] if res["trace"] else None
                    first_zero_run = None
                    cc = 0
                    while cc < n_ch and chunk_agg[cc]["tokens"] > 0:
                        cc += 1
                    first_zero_from = cc if cc < n_ch else None
                    rec = {
                        "idx": idx, "cfg": key, "dur_s": round(it["dur_s"], 3), "T": T, "n_chunks": n_ch,
                        "ref": it["ref"], "whole_text": w["text"], "stream_text": res["text"],
                        "whole_frames_equal_diag": True,
                        "stream_tokens": res["n_tokens"], "last_token_frame": last_tok,
                        "chunk_tokens": res["chunk_tokens"], "first_chunk_with_zero_tokens": first_zero_from,
                        "onset": onset,
                        "cos": rlist(cos, 4), "rel_l2": rlist(rel, 4), "max_abs": rlist(mabs, 2),
                        "chunk_agg": chunk_agg, "pos_agg": pos,
                    }
                    A[f"{key}_{idx}"] = rec
                    sv.log(f"  A {key} idx={idx} T={T} chunks={n_ch} tokens={res['n_tokens']} last_tok={last_tok} "
                           f"chunk_tokens={res['chunk_tokens']} cos min/mean={cos.min():.4f}/{cos.mean():.4f} "
                           f"onset.99={onset['0.99']} onset.95={onset['0.95']} onset.9={onset['0.9']} onset.8={onset['0.8']} onset.5={onset['0.5']}")
                    sv.log(f"     stream: {res['text'][:110]!r}")
                    sv.log(f"     whole : {w['text'][:110]!r}")
            out["A_frames"] = A
            fx.sv.save_json(OUT, out)

        # ================= PART B: H2 mask L sweep =================
        if "B_L_sweep" not in out:
            sv.log("=== PART B: H2 mask L sweep on failing clips")
            B = {}
            for key, idx in FAIL:
                it = clips[idx]
                cfg = fx.CFG[key]
                for L in (32, 64, 128, -1):
                    sv.ec.heartbeat()
                    res = fx.run_stream(streamer, it["mel"], Q=cfg["Q"], L=L, mask_mode=cfg["mask_mode"],
                                        lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"], decode=True)
                    ref = it["ref"]
                    B[f"{key}_{idx}_L{L}"] = {
                        "key": key, "idx": idx, "L": L, "n_tokens": res["n_tokens"], "n_chunks": res["n_chunks"],
                        "wer": round(sv.wer(ref, res["text"]), 4), "cer": round(sv.cer(ref, res["text"]), 4),
                        "text": res["text"], "chunk_tokens": res["chunk_tokens"],
                        "enc_s": round(res["enc_s"], 3)}
                    sv.log(f"  B {key} idx={idx} L={L}: tokens={res['n_tokens']} wer={sv.wer(ref, res['text']):.3f} "
                           f"chunks_tokens={res['chunk_tokens']} hyp={res['text'][:70]!r}")
            out["B_L_sweep"] = B
            sv.save_json(OUT, out)

        # ================= PART C: H3 KV cache slicing =================
        if "C_kv_slice" not in out:
            sv.log("=== PART C: H3 runner-side KV cache slicing (cache_window=32)")
            C = {}
            # 1) control clip parity: unsliced vs sliced vs whole frames
            c0 = clips[0]; cfg = fx.CFG["U24"]
            full = fx.run_stream(streamer, c0["mel"], Q=cfg["Q"], L=32, lookahead=cfg["lookahead"], collect_frames=True)
            sli = fx.run_stream(streamer, c0["mel"], Q=cfg["Q"], L=32, lookahead=cfg["lookahead"], collect_frames=True,
                                cache_window=32)
            wh = fx.whole_frames(streamer, tdt, c0["mel"])
            d_fs = fx.frame_divergence(sli["enc_frames"], full["enc_frames"])
            d_sw = fx.frame_divergence(sli["enc_frames"], wh["frames"])
            d_fw = fx.frame_divergence(full["enc_frames"], wh["frames"])
            C["control_idx0_U24"] = {
                "dur_s": round(c0["dur_s"], 3), "text_equal_sliced_vs_full": sli["text"] == full["text"],
                "full_text": full["text"], "sliced_text": sli["text"],
                "sliced_vs_full_maxabs_max": round(float(d_fs["max_abs"].max()), 5),
                "sliced_vs_full_cos_min": round(float(d_fs["cos"].min()), 6),
                "sliced_vs_whole_cos_mean": round(float(d_sw["cos"].mean()), 5),
                "full_vs_whole_cos_mean": round(float(d_fw["cos"].mean()), 5),
                "sliced_vs_whole_maxabs_max": round(float(d_sw["max_abs"].max()), 4),
                "full_vs_whole_maxabs_max": round(float(d_fw["max_abs"].max()), 4),
                "sliced_enc_s": round(sli["enc_s"], 4), "full_enc_s": round(full["enc_s"], 4),
            }
            sv.log(f"  C control idx0 U24: text_equal={sli['text']==full['text']} sliced-vs-full maxabs={d_fs['max_abs'].max():.5f} "
                   f"cos_min={d_fs['cos'].min():.6f}; vs whole cos mean sliced={d_sw['cos'].mean():.5f} full={d_fw['cos'].mean():.5f}")
            # 2) failing clips with failing cfg + sliced
            for key, idx in FAIL:
                it = clips[idx]; cfg = fx.CFG[key]
                sv.ec.heartbeat()
                sli = fx.run_stream(streamer, it["mel"], Q=cfg["Q"], L=32, mask_mode=cfg["mask_mode"],
                                    lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"], collect_frames=True,
                                    decode=True, cache_window=32)
                res_full = None
                # compare against whole frames
                wh = fx.whole_frames(streamer, tdt, it["mel"])
                d_sw = fx.frame_divergence(sli["enc_frames"], wh["frames"])
                C[f"fail_{key}_{idx}"] = {
                    "key": key, "idx": idx, "n_tokens": sli["n_tokens"], "n_chunks": sli["n_chunks"],
                    "wer": round(sv.wer(it["ref"], sli["text"]), 4), "cer": round(sv.cer(it["ref"], sli["text"]), 4),
                    "chunk_tokens": sli["chunk_tokens"], "text": sli["text"],
                    "sliced_vs_whole_cos_mean": round(float(d_sw["cos"].mean()), 4),
                    "sliced_vs_whole_cos_min": round(float(d_sw["cos"].min()), 4),
                    "sliced_vs_whole_maxabs_max": round(float(d_sw["max_abs"].max()), 2),
                    "enc_s": round(sli["enc_s"], 3),
                }
                sv.log(f"  C {key} idx={idx} sliced: tokens={sli['n_tokens']} wer={sv.wer(it['ref'], sli['text']):.3f} "
                       f"chunks_tokens={sli['chunk_tokens']} vs-whole cos mean/min={d_sw['cos'].mean():.4f}/{d_sw['cos'].min():.4f} "
                       f"hyp={sli['text'][:70]!r}")
                sv.ec.heartbeat()
            # 3) TV timing + accuracy, unsliced vs sliced (U24 and U16)
            for key in ("U24", "U16"):
                cfg = fx.CFG[key]
                for label, kw in (("full", {}), ("sliced32", {"cache_window": 32})):
                    sv.ec.heartbeat()
                    res = fx.run_stream(streamer, tv["mel"], Q=cfg["Q"], L=32, mask_mode=cfg["mask_mode"],
                                        lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"], decode=True, **kw)
                    cs = np.array([r["enc_s"] for r in res["rows"]], dtype=np.float64)
                    rec = {
                        "key": key, "variant": label, "n_chunks": res["n_chunks"], "n_tokens": res["n_tokens"],
                        "wer": round(sv.wer(tv["ref"], res["text"]), 4), "cer": round(sv.cer(tv["ref"], res["text"]), 4),
                        "enc_s": round(res["enc_s"], 3), "dec_s": round(res["dec_s"], 3),
                        "enc_rtf": round(res["enc_s"] / tv["dur_s"], 4),
                        "e2e_rtf": round((res["enc_s"] + res["dec_s"]) / tv["dur_s"], 4),
                        "chunk_ms_mean": round(float(cs.mean() * 1000), 1),
                        "chunk_ms_p50": round(float(np.median(cs) * 1000), 1),
                        "chunk_ms_p95": round(float(np.percentile(cs, 95) * 1000), 1),
                        "chunk_ms_max": round(float(cs.max() * 1000), 1),
                        "chunk_ms_first5_last5": [round(float(x) * 1000, 1) for x in cs[:5]] + [round(float(x) * 1000, 1) for x in cs[-5:]],
                        "text": res["text"],
                    }
                    C[f"tv_{key}_{label}"] = rec
                    sv.log(f"  C TV {key} {label}: {rec['n_chunks']} chunks enc_s={rec['enc_s']} enc_rtf={rec['enc_rtf']} "
                           f"chunk ms mean/p50/p95/max={rec['chunk_ms_mean']}/{rec['chunk_ms_p50']}/{rec['chunk_ms_p95']}/{rec['chunk_ms_max']} "
                           f"WER={rec['wer']} tokens={rec['n_tokens']}")
            out["C_kv_slice"] = C
            sv.save_json(OUT, out)

        # ================= PART D: H4 tail padding variant =================
        if "D_tail" not in out:
            sv.log("=== PART D: H4 tail zero-lookahead-padding variant")
            D = {}
            for key, idx in (("U24", 1008), ("U24", 0)):
                it = clips[idx]; cfg = fx.CFG[key]
                res = fx.run_stream(streamer, it["mel"], Q=cfg["Q"], L=32, mask_mode=cfg["mask_mode"],
                                    lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"], decode=True,
                                    collect_frames=True, tail_pad_zeros=True)
                wh = fx.whole_frames(streamer, tdt, it["mel"])
                div = fx.frame_divergence(res["enc_frames"], wh["frames"])
                D[f"{key}_{idx}"] = {
                    "n_tokens": res["n_tokens"], "wer": round(sv.wer(it["ref"], res["text"]), 4),
                    "chunk_tokens": res["chunk_tokens"], "last_chunk_E": res["rows"][-1]["T_new"],
                    "last_chunk_core": res["rows"][-1]["core"],
                    "cos_last16_mean": round(float(div["cos"][-16:].mean()), 4),
                    "cos_min": round(float(div["cos"].min()), 4),
                    "text": res["text"], "whole_text": wh["text"],
                }
                sv.log(f"  D {key} idx={idx} tail_pad_zeros: tokens={res['n_tokens']} wer={sv.wer(it['ref'], res['text']):.3f} "
                       f"lastE={res['rows'][-1]['T_new']} lastcore={res['rows'][-1]['core']} cos_last16_mean={div['cos'][-16:].mean():.4f}")
            out["D_tail"] = D
            sv.save_json(OUT, out)

        del sess, streamer, tdt
        gc.collect()
        sv.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
