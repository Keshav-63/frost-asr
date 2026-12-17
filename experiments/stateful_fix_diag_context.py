"""Second diagnostic (dynamic DQL session):
1) U24 idx1008: compare L=32 vs L=64 streamed frames per chunk (first differing chunk), L=64 vs L=128 vs -1.
2) Lookahead A sweep (16/20/24/28) x L (32/64/-1) for U16 failures (1533/1701/567/1029) + control; tests
   whether A=16 lookahead depth is the second failure mode.
3) TV: U24 L sweep (32/64/128/-1) WER/tokens/enc timings.
4) KV-slice parity on a longer GOOD clip (idx 1247, 12.75s) full vs sliced32 frames/text; and 1008 L=64
   full vs sliced64; TV U24 L=64 sliced64 timing/accuracy.
5) Token-level detail for U16 idx1533/1701 with A=16 vs A=24 (chunks_tokens, text)."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import fix_lib as fx  # noqa: E402
sv = fx.sv

OUT = fx.SV / "diag_context.json"


def r4(a):
    return [round(float(x), 4) for x in np.asarray(a).ravel()]


def main():
    fx.set_log("diag_context.log")
    out = {}
    if OUT.exists():
        try:
            out = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    t_all = time.time()
    clips = {it["idx"]: it for it in fx.load_clean_rows([0, 567, 1008, 1029, 1247, 1533, 1701])}
    tv = sv.tv_item()
    sv.log(f"clips: {[(i, round(clips[i]['dur_s'], 2)) for i in sorted(clips)]}")

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        out["build"] = {"build_session_s": round(time.time() - t0, 1)}
        sv.log(f"dynamic session built {out['build']}")
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)

        # ---------- 1) U24 idx1008 L=32 vs L=64 vs 128 vs -1 frame comparison ----------
        if "p1_1008_L" not in out:
            sv.log("=== P1: U24 idx1008 streamed frames by L")
            it = clips[1008]; cfg = fx.CFG["U24"]
            runs = {}
            for L in (32, 64, 128, -1):
                r = fx.run_stream(streamer, it["mel"], Q=16, L=L, lookahead=24, hide_lookahead_keys=False,
                                  collect_frames=True, decode=True)
                runs[L] = r
            P1 = {"tokens": {str(L): runs[L]["n_tokens"] for L in runs},
                  "wer": {str(L): round(sv.wer(it["ref"], runs[L]["text"]), 4) for L in runs},
                  "chunk_tokens": {str(L): runs[L]["chunk_tokens"] for L in runs},
                  "pairs": {}}
            ref_fr = runs[64]["enc_frames"]
            for L in (32, 128, -1):
                fr = runs[L]["enc_frames"]
                diff = fr - ref_fr
                maxa = np.abs(diff).max(axis=1)
                cos = (fr * ref_fr).sum(1) / np.maximum(np.linalg.norm(fr, axis=1) * np.linalg.norm(ref_fr, axis=1), 1e-12)
                chunk_d = []
                for c in range(runs[L]["n_chunks"]):
                    a, b_ = 16 * c, min(len(maxa), 16 * c + 16)
                    chunk_d.append({"chunk": c, "maxabs_max": round(float(maxa[a:b_].max()), 3),
                                    "maxabs_mean": round(float(maxa[a:b_].mean()), 3),
                                    "cos_mean": round(float(cos[a:b_].mean()), 5), "cos_min": round(float(cos[a:b_].min()), 5)})
                P1["pairs"][f"L{L}_vs_L64"] = {"chunk": chunk_d}
            first_diff_chunk = None
            for cd in P1["pairs"]["L32_vs_L64"]["chunk"]:
                if cd["maxabs_max"] > 1e-4:
                    first_diff_chunk = cd["chunk"]; break
            P1["first_diff_chunk_L32_vs_L64"] = first_diff_chunk
            out["p1_1008_L"] = P1
            sv.log(f"  P1 1008 tokens by L: {P1['tokens']} wer {P1['wer']} first diff chunk L32 vs L64: {first_diff_chunk}")
            sv.log("  P1 chunk maxabs L32-vs-L64: " + str([c["maxabs_max"] for c in P1["pairs"]["L32_vs_L64"]["chunk"]]))
            sv.log("  P1 chunk maxabs L128-vs-L64: " + str([c["maxabs_max"] for c in P1["pairs"]["L128_vs_L64"]["chunk"]]))
            fx.sv.save_json(OUT, out)

        # ---------- 2) A sweep x L for U16 failures + control ----------
        if "p2_A_L" not in out:
            sv.log("=== P2: lookahead A x mask L sweep")
            P2 = {}
            for idx in (0, 1533, 1701, 567, 1029, 1247):
                it = clips[idx]
                for L in (32, 64, -1):
                    for A in (16, 20, 24):
                        sv.ec.heartbeat()
                        r = fx.run_stream(streamer, it["mel"], Q=16, L=L, lookahead=A, hide_lookahead_keys=False, decode=True)
                        key = f"idx{idx}_L{L}_A{A}"
                        P2[key] = {"idx": idx, "L": L, "A": A, "n_tokens": r["n_tokens"], "wer": round(sv.wer(it["ref"], r["text"]), 4),
                                   "cer": round(sv.cer(it["ref"], r["text"]), 4), "chunk_tokens": r["chunk_tokens"],
                                   "text": r["text"]}
                        sv.log(f"  P2 idx={idx} L={L} A={A}: tokens={r['n_tokens']} wer={sv.wer(it['ref'], r['text']):.3f} "
                               f"chunks_tokens={r['chunk_tokens']} hyp={r['text'][:65]!r}")
            out["p2_A_L"] = P2
            fx.sv.save_json(OUT, out)

        # ---------- 3) TV L sweep U24 ----------
        if "p3_tv_L" not in out:
            sv.log("=== P3: TV U24 mask L sweep")
            P3 = {}
            for L in (32, 64, 128, -1):
                sv.ec.heartbeat()
                r = fx.run_stream(streamer, tv["mel"], Q=16, L=L, lookahead=24, hide_lookahead_keys=False, decode=True)
                cs = np.array([x["enc_s"] for x in r["rows"]], dtype=np.float64)
                P3[f"L{L}"] = {"n_tokens": r["n_tokens"], "wer": round(sv.wer(tv["ref"], r["text"]), 4),
                               "cer": round(sv.cer(tv["ref"], r["text"]), 4), "enc_s": round(r["enc_s"], 3),
                               "chunk_ms_mean": round(float(cs.mean() * 1000), 1),
                               "chunk_ms_p95": round(float(np.percentile(cs, 95) * 1000), 1),
                               "text": r["text"]}
                sv.log(f"  P3 TV U24 L={L}: tokens={r['n_tokens']} wer={P3[f'L{L}']['wer']} cer={P3[f'L{L}']['cer']} "
                       f"enc_s={P3[f'L{L}']['enc_s']} chunk_ms={P3[f'L{L}']['chunk_ms_mean']}")
            out["p3_tv_L"] = P3
            fx.sv.save_json(OUT, out)

        # ---------- 4) KV-slice parity on longer good clip + 1008 L64 + TV L64 ----------
        if "p4_slice_parity" not in out:
            sv.log("=== P4: KV-slice parity (longer good clip idx1247 U24; 1008 L64; TV L64)")
            P4 = {}
            # idx 1247 U24 L=32 full vs sliced32
            it = clips[1247]; cfg = fx.CFG["U24"]
            full = fx.run_stream(streamer, it["mel"], Q=16, L=32, lookahead=24, collect_frames=True, decode=True)
            sli = fx.run_stream(streamer, it["mel"], Q=16, L=32, lookahead=24, collect_frames=True, decode=True, cache_window=32)
            d = fx.frame_divergence(sli["enc_frames"], full["enc_frames"])
            chunk_max = [round(float(d["max_abs"][16 * c:min(full["frames"], 16 * c + 16)].max()), 3) for c in range(full["n_chunks"])]
            chunk_cosmin = [round(float(d["cos"][16 * c:min(full["frames"], 16 * c + 16)].min()), 5) for c in range(full["n_chunks"])]
            P4["idx1247_U24_L32"] = {
                "text_equal": full["text"] == sli["text"], "full_tokens": full["n_tokens"], "sliced_tokens": sli["n_tokens"],
                "full_wer": round(sv.wer(it["ref"], full["text"]), 4), "sliced_wer": round(sv.wer(it["ref"], sli["text"]), 4),
                "sliced_vs_full_maxabs_max": round(float(d["max_abs"].max()), 3),
                "sliced_vs_full_cos_min": round(float(d["cos"].min()), 5),
                "chunk_maxabs_max": chunk_max, "chunk_cos_min": chunk_cosmin,
                "full_text": full["text"], "sliced_text": sli["text"],
                "full_chunk_ms_mean": round(float(np.mean([x["enc_s"] for x in full["rows"]]) * 1000), 1),
                "sliced_chunk_ms_mean": round(float(np.mean([x["enc_s"] for x in sli["rows"]]) * 1000), 1),
            }
            sv.log(f"  P4 1247 U24 L32 full-vs-sliced32: text_eq={P4['idx1247_U24_L32']['text_equal']} maxabs_max={P4['idx1247_U24_L32']['sliced_vs_full_maxabs_max']} "
                   f"cos_min={P4['idx1247_U24_L32']['sliced_vs_full_cos_min']} chunk maxabs={chunk_max}")
            # 1008 U24 L=64 full vs sliced64
            it = clips[1008]
            full = fx.run_stream(streamer, it["mel"], Q=16, L=64, lookahead=24, collect_frames=True, decode=True)
            sli = fx.run_stream(streamer, it["mel"], Q=16, L=64, lookahead=24, collect_frames=True, decode=True, cache_window=64)
            d = fx.frame_divergence(sli["enc_frames"], full["enc_frames"])
            P4["idx1008_U24_L64"] = {
                "text_equal": full["text"] == sli["text"], "full_tokens": full["n_tokens"], "sliced_tokens": sli["n_tokens"],
                "full_wer": round(sv.wer(it["ref"], full["text"]), 4), "sliced_wer": round(sv.wer(it["ref"], sli["text"]), 4),
                "sliced_vs_full_maxabs_max": round(float(d["max_abs"].max()), 3),
                "sliced_vs_full_cos_min": round(float(d["cos"].min()), 5),
                "full_chunk_tokens": full["chunk_tokens"], "sliced_chunk_tokens": sli["chunk_tokens"],
                "full_text": full["text"], "sliced_text": sli["text"],
            }
            sv.log(f"  P4 1008 U24 L64 full-vs-sliced64: text_eq={P4['idx1008_U24_L64']['text_equal']} full_wer={P4['idx1008_U24_L64']['full_wer']} sliced_wer={P4['idx1008_U24_L64']['sliced_wer']} "
                   f"maxabs_max={P4['idx1008_U24_L64']['sliced_vs_full_maxabs_max']} cos_min={P4['idx1008_U24_L64']['sliced_vs_full_cos_min']}")
            # TV U24 L=64 full vs sliced64 timing/accuracy
            full = fx.run_stream(streamer, tv["mel"], Q=16, L=64, lookahead=24, decode=True)
            sli = fx.run_stream(streamer, tv["mel"], Q=16, L=64, lookahead=24, decode=True, cache_window=64)
            for label, r in (("full", full), ("sliced64", sli)):
                cs = np.array([x["enc_s"] for x in r["rows"]], dtype=np.float64)
                P4[f"tv_U24_L64_{label}"] = {
                    "n_tokens": r["n_tokens"], "text_equal_to_other": r["text"] == full["text"],
                    "wer": round(sv.wer(tv["ref"], r["text"]), 4), "cer": round(sv.cer(tv["ref"], r["text"]), 4),
                    "enc_s": round(r["enc_s"], 3), "enc_rtf": round(r["enc_s"] / tv["dur_s"], 4),
                    "chunk_ms_mean": round(float(cs.mean() * 1000), 1),
                    "chunk_ms_p95": round(float(np.percentile(cs, 95) * 1000), 1),
                    "chunk_ms_max": round(float(cs.max() * 1000), 1), "text": r["text"],
                }
                sv.log(f"  P4 TV U24 L64 {label}: tokens={r['n_tokens']} wer={sv.wer(tv['ref'], r['text']):.4f} enc_rtf={P4[f'tv_U24_L64_{label}']['enc_rtf']} chunk_ms_mean={P4[f'tv_U24_L64_{label}']['chunk_ms_mean']}")
            out["p4_slice_parity"] = P4
            fx.sv.save_json(OUT, out)

        del sess, streamer, tdt
        gc.collect()
        sv.log(f"diag_context done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
