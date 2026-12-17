"""Task 3: streaming latency (real-time pacing simulation) for U24 and U16 on a few Libri utts
and TV (+ mid-utterance TV segment for first-token latency). Uses run_lookahead_timed (copy of
combined_lib.run_lookahead + wall-clock/trace capture) and an arrival-grid simulation:
audio bursts every 1.28 s (128 mel frames); call j ready at 1.28*ceil(window_end_mel/128);
sequential processing finish = max(ready, prev_finish) + chunk_wall. Token frame t covers audio
[0.08 t, 0.08 (t+1)]. Temp only; checkpointed after each config."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import sv_lib as sv  # noqa: E402

OUT = sv.SV / "task3_latency.json"


def summarize_run(timed, dur_s, ref=None):
    audio_s = timed["T_mel"] / 100.0
    rows = timed["rows"]
    enc = [r["enc_s"] * 1000 for r in rows]
    dec = [r["dec_s"] * 1000 for r in rows]
    wall = [r["chunk_wall_s"] * 1000 for r in rows]
    sim = sv.simulate_latency(timed, dur_s)
    toks = sim["tokens"]
    chunks = sim["chunks"]
    # first token latency: wall time (stream start t=0) when first token is emitted under burst / continuous arrival
    first_tok = None
    if toks:
        t0 = toks[0]
        ch = next(c for c in chunks if c["chunk"] == t0["chunk"])
        first_tok = {
            "frame": t0["frame"], "piece": t0["piece"], "frame_end_s": t0["frame_end_s"],
            "first_token_latency_burst_s": ch["finish_burst_s"],
            "first_token_latency_cont_s": ch["finish_cont_s"],
            "first_token_latency_window_s": ch["window_end_s"],
            "lag_burst_s": t0["lag_burst_s"], "lag_avail_s": t0["lag_avail_s"],
            "lag_window_s": t0["lag_window_s"],
        }
    return {
        "dur_s": round(dur_s, 3), "T_mel": timed["T_mel"], "audio_s": round(audio_s, 3),
        "n_chunks": timed["n_chunks"], "frames": timed["frames"], "n_tokens": timed["n_tokens"],
        "enc_ms": sv.stat_summary(enc), "dec_ms": sv.stat_summary(dec), "chunk_wall_ms": sv.stat_summary(wall),
        "enc_s": round(sum(r["enc_s"] for r in rows), 4), "dec_s": round(sum(r["dec_s"] for r in rows), 4),
        "chunk_wall_s": round(sum(r["chunk_wall_s"] for r in rows), 4),
        "enc_rtf": round(sum(r["enc_s"] for r in rows) / audio_s, 4),
        "end2end_rtf": round((sum(r["enc_s"] for r in rows) + sum(r["dec_s"] for r in rows)) / audio_s, 4),
        "chunk_wall_rtf": round(sum(r["chunk_wall_s"] for r in rows) / audio_s, 4),
        "token_lag_window_s": sv.stat_summary([t["lag_window_s"] for t in toks]),
        "token_lag_cont_s": sv.stat_summary([t["lag_cont_s"] for t in toks]),
        "token_lag_burst_s": sv.stat_summary([t["lag_burst_s"] for t in toks]),
        "token_lag_avail_s": sv.stat_summary([t["lag_avail_s"] for t in toks]),
        "max_backlog_s": round(max(c["backlog_s"] for c in chunks), 4) if chunks else None,
        "first_token": first_tok,
        "text": timed["text"], "ref": ref,
        "chunks": chunks, "tokens": toks,
    }


def main():
    sv.set_log("task3_latency.log")
    out = {"threads": 2, "arena": True, "model": "combined lookahead_q=16 (built in memory bytes)",
           "pacing": "burst arrivals every 1.28 s (128 mel frames), burst k at wall t=1.28*k; call ready = "
                     "1.28*ceil(window_end_mel/128); sequential finish=max(ready,prev_finish)+chunk_wall_s",
           "token_frame_time": "frame t covers audio [0.08*t, 0.08*(t+1)]; frame_end=0.08*(t+1)",
           "lag_defs": {
               "lag_window_s": "window_end_audio_time - frame_end (intrinsic lookahead, no arrival grid/processing)",
               "lag_cont_s": "wall emission time under continuous 1x arrival - frame_end",
               "lag_burst_s": "wall emission time under 1.28 s burst arrival - frame_end (includes processing)",
               "lag_avail_s": "audio time available at emission (burst grid: 1.28*floor(finish_burst/1.28), capped at dur) - frame_end",
           }}
    t_all = time.time()

    # select 4 Libri utts across duration quantiles from 60+30 subset
    libri = sv.load_libri_raw(clean_n=60, other_n=30)
    ranked = sorted(range(len(libri)), key=lambda i: libri[i]["dur_s"])
    picks = []
    for q in (0.10, 0.40, 0.70, 0.90):
        i = ranked[min(len(ranked) - 1, int(round(q * (len(ranked) - 1))))]
        if i not in picks:
            picks.append(i)
    # add longest utt if not already
    if ranked[-1] not in picks:
        picks.append(ranked[-1])
    sel = [libri[i] for i in picks]
    sv.log("selected Libri utts: " + ", ".join(f"{r['set']}[{r['idx']}] {r['dur_s']:.2f}s" for r in sel))
    tv = sv.tv_item()
    crop_a, crop_b = 20.0, 30.0
    xa, xb = int(crop_a * 16000), int(crop_b * 16000)
    crop_x = tv["audio"][xa:xb]
    crop_raw = sv.raw_logmel(crop_x)
    crop = {"set": "tv_segment", "idx": 0, "ref": None, "raw": crop_raw, "mel": sv.norm_pop(crop_raw),
            "dur_s": len(crop_x) / 16000.0}
    items = sel + [tv, crop]

    out["selected_libri"] = [{"set": r["set"], "idx": r["idx"], "dur_s": round(r["dur_s"], 3), "ref": r["ref"]}
                             for r in sel]
    out["tv"] = {"dur_s": round(tv["dur_s"], 3)}
    out["tv_segment"] = {"start_s": crop_a, "end_s": crop_b, "dur_s": round(crop["dur_s"], 3)}

    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        t1 = time.time()
        nbytes = len(b)
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        out["build"] = {"build_s": round(time.time() - t0, 1), "bytes_mb": round(nbytes / 1e6, 1),
                        "session_create_s": round(time.time() - t1, 1)}
        sv.log(f"build+session done: {out['build']}")
        sv.ec.heartbeat()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)

        # warmup (not recorded): run first selected utt once with timed runner
        wres = sv.run_lookahead_timed(streamer, sel[0]["mel"], Q=16, L=32, mask_mode="chunk_full",
                                      lookahead=24, hide_lookahead_keys=False)
        sv.log(f"warmup done: {sel[0]['dur_s']:.2f}s text={wres['text'][:60]!r}")
        out.setdefault("configs", {})
        for key in ("U24", "U16"):
            if key in out["configs"] and out["configs"][key].get("complete"):
                continue
            cfg = sv.CFG[key]
            sv.ec.heartbeat()
            sv.log(f"=== {key}: {cfg}")
            res_cfg = {"config": cfg, "runs": []}
            for i, it in enumerate(items):
                # verify timed runner reproduces original transcript on TV (largest) and first utt
                timed = sv.run_lookahead_timed(streamer, it["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                                               lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"])
                if i in (0, len(items) - 2):
                    ref_res = streamer.run_lookahead(it["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                                                     decode=True, collect_frames=False, lookahead=cfg["lookahead"],
                                                     hide_lookahead_keys=cfg["hide"])
                    same = (ref_res["text"] == timed["text"])
                    assert same, (key, i, ref_res["text"][:80], timed["text"][:80])
                    sv.log(f"  parity timed-vs-combined_lib text: {same} ({it['set']}[{it['idx']}])")
                s = summarize_run(timed, it["dur_s"], ref=it["ref"])
                s["name"] = f"{it['set']}[{it['idx']}]"
                s["set"] = it["set"]
                s["idx"] = it["idx"]
                res_cfg["runs"].append(s)
                sv.log(f"  {key} {s['name']} dur={s['dur_s']}s chunks={s['n_chunks']} enc ms mean/p95="
                       f"{s['enc_ms']['mean']}/{s['enc_ms']['p95']} e2e_rtf={s['end2end_rtf']} "
                       f"lag_window p50/p95={s['token_lag_window_s']['p50']}/{s['token_lag_window_s']['p95']} "
                       f"lag_burst p50/p95={s['token_lag_burst_s']['p50']}/{s['token_lag_burst_s']['p95']} "
                       f"lag_avail p50/p95={s['token_lag_avail_s']['p50']}/{s['token_lag_avail_s']['p95']} "
                       f"first_tok_burst={s['first_token']['first_token_latency_burst_s'] if s['first_token'] else None}")
                sv.ec.heartbeat()
            # aggregates over Libri selected utts (exclude tv full and tv segment)
            lib_runs = [r for r in res_cfg["runs"] if r["set"] in ("test-clean", "test-other")]
            enc_all = [x for r in lib_runs for x in [r["enc_ms"]]]  # placeholder not used
            enc_vals = []
            dec_vals = []
            wall_vals = []
            toks_all = []
            chunks_all = []
            for r in lib_runs:
                # rebuild raw lists from chunks/tokens
                enc_vals += [c["enc_ms"] for c in r["chunks"]]
                dec_vals += [c["dec_ms"] for c in r["chunks"]]
                wall_vals += [c["chunk_wall_ms"] for c in r["chunks"]]
                toks_all += r["tokens"]
                chunks_all += r["chunks"]
            audio_lib = sum(r["dur_s"] for r in lib_runs)
            res_cfg["libri_agg"] = {
                "n_utts": len(lib_runs), "audio_s": round(audio_lib, 3), "n_chunks": len(chunks_all),
                "n_tokens": len(toks_all),
                "enc_ms": sv.stat_summary(enc_vals), "dec_ms": sv.stat_summary(dec_vals),
                "chunk_wall_ms": sv.stat_summary(wall_vals),
                "e2e_rtf": round((sum(r["enc_s"] + r["dec_s"] for r in lib_runs)) / audio_lib, 4),
                "chunk_wall_rtf": round(sum(r["chunk_wall_s"] for r in lib_runs) / audio_lib, 4),
                "token_lag_window_s": sv.stat_summary([t["lag_window_s"] for t in toks_all]),
                "token_lag_cont_s": sv.stat_summary([t["lag_cont_s"] for t in toks_all]),
                "token_lag_burst_s": sv.stat_summary([t["lag_burst_s"] for t in toks_all]),
                "token_lag_avail_s": sv.stat_summary([t["lag_avail_s"] for t in toks_all]),
            }
            res_cfg["complete"] = True
            out["configs"][key] = res_cfg
            sv.save_json(OUT, out)
            sv.log(f"=== {key} done, saved {OUT}")
        del sess, streamer, tdt
        gc.collect()
        sv.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
