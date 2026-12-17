"""Task 1a/1b: TV whole-file + Monsoon6 for U24, U16, whole baselines (sherpa direct + matched
manual single-shot), threads=2, frost.wer marks-kept, incremental greedy TDT. Temp only."""
from __future__ import annotations

import gc
import json
import sys
import time

import sv_lib as sv  # noqa: E402

OUT = sv.SV / "task1_tv_monsoon.json"


def main():
    sv.set_log("task1_tv_monsoon.log")
    out = {"threads": 2, "arena": True, "model": "combined lookahead_q=16 (built in memory bytes)",
           "normalizer": "sherpa_logmel(128) + whole-utterance per-feature population norm (combined_lib.mel_frontend)",
           "wer_normalizer": "frost.wer normaliser (marks kept), corpus WER/CER; greedy incremental TDT"}
    t_all = time.time()
    tv = sv.tv_item()
    mon = sv.monsoon_items()
    items = [tv] + mon
    sv.log(f"data ready: TV {tv['dur_s']:.2f}s T_mel={tv['raw'].shape[1]}, "
           f"monsoon6 {len(mon)} wavs total {sum(m['dur_s'] for m in mon):.2f}s")

    sv.ec.acquire_lock()
    try:
        # ---- sherpa direct whole-file baseline (TV + Monsoon6)
        sv.log("=== sherpa direct baseline (TV + monsoon6)")
        base = sv.sherpa_baseline(items, threads=2)
        out["sherpa_baseline"] = base
        sv.save_json(OUT, out)

        # ---- build combined lookahead_q=16 graph in memory + single encoder session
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
        sv.log(f"build+session done in {time.time()-t0:.1f}s")
        sv.ec.heartbeat()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)

        # ---- matched manual harness whole single-shot baseline
        sv.log("=== matched manual harness whole single-shot (combined graph one-shot, cache_len=0)")
        whole = {"sets": {}}
        for it in items:
            sv.ec.heartbeat()
            r = sv.run_whole_single_shot(streamer, tdt, it["mel"])
            d = r["text"]
            whole["sets"].setdefault(it["set"], []).append({
                "idx": it["idx"], "dur_s": round(it["dur_s"], 4), "audio_s": round(r["audio_s"], 4),
                "frames": r["frames"], "enc_s": round(r["enc_s"], 5), "dec_s": round(r["dec_s"], 5),
                "n_joins": r["n_joins"], "ref": it["ref"], "hyp": d,
                "wer": round(sv.wer(it["ref"], d), 4), "cer": round(sv.cer(it["ref"], d), 4),
            })
        # summarize
        for sname, utts in whole["sets"].items():
            refs = [u["ref"] for u in utts]
            hyps = [u["hyp"] for u in utts]
            audio_s = sum(u["dur_s"] for u in utts)
            enc_s = sum(u["enc_s"] for u in utts)
            dec_s = sum(u["dec_s"] for u in utts)
            whole.setdefault("summary", {})[sname] = {
                "n": len(utts), "wer": round(sv.corpus_wer(refs, hyps), 4), "cer": round(sv.corpus_cer(refs, hyps), 4),
                "audio_s": round(audio_s, 2), "enc_s": round(enc_s, 3), "dec_s": round(dec_s, 3),
                "enc_rtf": round(enc_s / audio_s, 4), "end2end_rtf": round((enc_s + dec_s) / audio_s, 4),
            }
            sv.log(f"  >>> whole-manual {sname}: {whole['summary'][sname]}")
        out["whole_manual_baseline"] = whole
        sv.save_json(OUT, out)

        # ---- U24, U16
        out.setdefault("configs", {})
        for key in ("U24", "U16"):
            cfg = sv.CFG[key]
            sv.log(f"=== {key}: {cfg}")
            t0 = time.time()
            r = sv.evaluate_items(streamer, tdt, items, cfg, key, heartbeat_cb=sv.ec.heartbeat, parity=True)
            r["eval_s"] = round(time.time() - t0, 1)
            out["configs"][key] = r
            sv.save_json(OUT, out)
            sv.log(f"=== {key} done in {r['eval_s']}s")
        del sess, streamer, tdt
        gc.collect()
        sv.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
