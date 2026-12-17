"""Diagnose long-utterance truncations seen in task1_libri180 (U24 idx 1008; U16 idx 1533/1701/567/1029).
Checks: incremental-vs-batch TDT parity, per-chunk token emission, whole single-shot manual TDT,
per-frame blank/duration stats and trace next_frame. Temp only."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import sv_lib as sv  # noqa: E402

OUT = sv.SV / "diag_trunc.json"


def main():
    sv.set_log("diag_trunc.log")
    sv.ec.acquire_lock()
    try:
        # load raw audio for specific test-clean rows
        wanted = {1008, 1533, 1701, 567, 1029}
        rows = sv._parquet_rows("test.clean.parquet", wanted, with_audio=True)
        items = []
        for gi in sorted(wanted):
            x = rows[gi]["audio"]
            raw = sv.raw_logmel(x)
            items.append({"set": "test-clean", "idx": gi, "ref": rows[gi]["text"], "raw": raw,
                          "mel": sv.norm_pop(raw), "dur_s": len(x) / 16000.0})
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)
        res = {}
        for key in ("U24", "U16"):
            cfg = sv.CFG[key]
            for it in items:
                sv.ec.heartbeat()
                r = streamer.run_lookahead(it["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True,
                                           collect_frames=True, lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"])
                frames = r.pop("enc_frames")
                btext, bjoins = sv.cl.batch_tdt(tdt, frames)
                w = sv.run_whole_single_shot(streamer, tdt, it["mel"])
                timed = sv.run_lookahead_timed(streamer, it["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                                               lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"])
                toks = [t for row in timed["rows"] for t in row["tokens"]]
                rec = {
                    "idx": it["idx"], "dur_s": round(it["dur_s"], 3), "frames": r["frames"],
                    "incremental": r["text"], "batch_tdt": btext, "parity": r["text"] == btext,
                    "whole_manual": w["text"], "whole_joins": w["n_joins"],
                    "inc_tokens": r["n_tokens"], "batch_joins": bjoins,
                    "chunks_tokens": [len(row["tokens"]) for row in timed["rows"]],
                    "last_frames": [t["frame"] for t in toks[-8:]],
                    "frame_norms": [round(float(np.linalg.norm(frames[i])), 2) for i in range(0, len(frames), 8)],
                    "ref": it["ref"],
                }
                res[f"{key}_{it['idx']}"] = rec
                sv.log(f"{key} idx={it['idx']} dur={it['dur_s']:.2f}s parity={rec['parity']} inc_tokens={r['n_tokens']} "
                       f"batch_joins={bjoins} chunks_tokens={rec['chunks_tokens']} last_frames={rec['last_frames']}")
                sv.log(f"  inc  : {r['text'][:220]!r}")
                sv.log(f"  batch: {btext[:220]!r}")
                sv.log(f"  whole: {w['text'][:220]!r}")
        res["note"] = ("U24 idx1008 expected frames 189 (T_mel 1507); U16 idx1533 129 frames etc. "
                       "chunks_tokens counts tokens emitted per chunk; last_frames = frames of last tokens.")
        sv.save_json(OUT, res)
        del sess, streamer, tdt
        gc.collect()
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
